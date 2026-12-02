# One overview sheet of d2d's final segmentation on every benchmark dataset, after the fixes.
#
# Per dataset, one row: 4 held-out images (not in the 30-image reference sample), each as a pair
#   left = the pipeline's final segmentation   right = the reference mask
# with every structure drawn in the same colours on both sides (outline gold, inner region blue,
# counted objects red). The picks are the current selection rule (zoo.choose) applied to the latest
# eval run's reference scores; the row label gives the models and the held-out r values from that
# run. The 4 images are the best by mean score (IoU for regions, F1 for objects) over the
# structures; the label also gives the median over all held-out images, for the typical case.
# Writes results/playground/segmentation_examples/overview_all_datasets.png
#   uv run --offline --locked --extra segmentation python code/session_scripts/segmentation_overview.py
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import d2d  # noqa: E402,F401
from d2d import mask_check as MC, zoo  # noqa: E402
from d2d.measure import measure_array  # noqa: E402
from d2d.project import Dataset, host_path  # noqa: E402
from d2d.stages.images import render  # noqa: E402
import pipeline_segmentation_eval as E  # noqa: E402
from segmentation_examples import f1  # noqa: E402

PLAY = ROOT / 'results' / 'playground'
OUT = PLAY / 'segmentation_examples' / 'overview_all_datasets.png'
RUNS = ['run4', 'run3']          # latest first
TILE, PER_ROW, POOL = 200, 4, 40
COL = {'subject': (241, 184, 45), 'inner': (60, 140, 255), 'objects': (230, 50, 50)}
try:
    FONT = ImageFont.truetype('arial.ttf', 14)
    BOLD = ImageFont.truetype('arialbd.ttf', 16)
    BIG = ImageFont.truetype('arialbd.ttf', 24)
except OSError:
    FONT = BOLD = BIG = None
NICE = {'subject': 'outline', 'inner': 'inner', 'nuclei_count': 'count', 'nuclei_mean_area_px': 'size',
        'subject_area_px': 'area', 'inner_area_px': 'inner area'}


def latest(name):
    for r in RUNS:
        p = PLAY / f'pipeline_segmentation_{r}'
        if (p / f'{name}.json').exists():
            return r, json.loads((p / f'{name}.json').read_text()), pd.read_csv(p / 'summary.csv')
    raise SystemExit(f'no eval run for {name}')


def edges(lab):
    lab = np.asarray(lab)
    e = np.zeros(lab.shape, bool)
    e[:-1] |= lab[:-1] != lab[1:]
    e[1:] |= lab[:-1] != lab[1:]
    e[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    e[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    return ndimage.binary_dilation(e & (lab > 0), iterations=1)   # each object's own border


def draw(img, layers):
    o = img.copy()
    for kind, lab in layers:
        o[edges(lab)] = COL[kind]
    return o


def trait_text(summary, name):
    s = summary[(summary.dataset == name) & (summary.recipe == 'pipeline')]
    parts = []
    for _, r in s.iterrows():
        t = r.trait.replace('_mean_area_px', ' size').replace('_count', ' count').replace('_area_px', ' area')
        t = t.replace('subject', 'outline')
        parts.append(f'{t} {r.r:.2f}' if pd.notna(r.r) else f'{t} -')
    return 'held-out r: ' + ', '.join(parts)


def row(name):
    cfg = E.DATASETS[name]
    run, check, summary = latest(name)
    ds = Dataset(name)
    recipe = dict((ds.config().get('traits') or {}).get('recipe') or {})
    recipe = zoo.with_learned(recipe, check.get('learned_blobs') or [])
    recipe['zoo'] = zoo.choose(check['scores'])
    if 'fewshot_dinov2' in zoo.models_in(recipe['zoo']):
        recipe['fewshot_path'] = str(zoo.fewshot_path(ds))
    spec = cfg['spec']
    structures = cfg['truth'] if isinstance(cfg['truth'], list) else [cfg['truth']]
    meta = pd.read_csv(ds.scaled_metadata_path()).set_index('image_id')
    index = pd.read_csv(ds.image_index_path).set_index('image_id')
    refs = {s['image_id'] for s in MC.sample(ds)}
    pool = [i for i in meta.index if i not in refs] or list(meta.index)
    if len(pool) > POOL:
        pool = list(pd.Series(pool).sample(POOL, random_state=1))
    d = dict(ds.decision('images') or {})
    d = d.get('decision', d)
    d['canvas_px'] = (ds.config().get('images') or {}).get('canvas_px', d.get('canvas_px'))
    masks_dir = {p.stem: p for p in (host_path(ds.config()['source']) / 'masks').rglob('*') if p.is_file()}
    zoo.prepare_batch(recipe['zoo'], [np.asarray(Image.open(ds.scaled_dir() / meta.loc[i, 'scaled_filename']).convert('RGB'))
                                      for i in pool])
    items = []
    for iid in pool:
        mp = masks_dir.get(Path(str(meta.loc[iid, 'relpath'])).stem)
        if mp is None:
            continue
        lab = np.asarray(Image.open(mp))
        lab = lab[..., 0] if lab.ndim == 3 else lab
        px = index.loc[iid].get('pixel_size_um', np.nan)
        _, _, placed = render(index.loc[iid, 'source_path'], d, float(px) if pd.notna(px) else 0.0,
                              float(meta.loc[iid].get('scale_factor', 1.0)), label=lab)
        img = np.asarray(Image.open(ds.scaled_dir() / meta.loc[iid, 'scaled_filename']).convert('RGB'))
        _, masks = measure_array(img.astype(np.float32) / 255, recipe, return_masks=True)
        scores, mine, theirs = [], [], []
        for s in structures:
            if s in ('subject', 'inner'):
                sel = spec.get(s, 'foreground' if s == 'subject' else None)
                ref = (placed > 0 if sel == 'foreground' else np.isin(placed, sel)) if sel else None
                if ref is None:
                    continue
                if s == 'subject':
                    ref = ndimage.binary_fill_holes(ref)
                pred = np.asarray(masks.get(s, np.zeros(img.shape[:2], bool)), bool)
                u = (pred | ref).sum()
                scores.append(float((pred & ref).sum() / u) if u else 0.0)
                mine.append((s, pred.astype(np.int32)))
                # drawn as one region: the root stele reference is a mesh of cells, whose every
                # gap would otherwise be outlined (scores above use the mask as it is)
                theirs.append((s, ndimage.binary_fill_holes(ndimage.binary_closing(ref, iterations=3)).astype(np.int32)))
            else:
                labels = spec['points'][s]
                ref = placed if labels == 'instances' else ndimage.label(np.isin(placed, labels))[0]
                pred = masks.get(s)
                if pred is None:
                    pred = np.zeros(img.shape[:2], bool)
                pred = ndimage.label(np.asarray(pred) > 0)[0]
                scores.append(f1(pred, ref))
                mine.append(('objects', pred))
                theirs.append(('objects', np.asarray(ref, np.int64)))
        if scores:
            items.append((float(np.mean(scores)), img, mine, theirs))
    zoo.release()
    items.sort(key=lambda x: -x[0])
    med = float(np.median([x[0] for x in items]))
    models = '; '.join(f"{NICE.get(p['structure'], p['structure'])}: {p['model']}"
                       + (f" (size: {p['size_model']})" if p.get('size_model') else '') for p in recipe['zoo'])
    head = f"{cfg['label']}"
    sub = (f"models - {models or 'generic recipe'}" + ('' if 'subject' not in structures or any(
        p['structure'] == 'subject' for p in recipe['zoo']) else '; outline: generic recipe'))
    stats = f"{trait_text(summary, name)}   |   mean overlap of these 4: {np.mean([x[0] for x in items[:PER_ROW]]):.2f}, median over {len(items)} held-out: {med:.2f}"
    print(name, run, models, f'median {med:.2f}', flush=True)
    return head, sub, stats, items[:PER_ROW]


def main():
    names = sys.argv[1:] or list(E.DATASETS)
    rows = [row(n) for n in names]
    pair_w = 2 * TILE + 6
    W = PER_ROW * pair_w + (PER_ROW - 1) * 14 + 24
    RH = 66 + TILE + 22
    H = 96 + len(rows) * RH
    sheet = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), 'd2d final segmentation, every benchmark dataset (current selection rule, held-out images)', fill='black', font=BIG)
    dr.text((12, 44), 'Each pair: left = pipeline, right = reference mask.  Same colours on both:  outline gold,  inner region blue,  '
                      'counted objects red.', fill=(60, 60, 60), font=FONT)
    dr.text((12, 64), 'r values: pipeline traits vs reference traits on held-out images.  Overlap: IoU for regions, F1 for objects, '
                      'averaged over the structures.', fill=(60, 60, 60), font=FONT)
    for k, (head, sub, stats, items) in enumerate(rows):
        y0 = 96 + k * RH
        dr.line([(12, y0 - 6), (W - 12, y0 - 6)], fill=(210, 210, 210), width=1)
        dr.text((12, y0), head, fill='black', font=BOLD)
        dr.text((12, y0 + 22), sub, fill=(40, 40, 40), font=FONT)
        dr.text((12, y0 + 40), stats, fill=(40, 40, 40), font=FONT)
        for j, (score, img, mine, theirs) in enumerate(items):
            x = 12 + j * (pair_w + 14)
            y = y0 + 62
            sheet.paste(Image.fromarray(draw(img, mine)).resize((TILE, TILE)), (x, y))
            sheet.paste(Image.fromarray(draw(img, theirs)).resize((TILE, TILE)), (x + TILE + 6, y))
            dr.text((x + 2, y + TILE + 3), f'pipeline  (overlap {score:.2f})', fill='black', font=FONT)
            dr.text((x + TILE + 8, y + TILE + 3), 'reference', fill='black', font=FONT)
    sheet.save(OUT)
    print('saved', OUT)


if __name__ == '__main__':
    main()
