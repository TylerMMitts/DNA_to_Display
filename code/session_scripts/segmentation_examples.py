# Example sheets of what d2d's final segmentation draws, per dataset and structure.
#
# For every held-out image (not in the 30-image reference sample) the dataset's final recipe
# (the models the pipeline chose, learned structure definitions) segments each structure, and
# the result is scored against the reference mask: IoU for regions, F1 at IoU >= 0.5 for
# counted structures. The sheet shows the 10 best-scoring images, each as a pair:
#   left  = the pipeline's segmentation (gold)   right = the reference (green)
# with its score; the header gives the median score over all held-out images and how many
# there are, so the examples can be read against the typical case.
# Writes results/playground/segmentation_examples/<dataset>__<structure>.png and index.csv.
#   uv run --offline --locked --extra segmentation python code/session_scripts/segmentation_examples.py [datasets]
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2d  # noqa: E402,F401
from d2d import mask_check as MC, zoo  # noqa: E402
from d2d.measure import measure_array  # noqa: E402
from d2d.project import Dataset, host_path  # noqa: E402
from d2d.stages.images import render  # noqa: E402
import pipeline_segmentation_eval as E  # noqa: E402

OUT = ROOT / 'results' / 'playground' / 'segmentation_examples'
OUT.mkdir(parents=True, exist_ok=True)
CHECKS = ROOT / 'results' / 'playground' / ('pipeline_segmentation_' + __import__('os').environ.get('EVAL_TAG', 'run2'))
TILE, N = 220, 10
try:
    FONT = ImageFont.truetype('arial.ttf', 15)
    BIG = ImageFont.truetype('arialbd.ttf', 20)
except OSError:
    FONT = BIG = None
NAMES = {'subject': 'outline', 'inner': 'inner region'}


def outline(img, m, colour):
    o = img.copy()
    m = np.asarray(m) > 0
    edge = ndimage.binary_dilation(m ^ ndimage.binary_erosion(m), iterations=1)
    o[edge] = colour
    return o


def f1(pred_lab, ref_lab):
    pr, gt = np.asarray(pred_lab, np.int64), np.asarray(ref_lab, np.int64)
    ng, npd = int(len(np.unique(gt)) - (0 in gt)), int(len(np.unique(pr)) - (0 in pr))
    if not ng or not npd:
        return 0.0
    both = (gt > 0) & (pr > 0)
    k = pr.max() + 1
    pairs, inter = np.unique(gt[both] * k + pr[both], return_counts=True)
    ga, pa = np.bincount(gt.ravel()), np.bincount(pr.ravel())
    g, p = pairs // k, pairs % k
    tp = int(((inter / (ga[g] + pa[p] - inter)) >= 0.5).sum())
    return 2 * tp / (ng + npd)


def run(name):
    spec_all = E.DATASETS[name]
    ds = Dataset(name)
    recipe = dict((ds.config().get('traits') or {}).get('recipe') or {})
    if spec_all.get('original'):
        check = json.loads((CHECKS / f'{name}.json').read_text())
        recipe = zoo.with_learned(recipe, check.get('learned_blobs') or [])
        recipe['zoo'] = check.get('picks') or []
        if 'fewshot_dinov2' in zoo.models_in(recipe['zoo']):
            recipe['fewshot_path'] = str(zoo.fewshot_path(ds))
    picked = {p['structure']: p['model'] for p in recipe.get('zoo') or []}
    spec = spec_all['spec']
    structures = spec_all['truth'] if isinstance(spec_all['truth'], list) else [spec_all['truth']]
    meta = pd.read_csv(ds.scaled_metadata_path()).set_index('image_id')
    index = pd.read_csv(ds.image_index_path).set_index('image_id')
    refs = {s['image_id'] for s in MC.sample(ds)}
    pool = [i for i in meta.index if i not in refs] or list(meta.index)
    pool = list(pd.Series(pool).sample(min(60, len(pool)), random_state=1)) if len(pool) > 60 else pool
    d = dict(ds.decision('images') or {})
    d = d.get('decision', d)
    d['canvas_px'] = (ds.config().get('images') or {}).get('canvas_px', d.get('canvas_px'))
    masks_dir = {p.stem: p for p in (host_path(ds.config()['source']) / 'masks').rglob('*') if p.is_file()}
    rows = {s: [] for s in structures}
    # Models in their own environment run once over all images (not once per image).
    zoo.prepare_batch(recipe.get('zoo') or [],
                      [np.asarray(Image.open(ds.scaled_dir() / meta.loc[i, 'scaled_filename']).convert('RGB')) for i in pool])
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
                score = float((pred & ref).sum() / u) if u else np.nan
            else:
                labels = spec['points'][s]
                ref = placed if labels == 'instances' else ndimage.label(np.isin(placed, labels))[0]
                pred = masks.get(s)
                if pred is None:
                    gen = next((b['name'] for b in recipe.get('blobs', []) if b['name'] == s), None)
                    pred = masks.get(gen, np.zeros(img.shape[:2], bool))
                pred = ndimage.label(np.asarray(pred) > 0)[0]
                score = f1(pred, ref)
            rows[s].append((score, iid, img, pred, ref))
    zoo.release()
    index_rows = []
    for s, items in rows.items():
        items = [x for x in items if np.isfinite(x[0])]
        if not items:
            continue
        items.sort(key=lambda x: -x[0])
        med = float(np.median([x[0] for x in items]))
        metric = 'IoU' if s in ('subject', 'inner') else 'F1'
        model = picked.get(s, 'generic recipe')
        top = items[:N]
        cols, rws = 5, (len(top) + 4) // 5
        W, H = cols * (2 * TILE + 12), 70 + rws * (TILE + 28)
        sheet = Image.new('RGB', (W, H), 'white')
        dr = ImageDraw.Draw(sheet)
        title = f"{spec_all['label']} - {NAMES.get(s, s)} - model: {model}"
        dr.text((10, 8), title, fill='black', font=BIG)
        dr.text((10, 38), f'Best {len(top)} of {len(items)} held-out images ({metric}).  Median over all {len(items)}: '
                          f'{med:.2f}.  Left: pipeline (gold).  Right: reference (green).', fill=(60, 60, 60), font=FONT)
        for k, (score, iid, img, pred, ref) in enumerate(top):
            x, y = (k % cols) * (2 * TILE + 12), 70 + (k // cols) * (TILE + 28)
            a = Image.fromarray(outline(img, pred, (241, 184, 45))).resize((TILE, TILE))
            b = Image.fromarray(outline(img, ref, (40, 190, 80))).resize((TILE, TILE))
            sheet.paste(a, (x, y))
            sheet.paste(b, (x + TILE + 2, y))
            dr.text((x + 4, y + TILE + 4), f'{metric} {score:.2f}   rank {k + 1}/{len(items)}', fill='black', font=FONT)
        f = OUT / f'{name}__{s}.png'
        sheet.save(f)
        index_rows.append({'dataset': name, 'structure': s, 'model': model, 'metric': metric, 'images': len(items),
                           'median': med, 'best10_min': top[-1][0], 'best10_max': top[0][0], 'file': f.name})
        print(name, s, model, f'median {med:.2f}', f'top10 {top[-1][0]:.2f}-{top[0][0]:.2f}', flush=True)
    return index_rows


if __name__ == '__main__':
    names = sys.argv[1:] or list(E.DATASETS)
    out = []
    for n in names:
        out += run(n)
    old = OUT / 'index.csv'
    prev = pd.read_csv(old) if old.exists() else pd.DataFrame()
    if len(prev):
        prev = prev[~prev.dataset.isin(names)]
    pd.concat([prev, pd.DataFrame(out)]).to_csv(old, index=False)
    print('done ->', OUT)
