# Can d2d identify and segment traits on biological images it was never built for?
#
# Seven image types with expert ground-truth masks (dataset/segmentation_benchmarks/):
#   bbbc039      fluorescence nuclei (U2OS)                 instances: nuclei
#   tnbc         H&E histology, breast cancer               instances: nuclei
#   bbbc010      C. elegans, brightfield                    region: worms (all of them)
#   epfl_em      FIB-SEM hippocampus                        region + instances: mitochondria
#   gmi_rosette  Arabidopsis rosette, top-view photo        region: plant
#   stare        retinal fundus photo                       region: vessels
#   widiv        maize root cross-section (laser ablation)  stele, vessels (zoo_check.json, earlier run)
# No genotypes: only the trait step is tested. Every image is padded to a square and scaled
# to 512 px like d2d's prepared images (masks with nearest neighbour).
#
# For each dataset:
#   router   SigLIP2's vote over 12 images against the expected image type
#   segment  every candidate d2d has for the structure, scored on the ground truth:
#            the generic trial recipe (subject, inner region, each blob type), SAM 2.1 at the
#            subject centre, few-shot DINOv2 (2-fold cross-validated on the ground truth),
#            Cellpose-SAM, micro-SAM 2, Omnipose and HoVer-Net.
#            Regions: IoU (boundary pixels marked 'ignore' excluded). Instances: F1 of
#            detections matched one to one at IoU >= 0.5, and count error.
#   traits   the structure's trait (count, area, area share) from the generic recipe's best
#            and from the best candidate, against the same trait from the ground truth.
# Writes results/playground/segmentation_benchmark/{scores,traits,router}.csv, summary.json and
# one contact sheet per dataset (image | ground truth | generic recipe | best model).
#   uv run --offline --locked --extra segmentation python code/session_scripts/segmentation_benchmark.py [datasets...]
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import d2d  # noqa: E402,F401  (model folders on E:)
from d2d import zoo  # noqa: E402
from d2d.measure import measure_array  # noqa: E402
from d2d.stages.traits import TRIAL_RECIPE  # noqa: E402

B = ROOT / 'dataset' / 'segmentation_benchmarks'
OUT = ROOT / 'results' / 'playground' / 'segmentation_benchmark'
OUT.mkdir(parents=True, exist_ok=True)
N = 24
S = 512
IGNORE = 255
rng = np.random.default_rng(0)


# ---- loading -------------------------------------------------------------------------------
def to_u8(a):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, (0.5, 99.8))
    g = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return (g * 255).astype(np.uint8)


def rgb(a):
    a = np.asarray(a)
    if a.ndim == 2:
        a = to_u8(a) if a.dtype != np.uint8 else a
        return np.repeat(a[..., None], 3, -1)
    return a[..., :3].astype(np.uint8)


def square(img, masks):
    """Pad to a square with the border colour, scale to S (masks: nearest)."""
    h, w = img.shape[:2]
    side = max(h, w)
    y0, x0 = (side - h) // 2, (side - w) // 2
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    out = np.empty((side, side, 3), np.uint8)
    out[:] = np.median(border, 0).astype(np.uint8)
    out[y0:y0 + h, x0:x0 + w] = img
    img = np.asarray(Image.fromarray(out).resize((S, S), Image.LANCZOS))
    res = {}
    for k, m in masks.items():
        pad = np.full((side, side), IGNORE if k.endswith('_ignore') else 0, m.dtype)
        pad[y0:y0 + h, x0:x0 + w] = m
        mode = 'I' if pad.dtype != np.uint8 else 'L'
        res[k] = np.asarray(Image.fromarray(pad.astype(np.int32) if mode == 'I' else pad).resize((S, S), Image.NEAREST))
    return img, res


def pick(paths, n=N):
    paths = sorted(paths)
    return [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]


def load_bbbc039():
    for p in pick((B / 'bbbc039' / 'images').glob('*.tif')):
        lab = np.asarray(Image.open(B / 'bbbc039' / 'masks' / f'{p.stem}.png'))[..., 0]
        inst, _ = ndimage.label(lab == 1)
        # Interior labels grown by one pixel into the boundary class (2), as the dataset intends.
        grown = ndimage.grey_dilation(inst, size=3)
        inst = np.where((inst == 0) & (lab == 2), grown, inst)
        yield p.stem[:24], rgb(np.asarray(Image.open(p))), {'nuclei': inst.astype(np.int32)}


def load_tnbc():
    root = B / 'tnbc' / 'TNBC_dataset'
    for p in pick(root.glob('Slide_*/*.png')):
        gt = np.asarray(Image.open(root / p.parent.name.replace('Slide', 'GT') / p.name)) > 0
        yield p.stem, rgb(np.asarray(Image.open(p))), {'nuclei': ndimage.label(gt)[0].astype(np.int32)}


def load_bbbc010():
    root = B / 'bbbc010'
    for f in pick((root / 'BBBC010_v1_foreground').glob('*_binary.png')):
        well = f.name.split('_')[0]
        img = next(root.glob(f'*_{well}_w2_*.tif'))      # w2 = brightfield (w1 is the GFP stain)
        gt = np.asarray(Image.open(f))
        gt = (gt[..., 0] if gt.ndim == 3 else gt) > 0
        yield well, rgb(np.asarray(Image.open(img))), {'worms': gt.astype(np.uint8)}


def load_epfl_em():
    im, gt = Image.open(B / 'epfl_em' / 'raw' / 'testing.tif'), Image.open(B / 'epfl_em' / 'raw' / 'testing_groundtruth.tif')
    for i in np.linspace(0, im.n_frames - 1, N).round().astype(int):
        im.seek(i)
        gt.seek(i)
        g = np.asarray(gt) > 0
        yield f'slice{i:03d}', rgb(np.asarray(im)), {'mitochondria': ndimage.label(g)[0].astype(np.int32)}


def load_gmi_rosette():
    root = B / 'gmi_rosette' / 'rosettes'
    for p in pick((root / 'SegmentationClassRaw').glob('*.png')):
        m = np.asarray(Image.open(p))
        yield p.stem, rgb(np.asarray(Image.open(root / 'PNGImages' / p.name))), {'plant_ignore': m}


def load_stare():
    root = B / 'stare'
    for p in sorted((root / 'labels').glob('*.ah.ppm.gz')):
        stem = p.name.split('.')[0]
        lab = np.asarray(Image.open(gzip.open(p))) > 0
        img = np.asarray(Image.open(gzip.open(root / 'images' / f'{stem}.ppm.gz')).convert('RGB'))
        yield stem, img, {'vessels': lab.astype(np.uint8)}


DATASETS = {
    'bbbc039': dict(load=load_bbbc039, expect='cells or nuclei (microscopy)', label='Fluorescence nuclei (BBBC039)'),
    'tnbc': dict(load=load_tnbc, expect='tissue section (histology)', label='H&E histology nuclei (TNBC)'),
    'bbbc010': dict(load=load_bbbc010, expect='worm, larva or whole small organism (microscopy)', label='C. elegans worms (BBBC010)'),
    'epfl_em': dict(load=load_epfl_em, expect='electron microscopy', label='EM mitochondria (EPFL)'),
    'gmi_rosette': dict(load=load_gmi_rosette, expect='whole plant or leaves', label='Arabidopsis rosettes (GMI)'),
    'stare': dict(load=load_stare, expect='retina or eye (fundus photo)', label='Retina vessels (STARE)'),
}
INSTANCES = {'nuclei', 'mitochondria'}
INSTANCE_MODELS = ['cellpose_sam', 'micro_sam', 'omnipose', 'hovernet']


# ---- scoring -------------------------------------------------------------------------------
def iou(pred, true, ignore=None):
    keep = ~ignore if ignore is not None else np.ones_like(true, bool)
    p, t = pred & keep, true & keep
    u = (p | t).sum()
    return float((p & t).sum() / u) if u else np.nan


def match_f1(pr, gt, thr=0.5):
    """Detections matched one to one at IoU >= thr (above 0.5 a match is unique)."""
    pr, gt = np.asarray(pr, np.int64), np.asarray(gt, np.int64)
    ng, npd = int(len(np.unique(gt)) - (0 in gt)), int(len(np.unique(pr)) - (0 in pr))
    if not ng or not npd:
        return 0.0, ng, npd
    both = (gt > 0) & (pr > 0)
    pairs, inter = np.unique(gt[both] * (pr.max() + 1) + pr[both], return_counts=True)
    ga, pa = np.bincount(gt.ravel()), np.bincount(pr.ravel())
    g, p = pairs // (pr.max() + 1), pairs % (pr.max() + 1)
    tp = int(((inter / (ga[g] + pa[p] - inter)) >= thr).sum())
    return 2 * tp / (ng + npd), ng, npd


def relabel(lab):
    lab = np.asarray(lab)
    return lab if lab.max() == 0 or lab.dtype.kind == 'i' and len(np.unique(lab)) > 2 else ndimage.label(lab > 0)[0]


# ---- run -----------------------------------------------------------------------------------
def generic_masks(img):
    _, masks = measure_array(img.astype(np.float32) / 255, dict(TRIAL_RECIPE, zoo=[]), return_masks=True)
    return masks


def run(name):
    spec = DATASETS[name]
    t0 = time.time()
    items = [(i, *square(img, gt)) for i, img, gt in spec['load']()]
    imgs = [x[1] for x in items]
    gts = [x[2] for x in items]
    key = next(iter(gts[0]))
    struct = key.replace('_ignore', '')
    print(f'== {name}: {len(items)} images, structure {struct}', flush=True)

    paths = []
    tmp = OUT / '_tmp' / name
    tmp.mkdir(parents=True, exist_ok=True)
    for k, im in enumerate(imgs[:12]):
        Image.fromarray(im).save(tmp / f'{k}.png')
        paths.append(tmp / f'{k}.png')
    routed = zoo.route(paths)
    router = {'dataset': name, 'expected': spec['expect'], 'top': routed[0]['image_type'],
              'top_votes': routed[0]['votes'], 'correct': routed[0]['image_type'] == spec['expect'],
              'expected_votes': next((r['votes'] for r in routed if r['image_type'] == spec['expect']), 0.0)}

    def truth(g):
        m = g[key]
        if key.endswith('_ignore'):
            return m == 1, m == IGNORE
        return (m > 0), None

    preds = {}                                   # model -> list of masks (region) or labels (instances)
    gen = [generic_masks(im) for im in imgs]
    for s in ['subject', 'inner'] + [b['name'] for b in TRIAL_RECIPE['blobs']]:
        preds[f'generic:{s}'] = [m.get(s, np.zeros((S, S), bool)) for m in gen]
    preds['sam2_center'] = [zoo.segment('sam2_center', im, 'inner') for im in imgs]
    # Few-shot by 2-fold cross-validation on the ground truth itself.
    fs = [None] * len(imgs)
    half = [list(range(0, len(imgs), 2)), list(range(1, len(imgs), 2))]
    for k in (0, 1):
        tr = half[1 - k]
        clf = zoo.fewshot_fit([imgs[i] for i in tr], [truth(gts[i])[0] for i in tr])
        for i in half[k]:
            fs[i] = zoo._fewshot_predict(clf, imgs[i]) if clf is not None else np.zeros((S, S), bool)
    preds['fewshot_dinov2'] = fs
    for mname in INSTANCE_MODELS if struct in INSTANCES else []:
        if not zoo.available(mname):
            continue
        try:
            if zoo.MODELS[mname]['install'] == 'isolated':
                preds[mname] = zoo.segment_batch(mname, imgs)
            else:
                key_s = next(k for k, v in zoo.MODELS[mname]['structures'].items() if v == 'instances')
                preds[mname] = [zoo.segment(mname, im, key_s) for im in imgs]
        except Exception as e:  # noqa: BLE001
            print(f'  {mname} failed: {e}', flush=True)
    zoo.release()

    rows, trait_rows = [], []
    for model, ps in preds.items():
        region_ious, f1s, counts = [], [], []
        for p, g in zip(ps, gts):
            t, ign = truth(g)
            region_ious.append(iou(np.asarray(p) > 0, t, ign))
            if struct in INSTANCES:
                f1, ng, npd = match_f1(relabel(p), g[key])
                f1s.append(f1)
                counts.append((ng, npd))
        row = {'dataset': name, 'structure': struct, 'model': model, 'images': len(ps),
               'region_iou': float(np.nanmean(region_ious)), 'region_iou_median': float(np.nanmedian(region_ious))}
        if struct in INSTANCES:
            ng, npd = np.array(counts).T
            row.update(instance_f1=float(np.mean(f1s)), true_count=float(ng.mean()), found_count=float(npd.mean()),
                       count_error_pct=float(np.median(np.abs(npd - ng) / np.maximum(ng, 1) * 100)))
        rows.append(row)
    df = pd.DataFrame(rows)
    metric = 'instance_f1' if struct in INSTANCES else 'region_iou'
    df = df.sort_values(metric, ascending=False)
    best = df.iloc[0]['model']
    best_generic = df[df.model.str.startswith('generic')].iloc[0]['model']

    # Traits: what a user would measure from the structure, per image, against the truth.
    def trait(mask_or_lab, ign):
        m = np.asarray(mask_or_lab) > 0
        if ign is not None:
            m = m & ~ign
        if struct in INSTANCES:
            lab = relabel(mask_or_lab)
            sizes = np.bincount(np.asarray(lab).ravel())[1:]
            sizes = sizes[sizes > 0]
            return {'count': len(sizes), 'mean_area_px': float(sizes.mean()) if len(sizes) else 0.0,
                    'area_share': float(m.mean())}
        return {'area_share': float(m.mean())}
    for model in dict.fromkeys([best_generic, best]):
        tv, pv = [], []
        for p, g in zip(preds[model], gts):
            t, ign = truth(g)
            tv.append(trait(g[key] if struct in INSTANCES else t, ign))
            pv.append(trait(p, ign))
        for tname in tv[0]:
            a, b = np.array([x[tname] for x in tv]), np.array([x[tname] for x in pv])
            r = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else np.nan
            trait_rows.append({'dataset': name, 'structure': struct, 'model': model, 'trait': tname,
                               'true_mean': float(a.mean()), 'measured_mean': float(b.mean()), 'r': r,
                               'median_abs_error_pct': float(np.median(np.abs(b - a) / np.maximum(np.abs(a), 1e-9) * 100))})

    # Contact sheet: image | truth | best generic | best model, 6 images.
    def outline(img, m, colour):
        o = img.copy()
        m = np.asarray(m) > 0
        edge = m ^ ndimage.binary_erosion(m)
        o[ndimage.binary_dilation(edge)] = colour
        return o
    rows_img = []
    for i in range(min(6, len(imgs))):
        t, _ = truth(gts[i])
        cells = [imgs[i], outline(imgs[i], t, (40, 200, 80)), outline(imgs[i], preds[best_generic][i], (230, 60, 50)),
                 outline(imgs[i], preds[best][i], (240, 180, 30))]
        rows_img.append(np.hstack([np.asarray(Image.fromarray(c).resize((256, 256))) for c in cells]))
    Image.fromarray(np.vstack(rows_img)).save(OUT / f'{name}.png')
    print(df[['model', metric, 'region_iou'] + (['found_count', 'true_count'] if struct in INSTANCES else [])]
          .round(3).to_string(index=False), flush=True)
    print(f'  router: {router["top"]} ({router["top_votes"]:.0%}); expected {router["expected"]} '
          f'-> {"right" if router["correct"] else "wrong"}; {time.time() - t0:.0f}s', flush=True)
    return df, pd.DataFrame(trait_rows), router


if __name__ == '__main__':
    names = sys.argv[1:] or list(DATASETS)
    # Keep results of datasets not re-run now.
    def kept(f):
        p = OUT / f
        return [pd.read_csv(p).query('dataset not in @names')] if p.exists() else []
    all_s, all_t, all_r = kept('scores.csv'), kept('traits.csv'), [kept('router.csv')[0]] if kept('router.csv') else []
    all_r = [r for r in all_r]
    for n in names:
        s, t, r = run(n)
        all_s.append(s)
        all_t.append(t)
        all_r.append(pd.DataFrame([r]))
        pd.concat(all_s).to_csv(OUT / 'scores.csv', index=False)
        pd.concat(all_t).to_csv(OUT / 'traits.csv', index=False)
        pd.concat(all_r).to_csv(OUT / 'router.csv', index=False)
    print('done ->', OUT)
