# Small test of specialist segmenters against the generic d2d recipe, on the two datasets
# that ship tissue masks (WiDiv and RIL v5 synthetic roots): the same 58 sampled images and
# references as the mask check (d2d/mask_check.py, references from the dataset masks).
#   stele:   SAM 2.1 (base), prompted with one point at the root's centre
#   vessels: Cellpose-SAM (cpsam), every instance it finds, and only the round ones
# Scored like the mask check: stele IoU and area error; vessels: share of true metaxylem
# found (recall) and share of detections that are metaxylem (precision).
# Writes results/playground/segmentation_zoo/{scores.csv, summary.json, examples.png}.
#   uv run --extra segmentation python code/session_scripts/segmentation_zoo_test.py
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
from d2d import mask_check as MC                                     # noqa: E402
from d2d.measure import subject                                      # noqa: E402
from d2d.project import Dataset                                      # noqa: E402

OUT = ROOT / 'results' / 'playground' / 'segmentation_zoo'
OUT.mkdir(parents=True, exist_ok=True)

from cellpose import models as cp_models                             # noqa: E402
from ultralytics import SAM                                          # noqa: E402

cp = cp_models.CellposeModel(gpu=True)
sam = SAM(str(ROOT / 'models' / 'segmentation_zoo' / 'sam2.1_b.pt'))


def vessel_scores(labels, pts):
    n = int(labels.max())
    inside = [int(labels[int(round(y)), int(round(x))]) for x, y in pts
              if 0 <= int(round(y)) < labels.shape[0] and 0 <= int(round(x)) < labels.shape[1]]
    hit = {i for i in inside if i}
    return {'found': sum(1 for i in inside if i) / len(pts) if pts else np.nan,
            'real': len(hit) / n if n else np.nan, 'detected': n, 'true': len(pts)}


def round_only(labels, min_circ=0.75):
    keep = np.zeros_like(labels)
    k = 0
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = m.sum()
        perim = (m ^ ndimage.binary_erosion(m)).sum()
        if perim and 4 * np.pi * area / perim ** 2 >= min_circ:
            k += 1
            keep[sl][m] = k
    return keep


rows, examples = [], []
for name in ('test_widiv', 'test_ril_v5'):
    ds = Dataset(name)
    names = {s['image_id']: s['scaled_filename'] for s in MC.sample(ds)}
    for ref_p in sorted(MC.ann_dir(ds).glob('*.npz')):
        iid = ref_p.stem
        z = np.load(ref_p)
        stele_t, pts = z['inner'], json.loads(str(z['points'])).get('vessels', [])
        path = ds.scaled_dir() / names[iid]
        img = np.asarray(Image.open(path).convert('RGB'))
        row = {'dataset': name, 'image_id': iid}
        # Stele: SAM, one positive point at the root's centre of mass.
        t0 = time.time()
        cy, cx = ndimage.center_of_mass(subject(img.astype(np.float32) / 255, 0.06))
        r = sam(str(path), points=[[float(cx), float(cy)]], labels=[1], verbose=False)
        sm = r[0].masks.data.cpu().numpy()[0].astype(bool) if r[0].masks is not None else np.zeros(img.shape[:2], bool)
        row['sam_s'] = time.time() - t0
        if stele_t.size and stele_t.any():
            inter, union = (sm & stele_t).sum(), (sm | stele_t).sum()
            row['stele_iou_sam'] = inter / union if union else np.nan
            row['stele_area_error_pct_sam'] = abs(sm.sum() - stele_t.sum()) / stele_t.sum() * 100
        # Vessels: Cellpose-SAM instances, all and round only.
        t0 = time.time()
        labels, _, _ = cp.eval(img)
        row['cellpose_s'] = time.time() - t0
        for tag, lab in (('cellpose_all', labels), ('cellpose_round', round_only(labels))):
            for k, v in vessel_scores(lab, pts).items():
                row[f'vessels_{k}_{tag}'] = v
        rows.append(row)
        if len(examples) < 4 and len(pts) >= 5:
            examples.append((img, sm, labels, stele_t, pts, name))
    print(name, 'done', flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / 'scores.csv', index=False)
summary = {}
for name, g in df.groupby('dataset'):
    summary[name] = {c: round(float(g[c].mean()), 3) for c in g.columns if c not in ('dataset', 'image_id')}
generic = {n: json.loads((Dataset(n).stage_dir('traits') / 'mask_check.json').read_text()) for n in ('test_widiv', 'test_ril_v5')}
for n in summary:
    summary[n]['generic'] = {k: round(v['mean'], 3) for k, v in generic[n].items() if isinstance(v, dict) and 'mean' in v
                             and k in ('inner_iou', 'inner_area_error_pct', 'vessels_recall', 'vessels_precision')}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

# A contact sheet: image, SAM stele (gold) vs true stele (blue outline), Cellpose instances.
cells = []
for img, sm, labels, st, pts, name in examples:
    a = img.astype(float) / 255
    o = a.copy()
    o[sm] = o[sm] * 0.5 + np.array([241, 184, 45]) / 255 * 0.5
    e = st ^ ndimage.binary_erosion(st, iterations=2)
    o[e] = [0.18, 0.36, 0.83]
    c = a.copy()
    rng = np.random.default_rng(0)
    cols = rng.uniform(0.2, 1, (labels.max() + 1, 3))
    c[labels > 0] = c[labels > 0] * 0.3 + cols[labels[labels > 0]] * 0.7
    for x, y in pts:
        yy, xx = int(round(y)), int(round(x))
        c[max(yy - 2, 0):yy + 3, max(xx - 2, 0):xx + 3] = [1, 0, 0]
    cells.append(np.hstack([a, o, c]))
if cells:
    Image.fromarray(np.uint8(np.vstack(cells) * 255)).save(OUT / 'examples.png')
