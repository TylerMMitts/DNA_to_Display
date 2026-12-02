# Cellpose-SAM on real and generated MexMAGIC roots (laser ablation tomography).
# Six held-out genotypes: one real image each and one generated from the same genotype
# (diffusion_onehot_medium via the model toolkit). No ground-truth masks exist for these, so
# Cellpose is compared with what is known:
#   - the validated YOLO root segmenter (measure()): its metaxylem vessel count against the
#     number of large cells Cellpose finds inside the stele region;
#   - real against generated: number of cells, median cell size and the cell-size spread, i.e.
#     does Cellpose see the generated tissue the way it sees the real tissue.
# Images are upscaled 256 -> 512 px before Cellpose (cortex cells are a few pixels across).
# Writes results/playground/segmentation_zoo/cellpose_mexmagic.{csv,png}.
#   uv run --extra segmentation python code/session_scripts/cellpose_mexmagic_test.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from model_toolkit import load_session, measure                       # noqa: E402

OUT = ROOT / 'results' / 'playground' / 'segmentation_zoo'
OUT.mkdir(parents=True, exist_ok=True)

CACHE = OUT / 'cellpose_mexmagic_images.npz'
if not CACHE.exists():
    # Step 1 (run once, its own process: the diffusion model and Cellpose clash in one CUDA context).
    s = None
    for which in (300, 500, 'best'):
        try:
            s = load_session(which)
            print('model', which, flush=True)
            break
        except Exception as e:  # noqa: BLE001 - try the next checkpoint
            print('no', which, type(e).__name__, str(e)[:120], flush=True)
    held = list(s.genotypes_in('held out'))[:6]
    real = np.stack([s.real_images(g, 1)[0] for g in held])                      # (6, 256, 256, 3)
    gen = s.generate(held, seeds=[0], steps=50)[:, 0]                             # (6, 256, 256, 3)
    yr, yg = measure(list(real)), measure(list(gen))
    yr['genotype'], yg['genotype'] = held, held
    yr['kind'], yg['kind'] = 'real', 'generated'
    pd.concat([yr, yg]).to_csv(OUT / 'cellpose_mexmagic_yolo.csv', index=False)
    np.savez_compressed(CACHE, real=real, gen=gen, held=np.array(held))
    print('images saved; run again for Cellpose')
    sys.exit(0)
z = np.load(CACHE)
real, gen, held = z['real'], z['gen'], [str(h) for h in z['held']]
yolo = pd.read_csv(OUT / 'cellpose_mexmagic_yolo.csv')
yolo_real, yolo_gen = yolo[yolo.kind == 'real'].reset_index(drop=True), yolo[yolo.kind == 'generated'].reset_index(drop=True)

from cellpose import models                                                   # noqa: E402
cp = models.CellposeModel(gpu=True)


def cells(img):
    big = np.asarray(Image.fromarray(img).resize((512, 512), Image.LANCZOS))
    lab, _, _ = cp.eval(big)
    return np.asarray(Image.fromarray(lab.astype(np.int32)).resize((256, 256), Image.NEAREST))


def stats(lab):
    areas = np.bincount(lab.ravel())[1:]
    areas = areas[areas > 0]
    if not len(areas):
        return {'cells': 0}
    med = float(np.median(areas))
    return {'cells': int(len(areas)), 'median_cell_area_px': med,
            'cell_area_iqr_px': float(np.subtract(*np.percentile(areas, [75, 25]))),
            'large_cells': int((areas > 8 * med).sum())}


rows, sheet = [], []
for k, g in enumerate(held):
    for kind, img, y in (('real', real[k], yolo_real), ('generated', gen[k], yolo_gen)):
        lab = cells(img)
        row = {'genotype': g, 'kind': kind, **stats(lab)}
        yr = y.iloc[k] if hasattr(y, 'iloc') else {}
        for c in ('vessel_count_instances', 'stele_diameter_px', 'root_diameter_px'):
            if c in getattr(y, 'columns', []):
                row[f'yolo_{c}'] = float(yr[c])
        rows.append(row)
        o = img.astype(float) / 255
        edge = (ndimage.grey_dilation(lab, 3) != ndimage.grey_erosion(lab, 3)) & (lab > 0)
        o[edge] = [0.95, 0.72, 0.18]
        sheet.append((np.uint8(img), np.uint8(o * 255)))
    print(g, 'done', flush=True)
df = pd.DataFrame(rows)
df.to_csv(OUT / 'cellpose_mexmagic.csv', index=False)
print(df.round(1).to_string())
print(df.groupby('kind')[['cells', 'median_cell_area_px', 'cell_area_iqr_px', 'large_cells']].mean().round(1))
rows_img = [np.hstack([a, b, c, d]) for (a, b), (c, d) in zip(sheet[0::2], sheet[1::2])]
Image.fromarray(np.vstack(rows_img)).save(OUT / 'cellpose_mexmagic.png')
