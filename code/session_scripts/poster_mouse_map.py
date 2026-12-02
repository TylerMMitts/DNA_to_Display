# Mouse panel for the poster's real-data map row (presentation/poster_assets/real_mouse*.png),
# from the d2d analysis stage's gene maps (d2d/gene_maps.py) on the raw IMPC run:
# the GWAS gene whose map is strongest against the control, among those whose generated
# trait change agrees in direction with the GWAS. Its map is the mean change over 16 held-out
# mice x 2 seeds, each pair centred on the body; shown on one generated mouse. Run after the
# analysis stage.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from d2d.project import Dataset                                   # noqa: E402

OUT = ROOT / 'presentation' / 'poster_assets'
ds = Dataset('impc_bcm_raw')
an = ds.results_dir / 'analysis'
gm = json.loads((an / 'gene_maps.json').read_text())
cands = [g for g in gm['genes'] if not g.get('control') and g.get('sign_agrees')]
g = max(cands, key=lambda g: g.get('strength_vs_control') or 0)
k = g['k']
imgs = an / 'gene_maps' / 'images'
# Each pair (same mouse, same noise, gene off / on) is centred on the body's centre of mass
# before differencing: that removes the small sideways shift of the gene-on mice and keeps
# the change in shape. The gain in X-ray density (on - off), averaged over all pairs, is
# painted in gold on one sharp generated mouse (the first pair's gene-off image, centred).
from scipy import ndimage
pairs = []
for lo_p in sorted(imgs.glob(f'g{k}_*_lo_seed*.png')):
    hi_p = Path(str(lo_p).replace('_lo_seed', '_hi_seed'))
    lo = 255 - np.asarray(Image.open(lo_p).convert('L'), float)
    hi = 255 - np.asarray(Image.open(hi_p).convert('L'), float)
    if lo.std() >= 3 and hi.std() >= 3:          # blank (diverged) samples left out
        pairs.append((lo, hi))
H, W = pairs[0][0].shape
c0 = np.array([H / 2, W / 2])
centred = lambda ink: ndimage.shift(ink, c0 - np.array(ndimage.center_of_mass(ink)), order=1)
gain = ndimage.gaussian_filter(np.mean([centred(hi) - centred(lo) for lo, hi in pairs], 0), 4)
# Option L1: gold only where the X-ray gains density (the body grows), scaled to the
# strongest change either way.
v = np.percentile(np.abs(gain), 99.5)
h_any = np.clip((np.abs(gain) / v - 0.3) / 0.7, 0, 1) ** 0.7
h = np.clip((gain / v - 0.3) / 0.7, 0, 1)[..., None] ** 0.7
ref = 1 - centred(pairs[0][0]) / 255                                  # back to image brightness
base = np.repeat(np.clip(ref, 0, 1)[..., None], 3, -1)
mp = base * (1 - h) + np.array([241, 184, 45]) / 255 * h
# The same square crop for both panels.
ys, xs = np.nonzero((ref < 0.92) | (h_any > 0.05))
cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
half = int(max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.05)
y0, x0 = int(max(cy - half, 0)), int(max(cx - half, 0))
y1, x1 = int(min(cy + half, H)), int(min(cx + half, W))
Image.fromarray(np.uint8(base[y0:y1, x0:x1] * 255)).save(OUT / 'real_mouse.png')
Image.fromarray(np.uint8(np.clip(mp[y0:y1, x0:x1], 0, 1) * 255)).save(OUT / 'real_mouse_map.png')
hi = [p[1] for p in pairs]
print(f"shown: {g['marker']} ({g['trait']}), GWAS p {g['p']:.1e}, GWAS {g['gwas_change_sd_units']:+.2f} SD, "
      f"generated {g['generated_change_sd_units']:+.2f} SD, {g['strength_vs_control']:.1f}x control, {len(hi)} images")
