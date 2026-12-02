# More contribution-map options for the poster's real-data row, as numbered contact sheets in
# presentation/poster_assets/map_options/:
#   root_all_blocks.png   all 40 genome blocks of held-out MexMAGIC plant MEMA042 (B00-B39)
#   root_styles.png       the strongest blocks in other styles (S1...)
#   mouse_more_genes.png  six more significant GWAS genes from the d2d mouse run, mapped the same
#                         way (switched on in 16 held-out mice x 2 seeds, pairs centred) (G1...)
#   mouse_styles.png      Lep in other styles (L1...)
# Each tile is also saved on its own (<tag>.png) so a chosen one can go straight onto the poster.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'presentation' / 'poster_assets' / 'map_options'
OUT.mkdir(parents=True, exist_ok=True)
PA = ROOT / 'presentation' / 'portfolio_page' / 'assets' / 'contribution'
GOLD, BLUE = np.array([255, 200, 40]) / 255, np.array([47, 91, 211]) / 255
try:
    FONT, SMALL = ImageFont.truetype('arialbd.ttf', 30), ImageFont.truetype('arial.ttf', 20)
except OSError:
    FONT = SMALL = ImageFont.load_default()


def sheet(tiles, name, cols=5, cell=340, dark_tag=False):
    rows = (len(tiles) + cols - 1) // cols
    sh = Image.new('RGB', (cols * cell, rows * (cell + 40)), 'white')
    dr = ImageDraw.Draw(sh)
    for i, (tag, lab, im) in enumerate(tiles):
        x, y = (i % cols) * cell, (i // cols) * (cell + 40)
        Image.fromarray(im).save(OUT / f'{tag}.png')
        sh.paste(Image.fromarray(im).resize((cell - 10, cell - 10)), (x + 5, y + 5))
        dr.text((x + 12, y + 10), tag, fill=(20, 20, 20) if dark_tag else (255, 255, 255), font=FONT)
        dr.text((x + 8, y + cell - 2), lab[:34], fill=(30, 30, 30), font=SMALL)
    sh.save(OUT / name)


def thresh(h0, lo=70, hi=99.5, gamma=0.6):
    a, z = np.percentile(h0, lo), np.percentile(h0, hi)
    return np.clip((h0 - a) / (z - a), 0, 1) ** gamma


# ---- Root ---------------------------------------------------------------------------------
d = json.loads((PA / 'contribution.json').read_text())
root = np.asarray(Image.open(PA / 'root.webp').convert('RGB').resize((512, 512)), float) / 255
swaps = {b['id']: np.asarray(Image.open(PA / b['image']).convert('RGB').resize((512, 512)), float) / 255
         for b in d['blocks']}


def bold(h, dim=0.45, col=GOLD):
    h = h[..., None]
    return np.uint8(np.clip(root * dim * (1 - h) + col * h, 0, 1) * 255)


tiles = []
for b in sorted(d['blocks'], key=lambda b: b['id']):
    ch = ndimage.gaussian_filter(np.abs(swaps[b['id']] - root).mean(-1), 4)
    tiles.append((f"B{b['id']:02d}", f"block {b['id']} · change {b['whole_image_change']:.2f}", bold(thresh(ch))))
sheet(tiles, 'root_all_blocks.png', cols=8, cell=260)

top = sorted(d['blocks'], key=lambda b: -b['whole_image_change'])[:3]
tiles = []
for b in top:
    diff = swaps[b['id']] - root
    ch = ndimage.gaussian_filter(np.abs(diff).mean(-1), 4)
    signed = ndimage.gaussian_filter(diff.mean(-1), 4)
    n = b['id']
    tiles.append((f'S{len(tiles) + 1}', f'block {n}: gold, root undimmed', bold(thresh(ch, 75), dim=1.0)))
    tiles.append((f'S{len(tiles) + 1}', f'block {n}: gold, root dark', bold(thresh(ch, 60), dim=0.25)))
    # Gold where the swapped root is brighter, blue where darker.
    s = signed / np.percentile(np.abs(signed), 99.5)
    h = np.clip((np.abs(s) - 0.25) / 0.75, 0, 1)[..., None] ** 0.6
    tiles.append((f'S{len(tiles) + 1}', f'block {n}: gold lighter / blue darker',
                  np.uint8(np.clip(root * 0.45 * (1 - h) + np.where(s[..., None] > 0, GOLD, BLUE) * h, 0, 1) * 255)))
    # Heat colours (dark red to yellow) over a grey root.
    import matplotlib
    hm = matplotlib.colormaps['inferno'](thresh(ch, 50, 99.5, 0.8))[..., :3]
    a = thresh(ch, 50, 99.5, 0.8)[..., None]
    grey = np.repeat(root.mean(-1, keepdims=True), 3, -1) * 0.6
    tiles.append((f'S{len(tiles) + 1}', f'block {n}: heat colours', np.uint8(np.clip(grey * (1 - a) + hm * a, 0, 1) * 255)))
    # Gold outlines of the changed regions on the untouched root.
    m = thresh(ch, 85, 99.5, 1) > 0.15
    edge = ndimage.binary_dilation(m ^ ndimage.binary_erosion(m, iterations=2), iterations=1)
    o = root.copy()
    o[edge] = GOLD
    tiles.append((f'S{len(tiles) + 1}', f'block {n}: gold outlines', np.uint8(o * 255)))
# All 40 blocks summed, in the bold style and as heat colours.
heat = np.asarray(Image.open(PA / 'heatmap_total.png').convert('RGBA').resize((512, 512)), float)[..., 3] / 255
tiles.append((f'S{len(tiles) + 1}', 'all 40 blocks: gold, root dark', bold(thresh(ndimage.gaussian_filter(heat, 3), 55), dim=0.3)))
sheet(tiles, 'root_styles.png')

# ---- Mouse --------------------------------------------------------------------------------
import pandas as pd                                                  # noqa: E402
import torch                                                         # noqa: E402
from d2d import gene_maps as GM                                     # noqa: E402
from d2d.generate import find_checkpoint, generate                  # noqa: E402
from d2d.project import Dataset                                      # noqa: E402
from d2d.stages.genetics import load_genotypes                       # noqa: E402

ds = Dataset('impc_bcm_raw')
an = ds.results_dir / 'analysis'
gm = json.loads((an / 'gene_maps.json').read_text())
labels = gm['labels']
done = {g['marker'] for g in gm['genes']}
gw = pd.read_csv(an / 'gwas_validation.csv')
extra = (gw[gw.significant & ~gw.marker.isin(done)].sort_values('p').drop_duplicates('marker').head(6))
ckpt = find_checkpoint(ds)
ck = torch.load(ckpt, map_location='cpu', weights_only=False)
lines, cols, x = load_genotypes(ds)
cols = [str(c) for c in cols]
idx = {str(l): i for i, l in enumerate(lines)}
val = sorted(str(l) for l in ck['val_genotypes'] if str(l) in idx)
img_dir = an / 'gene_maps' / 'options'
geno, info = {}, []
for n, r in enumerate(extra.itertuples()):
    j = cols.index(r.marker)
    low, high = GM._states(x, j, [j])
    targets = [l for l in val if x[idx[l], j] == low[0]][:GM.MAP_LINES]
    for l in targets:
        for tag, v in (('lo', low[0]), ('hi', high[0])):
            row = np.array(x[idx[l]], dtype=float)
            row[j] = v
            geno[f'x{n}_{l}_{tag}'] = row
    info.append((n, r.marker, r.trait, r.p, int(r.carriers)))
generate(ds, ckpt, None, len(GM.MAP_SEEDS), img_dir, genotypes=geno, seed_start=GM.MAP_SEEDS[0])

H = W = 512
c0 = np.array([H / 2, W / 2])
cen = lambda ink: ndimage.shift(ink, c0 - np.array(ndimage.center_of_mass(ink)), order=1)  # noqa: E731


def pairs(folder, prefix):
    out = []
    for lo_p in sorted(folder.glob(f'{prefix}_*_lo_seed*.png')):
        lo = 255 - np.asarray(Image.open(lo_p).convert('L'), float)
        hi = 255 - np.asarray(Image.open(str(lo_p).replace('_lo_seed', '_hi_seed')).convert('L'), float)
        if lo.std() >= 3 and hi.std() >= 3:
            out.append((lo, hi))
    return out


def crop(img, mask):
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    hf = int(max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.05)
    return img[int(max(cy - hf, 0)):int(cy + hf), int(max(cx - hf, 0)):int(cx + hf)]


def mouse_map(ref_ink, gain, style='gold', vmax=None):
    base = np.repeat(np.clip(1 - ref_ink / 255, 0, 1)[..., None], 3, -1)
    v = vmax or np.percentile(np.abs(gain), 99.5)
    h = np.clip((np.abs(gain) / v - 0.3) / 0.7, 0, 1)[..., None] ** 0.7
    if style == 'gold':
        out = base * (1 - h) + GOLD * h
    elif style == 'gain_only':
        hp = np.clip((gain / v - 0.3) / 0.7, 0, 1)[..., None] ** 0.7
        out = base * (1 - hp) + GOLD * hp
    elif style == 'heat':
        import matplotlib
        hm = matplotlib.colormaps['inferno'](np.clip(np.abs(gain) / v, 0, 1))[..., :3]
        a = np.clip(np.abs(gain) / v, 0, 1)[..., None] ** 0.8
        out = base * (1 - a) + hm * a
    elif style == 'dark':
        out = (1 - base) * 0.85 * (1 - h) + GOLD * h            # inverted X-ray: white bone on black
    elif style == 'outline':
        m = (np.abs(gain) / v) > 0.4
        e = ndimage.binary_dilation(m ^ ndimage.binary_erosion(m, iterations=2), iterations=1)
        out = base.copy()
        out[e] = GOLD
    return np.uint8(np.clip(crop(out, (base[..., 0] < 0.92) | (h[..., 0] > 0.05)), 0, 1) * 255)


tiles = []
for n, marker, trait, p, carriers in info:
    pr = pairs(img_dir, f'x{n}')
    gain = ndimage.gaussian_filter(np.mean([cen(hi) - cen(lo) for lo, hi in pr], 0), 4)
    lo_m = np.mean([cen(lo) for lo, _ in pr], 0)
    dtrait = None
    tiles.append((f'G{n + 1}', f'{marker}: {labels.get(trait, trait)}, {carriers} mice', mouse_map(cen(pr[0][0]), gain)))
sheet(tiles, 'mouse_more_genes.png', dark_tag=True)

lep = next(g for g in gm['genes'] if g.get('marker') == 'Lep')
pr = pairs(an / 'gene_maps' / 'images', f"g{lep['k']}")
gain = ndimage.gaussian_filter(np.mean([cen(hi) - cen(lo) for lo, hi in pr], 0), 4)
ref = cen(pr[0][0])
tiles = [('L1', 'Lep: gold, body gain only', mouse_map(ref, gain, 'gain_only')),
         ('L2', 'Lep: heat colours', mouse_map(ref, gain, 'heat')),
         ('L3', 'Lep: inverted X-ray, gold', mouse_map(ref, gain, 'dark')),
         ('L4', 'Lep: gold outline of the change', mouse_map(ref, gain, 'outline'))]
# Side by side in one tile: the same mouse, knockout off and on (centred), gold on the gain.
lo_i, hi_i = cen(pr[0][0]), cen(pr[0][1])
pair = np.hstack([np.clip(1 - lo_i / 255, 0, 1), np.clip(1 - hi_i / 255, 0, 1)])
g2 = np.hstack([np.zeros_like(gain), gain])
h = np.clip((g2 / np.percentile(np.abs(gain), 99.5) - 0.3) / 0.7, 0, 1)[..., None] ** 0.7
both = np.repeat(pair[..., None], 3, -1) * (1 - h) + GOLD * h
ys, xs = np.nonzero(pair < 0.92)
pad = 12
both = both[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
side = Image.fromarray(np.uint8(np.clip(both, 0, 1) * 255))
sq = Image.new('RGB', (max(side.size),) * 2, 'white')
sq.paste(side, ((sq.size[0] - side.size[0]) // 2, (sq.size[1] - side.size[1]) // 2))
tiles.append(('L5', 'Lep: one mouse off → on', np.asarray(sq)))
for j in (3, 8, 15, 27):
    tiles.append((f'L{len(tiles) + 1}', f'Lep on mouse {j}', mouse_map(cen(pr[j][0]), gain)))
sheet(tiles, 'mouse_styles.png', dark_tag=True)
print('genes added:', [(m, t) for _, m, t, _, _ in info])
