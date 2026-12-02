# Assets for the interactive portfolio page (tylermitts.com/dna-to-display) - inference only.
# Writes presentation/portfolio_page/assets/:
#   denoise/step_00..50.webp     every reverse-diffusion step for held-out MEMA042, seed 6
#                                (the poster hero), 512 px; step_00 is the starting noise
#   latent/step_00..50.webp      the 4 x 32 x 32 latent at the same steps, magma, 256 px
#   which_is_real/tile_1..9.webp the poster's "which is real" grid as separate, unnumbered tiles
#   contribution/                hover map: the finished root, the same root with each of 40
#                                genome blocks swapped, and contribution.json (per 16 px cell,
#                                how much each block changed it)
#   encoder/encoder.json         one genotype through the SNP encoder: founder codes, PCA
#                                scores, the 8 x 256 tokens
#   gene_maps/*.png              the eight RIL tissue maps for a dark page: opacity follows the
#                                size of the change, so unchanged tissue fades out
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image
from scipy import ndimage

sys.path.insert(0, r'E:/D2D/DNA_to_Display/code')
from model_toolkit import load_session, _litevae, _scheduler

ROOT = Path(r'E:/D2D/DNA_to_Display')
OUT = ROOT / 'presentation' / 'portfolio_page' / 'assets'
G, SEED, STEPS, CELL = 'MEMA042', 6, 50, 16


def to_u8(img):
    return (torch.clamp((img + 1) / 2, 0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def save(arr, path, size=512, q=88):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).resize((size, size), Image.LANCZOS).save(path, quality=q, method=6)


s = load_session(300)
dev = s.device
_, decoder, _ = _litevae(dev)
sched = _scheduler(dev)
C = s.unet_cfg['latent_channels']
magma = colormaps['magma']

# 1. Every denoising step (same noise and genotype as the poster hero).
z = torch.randn(C, 32, 32, generator=torch.Generator().manual_seed(SEED))[None].to(dev)
with torch.no_grad():
    emb = s.encoder(torch.tensor(s.codes(G), device=dev))
    ts = sched.get_timesteps(STEPS, dev)

    def snap(k, z):
        save(to_u8(decoder(z, save_steps=False)[0]), OUT / 'denoise' / f'step_{k:02d}.webp')
        lat = z[0].cpu().numpy()
        lat = (lat - lat.mean()) / (lat.std() + 1e-6)
        tile = np.concatenate([np.concatenate(lat[:2], 1), np.concatenate(lat[2:4], 1)], 0)
        rgb = (magma(np.clip((tile + 2.5) / 5, 0, 1))[..., :3] * 255).astype(np.uint8)
        Image.fromarray(rgb).resize((256, 256), Image.NEAREST).save(
            (OUT / 'latent').mkdir(parents=True, exist_ok=True) or OUT / 'latent' / f'step_{k:02d}.webp', lossless=True)

    snap(0, z)
    for i, t in enumerate(ts):
        tb = torch.full((1,), int(t.item()), device=dev, dtype=torch.long)
        tp = int(ts[i + 1].item()) if i + 1 < len(ts) else -1
        z = sched.denoise_step(z, s.unet(z, tb, emb), tb, torch.full((1,), tp, device=dev, dtype=torch.long))
        snap(i + 1, z)
print('denoise frames done')

# 2. Which is real: same tiles and order as the poster, without the numbers.
answers = json.loads((ROOT / 'presentation/poster_assets/which_is_real_answers.json').read_text())
gen_seed = {('MEMA042', 0): 6, ('MEMA042', 1): 10, ('MEMA310', 0): 7, ('MEMA233', 0): 1, ('MEMA105', 0): 8}
seen = {}
for k, a in answers.items():
    g = a['genotype']
    if a['kind'] == 'real':
        im = s.real_images(g, 1)[0]
    else:
        n = seen.get(g, 0); seen[g] = n + 1
        im = s.generate(g, seeds=(gen_seed[(g, n)],))[0, 0]
    save(im, OUT / 'which_is_real' / f'tile_{k}.webp')
(OUT / 'which_is_real' / 'answers.json').write_text(json.dumps(answers, indent=1))
print('which is real done')

# 3. Contribution map: swap each of 40 contiguous locus blocks to a contrasting genotype,
# regenerate with the same noise and measure where the image changes.
trained = s.genotypes_in('trained')
dist = [(s.codes(G)[0] != s.codes(h)[0]).mean() for h in trained]
H = trained[int(np.argmax(dist))]
blocks = np.array_split(np.arange(len(s.loci)), 40)
variants = np.concatenate([s.codes(G)] + [s.swap(G, [s.loci[i] for i in b], H) for b in blocks])
imgs = s.generate(variants, seeds=(SEED,))[:, 0]
base = imgs[0].astype(np.float32)
cd = OUT / 'contribution'
save(imgs[0], cd / 'root.webp')
maps = []
for j in range(40):
    save(imgs[j + 1], cd / 'swapped' / f'block_{j:02d}.webp', size=256)
    d = np.abs(imgs[j + 1].astype(np.float32) - base).mean(-1)
    maps.append(ndimage.gaussian_filter(d, 2))
maps = np.stack(maps)                                   # (40, 256, 256)
grid = maps.reshape(40, 256 // CELL, CELL, 256 // CELL, CELL).mean((2, 4))   # (40, 16, 16)
q = np.round(grid / grid.max() * 255).astype(np.uint8)
total = maps.sum(0)
heat = total / np.percentile(total, 99.5)
cmap = LinearSegmentedColormap.from_list('mu', ['#0B1A33', '#1F4E9C', '#F1B82D', '#FFF3C4'])
rgba = (cmap(np.clip(heat, 0, 1)) * 255).astype(np.uint8)
rgba[..., 3] = (np.clip(heat, 0, 1) ** 0.7 * 235).astype(np.uint8)
Image.fromarray(rgba).resize((512, 512), Image.BICUBIC).save(cd / 'heatmap_total.png')
(cd / 'contribution.json').write_text(json.dumps({
    'genotype': G, 'contrast_genotype': H, 'seed': SEED, 'image_px': 256, 'cell_px': CELL,
    'grid': 256 // CELL, 'n_blocks': 40,
    'blocks': [{'id': j, 'first_locus': s.loci[b[0]], 'last_locus': s.loci[b[-1]], 'n_loci': int(len(b)),
                'loci_changed': int((s.codes(G)[0][b] != s.codes(H)[0][b]).sum()),
                'whole_image_change': round(float(maps[j].mean()), 3),
                'image': f'swapped/block_{j:02d}.webp'} for j, b in enumerate(blocks)],
    'cells_note': 'cells[row][col] = 40 values 0-255, how much swapping each block changed that 16 px cell '
                  '(same scale everywhere)',
    'cells': q.transpose(1, 2, 0).tolist()}))
print('contribution done; contrast genotype', H)

# 4. One genotype through the SNP encoder.
codes = s.codes(G)[0].astype(np.uint8)
enc = {'genotype': G, 'n_loci': int(len(codes)), 'founders': [int(f) for f in s.founders],
       'founder_share': {int(k): round(float(v), 4) for k, v in s.founder_share(G).iloc[0].items()},
       'codes_base64_uint8': base64.b64encode(codes.tobytes()).decode(),
       'pca_scores': np.round(s.project(G)[0], 3).tolist(),
       'tokens': np.round(s.embed(G)[0], 3).tolist(),
       'steps': ['43,788 markers, each coded by which of 8 founder lines it came from',
                 'one-hot: 8 columns per marker', 'PCA: 168 scores', 'MLP: 8 tokens x 256 numbers']}
(OUT / 'encoder').mkdir(parents=True, exist_ok=True)
(OUT / 'encoder' / 'encoder.json').write_text(json.dumps(enc))
print('encoder done')

# 5. RIL tissue maps, one transparent PNG each (same colours and stretch as the poster).
GM = ROOT / 'results/ril_v5/gene_maps'
zf = np.load(GM / 'gene_maps_methods.npz')
import pandas as pd
R = pd.read_csv(GM / 'gene_map_methods.csv'); R = R[R.method == 'tissue'].set_index('key')
COMP = ['vessels', 'stele', 'aerenchyma', 'outer', 'cortex']
tmpl = zf['template']; rootm = tmpl.sum(0) > 0.5
gl = LinearSegmentedColormap.from_list('gainloss', ['#2F5BD3', '#9DB4EE', '#FFFFFF', '#F7D27A', '#C98A00'])
panels = [('shared_stele_mx', 'stele'), ('mx_diam_add', 'vessels'), ('mx_diam_epi', 'vessels'),
          ('ctx_q1', 'cortex'), ('ctx_q2', 'cortex'), ('rca_linked1', 'aerenchyma'),
          ('lac_q', 'aerenchyma'), ('control6', None)]
(OUT / 'gene_maps').mkdir(parents=True, exist_ok=True)
for key, comp in panels:
    comp = comp or R.loc[key, 'points_to']
    m = zf[f'{key}__tissue'][COMP.index(comp)]
    d = np.sign(m) * np.sqrt(np.clip(np.abs(m) / 0.25, 0, 1))
    rgba = gl(TwoSlopeNorm(0, -1, 1)(np.where(rootm, d, 0)))
    # dark-page version: unchanged tissue fades out, a faint ring keeps the root's shape
    rgba[..., 3] = np.where(rootm, 0.10 + 0.90 * np.abs(d), 0)
    Image.fromarray((rgba * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST).save(OUT / 'gene_maps' / f'{key}.png')
print('gene maps done')
