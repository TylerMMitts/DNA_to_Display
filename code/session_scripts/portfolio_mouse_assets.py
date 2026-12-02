# Mouse chapter of the portfolio page - inference only, with the Hellbender mouse model
# (impc_bcm, large, qtl_only, epoch 209) that the d2d agent pipeline selected.
# Writes presentation/portfolio_page/assets/mouse/:
#   denoise/step_00..50.webp   reverse diffusion for one held-out mouse, seed 0 (512 px)
#   pairs/<mouse>_real.webp, <mouse>_generated.webp   held-out mice: X-ray vs the model's drawing
#   mouse.json                 the pairs' captions, per-trait accuracy, scatter points and the
#                              sex/batch-vs-knockout breakdown
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r'E:/D2D/DNA_to_Display')
sys.path.insert(0, str(ROOT))
from d2d.project import Dataset
from d2d.generate import find_checkpoint
from d2d.launch_trainer import prepare
from d2d.stages.genetics import load_genotypes, standardise

OUT = ROOT / 'presentation/portfolio_page/assets/mouse'
ds = Dataset('impc_bcm')
ckpt_path = find_checkpoint(ds, (ds.config().get('qc') or {}).get('recommended_checkpoint', ''))
GEN = ds.results_dir / 'analysis' / 'generated' / 'validation'
REAL = ROOT / 'results/impc_bcm/scaled_512'
table = pd.read_csv(ROOT / 'dataset/impc_bcm/metadata/mouse_table.csv', index_col='line')
scaled = pd.read_csv(ROOT / 'results/impc_bcm/scaled_512_metadata.csv', index_col='genotype')


def save(arr_or_img, path, size=512, q=88):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    im.convert('RGB').resize((size, size), Image.LANCZOS).save(path, quality=q, method=6)


# 1. Pairs: held-out mice, real X-ray beside the model's seed-0 drawing.
import torch
ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
val = [g for g in ck['val_genotypes'] if (GEN / f'{g}_seed0.png').exists() and g in scaled.index
       and not bool(scaled.loc[g, 'mouse_touches_edge'])]
v = table.loc[val]
rng = np.random.default_rng(11)
pick = []
for want in (('knockout', 'female'), ('knockout', 'male'), ('control', 'female'), ('control', 'male'),
             ('knockout', 'female'), ('knockout', 'male')):
    grp = 'experimental' if want[0] == 'knockout' else 'control'
    cand = [g for g in v.index[(v.biological_sample_group == grp) & (v.sex == want[1])] if g not in pick]
    pick.append(cand[rng.integers(len(cand))])
pairs = []
for g in pick:
    r = table.loc[g]
    save(Image.open(REAL / f'{g}.png'), OUT / 'pairs' / f'{g}_real.webp')
    save(Image.open(GEN / f'{g}_seed0.png'), OUT / 'pairs' / f'{g}_generated.webp')
    pairs.append({'mouse': g, 'sex': r.sex,
                  'genotype': 'wild type (control)' if r.biological_sample_group == 'control'
                  else f'{r.gene_symbol} knockout ({r.zygosity})',
                  'real': f'pairs/{g}_real.webp', 'generated': f'pairs/{g}_generated.webp'})
print('pairs done:', [(p['mouse'], p['genotype'], p['sex']) for p in pairs])

# 2. Denoising sequence for the first pair's mouse, seed 0 (ends on its generated image).
prepare(ds)
from latent_diffusion.models.unet import DenoisingUNet
from widiv_latents import LatentScaler, ScaledClampScheduler, ScaledDecoder, matched_start_noise
from widiv_litevae import load_widiv_litevae
from widiv_paths import WIDIV_GENOTYPE_CACHE, WIDIV_GENOTYPES, WIDIV_LITEVAE_MODEL
from widiv_snp_encoding import load_widiv_genotypes
from widiv_window_encoding import load_widiv_encoder

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HERO = pick[0]
_, dec_vae = load_widiv_litevae(WIDIV_LITEVAE_MODEL, dev)
sched = ScaledClampScheduler(num_steps=1000, beta_start=1e-4, beta_end=0.02)
sched.betas, sched.alphas, sched.alpha_bars = sched.betas.to(dev), sched.alphas.to(dev), sched.alpha_bars.to(dev)
enc, proj = load_widiv_encoder(ck, dev)
ucfg = dict(ck['unet_config']); ucfg['channel_mult'] = tuple(ucfg['channel_mult'])
unet = DenoisingUNet(**ucfg); unet.load_state_dict(ck['unet_state_dict']); unet.set_store_attention(False)
unet = unet.to(dev).eval()
scaler = LatentScaler.from_checkpoint(ck); sched.set_scaler(scaler)
decoder = ScaledDecoder(dec_vae, scaler)
names, snps, dosage = load_widiv_genotypes(WIDIV_GENOTYPES, WIDIV_GENOTYPE_CACHE)
row = {g: i for i, g in enumerate(names)}
cond = torch.tensor(proj.project_lines(dosage[[row[HERO]]], [HERO]), dtype=torch.float32, device=dev)
ls = ck.get('latent_size', 64)
z = torch.randn(ucfg['latent_channels'], ls, ls, generator=torch.Generator().manual_seed(0))[None].to(dev)
ts = sched.get_timesteps(50, dev)
if ck.get('latent_channel_mean') is not None:
    z = matched_start_noise(z, ck['latent_channel_mean'], sched.alpha_bars[int(ts[0])])


def snap(k, z):
    im = torch.clamp((decoder(z, save_steps=False) + 1) / 2, 0, 1)[0].permute(1, 2, 0).cpu().numpy()
    save((im * 255).round().astype(np.uint8), OUT / 'denoise' / f'step_{k:02d}.webp')


with torch.no_grad():
    emb = enc(cond)
    snap(0, z)
    for i, t in enumerate(ts):
        tb = torch.full((1,), int(t), device=dev, dtype=torch.long)
        tp = torch.full((1,), int(ts[i + 1]) if i + 1 < len(ts) else -1, device=dev, dtype=torch.long)
        z = sched.denoise_step(z, unet(z, tb, emb), tb, tp, eta=0.0)
        snap(i + 1, z)
print('denoise done for', HERO)

# 3. Accuracy (from the d2d analysis stage) and what drives it: ridge on sex + imaging month
# only, on the knockout columns only, and on everything, fitted on training mice.
from sklearn.linear_model import RidgeCV
acc = pd.read_csv(ds.results_dir / 'analysis' / 'trait_accuracy_validation.csv')
pts = pd.read_csv(ds.results_dir / 'analysis' / 'scatter_points_validation.csv')
real = pd.read_csv(ds.results_dir / 'traits' / 'real_line_means.csv', index_col=0); real.index = real.index.astype(str)
lines, cols, x = load_genotypes(ds)
zx, _ = standardise(x)
idx = {l: i for i, l in enumerate(lines)}
split = pd.read_csv(ds.split_path); test = set(split.line[split.split_random == 'test'].astype(str))
target = sorted(set(pts.line.astype(str)))
cov = [i for i, c in enumerate(cols) if c.startswith('SEX_') or c.startswith('BATCH_')]
genes = [i for i in range(len(cols)) if i not in set(cov)]
breakdown = []
for t in acc.trait:
    y = real[t].dropna()
    fit = [l for l in y.index if l in idx and l not in test and l not in set(target)]
    tg = [l for l in target if l in idx and l in y.index]
    rr = {}
    for name, sub in (('sex_and_month', cov), ('knockouts_only', genes), ('all_columns', list(range(len(cols))))):
        m = RidgeCV(alphas=np.logspace(-1, 6, 15)).fit(zx[[idx[l] for l in fit]][:, sub], y[fit].to_numpy())
        rr[name] = round(float(np.corrcoef(m.predict(zx[[idx[l] for l in tg]][:, sub]), y[tg])[0, 1]), 3)
    breakdown.append({'trait': t, **rr})
print(pd.DataFrame(breakdown))

z_ = lambda s: (s - s.mean()) / s.std()
traits = []
for _, a in acc.iterrows():
    p = pts[pts.trait == a.trait].dropna()
    traits.append({'trait': a.trait, 'label': a.label, 'n_mice': int(a.n_lines),
                   'r_generated': round(float(a.r_generated), 3), 'r_genomic_prediction': round(float(a.r_genomic_prediction), 3),
                   'points': [{'mouse': l, 'true_z': round(float(tz), 3), 'generated_z': round(float(gz), 3),
                               'gp_z': round(float(bz), 3)}
                              for l, tz, gz, bz in zip(p.line, z_(p.truth), z_(p.generated_mean), z_(p.genomic_prediction))]})
n_ko = int((table.loc[target].biological_sample_group == 'experimental').sum())
(OUT / 'mouse.json').write_text(json.dumps({
    'dataset': 'IMPC (International Mouse Phenotyping Consortium) skeletal X-rays, Baylor College of Medicine centre',
    'n_mice': int(len(scaled)), 'n_knockout_genes': int(sum(1 for c in cols if not (c.startswith('SEX_') or c.startswith('BATCH_')))),
    'genotype_columns': len(cols), 'validation_mice': len(target), 'validation_knockouts': n_ko,
    'validation_controls': len(target) - n_ko, 'checkpoint': ckpt_path.name, 'hero_mouse': HERO,
    'pairs': pairs, 'traits': traits, 'breakdown': breakdown,
    'breakdown_note': 'Ridge regression trained on training mice, scored on the held-out mice: sex and imaging '
                      'month only, knockout columns only, and all columns (the genomic-prediction baseline).',
}, indent=None))
print('mouse.json done')
