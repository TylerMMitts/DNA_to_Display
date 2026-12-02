# Kernel chapter of the portfolio page: every reverse-diffusion step of the seed (kernel)
# model, from pure noise to a generated maize kernel - the kernel counterpart of
# assets/denoise (root) and assets/mouse/denoise (mouse X-ray). Inference only.
#
# Model: models/diffusion_seeds_medium/diffusion_seeds_medium_best.pt with the seed LiteVAE,
# loaded the way latent_diffusion/analysis/sampling_trajectory.py loads them (its
# run_trajectory, with every step kept). One held-out genotype, noise seed SEED, 50 steps.
#
# Writes presentation/portfolio_page/assets/kernel/:
#   denoise/step_00..50.webp   512 px; step_00 = the starting noise decoded, step_50 = the kernel
#   latent/step_00..50.webp    the latent channel carrying the most layout, magma, 512 px
#   kernel.json                genotype, seed, model, epoch
#   uv run --offline --locked python code/session_scripts/portfolio_kernel_denoise.py [genotype] [seed]
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from paths import SEED_DIFFUSION_MODEL, SEED_RESULTS_DIR, pick_device                        # noqa: E402
from latent_diffusion.analysis.analyze_snp_attention import load_model                        # noqa: E402
from latent_diffusion.analysis.sampling_trajectory import autocorrelation, run_trajectory, to_rgb  # noqa: E402
from latent_diffusion.diffusion.scheduler import DiffusionScheduler                          # noqa: E402
from latent_diffusion.utils.dataset_inputs import checkpoint_dataset, load_decoder, load_snp_table, metadata_for  # noqa: E402

OUT = ROOT / 'presentation/portfolio_page/assets/kernel'
STEPS = 50
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def save(rgb01, path, size=512, q=88):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb01, 0, 1) * 255).round().astype(np.uint8)).resize(
        (size, size), Image.LANCZOS).save(path, quality=q, method=6)


dev = torch.device(pick_device())
dataset = checkpoint_dataset(SEED_DIFFUSION_MODEL)
ck = torch.load(SEED_DIFFUSION_MODEL, map_location='cpu', weights_only=False)
held_out, epoch = sorted(ck.get('val_genotypes') or []), ck.get('epoch')
del ck
names, _, snp = load_snp_table(dataset, None)
snp = np.asarray(snp)
row = {n: i for i, n in enumerate(names)}
meta_path, _ = metadata_for(dataset)
imaged = set(pd.read_csv(meta_path)['genotype'].astype(str))
pool = [g for g in held_out if g in row and g in imaged]
G = sys.argv[1] if len(sys.argv) > 1 else pool[len(pool) // 2]

encoder, unet, ucfg = load_model(SEED_DIFFUSION_MODEL, snp, dev, pca_cache=str(SEED_RESULTS_DIR / 'pca.pkl'))
unet.set_store_attention(False)
decoder = load_decoder(dataset, dev, ucfg['latent_channels'], None)
sched = DiffusionScheduler()
sched.betas, sched.alphas, sched.alpha_bars = sched.betas.to(dev), sched.alphas.to(dev), sched.alpha_bars.to(dev)
shape = (ucfg['latent_channels'], 32, 32)

noise, snaps, final = run_trajectory(encoder, unet, sched, decoder, snp[row[G]], SEED, shape, STEPS,
                                     set(range(STEPS)), dev)
with torch.no_grad():
    noise_img = torch.clamp(decoder(noise, save_steps=False), -1, 1)
channel = int(np.argmax([autocorrelation(final[0, c].cpu().numpy()) for c in range(final.shape[1])]))
frames = [(noise, noise_img)] + [(z, img) for _, _, z, img in snaps]
# One colour scale for every latent frame (that of the finished latent), so the code visibly
# settles instead of each frame being stretched to full contrast.
fin = final[0, channel].cpu().numpy()
lo, hi = np.percentile(fin, [1, 99])
magma = colormaps['magma']
for k, (z, img) in enumerate(frames):
    save(to_rgb(img), OUT / 'denoise' / f'step_{k:02d}.webp')
    lat = np.clip((z[0, channel].cpu().numpy() - lo) / max(hi - lo, 1e-6), 0, 1)
    save(magma(lat)[..., :3], OUT / 'latent' / f'step_{k:02d}.webp')
(OUT / 'kernel.json').write_text(json.dumps({
    'genotype': G, 'split': 'held out', 'noise_seed': SEED, 'steps': STEPS, 'model': SEED_DIFFUSION_MODEL.name,
    'epoch': epoch, 'latent_channel_shown': channel, 'image_px': 256, 'asset_px': 512,
    'frames': 'denoise/step_00..50.webp, latent/step_00..50.webp (step_00 = starting noise)'}, indent=1))
print('kernel denoise done:', G, 'seed', SEED, 'epoch', epoch, '->', OUT)
