# Trains the genotype-conditioned diffusion model on the WiDiv synthetic roots.
#
# Forked from latent_diffusion/training/train_seeds.py, one file per dataset as
# for roots and seeds. What differs:
#   - genotypes are 0/1/2 SNP dosages, not founder codes, so they go through
#     DosagePCAProjector (widiv_snp_encoding.py) instead of the one-hot PCA
#   - the train/test split is the one delivered with the data, split_random or
#     split_cluster; test lines are never trained on, never shape the PCA, and
#     never pick a checkpoint. Validation lines come from the training side,
#     chosen the way that split chose its test lines (widiv_data.py)
#   - 512 px images at one common scale (prepare_widiv_images.py), so a
#     4 x 64 x 64 latent from the WiDiv LiteVAE (train_litevae_widiv.py)
#   - quarter turns and both flips, no colour jitter
#   - the frozen LiteVAE encodes every image once, in all eight quarter-turn and
#     flip views, and training reads those latents instead of re-encoding the
#     images each step. Re-encoding was two thirds of a CPU training step (4.6 s
#     of about 7 s per batch of 16 on a laptop). The cache keeps each latent's
#     mean and log-variance, so it serves either training target below.
#   - trains on the encoder's mean latent by default (latent_target), not a
#     sample from it; the first runs trained on samples, and some noise seeds
#     then generated roots with white holes (see the cfg comment)
#   - optional latent scaling (latent_scaling) and an optional fifth layout
#     channel marking the root (layout_channel); both in widiv_latents.py
#   - previews sample from starting noise matched to the training latents'
#     per-channel mean (widiv_latents.matched_start_noise), saved in every
#     checkpoint as latent_channel_mean for generation to do the same
#   - snp_encoding 'windows' swaps the PCA for option F: a few PCs plus gated
#     windows of SNPs (widiv_window_encoding.py), with a sparsity penalty that
#     closes windows the model does not need
#   - snp_encoding 'hybrid' adds tokens from an out-of-fold genomic prediction
#     of each line's image to the 'windows' tokens, which are dropped for half
#     the training samples (widiv_hybrid_encoding.py)
#
# The UNet presets are the root and seed ones. It is fully convolutional, so
# the parameter counts are unchanged at 64x64; each level is twice the size
# (64 -> 32 -> 16 -> 8 -> 4), so the analysis scripts' 'up_2' layer is 32x32
# here rather than 16x16, and each step costs about four times as much.
#
# Weights go to models/diffusion_widiv_<size>_<split>/, previews and loss
# history to results/training/diffusion_widiv_<size>_<split>/.
#
# WIDIV_DATASET=ril_v5 trains the same model on the biparental RIL set instead
# (widiv_paths.py): models/diffusion_ril_v5_<size>_<split>... and so on, with
# epoch defaults scaled to that set's one image per line (DATASET_DEFAULTS).

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Puts code/ and code/widiv/ on the import path so this runs directly by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import (
    pick_device, MODELS_DIR, TRAINING_RESULTS_DIR,
    apply_overrides, best_checkpoint_path, checkpoint_path, find_latest_checkpoint,
    resolve_input, resolve_output,
)
from widiv_paths import (
    WIDIV_DATASET, WIDIV_GENOTYPE_CACHE, WIDIV_GENOTYPES, WIDIV_IMAGE_SIZE, WIDIV_LATENT_CACHE_DIR,
    WIDIV_LITEVAE_MODEL, WIDIV_QTL, WIDIV_SCALED_DIR, WIDIV_SCALED_METADATA, WIDIV_SNP_MAP, WIDIV_SPLIT,
    WIDIV_UPRIGHT,
)
from widiv_data import SPLITS, choose_val_lines, load_split, make_transforms
from widiv_litevae import load_widiv_litevae
from widiv_snp_encoding import (DosagePCAEncoder, DosagePCAProjector, QTLOnlyProjector, load_widiv_genotypes,
                                qtl_columns)
from widiv_window_encoding import DosageWindowLayout, GatedDosageWindowEncoder
from widiv_hybrid_encoding import HybridDosageEncoder, HybridLayout, tissue_layout_summary

from latent_diffusion.models.ldm import LatentDiffusionModel
from latent_diffusion.models.unet import DenoisingUNet
from latent_diffusion.models.window_encoding import penalty_weight, save_gate_report
from widiv_latents import (
    LatentScaler, ScaledClampScheduler, ScaledDecoder, channel_mean, generate_widiv_batch, root_layout,
)
from latent_diffusion.generation.generate_from_dataset import load_original, save_multi_comparison

# Every checkpoint this script writes is prefixed with this, so a stray .pt file
# still says which model produced it once it has been copied elsewhere.
MODEL_NAME = f'diffusion_{WIDIV_DATASET}'

# Settings that differ by dataset.
#
# Epochs, and the window encoding's warm-up and ramp: a WiDiv epoch is about 183
# optimiser steps (about 2,930 images from 733 lines), a RIL epoch about 111
# (one image each from about 1,780 lines). The RIL values keep the step counts
# of the WiDiv v3 runs: 500 epochs (the length those ran) and a 100 + 100 epoch
# warm-up and ramp.
#
# PCA size: both are set the same way, at the variance where ridge regression on
# the PCs predicts as well as on every marker. WiDiv: 80% (369 PCs; 400 PCs
# matched GBLUP). The RIL is one cross, so long shared blocks make its markers
# far more redundant: 80% is only 33 PCs, which fall well short (mean r over the
# seven traits on validation lines 0.567, against 0.654 on all 10,000 markers),
# and 95% is 124 PCs at 0.650.
DATASET_DEFAULTS = {
    'widiv':  {'epochs': 400, 'window_warmup': 100, 'window_ramp': 100, 'pca_variance': 0.80},
    'ril_v5': {'epochs': 800, 'window_warmup': 160, 'window_ramp': 160, 'pca_variance': 0.95},
    # IMPC BCM: 8,835 mice, one X-ray each; about 6,750 train once the 15% test and
    # 10% validation mice are set aside, 3.8 times the RIL's 1,780, so 210 epochs
    # are about the RIL's 800 in optimiser steps. Train it with
    # snp_encoding='qtl_only' (WIDIV_QTL lists every column); the window and PCA
    # settings below are unused there.
    'impc_bcm': {'epochs': 210, 'window_warmup': 40, 'window_ramp': 40, 'pca_variance': 0.95},
}[WIDIV_DATASET]

# Same presets as the root and seed trainers. WiDiv has about 3,000 training
# images from about 730 lines once validation lines are set aside: 1.6 times
# the MEMA crops and five times the lines, so medium (about 2.7k parameters per
# training image, against 4.4k for roots and 16k for seeds) is the safe default
# and large (about 9k) a reasonable second run.
SIZE_PRESETS = {
    #            UNet    SNP encoder (input 400 PCs)
    'small':  {'base_channels': 32, 'channel_mult': (1, 2, 2, 2),       # 2.7M   0.2M
               'snp_embed_dim': 128, 'd_attention': 128, 'encoder_hidden_dim': 256},
    'medium': {'base_channels': 64, 'channel_mult': (1, 2, 2, 2),       # 8.8M   0.85M
               'snp_embed_dim': 256, 'd_attention': 256, 'encoder_hidden_dim': 512},
    'large':  {'base_channels': 128, 'channel_mult': (1, 2, 2, 2),      # 29.3M  0.85M
               'snp_embed_dim': 256, 'd_attention': 256, 'encoder_hidden_dim': 512},
}


# Loads images and their line's precomputed PCA scores.
class ProjectedWidivDataset(Dataset):

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return {
            'image': image,
            'snp': torch.tensor(sample['projected'], dtype=torch.float32),
            # Another line's scores, used only by evaluation to measure how much
            # the right genotype actually helps.
            'wrong_snp': torch.tensor(sample.get('wrong_projected', sample['projected']),
                                      dtype=torch.float32),
            'genotype': sample['genotype'],
        }


# Ensures that each training sample has both an image and genotype scores.
def build_samples(metadata, image_dir, projected_by_genotype, lines):
    samples, skipped_no_snp, skipped_no_file = [], 0, 0
    for _, row in metadata[metadata.genotype.isin(sorted(lines))].iterrows():
        genotype = row['genotype']
        if genotype not in projected_by_genotype:
            skipped_no_snp += 1
            continue
        path = Path(image_dir) / row['scaled_filename']
        if not path.exists():
            skipped_no_file += 1
            continue
        samples.append({'image_path': path, 'genotype': genotype,
                        'projected': projected_by_genotype[genotype]})
    return samples, skipped_no_snp, skipped_no_file


# Gives every sample a fixed stand-in line from its own split, never its own.
# Fixed so the with/without comparison uses the same pairs every epoch.
def assign_wrong_genotypes(samples, projected_by_genotype, seed):
    rng = np.random.default_rng(seed)
    pool = sorted({s['genotype'] for s in samples})
    if len(pool) < 2:
        return
    partner = {}
    for g in pool:
        others = [o for o in pool if o != g]
        partner[g] = others[rng.integers(len(others))]
    for s in samples:
        s['wrong_projected'] = projected_by_genotype[partner[s['genotype']]]


# Saves and restores every random generator evaluation touches, so evaluation
# can reseed for identical draws each epoch without disturbing training.
def get_rng_state(device):
    state = {'cpu': torch.get_rng_state()}
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device)
    elif device.type == 'mps':
        state['mps'] = torch.mps.get_rng_state()
    return state


def set_rng_state(device, state):
    torch.set_rng_state(state['cpu'])
    if 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'], device)
    if 'mps' in state:
        torch.mps.set_rng_state(state['mps'])


# The eight views augmentation can produce: no flip or a horizontal flip, each
# turned 0-3 quarter turns. View 0 is the image as it is.
def dihedral_views(x):
    views = []
    for flip in (False, True):
        y = torch.flip(x, dims=(-1,)) if flip else x
        for k in range(4):
            views.append(torch.rot90(y, k, dims=(-2, -1)))
    return views


class CacheImageDataset(Dataset):

    def __init__(self, paths):
        self.paths = list(paths)
        self.transform = make_transforms(False)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert('RGB'))


# Encodes every image in all eight views with the frozen LiteVAE, or loads the
# result if this LiteVAE checkpoint has already been through it. Returns
# filename -> row, and float16 means and log-variances of shape
# (images, 8, channels, latent, latent), kept on the CPU.
#
# Keyed on the checkpoint's name, size and modification time: train_litevae_widiv.py
# rewrites its _best.pt whenever validation improves, and latents from
# an older autoencoder would not be the space the UNet is meant to learn.
def load_or_build_latent_cache(encoder, litevae_path, image_dir, filenames, device,
                               batch_images, num_workers):
    litevae_path = Path(litevae_path)
    stat = litevae_path.stat()
    key = {'litevae': litevae_path.name, 'size': stat.st_size, 'mtime': int(stat.st_mtime)}
    WIDIV_LATENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = WIDIV_LATENT_CACHE_DIR / f"{litevae_path.stem}_{key['size']}_{key['mtime']}.pt"
    if path.exists():
        cache = torch.load(path, map_location='cpu', weights_only=False)
        if cache['key'] == key and set(filenames) <= set(cache['filenames']):
            print(f"Latent cache: {path.name} ({len(cache['filenames'])} images x 8 views)")
            return ({n: i for i, n in enumerate(cache['filenames'])},
                    cache['mean'], cache['logvar'])

    filenames = sorted(filenames)
    print(f"Latent cache: encoding {len(filenames)} images x 8 views with {litevae_path.name} "
          "(once per LiteVAE checkpoint)")
    loader = DataLoader(CacheImageDataset(Path(image_dir) / n for n in filenames),
                        batch_size=batch_images, shuffle=False, num_workers=num_workers)
    means, logvars = [], []
    t0 = time.time()
    with torch.no_grad():
        for images in tqdm(loader, desc='Encoding latents'):
            views = torch.stack(dihedral_views(images.to(device)), dim=1)    # B, 8, 3, H, W
            b = views.shape[0]
            _, mean, logvar = encoder(views.flatten(0, 1))
            means.append(mean.view(b, 8, *mean.shape[1:]).half().cpu())
            logvars.append(logvar.view(b, 8, *logvar.shape[1:]).half().cpu())
    mean, logvar = torch.cat(means), torch.cat(logvars)
    # Written under a per-process name and moved into place, so the two split
    # jobs building it at the same time cannot leave a half-written file.
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save({'key': key, 'filenames': filenames, 'mean': mean, 'logvar': logvar}, tmp)
    os.replace(tmp, path)
    print(f"  {mean.numel() * 4 / 1e9:.1f} GB in {time.time() - t0:.0f}s, saved to {path}")
    return {n: i for i, n in enumerate(filenames)}, mean, logvar


# Every image's layout channel (widiv_latents.root_layout) in all eight views,
# or the saved copy. It depends only on the images, not on any model, so one
# file serves every run; it is rebuilt if the image list changes. Returns
# filename -> row and float16 masks of shape (images, 8, 1, latent, latent).
def load_or_build_layout_cache(image_dir, filenames, image_size, batch_images, num_workers):
    WIDIV_LATENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = WIDIV_LATENT_CACHE_DIR / f'layout_{image_size}.pt'
    if path.exists():
        cache = torch.load(path, map_location='cpu', weights_only=False)
        if set(filenames) <= set(cache['filenames']):
            print(f"Layout cache: {path.name} ({len(cache['filenames'])} images x 8 views)")
            return {n: i for i, n in enumerate(cache['filenames'])}, cache['layout']
    filenames = sorted(filenames)
    print(f"Layout cache: computing {len(filenames)} images x 8 views")
    loader = DataLoader(CacheImageDataset(Path(image_dir) / n for n in filenames),
                        batch_size=batch_images, shuffle=False, num_workers=num_workers)
    with torch.no_grad():
        layout = torch.cat([torch.stack(dihedral_views(root_layout(images)), dim=1).half()
                            for images in tqdm(loader, desc='Layout masks')])
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save({'filenames': filenames, 'layout': layout}, tmp)
    os.replace(tmp, path)
    return {n: i for i, n in enumerate(filenames)}, layout


# The run-name suffix for the autoencoder a run learns on: '' for v2, which
# trained every run before v3 (so they keep their names and still resume), and
# '_vaev3' and so on for later ones, so a run on a new latent space never
# resumes from, or overwrites, one on an old space.
def litevae_tag(litevae_checkpoint):
    folder = Path(litevae_checkpoint).parent.name
    return '' if folder == 'litevae_widiv_v2' else '_' + folder.replace(f'litevae_{WIDIV_DATASET}_', 'vae')


# Finds the newest checkpoint to resume from, or None if the folder holds none.
def find_resumable_checkpoint(save_dir, run_name):
    try:
        return find_latest_checkpoint(save_dir, run_name)
    except FileNotFoundError:
        return None


# 'random' and 'cluster' are accepted for the delivered split columns (the RIL
# has only split_random).
def split_column(name):
    name = name if name.startswith('split_') else f'split_{name}'
    if name not in SPLITS:
        raise SystemExit(f"split must be one of {SPLITS} for {WIDIV_DATASET}, not {name!r}")
    return name


def main(overrides=None):
    # Edit these values, then run:
    #     python code/widiv/train_widiv.py
    # On Hellbender, train_widiv_hellbender.sbatch runs one split per array task.
    class cfg:
        # One of SIZE_PRESETS. DIFFUSION_SIZE overrides it.
        model_size = os.environ.get('DIFFUSION_SIZE', 'medium')
        # Which delivered split to train on: 'random' (test lines have relatives
        # in training, like real use) or 'cluster' (whole genetic clusters held
        # out). The README asks for both; the drop between them is how much of
        # the score comes from relatives. WIDIV_SPLIT overrides it.
        split = os.environ.get('WIDIV_SPLIT', 'random')

        # None -> diffusion_widiv_<size>_<split>.
        run_name = None

        genotypes_path = WIDIV_GENOTYPES
        genotype_cache = WIDIV_GENOTYPE_CACHE
        # SNP chromosomes and positions, for the window encoding's layout.
        snp_map_path = WIDIV_SNP_MAP
        split_path = WIDIV_SPLIT
        metadata_path = WIDIV_SCALED_METADATA
        # The common-scale images, not the delivered ones (see prepare_widiv_images.py).
        image_dir = WIDIV_SCALED_DIR
        # The WiDiv autoencoder. Train it first with code/widiv/train_litevae_widiv.py.
        litevae_checkpoint = WIDIV_LITEVAE_MODEL

        # Share of training lines held back for checkpoint selection and the
        # per-epoch genotype gain. The delivered test lines are separate again.
        # WIDIV_VAL_FRACTION overrides it.
        val_fraction = float(os.environ.get('WIDIV_VAL_FRACTION', 0.1))
        # K-fold validation for small panels, where 10% is a handful of lines: the
        # training lines are cut into val_folds parts and this run holds out part
        # val_fold (0-based), so K runs together score every training line once.
        # 0 keeps the single val_fraction hold-out. WIDIV_VAL_FOLDS / WIDIV_VAL_FOLD set them.
        val_folds = int(os.environ.get('WIDIV_VAL_FOLDS', 0))
        val_fold = int(os.environ.get('WIDIV_VAL_FOLD', 0))
        save_every = 25

        # PCA size. 0.80 of the training lines' variance is 369 components for
        # split_random and 340 for split_cluster: on this data ridge regression
        # on about 400 PCs matched GBLUP and 168 fell short
        # (results/widiv/genetics_profile/). The RIL uses 0.95 (DATASET_DEFAULTS
        # says why). pca_n_components fixes the number instead. WIDIV_PCA_VARIANCE
        # overrides it; 1.0 keeps every component the fitting lines support (732
        # on split_random), which on test lines decodes SNPs as well as any linear
        # encoding fitted on these lines can and predicts traits about as well as
        # GBLUP (results/widiv/snp_encoding_analysis/).
        pca_target_variance = float(os.environ.get('WIDIV_PCA_VARIANCE', DATASET_DEFAULTS['pca_variance']))
        pca_n_components = None
        # Shrink the training lines' PC scores to the spread unseen lines have
        # (widiv_snp_encoding.heldout_score_scale), so validation and test lines
        # are not pulled towards the centre of what the model trained on.
        # WIDIV_PCA_MATCH_HELDOUT=1 turns it on.
        pca_match_heldout = os.environ.get('WIDIV_PCA_MATCH_HELDOUT', '0') == '1'

        # Leave the designed QTL out of the genotype, to see how much the model leans
        # on them. exclude_qtl_kb: the PCA never sees the 40 QTL SNPs (0), or those plus
        # every SNP within this many kb of one; None keeps them all. orthogonalize_qtl:
        # also subtract from the scores whatever they can linearly say about the QTL
        # (DosagePCAProjector.transform). Without it the test is weak: relatives share
        # the QTL, so the remaining PCs still predict them nearly as well (R^2 0.37 vs
        # 0.375 with the 40 SNPs gone; results/widiv/genetics_profile/qtl_removal_check.csv).
        # WIDIV_EXCLUDE_QTL_KB and WIDIV_ORTHOGONALIZE_QTL=1 override them. For
        # 'windows' and 'hybrid' only orthogonalize_qtl applies: every standardised
        # SNP has the QTL genotypes regressed out (DosageWindowLayout), which on the
        # RIL takes a designed QTL from R^2 0.98 readable to 0.00, where deleting even
        # +/-10 cM around each leaves 0.54 (results/ril_v5/checkpoint_selection/
        # qtl_leak_by_radius.csv).
        # The QTL table: any CSV with a 'snp' column. The RIL's is held back from
        # the default paths; point WIDIV_QTL_TABLE at one to run these tests, e.g.
        # dataset/ril_v5/genetic/answer_key_ril_v5/designed_qtl_markers.csv.
        qtl_path = Path(os.environ['WIDIV_QTL_TABLE']) if os.environ.get('WIDIV_QTL_TABLE') else WIDIV_QTL
        exclude_qtl_kb = (int(os.environ['WIDIV_EXCLUDE_QTL_KB'])
                          if os.environ.get('WIDIV_EXCLUDE_QTL_KB') else None)
        orthogonalize_qtl = os.environ.get('WIDIV_ORTHOGONALIZE_QTL', '0') == '1'

        # How the genotype reaches the UNet:
        #   'pca'     - option A, the PCA above (widiv_snp_encoding.py)
        #   'windows' - option F: window_pcs PCs for relatedness plus windows of
        #               neighbouring SNPs, each with its own learned map and a
        #               gate a sparsity penalty pushes shut (widiv_window_encoding.py).
        #               The PCA keeps too little of any one SNP for designed
        #               genes to move their trait (about 0.4% of designed size).
        #   'qtl_only' - the dosages of the QTL in qtl_path and nothing else, through
        #               the PCA encoding's MLP (QTLOnlyProjector): how much the QTL
        #               alone carry.
        #   'hybrid'  - out-of-fold genomic prediction of each line's image
        #               (a tissue-layout summary) as its own tokens, plus the
        #               'windows' tokens, dropped for a share of training samples
        #               (widiv_hybrid_encoding.py). Aimed at the UNet learning
        #               each training image's noise along with its genetics.
        #               Uses the window settings below as well.
        # WIDIV_SNP_ENCODING overrides it.
        snp_encoding = os.environ.get('WIDIV_SNP_ENCODING', 'pca')
        # Hybrid only: summary PCs predicted from the genotype (WIDIV_HYBRID_SUMMARY_PCS),
        # the share of training samples whose window tokens are replaced by null
        # tokens (WIDIV_HYBRID_WINDOW_DROPOUT), and the number of summary tokens.
        hybrid_summary_pcs = int(os.environ.get('WIDIV_HYBRID_SUMMARY_PCS', 256))
        hybrid_window_dropout = float(os.environ.get('WIDIV_HYBRID_WINDOW_DROPOUT', 0.5))
        hybrid_summary_tokens = 8
        # SNPs per window: about 460 windows of 200, none crossing a chromosome.
        # WIDIV_WINDOW_SIZE overrides it.
        window_size = int(os.environ.get('WIDIV_WINDOW_SIZE', 200))
        # LD-block windows instead of fixed ones (snp_encoding 'windows' only): a
        # window is a run of SNPs each in r^2 >= this with the run's first SNP, found
        # on the training lines' genotypes (widiv_window_encoding.ld_blocks), so the
        # windows follow the recombination landscape; window_size is then unused.
        # On RIL v5, 0.5 gives 146 blocks of 5-495 SNPs. None keeps fixed windows.
        # WIDIV_WINDOW_LD_R2 sets it (e.g. 0.5).
        window_ld_r2 = (float(os.environ['WIDIV_WINDOW_LD_R2'])
                        if os.environ.get('WIDIV_WINDOW_LD_R2') else None)
        # LD-cut windows (snp_encoding 'windows' only): as many windows of about
        # window_size SNPs as fixed ones, but each boundary moved to the weakest LD
        # point within 40% of a window of its even position
        # (widiv_window_encoding.ld_cut_windows). For panels like WiDiv where LD
        # decays faster than the SNP spacing, so LD blocks come out as single SNPs.
        # WIDIV_WINDOW_LD_CUTS=1 sets it.
        window_ld_cuts = os.environ.get('WIDIV_WINDOW_LD_CUTS', '0') == '1'
        # PCs kept beside the windows for population structure. WIDIV_WINDOW_PCS overrides it.
        window_pcs = int(os.environ.get('WIDIV_WINDOW_PCS', 32))
        # Features each window's SNPs are mapped to.
        window_dim = 4
        # Penalty added to the loss per window expected to be open; a window
        # stays open only if it lowers the denoising loss by more than this.
        # Scale: the whole genotype is worth about 1% of a loss of 0.06, so
        # about 6e-4 over ~460 windows, about 1e-6 each. On MEMA roots 1e-4 shut
        # every window and 1e-6 kept them all (the planted stele test).
        # WIDIV_WINDOW_SPARSITY overrides it.
        window_sparsity = float(os.environ.get('WIDIV_WINDOW_SPARSITY', 1e-6))
        # Every gate held open with no penalty for the warm-up, then the penalty
        # ramps from 0 to full, as in train_seeds.py: with the full penalty from
        # the first step every seed window shut before the model had learned to
        # use any, and a shut gate cannot reopen. WIDIV_WINDOW_WARMUP / _RAMP override them.
        # Defaults per dataset in DATASET_DEFAULTS.
        window_warmup_epochs = int(os.environ.get('WIDIV_WINDOW_WARMUP', DATASET_DEFAULTS['window_warmup']))
        window_ramp_epochs = int(os.environ.get('WIDIV_WINDOW_RAMP', DATASET_DEFAULTS['window_ramp']))
        # Faster than the network's 1e-4 so gates can settle within the run.
        window_gate_learning_rate = 1e-3
        # Warn when more than this share of gates is shut before the ramp ends.
        window_collapse_warning = 0.9

        # Saves sample images for preview during training
        save_previews = True
        n_preview_genotypes = 3
        n_preview_seeds = 3
        preview_sampling_steps = 20
        preview_latent_size = WIDIV_IMAGE_SIZE // 8

        resume = True

        # Encode every image once (all eight views) and train from the cached
        # latents rather than running the frozen LiteVAE every step. About 2.2 GB
        # on disk and in memory for the 4,184 images; built on the first run for
        # each LiteVAE checkpoint and reused by later runs and the other split.
        cache_latents = True
        # Images per encoding batch while building it; each becomes eight views.
        cache_batch_images = 4

        # What the UNet learns to generate: 'mean' (the encoder's mean latent) or
        # 'sample' (a fresh draw from the encoder's distribution every step, as
        # the first WiDiv runs did). The LiteVAE leaves the background at its
        # prior (sigma ~1.0 there, ~0.1 in the root), so a sampled background is
        # pure N(0,1) noise - the same spread as root latents - and the decoder
        # draws any noise-like latent as white background. Trained on samples,
        # the model sometimes left parts of the root noise-like and they came
        # out as white holes, for every line with the same seed
        # (results/widiv/seed_sweep/). The mean keeps the background a smooth,
        # low-spread pattern distinct from tissue. WIDIV_LATENT_TARGET overrides it.
        # Default back to 'sample': on the v2 LiteVAE, 'mean' cut valid roots from
        # 55% to 6% (results/widiv/seed_sweep/).
        latent_target = os.environ.get('WIDIV_LATENT_TARGET', 'sample')
        # 'channel' standardises each latent channel to mean 0, spread 1 over the
        # training latents before diffusion (widiv_latents.py), as latent
        # diffusion models usually do; 'none' trains on the LiteVAE's raw units,
        # as every run before this setting did. Mean latents have spread 0.60,
        # sampled ones 0.99, so it matters mainly with latent_target = 'mean'.
        # WIDIV_LATENT_SCALING overrides it.
        # Default 'none': with mean latents on the v2 LiteVAE, scaling gave 9% valid.
        latent_scaling = os.environ.get('WIDIV_LATENT_SCALING', 'none')
        # Adds a fifth channel the UNet generates beside the four LiteVAE ones:
        # +1 inside the root, -1 outside (widiv_latents.root_layout). Root and
        # background latents differ mostly in spread, which heavy noise hides,
        # so without it the root's outline is settled late and by the starting
        # noise; a +1/-1 contrast survives the noise and is settled first. The
        # decoder never sees it. WIDIV_LAYOUT_CHANNEL=1 turns it on.
        layout_channel = os.environ.get('WIDIV_LAYOUT_CHANNEL', '0') == '1'

        latent_channels = 4
        num_tokens = 8
        num_res_blocks = 2
        attention_resolutions = [1, 2]

        # Diffusion / optimisation
        num_steps = 1000
        beta_start = 1e-4
        beta_end = 0.02
        learning_rate = 1e-4
        snp_encoder_learning_rate = 1e-4
        # Warm restart: the cosine schedule ends at 1e-7, so resuming a finished
        # run with more epochs would carry on at 1e-7 and learn almost nothing.
        # WIDIV_RESTART_LR sets the learning rate the resumed run starts from
        # (the SNP encoder and window gates scaled by the same factor), and a new
        # cosine schedule falls from there to the new num_epochs.
        restart_learning_rate = (float(os.environ['WIDIV_RESTART_LR'])
                                 if os.environ.get('WIDIV_RESTART_LR') else None)
        # About 180 optimiser steps per epoch at this batch size, against about
        # 23 for seeds, so 400 epochs is about three times the seed run in steps.
        # The v3 random and cluster models ran 500, which also sets the cosine learning
        # rate, so a comparison run needs the same. The RIL default (800) is the
        # same number of steps as those 500 (DATASET_DEFAULTS). WIDIV_NUM_EPOCHS overrides it.
        num_epochs = int(os.environ.get('WIDIV_NUM_EPOCHS', DATASET_DEFAULTS['epochs']))
        batch_size = 16
        num_workers = 8
        image_size = WIDIV_IMAGE_SIZE
        seed = 0
        device = pick_device()

        # Evaluation draws the same timesteps and noise every epoch, so a change
        # in validation loss is the model changing, not a different random draw.
        eval_repeats = 4
        n_train_eval_images = 160

    apply_overrides(cfg, overrides)
    size = cfg.model_size
    if size not in SIZE_PRESETS:
        raise SystemExit(f"unknown model size {size!r}; choose one of {list(SIZE_PRESETS)}")
    split = split_column(cfg.split)
    if cfg.latent_target not in ('mean', 'sample'):
        raise SystemExit(f"latent_target must be 'mean' or 'sample', not {cfg.latent_target!r}")
    if cfg.latent_scaling not in ('channel', 'none'):
        raise SystemExit(f"latent_scaling must be 'channel' or 'none', not {cfg.latent_scaling!r}")
    if cfg.snp_encoding not in ('pca', 'windows', 'hybrid', 'qtl_only'):
        raise SystemExit(f"snp_encoding must be 'pca', 'windows', 'hybrid' or 'qtl_only', "
                         f"not {cfg.snp_encoding!r}")
    # The hybrid contains the windows encoder, so everything about gates applies to it too.
    hybrid = cfg.snp_encoding == 'hybrid'
    windows = cfg.snp_encoding in ('windows', 'hybrid')
    qtl_only = cfg.snp_encoding == 'qtl_only'
    if windows and cfg.exclude_qtl_kb is not None:
        raise SystemExit("exclude_qtl_kb is only implemented for snp_encoding='pca'; use "
                         "orthogonalize_qtl (WIDIV_ORTHOGONALIZE_QTL=1) for windows and hybrid")
    if qtl_only and (cfg.exclude_qtl_kb is not None or cfg.orthogonalize_qtl):
        raise SystemExit("qtl_only keeps only the QTL; it cannot also leave them out")
    if qtl_only and cfg.qtl_path is None:
        raise SystemExit(f"{WIDIV_DATASET} has no default QTL table; set WIDIV_QTL_TABLE")
    if cfg.window_ld_r2 is not None and cfg.snp_encoding != 'windows':
        raise SystemExit("window_ld_r2 (LD-block windows) is only implemented for snp_encoding='windows'")
    if cfg.window_ld_r2 is not None and not 0 < cfg.window_ld_r2 < 1:
        raise SystemExit(f"window_ld_r2 must be between 0 and 1, not {cfg.window_ld_r2}")
    if cfg.window_ld_cuts and cfg.snp_encoding != 'windows':
        raise SystemExit("window_ld_cuts (LD-cut windows) is only implemented for snp_encoding='windows'")
    if cfg.window_ld_cuts and cfg.window_ld_r2 is not None:
        raise SystemExit("set one of window_ld_cuts and window_ld_r2, not both")
    if cfg.val_folds and not (cfg.val_folds >= 2 and 0 <= cfg.val_fold < cfg.val_folds):
        raise SystemExit(f"val_fold must be 0..{cfg.val_folds - 1} and val_folds at least 2, "
                         f"not fold {cfg.val_fold} of {cfg.val_folds}")
    if not cfg.val_folds and not 0 < cfg.val_fraction < 1:
        raise SystemExit(f"val_fraction must be between 0 and 1, not {cfg.val_fraction}")
    if cfg.pca_match_heldout and (windows or cfg.orthogonalize_qtl):
        raise SystemExit("pca_match_heldout is only implemented for snp_encoding='pca' "
                         "without orthogonalize_qtl")
    if (cfg.exclude_qtl_kb is not None or cfg.orthogonalize_qtl) and cfg.qtl_path is None:
        raise SystemExit(f"{WIDIV_DATASET} has no default QTL table (the sender holds it back); "
                         "set WIDIV_QTL_TABLE to leave QTL out")
    qtl_removal = {'exclude_qtl_kb': cfg.exclude_qtl_kb, 'orthogonalize_qtl': cfg.orthogonalize_qtl}
    encoding_name = ('widiv_dosage_hybrid' if hybrid else 'widiv_dosage_windows' if windows
                     else 'widiv_dosage_qtl_only' if qtl_only else 'widiv_dosage_pca')
    # ld_r2 and ld_cuts are appended only when set, so fixed-window checkpoints still resume.
    window_settings = ((cfg.window_size, cfg.window_pcs, cfg.window_dim, cfg.window_sparsity,
                        cfg.window_warmup_epochs, cfg.window_ramp_epochs)
                       + ((cfg.window_ld_r2,) if cfg.window_ld_r2 is not None else ())
                       + (('ld_cuts',) if cfg.window_ld_cuts else ()))
    hybrid_settings = ((cfg.hybrid_summary_pcs, cfg.hybrid_window_dropout, cfg.hybrid_summary_tokens)
                       if hybrid else None)
    preset = SIZE_PRESETS[size]
    # Mean-latent and scaled runs get their own folders, so no run ever resumes
    # from one trained on different latents (the first runs keep the plain name).
    run_name = cfg.run_name or (f"{MODEL_NAME}_{size}_{split.replace('split_', '')}"
                                + ('_zmean' if cfg.latent_target == 'mean' else '')
                                + ('_scaled' if cfg.latent_scaling == 'channel' else '')
                                + ('_layout' if cfg.layout_channel else '')
                                + ((f'_ldwindows{cfg.window_ld_r2:g}' if cfg.window_ld_r2 is not None
                                    else f'_ldcuts{cfg.window_size}' if cfg.window_ld_cuts
                                    else f'_windows{cfg.window_size}')
                                   + f'_pc{cfg.window_pcs}_sp{cfg.window_sparsity:.0e}' if windows else '')
                                + (f'_hybrid{cfg.hybrid_summary_pcs}_drop{cfg.hybrid_window_dropout:g}'
                                   if hybrid else '')
                                + ('_qtlonly' if qtl_only else '')
                                + (f'_pca{round(cfg.pca_target_variance * 100)}'
                                   if not windows and not qtl_only and cfg.pca_n_components is None
                                   and cfg.pca_target_variance != DATASET_DEFAULTS['pca_variance'] else '')
                                + ('_matched' if cfg.pca_match_heldout else '')
                                + (f'_noqtl{cfg.exclude_qtl_kb}kb' if cfg.exclude_qtl_kb is not None else '')
                                + ('_orth' if cfg.orthogonalize_qtl else '')
                                + (f'_val{round(cfg.val_fraction * 100)}'
                                   if not cfg.val_folds and cfg.val_fraction != 0.1 else '')
                                + (f'_fold{cfg.val_fold}of{cfg.val_folds}' if cfg.val_folds else '')
                                + litevae_tag(cfg.litevae_checkpoint))
    # The UNet's channels: the LiteVAE's, plus the layout channel when it is on.
    unet_channels = cfg.latent_channels + int(cfg.layout_channel)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    save_dir = resolve_output(MODELS_DIR / run_name)
    save_dir.mkdir(parents=True, exist_ok=True)
    results_dir = resolve_output(TRAINING_RESULTS_DIR / run_name)
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Model size: {size}\nSplit: {split}\nDevice: {device}\n"
          f"Checkpoints: {save_dir}\nResults: {results_dir}")

    resume_path = find_resumable_checkpoint(save_dir, run_name) if cfg.resume else None
    resume_ckpt = None
    start_epoch = 0
    if resume_path is not None:
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        start_epoch = resume_ckpt['epoch']
        print(f"\nFound {resume_path.name} - resuming "
              f"({start_epoch} epochs already completed)")
        if resume_ckpt.get('split') != split:
            raise SystemExit(f"{resume_path.name} was trained on {resume_ckpt.get('split')}, "
                             f"not {split}. Give this run its own run_name.")
        # Checkpoints from before this setting existed were trained on samples.
        saved_target = resume_ckpt.get('latent_target', 'sample')
        if saved_target != cfg.latent_target:
            raise SystemExit(f"{resume_path.name} was trained with latent_target={saved_target!r}, "
                             f"not {cfg.latent_target!r}. Give this run its own run_name.")
        saved_scaling = resume_ckpt.get('latent_scaling', 'none')
        if saved_scaling != cfg.latent_scaling:
            raise SystemExit(f"{resume_path.name} was trained with latent_scaling={saved_scaling!r}, "
                             f"not {cfg.latent_scaling!r}. Give this run its own run_name.")
        # A diffusion model is tied to its autoencoder's latent space. Older
        # checkpoints did not record theirs; those were all trained on v2.
        saved_vae = resume_ckpt.get('litevae', 'litevae_widiv_v2_best.pt')
        if saved_vae != Path(cfg.litevae_checkpoint).name:
            raise SystemExit(f"{resume_path.name} was trained on {saved_vae}, not "
                             f"{Path(cfg.litevae_checkpoint).name}. Give this run its own run_name.")
        if bool(resume_ckpt.get('layout_channel', False)) != cfg.layout_channel:
            raise SystemExit(f"{resume_path.name} was trained with layout_channel="
                             f"{bool(resume_ckpt.get('layout_channel', False))}, not "
                             f"{cfg.layout_channel}. Give this run its own run_name.")
        if resume_ckpt.get('encoding', 'widiv_dosage_pca') != encoding_name:
            raise SystemExit(f"{resume_path.name} was trained with the {resume_ckpt.get('encoding')} "
                             f"encoding, not {encoding_name}. Give this run its own run_name.")
        saved_removal = resume_ckpt.get('qtl_removal') or {'exclude_qtl_kb': None, 'orthogonalize_qtl': False}
        if saved_removal != qtl_removal:
            raise SystemExit(f"{resume_path.name} was trained with QTL removal {saved_removal}, not "
                             f"{qtl_removal}. Give this run its own run_name.")
        saved_proj = resume_ckpt['snp_projector']
        if not windows and bool(saved_proj.get('match_heldout', False)) != cfg.pca_match_heldout:
            raise SystemExit(f"{resume_path.name} was trained with pca_match_heldout="
                             f"{bool(saved_proj.get('match_heldout', False))}, not "
                             f"{cfg.pca_match_heldout}. Give this run its own run_name.")
        if windows and tuple(resume_ckpt.get('window_settings', ())) != window_settings:
            raise SystemExit(f"{resume_path.name} was trained with window size, PCs, features, "
                             f"sparsity, warm-up and ramp {tuple(resume_ckpt.get('window_settings', ()))}, "
                             f"not {window_settings}. Give this run its own run_name.")
        saved_hybrid = resume_ckpt.get('hybrid_settings')
        if (tuple(saved_hybrid) if saved_hybrid else None) != hybrid_settings:
            raise SystemExit(f"{resume_path.name} was trained with hybrid settings {saved_hybrid}, "
                             f"not {hybrid_settings}. Give this run its own run_name.")
    elif cfg.resume:
        print(f"\nresume=True but no {run_name}_epoch_N.pt found in save_dir - starting fresh")
    else:
        print("\nresume=False - starting fresh")

    # Lines: training lines of this split minus validation lines fit the model;
    # test lines are left out entirely.
    split_table = load_split(resolve_input(cfg.split_path, 'WiDiv train/test split'))
    val_lines = choose_val_lines(split_table, split, cfg.val_fraction, cfg.seed,
                                 folds=cfg.val_folds, fold=cfg.val_fold)
    train_lines = set(split_table.index[split_table[split] == 'train']) - val_lines
    test_lines = set(split_table.index[split_table[split] == 'test'])
    if resume_ckpt is not None and set(resume_ckpt['val_genotypes']) != val_lines:
        raise SystemExit(
            "Resuming, but the validation lines do not match the checkpoint's - the "
            "split file or val_fraction must have changed. Fix the mismatch, or set "
            "resume = False to start over.")

    t0 = time.time()
    line_names, snp_names, dosage = load_widiv_genotypes(
        resolve_input(cfg.genotypes_path, 'WiDiv genotype table'), resolve_output(cfg.genotype_cache))
    print(f"\nGenotypes: {len(line_names)} lines x {len(snp_names):,} SNPs "
          f"({time.time() - t0:.1f}s)")
    row_of = {n: i for i, n in enumerate(line_names)}

    projector_class = (HybridLayout if hybrid else DosageWindowLayout if windows
                       else QTLOnlyProjector if qtl_only else DosagePCAProjector)
    if resume_ckpt is not None:
        # Reuses the exact basis already in use rather than refitting.
        projector = projector_class.from_state_dict(resume_ckpt['snp_projector'])
        projector.check_columns(snp_names)
        print(f"Restored SNP projector from checkpoint: "
              + (f"{projector.n_windows} windows + {projector.n_pcs} PCs" if windows
                 else f"{projector.output_dim} components")
              + (f" + {projector.summary_pcs} predicted image-summary PCs" if hybrid else ""))
    else:
        fit_rows = [row_of[g] for g in sorted(train_lines) if g in row_of]
        # QTL columns for orthogonalize_qtl (windows, hybrid) and qtl_only.
        qtl_cols = None
        if cfg.orthogonalize_qtl or qtl_only:
            _, qtl_cols = qtl_columns(snp_names, resolve_input(cfg.qtl_path, 'QTL table'),
                                      resolve_input(cfg.snp_map_path, 'WiDiv SNP map'), 0)
        if qtl_only:
            projector = QTLOnlyProjector().fit(dosage[fit_rows], snp_names, qtl_cols)
        elif hybrid:
            # Each training line's image summary (mean over its images), from the
            # images alone; validation and test images are never read here.
            snp_map = pd.read_csv(resolve_input(cfg.snp_map_path, 'WiDiv SNP map')).set_index('snp')
            snp_map = snp_map.loc[snp_names]
            files = pd.read_csv(resolve_input(cfg.metadata_path, 'scaled WiDiv metadata'),
                                usecols=['scaled_filename', 'genotype'])
            files = files[files.genotype.isin(train_lines)]
            folder = resolve_input(cfg.image_dir, 'scaled WiDiv image directory')
            t1 = time.time()
            per_image = {}
            for f, g in zip(files.scaled_filename, files.genotype):
                path = folder / f
                if path.exists():
                    rgb = torch.from_numpy(np.asarray(Image.open(path).convert('RGB')).copy()).to(device)
                    per_image.setdefault(g, []).append(tissue_layout_summary(rgb))
            summaries = {g: np.mean(v, axis=0) for g, v in per_image.items()}
            print(f"  hybrid: image summaries of {sum(map(len, per_image.values()))} training images "
                  f"({time.time() - t1:.0f}s)")
            projector = HybridLayout(cfg.window_size, cfg.window_pcs, cfg.hybrid_summary_pcs).fit(
                dosage, fit_rows, snp_names, snp_map['chr'].to_numpy(), snp_map['pos'].to_numpy(),
                line_names, summaries, orthogonalize_columns=qtl_cols if cfg.orthogonalize_qtl else None)
            print(f"  window sparsity {cfg.window_sparsity:g} per open window after a "
                  f"{cfg.window_warmup_epochs}-epoch warm-up and {cfg.window_ramp_epochs}-epoch ramp; "
                  f"window tokens dropped for {cfg.hybrid_window_dropout:.0%} of training samples")
        elif windows:
            snp_map = pd.read_csv(resolve_input(cfg.snp_map_path, 'WiDiv SNP map')).set_index('snp')
            snp_map = snp_map.loc[snp_names]
            projector = DosageWindowLayout(cfg.window_size, cfg.window_pcs, ld_r2=cfg.window_ld_r2,
                                           ld_cuts=cfg.window_ld_cuts).fit(
                dosage[fit_rows], snp_names, snp_map['chr'].to_numpy(), snp_map['pos'].to_numpy(),
                orthogonalize_columns=qtl_cols if cfg.orthogonalize_qtl else None)
            print(f"  window sparsity {cfg.window_sparsity:g} per open window after a "
                  f"{cfg.window_warmup_epochs}-epoch warm-up and {cfg.window_ramp_epochs}-epoch ramp")
        else:
            exclude, orthogonalize = None, None
            if cfg.exclude_qtl_kb is not None or cfg.orthogonalize_qtl:
                removed, qtl_cols = qtl_columns(
                    snp_names, resolve_input(cfg.qtl_path, 'WiDiv QTL table'),
                    resolve_input(cfg.snp_map_path, 'WiDiv SNP map'), cfg.exclude_qtl_kb or 0)
                exclude = removed if cfg.exclude_qtl_kb is not None else None
                orthogonalize = qtl_cols if cfg.orthogonalize_qtl else None
                print(f"  leaving QTL out: {0 if exclude is None else len(exclude):,} SNPs removed, "
                      f"{0 if orthogonalize is None else len(orthogonalize)} QTL orthogonalized")
            projector = DosagePCAProjector(n_components=cfg.pca_n_components,
                                           target_variance=cfg.pca_target_variance,
                                           match_heldout=cfg.pca_match_heldout)
            projector.fit(dosage[fit_rows], snp_names, exclude_columns=exclude,
                          orthogonalize_columns=orthogonalize,
                          line_names=[g for g in sorted(train_lines) if g in row_of])

    # The encoder's input per line: PCA scores, or (windows) the dosage row itself,
    # kept as int8 - 90,790 values per line - and cast inside the encoder. With
    # pca_match_heldout the training lines' scores are shrunk (project_lines).
    # Hybrid: the dosage row followed by the predicted image summary, as float16
    # (dosages are exact in it), training lines with their out-of-fold predictions.
    projected = projector.project_lines(dosage, line_names)
    projected_by_genotype = {name: projected[i] for i, name in enumerate(line_names)}
    snp_dtype = torch.float16 if hybrid else torch.int8 if windows else torch.float32

    # Image data and metadata
    image_dir = resolve_input(cfg.image_dir, 'scaled WiDiv image directory')
    # Only which image belongs to which line. The table also carries every
    # plot's measured traits (for analysis); training never loads them, so the
    # model learns from images and genotypes alone. True genetic values and the
    # designed QTL are never read here either (the QTL only by the deliberate
    # leave-the-QTL-out runs above, to remove them).
    metadata = pd.read_csv(resolve_input(cfg.metadata_path, 'scaled WiDiv metadata '
                                         '(run prepare_widiv_images.py)'),
                           usecols=['scaled_filename', 'genotype'])
    # Rows whose image is gone (removed as unusable, e.g. the four inverted IMPC
    # X-rays) are dropped here, so the latent and layout caches below, which
    # encode every listed image, never try to open them.
    present = np.array([(Path(image_dir) / f).exists() for f in metadata.scaled_filename])
    if not present.all():
        print(f"{(~present).sum()} images listed in the metadata are missing from {image_dir} "
              f"and are left out: {', '.join(metadata.scaled_filename[~present].head(10))}"
              + (' ...' if (~present).sum() > 10 else ''))
        metadata = metadata[present].reset_index(drop=True)
    train_samples, no_snp, no_file = build_samples(metadata, image_dir, projected_by_genotype,
                                                   train_lines)
    val_samples, v_no_snp, v_no_file = build_samples(metadata, image_dir, projected_by_genotype,
                                                     val_lines)
    print(f"\nImages: {len(train_samples)} train from {len({s['genotype'] for s in train_samples})} "
          f"lines, {len(val_samples)} val from {len({s['genotype'] for s in val_samples})} lines "
          f"({no_snp + v_no_snp} skipped for missing genotypes, {no_file + v_no_file} for "
          f"missing files); {len(test_lines)} test lines left out")
    if not train_samples or not val_samples:
        raise SystemExit("no usable samples - run prepare_widiv_images.py and check image_dir")

    assign_wrong_genotypes(train_samples, projected_by_genotype, cfg.seed)
    assign_wrong_genotypes(val_samples, projected_by_genotype, cfg.seed)
    pick = np.linspace(0, len(train_samples) - 1,
                       min(cfg.n_train_eval_images, len(train_samples))).astype(int)
    train_eval_samples = [train_samples[i] for i in pick]

    preview_by_genotype = {}
    for s in val_samples:
        preview_by_genotype.setdefault(s['genotype'], s)
    preview_candidates = sorted(preview_by_genotype.keys())
    np.random.default_rng(cfg.seed + 1).shuffle(preview_candidates)
    preview_genotypes = preview_candidates[:cfg.n_preview_genotypes]
    preview_samples = [preview_by_genotype[g] for g in preview_genotypes]
    if cfg.save_previews:
        print(f"  preview lines (validation): {preview_genotypes}")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        ProjectedWidivDataset(train_samples, make_transforms(True)),
        batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        pin_memory=pin, drop_last=True)
    val_loader = DataLoader(
        ProjectedWidivDataset(val_samples, make_transforms(False)),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
    train_eval_loader = DataLoader(
        ProjectedWidivDataset(train_eval_samples, make_transforms(False)),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

    if hybrid:
        encoder_config = HybridDosageEncoder.for_layout(
            projector, window_dim=cfg.window_dim, embedding_dim=preset['snp_embed_dim'],
            num_tokens=cfg.num_tokens, hidden_dim=preset['encoder_hidden_dim'],
            summary_tokens=cfg.hybrid_summary_tokens,
            window_token_dropout=cfg.hybrid_window_dropout).config()
    elif windows:
        encoder_config = GatedDosageWindowEncoder.for_layout(
            projector, window_dim=cfg.window_dim, embedding_dim=preset['snp_embed_dim'],
            num_tokens=cfg.num_tokens, hidden_dim=preset['encoder_hidden_dim']).config()
    else:
        encoder_config = {
            'input_dim': projector.output_dim,
            'embedding_dim': preset['snp_embed_dim'],
            'num_tokens': cfg.num_tokens,
            'hidden_dim': preset['encoder_hidden_dim'],
        }
    unet_config = {
        'latent_channels': unet_channels, 'base_channels': preset['base_channels'],
        'snp_embed_dim': preset['snp_embed_dim'], 'd_attention': preset['d_attention'],
        'num_res_blocks': cfg.num_res_blocks,
        'attention_resolutions': cfg.attention_resolutions,
        'channel_mult': tuple(preset['channel_mult']),
    }
    if resume_ckpt is not None:
        saved_unet = dict(resume_ckpt['unet_config'])
        saved_unet['channel_mult'] = tuple(saved_unet['channel_mult'])
        if saved_unet != unet_config or resume_ckpt['snp_encoder_config'] != encoder_config:
            raise SystemExit(
                f"{resume_path.name} was trained with a different architecture than "
                f"the '{size}' preset now describes.\n"
                f"  checkpoint: {saved_unet}\n  preset:     {unet_config}\n"
                "Restore the preset, or move that folder's checkpoints aside to start over.")

    snp_encoder = (HybridDosageEncoder if hybrid else GatedDosageWindowEncoder if windows
                   else DosagePCAEncoder)(**encoder_config)
    unet = DenoisingUNet(**unet_config).to(device)
    if resume_ckpt is not None:
        snp_encoder.load_state_dict(resume_ckpt['snp_encoder_state_dict'])
        unet.load_state_dict(resume_ckpt['unet_state_dict'])
        print("Restored SNP encoder and UNet weights from the resume checkpoint")
    else:
        if windows:
            snp_encoder.set_layout(projector)
        print("UNet initialised from scratch")
    snp_encoder = snp_encoder.to(device)
    # Keeps attention_history from growing unboundedly during training, each
    # cross-attention block appends to it on every forward pass otherwise.
    unet.set_store_attention(False)

    litevae_encoder, litevae_decoder = load_widiv_litevae(
        resolve_input(cfg.litevae_checkpoint, 'WiDiv LiteVAE checkpoint '
                      '(train it with train_litevae_widiv.py)'), device)
    litevae_epoch = getattr(litevae_encoder, 'litevae_epoch', None)

    scheduler = ScaledClampScheduler(num_steps=cfg.num_steps, beta_start=cfg.beta_start,
                                     beta_end=cfg.beta_end)
    # The scheduler holds plain tensors, not module buffers, so .to(device) on
    # the model does not move them.
    scheduler.betas = scheduler.betas.to(device)
    scheduler.alphas = scheduler.alphas.to(device)
    scheduler.alpha_bars = scheduler.alpha_bars.to(device)

    ldm = LatentDiffusionModel(
        litevae_encoder=litevae_encoder, litevae_decoder=litevae_decoder,
        snp_encoder=snp_encoder, unet=unet, scheduler=scheduler, device=device)

    # The latent the UNet will see must be the one previews and analysis assume.
    with torch.no_grad():
        probe = ldm.encode_image(next(iter(val_loader))['image'][:1].to(device))
    if tuple(probe.shape[1:]) != (cfg.latent_channels, cfg.preview_latent_size,
                                  cfg.preview_latent_size):
        raise SystemExit(f"LiteVAE gives a {tuple(probe.shape[1:])} latent, expected "
                         f"{cfg.latent_channels} x {cfg.preview_latent_size} x "
                         f"{cfg.preview_latent_size}")

    if cfg.cache_latents:
        # Every scaled image, not only this split's, so one cache serves both
        # splits; test images are encoded but never trained on.
        cache_row, cache_mean, cache_logvar = load_or_build_latent_cache(
            litevae_encoder, resolve_input(cfg.litevae_checkpoint, 'WiDiv LiteVAE checkpoint'),
            image_dir, metadata.scaled_filename.tolist(), device,
            cfg.cache_batch_images, cfg.num_workers)

        def cached_rows(samples):
            return torch.tensor([cache_row[s['image_path'].name] for s in samples])

        train_rows = cached_rows(train_samples)
        train_snp = torch.tensor(np.stack([s['projected'] for s in train_samples]),
                                 dtype=snp_dtype)

    # The latent the UNet trains on, in the LiteVAE's own units: the encoder's
    # mean, or a sample from its distribution as LiteVAEEncoder returns it
    # (see cfg.latent_target).
    def raw_latent(mean, logvar):
        mean = mean.to(device).float()
        if cfg.latent_target == 'mean':
            return mean
        logvar = logvar.to(device).float()
        return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)

    def raw_encode(images):
        with torch.no_grad():
            z, mean, _ = litevae_encoder(images)
        return mean if cfg.latent_target == 'mean' else z

    # The scaling, fitted once on the training latents of this run's target and
    # kept from then on: a resumed run reuses the checkpoint's numbers, so the
    # UNet never sees its units change.
    if resume_ckpt is not None:
        scaler = LatentScaler.from_checkpoint(resume_ckpt, cfg.latent_channels)
    elif cfg.latent_scaling == 'none':
        scaler = LatentScaler.identity(cfg.latent_channels)
    else:
        torch.manual_seed(cfg.seed + 7)
        if cfg.cache_latents:
            fit_latents = raw_latent(cache_mean[train_rows, 0], cache_logvar[train_rows, 0]).cpu()
        else:
            fit_latents = torch.cat([raw_encode(b['image'].to(device)).cpu()
                                     for _, b in zip(range(32), train_loader)])
        scaler = LatentScaler.fit(fit_latents)
        del fit_latents
    print(f"Latent scaling ({cfg.latent_scaling}, target {cfg.latent_target}): {scaler}")
    scheduler.set_scaler(scaler, extra_channels=int(cfg.layout_channel))

    # Each image's layout channel in all eight views, computed once from the
    # images; a 64x64 mask turns exactly with its image, so view k of the mask
    # matches view k of the cached latent.
    if cfg.layout_channel and cfg.cache_latents:
        layout_row, layout_views = load_or_build_layout_cache(
            image_dir, metadata.scaled_filename.tolist(), cfg.image_size,
            cfg.cache_batch_images * 4, cfg.num_workers)

        def layout_rows(samples):
            return torch.tensor([layout_row[s['image_path'].name] for s in samples])

        train_layout_rows = layout_rows(train_samples)
        print(f"Layout channel on: root covers {float((layout_views[:, 0] > 0).float().mean()):.0%} "
              "of the latent on average")

    # What the UNet trains on and generates: the target latent in scaled units,
    # with the layout channel after it when that is on.
    def sample_latent(mean, logvar, layout=None):
        z = scaler.encode(raw_latent(mean, logvar))
        return torch.cat([z, layout.to(device).float()], 1) if layout is not None else z

    # The same for images encoded on the fly (cache_latents = False).
    def encode_for_training(images):
        z = scaler.encode(raw_encode(images))
        return torch.cat([z, root_layout(images)], 1) if cfg.layout_channel else z

    # Each channel's mean training latent in the UNet's units, which sampling
    # gives its starting noise (widiv_latents.matched_start_noise). Quarter turns
    # and flips keep an image's spatial average, so view 0 is enough.
    if cfg.cache_latents:
        latent_mean = channel_mean(scaler.encode(cache_mean[train_rows, 0].float()))
        if cfg.layout_channel:
            latent_mean += channel_mean(layout_views[train_layout_rows, 0])
    else:
        latent_mean = channel_mean(torch.cat([encode_for_training(b['image'].to(device)).cpu()
                                              for _, b in zip(range(32), train_loader)]))
    print(f"Sampling starts from noise matched to the training latent mean "
          f"{[round(v, 2) for v in latent_mean]}")

    # LatentDiffusionModel.forward from an already-encoded latent.
    def denoising_loss(z, snp):
        t = torch.randint(0, scheduler.num_steps, (z.shape[0],), device=device)
        noise = torch.randn_like(z)
        z_t = scheduler.add_noise(z, noise, t)
        return F.mse_loss(unet(z_t, t, snp_encoder(snp)), noise)

    # Training batches: from the cache, a random one of the eight views per
    # image (the same augmentation the image transforms apply); otherwise
    # straight from the image loader, encoded on the fly.
    def training_batches():
        if not cfg.cache_latents:
            for batch in train_loader:
                yield (encode_for_training(batch['image'].to(device, non_blocking=True)),
                       batch['snp'].to(device, non_blocking=True))
            return
        order = torch.randperm(len(train_samples))
        for start in range(0, len(order) - cfg.batch_size + 1, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            # dihedral_views order: views 0-3 unflipped quarter turns, 4-7 the same
            # mirrored. Upright images (IMPC) use only 0 and 4: as is, or mirrored.
            view = (4 * torch.randint(2, (len(idx),)) if WIDIV_UPRIGHT
                    else torch.randint(8, (len(idx),)))
            rows = train_rows[idx]
            layout = layout_views[train_layout_rows[idx], view] if cfg.layout_channel else None
            yield (sample_latent(cache_mean[rows, view], cache_logvar[rows, view], layout),
                   train_snp[idx].to(device))

    n_batches = (len(train_samples) // cfg.batch_size if cfg.cache_latents
                 else len(train_loader))

    n_unet = sum(p.numel() for p in unet.parameters())
    n_encoder = sum(p.numel() for p in snp_encoder.parameters())
    print(f"\nTrainable parameters: {n_unet + n_encoder:,} "
          f"(UNet {n_unet:,}, SNP encoder {n_encoder:,}); "
          f"{(n_unet + n_encoder) / len(train_samples):,.0f} per training image")

    groups = [{'params': ldm.unet.parameters(), 'lr': cfg.learning_rate}]
    if windows:
        groups += [{'params': [p for n, p in ldm.snp_encoder.named_parameters() if n != 'log_alpha'],
                    'lr': cfg.snp_encoder_learning_rate},
                   {'params': [ldm.snp_encoder.log_alpha], 'lr': cfg.window_gate_learning_rate}]
    else:
        groups += [{'params': ldm.snp_encoder.parameters(), 'lr': cfg.snp_encoder_learning_rate}]
    base_lrs = [g['lr'] for g in groups]
    optimizer = optim.Adam(groups)
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
        for group, base in zip(optimizer.param_groups, base_lrs):
            if cfg.restart_learning_rate is not None:
                group['lr'] = base * cfg.restart_learning_rate / cfg.learning_rate
            group['initial_lr'] = group['lr']
        print("Restored optimizer state"
              + (f"; warm restart at lr {cfg.restart_learning_rate:.1e}"
                 if cfg.restart_learning_rate is not None else ""))
    elif cfg.restart_learning_rate is not None:
        raise SystemExit("WIDIV_RESTART_LR only applies when resuming; no checkpoint found for this run")

    # T_max is the epochs remaining, so the cosine schedule continues smoothly
    # from the resumed epoch.
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.num_epochs - start_epoch, 1), eta_min=1e-7)

    if start_epoch >= cfg.num_epochs:
        raise SystemExit(
            f"Checkpoint already has {start_epoch} epochs completed, which is "
            f">= num_epochs={cfg.num_epochs}. Raise num_epochs to continue training.")

    best_val = float('inf')
    best_path = best_checkpoint_path(save_dir, run_name)
    if best_path.exists():
        try:
            best_val = torch.load(best_path, map_location='cpu', weights_only=False)['val_loss']
        except Exception:
            pass
    elif resume_ckpt is not None:
        best_val = resume_ckpt.get('val_loss', float('inf'))

    history = []
    history_path = results_dir / 'training_history.csv'
    if resume_ckpt is not None and history_path.exists():
        # Checkpoints are written every save_every epochs, history every epoch,
        # so rows past the checkpoint are redone. An unreadable file only costs
        # the loss curve, not the run.
        try:
            history = [r for r in pd.read_csv(history_path).to_dict('records')
                       if r['epoch'] <= start_epoch]
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            print(f"  {history_path.name} is unreadable ({type(exc).__name__}) - "
                  "starting a fresh loss curve, training is unaffected")
            history = []

    # Trainable parts in train mode, the frozen LiteVAE always in eval, so its
    # latents never shift under the diffusion model.
    def set_train_mode():
        ldm.train()
        ldm.litevae_encoder.eval()
        ldm.litevae_decoder.eval()

    preview_dir = results_dir / 'previews'
    preview_latent_shape = (unet_channels, cfg.preview_latent_size, cfg.preview_latent_size)
    # Fixed seeds per line, reused at every preview, so what changes between
    # previews is the model and not the noise it started from.
    preview_seeds = [[cfg.seed + 100 * i + j for j in range(cfg.n_preview_seeds)]
                     for i in range(len(preview_samples))]

    def save_previews(epoch_num):
        ldm.eval()
        preview_dir.mkdir(parents=True, exist_ok=True)
        snp_batch = torch.tensor(
            np.stack([s['projected'] for s in preview_samples for _ in range(cfg.n_preview_seeds)]),
            dtype=snp_dtype, device=device)
        flat_seeds = [s for seeds in preview_seeds for s in seeds]
        with torch.no_grad():
            generated = generate_widiv_batch(snp_encoder, unet, scheduler,
                                             ScaledDecoder(litevae_decoder, scaler),
                                             snp_batch, flat_seeds, device, preview_latent_shape,
                                             cfg.preview_sampling_steps, latent_mean=latent_mean)
        for i, s in enumerate(preview_samples):
            original = load_original(s['image_path'], cfg.image_size)
            start = i * cfg.n_preview_seeds
            save_multi_comparison(
                original, generated[start:start + cfg.n_preview_seeds],
                s['genotype'], preview_seeds[i],
                preview_dir / f"{s['genotype']}_epoch{epoch_num:04d}.png")
        set_train_mode()
        print(f"  wrote {len(preview_samples)} preview images to {preview_dir}")

    # Denoising loss with each image's own line and with another line from the
    # same set, on identical timesteps and noise every call. The held-out gap is
    # what carries over to new lines; a trained gap far larger than it means the
    # genotype is being used as a key to recall memorised images.
    eval_cache = {}

    def evaluate(name, loader, samples):
        ldm.eval()
        saved = get_rng_state(device)
        true_total, wrong_total, n = 0.0, 0.0, 0
        with torch.no_grad():
            # Each image's latent drawn once, unaugmented (view 0), then reused.
            if name not in eval_cache:
                torch.manual_seed(cfg.seed + 999)
                if cfg.cache_latents:
                    rows = cached_rows(samples)
                    lrows = layout_rows(samples) if cfg.layout_channel else None
                    eval_cache[name] = []
                    for start in range(0, len(samples), cfg.batch_size):
                        part = samples[start:start + cfg.batch_size]
                        r = rows[start:start + cfg.batch_size]
                        layout = (layout_views[lrows[start:start + cfg.batch_size], 0]
                                  if cfg.layout_channel else None)
                        eval_cache[name].append((
                            sample_latent(cache_mean[r, 0], cache_logvar[r, 0], layout),
                            torch.tensor(np.stack([s['projected'] for s in part]),
                                         dtype=snp_dtype, device=device),
                            torch.tensor(np.stack([s['wrong_projected'] for s in part]),
                                         dtype=snp_dtype, device=device)))
                else:
                    eval_cache[name] = [
                        (encode_for_training(b['image'].to(device)), b['snp'].to(device),
                         b['wrong_snp'].to(device)) for b in loader]
            torch.manual_seed(cfg.seed + 1000)
            for _ in range(cfg.eval_repeats):
                for z, snp, wrong_snp in eval_cache[name]:
                    t = torch.randint(0, scheduler.num_steps, (z.shape[0],), device=device)
                    noise = torch.randn_like(z)
                    z_t = scheduler.add_noise(z, noise, t)
                    true_total += F.mse_loss(unet(z_t, t, snp_encoder(snp)), noise,
                                             reduction='sum').item()
                    wrong_total += F.mse_loss(unet(z_t, t, snp_encoder(wrong_snp)), noise,
                                              reduction='sum').item()
                    n += noise.numel()
        set_rng_state(device, saved)
        true_loss, wrong_loss = true_total / n, wrong_total / n
        return true_loss, wrong_loss, wrong_loss / true_loss - 1.0

    if resume_ckpt is not None:
        print(f"Resuming at epoch {start_epoch + 1}/{cfg.num_epochs}, "
              f"best validation loss so far {best_val:.4f}")

    collapse_warned = False
    for epoch in range(start_epoch, cfg.num_epochs):
        set_train_mode()
        total = 0.0
        weight = 0.0
        if windows:
            snp_encoder.force_open = epoch < cfg.window_warmup_epochs
            weight = penalty_weight(epoch, cfg.window_sparsity, cfg.window_warmup_epochs,
                                    cfg.window_ramp_epochs)
        for z, snp in tqdm(training_batches(), total=n_batches,
                           desc=f"Epoch {epoch + 1}/{cfg.num_epochs}"):
            loss = denoising_loss(z, snp)
            objective = loss + weight * snp_encoder.expected_open() if weight > 0 else loss
            optimizer.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(ldm.unet.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(ldm.snp_encoder.parameters(), 1.0)
            optimizer.step()
            # The denoising loss alone, so the curve stays comparable with PCA runs.
            total += loss.item()
        train_loss = total / max(n_batches, 1)

        # Evaluation uses the learned gates (eval mode), never the warm-up's
        # forced-open ones, so the genotype gain is what this checkpoint gives.
        if windows:
            snp_encoder.force_open = False
        val_loss, val_wrong, val_gain = evaluate('val', val_loader, val_samples)
        train_eval, train_wrong, train_gain = evaluate('train', train_eval_loader,
                                                       train_eval_samples)

        window_stats = {}
        if windows:
            snp_encoder.eval()
            with torch.no_grad():
                window_stats = {'windows_open': int((snp_encoder.gates() > 0).sum().item()),
                                'windows_expected_open': float(snp_encoder.expected_open().item()),
                                'window_penalty': weight}
            set_train_mode()
            shut = 1 - window_stats['windows_open'] / projector.n_windows
            if (not collapse_warned and epoch < cfg.window_warmup_epochs + cfg.window_ramp_epochs
                    and shut > cfg.window_collapse_warning):
                collapse_warned = True
                print(f"  WARNING: {shut:.0%} of window gates are shut at epoch {epoch + 1}, before "
                      "the penalty ramp has finished. Closed gates cannot reopen, so if the "
                      "genotype gain is near zero this run has collapsed: lower "
                      "window_sparsity or lengthen the warm-up and ramp.")

        lr_scheduler.step()
        history.append({'epoch': epoch + 1, 'train_loss': train_loss,
                        'val_loss': val_loss, 'val_loss_wrong_genotype': val_wrong,
                        'train_eval_loss': train_eval,
                        'train_eval_loss_wrong_genotype': train_wrong,
                        'genotype_gain_heldout': val_gain,
                        'genotype_gain_trained': train_gain,
                        'lr': lr_scheduler.get_last_lr()[0], **window_stats})
        print(f"  train {train_loss:.4f}   val {val_loss:.4f}   "
              f"genotype gain: held-out {val_gain:+.1%}, trained {train_gain:+.1%}   "
              f"lr {lr_scheduler.get_last_lr()[0]:.2e}"
              + (f"   windows open {window_stats['windows_open']}/{projector.n_windows}"
                 f"   penalty {weight:.1e}" if windows else ''))

        def checkpoint(path, note):
            torch.save({
                'epoch': epoch + 1,
                'note': note,
                'unet_state_dict': unet.state_dict(),
                'snp_encoder_state_dict': snp_encoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'lr_scheduler_state_dict': lr_scheduler.state_dict(),
                'loss': train_loss,
                'val_loss': val_loss,
                # Saved so analysis never has to refit and guess the basis.
                'snp_projector': projector.state_dict(),
                'snp_encoder_config': encoder_config,
                'unet_config': unet_config,
                # widiv_window_encoding.load_widiv_encoder reads either encoding back.
                'encoding': encoding_name,
                # (window size, PCs, features per window, sparsity, warm-up, ramp).
                'window_settings': window_settings if windows else None,
                # (summary PCs, window-token dropout, summary tokens), hybrid only.
                'hybrid_settings': hybrid_settings,
                'qtl_removal': qtl_removal,
                'latent_target': cfg.latent_target,
                # Generation must decode with these: widiv_latents.ScaledDecoder
                # and LatentScaler.from_checkpoint read them back.
                'latent_scaling': cfg.latent_scaling,
                'latent_scaler': scaler.state_dict(),
                # A fifth UNet channel (unet_config latent_channels = 5): generate
                # 5 channels and decode through ScaledDecoder, which drops it.
                'layout_channel': cfg.layout_channel,
                # Sample from widiv_latents.matched_start_noise with this
                # (generate_widiv_batch's latent_mean); plain noise breaks most v3 roots.
                'latent_channel_mean': latent_mean,
                # The autoencoder whose latent space this model learned; decode
                # its images with that checkpoint, never another.
                'litevae': Path(cfg.litevae_checkpoint).name,
                'litevae_epoch': litevae_epoch,
                'split': split,
                'val_genotypes': sorted(val_lines),
                'val_fold': [cfg.val_fold, cfg.val_folds] if cfg.val_folds else None,
                'test_genotypes': sorted(test_lines),
                'model_size': size,
                'image_size': cfg.image_size,
                'latent_size': cfg.preview_latent_size,
                # Says which dataset this came from, so a WiDiv checkpoint copied
                # next to a root one still identifies itself.
                'dataset': WIDIV_DATASET,
                'genotype_gain_heldout': val_gain,
                'genotype_gain_trained': train_gain,
            }, path)

        if (epoch + 1) % cfg.save_every == 0:
            checkpoint(checkpoint_path(save_dir, epoch + 1, run_name), 'periodic')
            if cfg.save_previews and preview_samples:
                save_previews(epoch + 1)
            if windows:
                n_open = save_gate_report(snp_encoder, projector,
                                          results_dir / f'window_gates_epoch_{epoch + 1:04d}.csv')
                print(f"  {n_open} windows open; gate report written")
        if val_loss < best_val:
            best_val = val_loss
            checkpoint(best_path, 'best validation loss')

        # Written to a temporary file and moved into place, so an interrupted
        # or out-of-disk write cannot leave a half-written file behind.
        tmp_path = history_path.with_suffix('.csv.tmp')
        pd.DataFrame(history).to_csv(tmp_path, index=False)
        os.replace(tmp_path, history_path)

    with open(results_dir / 'run_summary.json', 'w') as f:
        json.dump({
            'dataset': WIDIV_DATASET, 'split': split,
            'model_size': size, 'unet_parameters': n_unet,
            'snp_encoder_parameters': n_encoder,
            'encoding': encoding_name,
            'window_settings': window_settings if windows else None,
            'hybrid_settings': hybrid_settings,
            'qtl_removal': qtl_removal,
            'latent_target': cfg.latent_target,
            'latent_scaling': cfg.latent_scaling,
            'latent_scaler': scaler.state_dict(),
            'layout_channel': cfg.layout_channel,
            'latent_channel_mean': latent_mean,
            'litevae': Path(cfg.litevae_checkpoint).name,
            'litevae_epoch': litevae_epoch,
            'projected_dim': int(projector.output_dim),
            'pca_variance': (None if qtl_only else float((projector.pca if windows else projector)
                                                         .explained_variance_ratio_.sum())),
            'windows': projector.n_windows if windows else None,
            'train_lines': len({s['genotype'] for s in train_samples}),
            'val_lines': len(val_lines), 'test_lines': len(test_lines),
            'train_images': len(train_samples),
            'resumed_from': str(resume_path) if resume_path else None,
            'started_at_epoch': start_epoch,
            'image_dir': str(image_dir),
            'image_size': cfg.image_size,
            'epochs': cfg.num_epochs,
            'best_val_loss': best_val,
            'final': history[-1] if history else None,
            'preview_genotypes': preview_genotypes if cfg.save_previews else None,
        }, f, indent=2, default=float)

    print(f"\nTraining complete. Best validation loss {best_val:.4f}")
    print(f"Checkpoints in {save_dir}")
    print(f"training_history.csv and run_summary.json in {results_dir}")


if __name__ == '__main__':
    main()
