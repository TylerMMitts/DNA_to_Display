# Runs the project's own trainers on a d2d dataset without changing a file of them.
#
#     python -m d2d.launch_trainer <dataset> litevae
#     python -m d2d.launch_trainer <dataset> both             (LiteVAE, then every planned diffusion run)
#     python -m d2d.launch_trainer <dataset> diffusion        (every planned run; DIFFUSION_SIZE set = that size only)
#     python -m d2d.launch_trainer <dataset> litevae|diffusion|both --dry-run
#
# --dry-run is a smoke test light enough for the laptop: the trainer runs its whole
# setup (paths, patches, config, data, split, models, LiteVAE loading) with 0 data
# workers, then, in place of the training loop, loads one batch and passes one
# image through the models without gradients. No optimiser step, nothing written
# to the workspace: every output goes to a temporary folder that is deleted after.
# The diffusion dry run encodes images on the fly instead of building the latent
# cache, and uses a random-weight stand-in LiteVAE when none is trained yet.
#
# The trainers (code/widiv/train_litevae_widiv.py, train_widiv.py) take every
# input and output location from two modules, paths.py and widiv_paths.py. This
# launcher, in memory only:
#   1. imports the real paths.py and points its DATASET_DIR, RESULTS_DIR,
#      MODELS_DIR and TRAINING_RESULTS_DIR at the d2d workspace;
#   2. registers a stand-in widiv_paths module built from the dataset's d2d.json,
#      with every name the widiv modules import;
#   3. reads the trainer's source, swaps the one dictionary lookup that knows only
#      the built-in dataset names for one that falls back to d2d's defaults, and
#      runs it as __main__.
# The trainer files on disk are never written. If a trainer changes so that a
# patch no longer applies, the launcher stops and says which one.
import os
import re
import sys
import types
from pathlib import Path

from .project import PROJECT_ROOT, ROOT, Dataset

CODE = PROJECT_ROOT / 'code'
TRAINERS = {
    'litevae': CODE / 'widiv' / 'train_litevae_widiv.py',
    'diffusion': CODE / 'widiv' / 'train_widiv.py',
}
# (pattern, replacement) applied to the trainer source in memory.
PATCHES = {
    'diffusion': [(r"\n\}\[WIDIV_DATASET\]\n",
                   "\n}.get(WIDIV_DATASET, __import__('widiv_paths').D2D_TRAIN_DEFAULTS)\n")],
    'litevae': [(r"(num_epochs = \{[^}]*\})\[WIDIV_DATASET\]",
                 r"\1.get(WIDIV_DATASET, __import__('widiv_paths').D2D_LITEVAE_EPOCHS)"),
                # Batch 8 at 512 px fills a 32 GB GPU (29 GB allocated); D2D_LITEVAE_BATCH
                # (set by litevae_batch below) lets a smaller GPU run.
                (r"batch_size = 8\n",
                 "batch_size = int(__import__('os').environ.get('D2D_LITEVAE_BATCH', 8))\n")],
}


# Adaptive stopping (every d2d diffusion run unless D2D_EARLY_STOP=0): at the end of each epoch,
# after the history is written, _d2d_should_stop(history, cfg) decides; on a stop the epoch's
# checkpoint is saved (if it is not a periodic one) and the loop ends, so the run summary is
# still written.
PATCHES['diffusion'].append((r"\n        os\.replace\(tmp_path, history_path\)\n",
                             "\n        os.replace(tmp_path, history_path)\n"
                             "        _stop = _d2d_should_stop(history, cfg)\n"
                             "        if _stop:\n"
                             "            print(f'd2d: stopping early after epoch {epoch + 1}: {_stop}', flush=True)\n"
                             "            if (epoch + 1) % cfg.save_every != 0:\n"
                             "                checkpoint(checkpoint_path(save_dir, epoch + 1, run_name), 'early stop')\n"
                             "            break\n"))


# The LiteVAE stops the same way once its validation loss plateaus: _d2d_litevae_stop(history, cfg)
# after each epoch's history is written. Its _best.pt (rewritten on every improvement) is what the
# diffusion trainer loads, so stopping loses nothing.
PATCHES['litevae'].append((r"\n        with open\(results_dir / 'training_history\.json', 'w'\) as f:\n"
                           r"            json\.dump\(history, f, indent=2, default=float\)\n",
                           "\n        with open(results_dir / 'training_history.json', 'w') as f:\n"
                           "            json.dump(history, f, indent=2, default=float)\n"
                           "        _stop = _d2d_litevae_stop(history, cfg)\n"
                           "        if _stop:\n"
                           "            print(f'd2d: stopping early after epoch {epoch}: {_stop}', flush=True)\n"
                           "            break\n"))


def litevae_should_stop(history, cfg):
    """Stop the LiteVAE once it stops improving on images it has not trained on. Its _best.pt (the
    lowest validation loss) is already saved and is what diffusion loads, so nothing is lost.
      overfitting: validation loss more than 5% above its best for 20 epochs in a row (training loss
                   still falling: it is memorising the training images; GLO-Roots: best at epoch 54,
                   13% worse by 99);
      plateau:     no improvement over 1% of its best for max(30, 5% of the planned epochs).
    Never before max(30, 5% of the plan). Returns the reason, or ''."""
    if os.environ.get('D2D_EARLY_STOP', '1') == '0' or not history:
        return ''
    planned = int(cfg.num_epochs)
    patience = max(30, int(0.05 * planned))
    v = [float(r['val_loss']) for r in history if r.get('val_loss') is not None]
    epoch = int(history[-1]['epoch'])
    if epoch < patience or len(v) <= 20:
        return ''
    best = min(v)
    best_epoch = int(history[v.index(best)]['epoch'])
    if all(x > 1.05 * best for x in v[-20:]):
        return (f'validation loss has been over 5% above its best ({best:.4f}, epoch {best_epoch}) for 20 '
                f'epochs: overfitting; the best checkpoint is kept')
    if len(v) > patience and min(v[-patience:]) > min(v[:-patience]) * 0.99:
        return (f'validation loss improved less than 1% in the last {patience} epochs (best {best:.4f}, '
                f'epoch {best_epoch}); the best checkpoint is kept')
    return ''


def should_stop(history, cfg):
    """Stop once training stops helping new lines. The held-out genotype gain (how much a line's own
    genotype lowers the denoising loss of images of lines never trained on) is what carries over;
    a training-line gain far above it means the genotype is used to recall memorised images.

    Never before max(window warm-up + ramp, 20% of the planned epochs) + patience, with patience
    max(100, 15% of the planned epochs). Then stop when the 5-epoch held-out gain has not beaten
    its best for `patience` epochs while the model memorises (trained gain > 1.5x held-out), or
    for 2 x patience epochs whatever the reason. Returns the reason, or ''."""
    if os.environ.get('D2D_EARLY_STOP', '1') == '0' or not history:
        return ''
    import pandas as pd
    from .qc_checks import MEMORISATION_RATIO, gains
    h = pd.DataFrame(history)
    if not {'genotype_gain_heldout', 'genotype_gain_trained'} <= set(h.columns):
        return ''
    planned = int(cfg.num_epochs)
    patience = max(100, int(0.15 * planned))
    # The window warm-up (gates forced open, then a ramp) only exists for window encodings.
    windows = getattr(cfg, 'snp_encoding', 'windows') in ('windows', 'hybrid')
    warm = (int(getattr(cfg, 'window_warmup_epochs', 0)) + int(getattr(cfg, 'window_ramp_epochs', 0))) if windows else 0
    start = max(warm,
                int(0.2 * planned)) + patience
    epoch = int(h.epoch.iloc[-1])
    # Overfitting, whatever the gains say: validation loss held VAL_RISE above its best for
    # max(100, 5% of the plan) epochs. Checked from 10% of the plan, before the gain rules start.
    from .qc_checks import VAL_RISE, smoothed_val
    v = smoothed_val(h)
    vpat = max(100, int(0.05 * planned))
    if v is not None and epoch >= max(warm, int(0.1 * planned)) + vpat and len(v) > vpat:
        vbest_i = int(v.idxmin())
        if epoch - int(h.epoch[vbest_i]) >= vpat and v.iloc[-vpat:].min() > v[vbest_i] * (1 + VAL_RISE):
            return (f'validation loss has stayed more than {VAL_RISE:.0%} above its best ({v[vbest_i]:.4f} at '
                    f'epoch {int(h.epoch[vbest_i])}) for {vpat} epochs: overfitting; QC picks the best saved epoch')
    if epoch < start:
        return ''
    gh, gt, ratio = gains(h)
    best_i = int(gh.idxmax())
    since = epoch - int(h.epoch[best_i])
    r = ratio.iloc[-1]
    if since >= patience and r == r and r > MEMORISATION_RATIO:
        return (f'held-out genotype gain has not improved for {since} epochs (best {gh[best_i]:.4f} at epoch '
                f'{int(h.epoch[best_i])}) and training lines gain {r:.1f}x as much: memorising')
    if since >= 2 * patience:
        return f'held-out genotype gain has not improved for {since} epochs (best at epoch {int(h.epoch[best_i])})'
    return ''


# Further patches for --dry-run only: 0 workers, and the training loop replaced by
# _d2d_dry(locals()), which the launcher puts in the trainer's globals.
_LOOP = {'litevae': 'for epoch in range(start_epoch, cfg.num_epochs + 1):',
         'diffusion': 'for epoch in range(start_epoch, cfg.num_epochs):'}
DRY_PATCHES = {
    'litevae': [(r"\n        num_workers = 8\n", "\n        num_workers = 0\n")],
    'diffusion': [(r"\nif __name__ == '__main__':\n    main\(\)\n",
                   "\nif __name__ == '__main__':\n"
                   "    main({'cache_latents': False, 'num_workers': 0, 'batch_size': 2})\n")],
}
for _w, _loop in _LOOP.items():
    DRY_PATCHES[_w].append((r"\n    " + re.escape(_loop) + r"\n",
                            "\n    _d2d_dry(locals()); return\n    " + _loop + "\n"))


def _finite(*xs):
    import torch
    return all(bool(torch.isfinite(x).all()) for x in xs)


def _gpu_peak():
    import torch
    return f', peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB' if torch.cuda.is_available() else ''


def dry_litevae(ns):
    """One batch through the LiteVAE without gradients; saves the random-weight models as a stand-in."""
    import torch
    cfg, enc, dec, dev = ns['cfg'], ns['encoder'], ns['decoder'], ns['device']
    images = next(iter(ns['train_loader']))
    print(f'dry run: a training batch {tuple(images.shape)}, values {images.min():.2f} to {images.max():.2f}; '
          f'on this GPU a real run would use batch {cfg.batch_size}, {len(ns["train_loader"])} batches per epoch')
    enc.eval(); dec.eval()
    with torch.no_grad():
        x = images[:1].to(dev)
        z, mean, logvar = enc(x)
        recon = dec(z, save_steps=False)
        loss, recon_loss, kl, mse = ns['criterion'](recon, x, mean, logvar)
    ok = recon.shape == x.shape and _finite(z, recon, loss)
    print(f'dry run: image {tuple(x.shape)} -> latent {tuple(z.shape)} -> reconstruction {tuple(recon.shape)}, '
          f'loss {loss.item():.4f}{_gpu_peak()}')
    stand_in = sys.modules['widiv_paths'].D2D_DRY_LITEVAE
    stand_in.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'encoder_state_dict': enc.state_dict(), 'decoder_state_dict': dec.state_dict(),
                'config': ns['model_config'], 'image_size': cfg.image_size, 'epoch': 0}, stand_in)
    if not ok:
        raise SystemExit('dry run FAILED: shapes do not match or values are not finite')
    print('dry run: LiteVAE OK')


def dry_diffusion(ns):
    """One training batch through the SNP encoder and UNet without gradients."""
    import torch
    cfg = ns['cfg']
    z, snp = next(ns['training_batches']())
    with torch.no_grad():
        loss = ns['denoising_loss'](z, snp)
    print(f'dry run: latents {tuple(z.shape)}, genotype input {tuple(snp.shape)}, denoising loss {loss.item():.4f}'
          f'{_gpu_peak()}; {len(ns["train_samples"])} training images, run {ns["run_name"]}')
    if not _finite(z, loss):
        raise SystemExit('dry run FAILED: values are not finite')
    print(f'dry run: diffusion OK (the real run uses batch 16 and the latent cache; '
          f'{cfg.num_epochs} epochs)')


DRY_HOOKS = {'litevae': dry_litevae, 'diffusion': dry_diffusion}


def litevae_batch():
    """Batch 8 (the trainer's own) on a 32 GB GPU or larger, else the largest that fits.
    On 32 GB it ran 22 epochs, then hit a fragmentation OOM (2.4 GB reserved but unusable);
    expandable_segments, set in run(), is what fixes that."""
    if os.environ.get('D2D_LITEVAE_BATCH'):
        return
    import torch
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    except (AssertionError, RuntimeError):     # a GPU hidden by CUDA_VISIBLE_DEVICES: CPU
        return
    batch = 8 if gb >= 30 else 4 if gb >= 16 else 2
    if batch != 8:
        os.environ['D2D_LITEVAE_BATCH'] = str(batch)
        print(f'd2d: {torch.cuda.get_device_name(0)} has {gb:.0f} GB; LiteVAE batch {batch} instead of 8 '
              '(batch 8 at 512 px needs a 32 GB GPU). Set D2D_LITEVAE_BATCH to override.', flush=True)


def widiv_paths_module(ds):
    cfg = ds.config()
    pipe = cfg.get('pipeline', {})
    m = types.ModuleType('widiv_paths')
    d = ds.dataset_dir
    r = ds.results_dir
    size = pipe.get('image_size', 512)
    qtl = (cfg.get('genetics') or {}).get('env', {}).get('WIDIV_QTL_TABLE')
    values = dict(
        WIDIV_DATASET=ds.name, RIL=False, IMPC=False,
        WIDIV_UPRIGHT=bool(pipe.get('upright', False)),
        WIDIV_DIR=d, WIDIV_IMAGES_DIR=d / 'images', WIDIV_MASKS_DIR=d / 'masks',
        WIDIV_PIXEL_SIZE_UM=pipe.get('pixel_size_um') or 0.0,
        WIDIV_GENETIC_DIR=ds.genetic_dir, WIDIV_GENOTYPES=ds.genotypes_path, WIDIV_SNP_MAP=ds.snp_map_path,
        WIDIV_METADATA_DIR=ds.metadata_dir, WIDIV_SPLIT=ds.split_path,
        WIDIV_SPLITS=tuple(pipe.get('splits', ['split_random'])),
        WIDIV_GENETIC_VALUES=None,
        WIDIV_QTL=(ROOT / qtl) if qtl else None,
        WIDIV_PLOT_PHENOTYPES=ds.traits_path if ds.traits_path.exists() else None,
        WIDIV_GENOTYPE_MEANS=ds.traits_path if ds.traits_path.exists() else None,
        WIDIV_IMAGE_METADATA=ds.image_index_path, WIDIV_GENOTYPE_LIST=ds.metadata_dir / 'genotype_list.csv',
        WIDIV_KINSHIP_MATRIX=ds.metadata_dir / 'kinship_matrix.csv', WIDIV_PLOT_TABLE=ds.image_index_path,
        WIDIV_RESULTS_DIR=r, WIDIV_CANVAS_PX=(cfg.get('images') or {}).get('canvas_px', size),
        WIDIV_IMAGE_SIZE=size, WIDIV_SCALED_DIR=r / f'scaled_{size}',
        WIDIV_SCALED_MASKS_DIR=r / f'scaled_{size}_masks', WIDIV_SCALED_METADATA=r / f'scaled_{size}_metadata.csv',
        WIDIV_GENOTYPE_CACHE=ROOT / 'results' / 'cache' / f'{ds.name}_genotypes.npz',
        WIDIV_LATENT_CACHE_DIR=ROOT / 'results' / 'cache' / f'{ds.name}_latents',
        WIDIV_LITEVAE_DIR=ROOT / 'models' / f'litevae_{ds.name}_v3',
        WIDIV_LITEVAE_MODEL=ROOT / 'models' / f'litevae_{ds.name}_v3' / f'litevae_{ds.name}_v3_best.pt',
        WIDIV_LITEVAE_V2_MODEL=ROOT / 'models' / 'litevae_none_v2' / 'missing.pt',
        D2D_TRAIN_DEFAULTS={'epochs': int(pipe.get('epochs', 400)),
                            'window_warmup': int(pipe.get('window_warmup', 80)),
                            'window_ramp': int(pipe.get('window_ramp', 80)),
                            'pca_variance': float(pipe.get('pca_variance', 0.95))},
        D2D_LITEVAE_EPOCHS=int(pipe.get('litevae_epochs', 250)),
    )
    for k, v in values.items():
        setattr(m, k, v)
    return m


def prepare(ds, dry=None):
    """Point the project's path modules at the workspace (or, for a dry run, every
    output at the folder dry). Returns nothing; sys.modules is set."""
    for p in (CODE, CODE / 'widiv'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import paths  # the real module, then redirected
    paths.DATASET_DIR = ROOT / 'dataset'
    paths.RESULTS_DIR = ROOT / 'results'
    paths.MODELS_DIR = ROOT / 'models'
    paths.TRAINING_RESULTS_DIR = ROOT / 'results' / 'training'
    W = widiv_paths_module(ds)
    if dry is not None:
        paths.MODELS_DIR = dry / 'models'
        paths.TRAINING_RESULTS_DIR = dry / 'training'
        W.D2D_DRY_LITEVAE = dry / 'models' / W.WIDIV_LITEVAE_DIR.name / W.WIDIV_LITEVAE_MODEL.name
        if not W.WIDIV_LITEVAE_MODEL.exists():
            W.WIDIV_LITEVAE_MODEL = W.D2D_DRY_LITEVAE
        W.WIDIV_LITEVAE_DIR = W.D2D_DRY_LITEVAE.parent
        W.WIDIV_GENOTYPE_CACHE = dry / 'cache' / W.WIDIV_GENOTYPE_CACHE.name
        W.WIDIV_LATENT_CACHE_DIR = dry / 'cache' / W.WIDIV_LATENT_CACHE_DIR.name
    sys.modules['widiv_paths'] = W


def ids_as_text():
    """Line IDs stay text in the trainer's tables. The trainers read the split and metadata with
    pandas' defaults, so numeric IDs (Arabidopsis accessions 6932, mice 1, 4, 5) became integers
    that never matched the genotype table's text row names, and the encoder was fitted on no lines.
    In this process only, read_csv reads 'line' and 'genotype' columns as text unless told otherwise."""
    import pandas as pd
    if getattr(pd.read_csv, '_d2d_ids', False):
        return
    original = pd.read_csv

    def read_csv(*args, **kwargs):
        dt = kwargs.get('dtype')
        if dt is None:
            kwargs['dtype'] = {'line': str, 'genotype': str}
        elif isinstance(dt, dict):
            kwargs['dtype'] = {'line': str, 'genotype': str, **dt}
        return original(*args, **kwargs)
    read_csv._d2d_ids = True
    pd.read_csv = read_csv


def run(name, which, dry=None):
    # Before torch is imported: lets freed blocks be reused, avoiding fragmentation OOMs.
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    ds = Dataset(name)
    if not ds.config_path.exists():
        raise SystemExit(f'no d2d dataset {name!r} in {ROOT}')
    if dry is None:
        retire_stale_runs(ds)
    path = TRAINERS[which]
    source = path.read_text(encoding='utf-8')
    for pattern, repl in PATCHES[which] + (DRY_PATCHES[which] if dry is not None else []):
        source, n = re.subn(pattern, repl, source)
        if n != 1:
            raise SystemExit(f'{path.name} has changed: the launcher patch {pattern!r} matched {n} times. '
                             'Update PATCHES in d2d/launch_trainer.py.')
    os.environ['WIDIV_DATASET'] = name
    for k, v in (ds.config().get('training') or {}).get('env', {}).items():
        os.environ.setdefault(k, str(v))
    # Workspace-relative table paths become absolute on whatever machine this runs.
    q = os.environ.get('WIDIV_QTL_TABLE')
    if q and not Path(q).is_absolute():
        os.environ['WIDIV_QTL_TABLE'] = str(ROOT / q)
    prepare(ds, dry)
    ids_as_text()
    if which == 'litevae':
        litevae_batch()
    sys.argv = [str(path)]
    print(f"d2d: {'DRY RUN of' if dry is not None else 'training'} {which} for {name} in {ROOT} "
          f"(trainer {path.relative_to(PROJECT_ROOT)}, unmodified on disk)", flush=True)
    code = compile(source, str(path), 'exec')
    g = {'__name__': '__main__', '__file__': str(path), '_d2d_should_stop': should_stop,
         '_d2d_litevae_stop': litevae_should_stop}
    if dry is not None:
        g['_d2d_dry'] = DRY_HOOKS[which]
    exec(code, g)


def dry_run(name, which):
    """litevae, diffusion or both, against a temporary output folder deleted afterwards.
    A diffusion dry run with no trained LiteVAE first runs the LiteVAE one for its stand-in."""
    import shutil
    import tempfile
    dry = Path(tempfile.mkdtemp(prefix='d2d_dryrun_'))
    try:
        steps = ['litevae', 'diffusion'] if which == 'both' else [which]
        if steps == ['diffusion'] and not widiv_paths_module(Dataset(name)).WIDIV_LITEVAE_MODEL.exists():
            print('d2d: no trained LiteVAE yet; the LiteVAE dry run makes a random-weight stand-in first')
            steps = ['litevae', 'diffusion']
        for w in steps:
            run(name, w, dry)
        print(f"\ndry run passed: {', '.join(steps)} (temporary outputs in {dry} removed)")
    finally:
        shutil.rmtree(dry, ignore_errors=True)


def encoding_of(run_name):
    """The SNP encoding a diffusion run used, from its folder name (the trainer names runs
    diffusion_<dataset>_<size>_<split>_<encoding settings>_vaev3; PCA adds no marker)."""
    for enc in ('hybrid', 'windows', 'qtlonly', 'qtl_only'):
        if enc in run_name:
            return 'qtlonly' if enc == 'qtl_only' else enc
    return 'pca'


def expand_runs(sizes, compare, validation=None):
    """(size, extra env) for each size x encoding to compare x validation fold."""
    runs = [(s, dict(c['env'])) for s in sizes for c in compare] or [(s, {}) for s in sizes]
    folds = int((validation or {}).get('folds') or 0) if (validation or {}).get('scheme') == 'kfold' else 0
    if folds:
        runs = [(s, {**e, 'WIDIV_VAL_FOLD': str(k)}) for s, e in runs for k in range(folds)]
    return runs


def planned_runs(ds):
    """Every diffusion run the training stage planned: each size times each encoding genetics
    left to compare, times each fold under K-fold validation. The job scripts, d2d.train and this
    launcher all train this list."""
    cfg = ds.config()
    tr = cfg.get('training') or {}
    compare = (cfg.get('genetics') or {}).get('compare') or []
    return expand_runs(tr.get('sizes') or ['medium'], compare, tr.get('validation'))


def validation_tag(env):
    """The part of a run's name its validation settings add (the trainer's run_name):
    '_fold<k>of<K>', '_val<pct>' for a hold-out other than 10%, or ''."""
    folds = int(env.get('WIDIV_VAL_FOLDS') or 0)
    if folds:
        return f"_fold{int(env.get('WIDIV_VAL_FOLD') or 0)}of{folds}"
    frac = float(env.get('WIDIV_VAL_FRACTION') or 0.1)
    return f'_val{round(frac * 100)}' if frac != 0.1 else ''


def run_validation_tag(run_name):
    m = re.search(r'(_fold\d+of\d+|_val\d+)(?=_|$)', run_name)
    return m.group(1) if m else ''


def run_finished(ds, size, extra):
    """A planned run is finished when its results folder has run_summary.json (the trainer
    writes it only at the end, early stop included), or when it was cut short (a walltime, say)
    after the stop rule would already have ended it: training it again would not help."""
    env = {**((ds.config().get('training') or {}).get('env') or {}), **extra}
    enc = str(env.get('WIDIV_SNP_ENCODING') or 'pca').replace('qtl_only', 'qtlonly')
    ld = bool(env.get('WIDIV_WINDOW_LD_R2'))
    for p in (ROOT / 'results' / 'training').glob(f'diffusion_{ds.name}_{size}_*'):
        if encoding_of(p.name) != enc or ('_ldwindows' in p.name) != ld:    # LD-block windows are their own run
            continue
        if run_validation_tag(p.name) != validation_tag(env):              # each fold is its own run
            continue
        if (p / 'run_summary.json').exists():
            return True
        if (p / 'training_history.csv').exists():
            import pandas as pd
            h = pd.read_csv(p / 'training_history.csv')
            cfg = types.SimpleNamespace(num_epochs=int(env.get('WIDIV_NUM_EPOCHS') or 0) or 1, snp_encoding=enc,
                                        window_warmup_epochs=int(env.get('WIDIV_WINDOW_WARMUP') or 0),
                                        window_ramp_epochs=int(env.get('WIDIV_WINDOW_RAMP') or 0))
            if len(h) and (int(h.epoch.iloc[-1]) >= cfg.num_epochs or should_stop(h.to_dict('records'), cfg)):
                return True
    return False


# --- which training images a run was trained on ----------------------------------------------
# Runs are named after the dataset and the model settings, not after the training images, so
# when the images stage is redone (new 512 px images) the old LiteVAE, diffusion runs and latent
# cache would still look finished and be reused. The images stage records a version of the images
# it wrote (config images.version); training records the version it trained on next to the runs
# (results/training/d2d_<dataset>_images_version.txt). When they differ, everything trained on
# the earlier images is moved to results/retired/ (never deleted) and training starts afresh.

def images_version(ds):
    return (ds.config().get('images') or {}).get('version')


def version_stamp(ds):
    return ROOT / 'results' / 'training' / f'd2d_{ds.name}_images_version.txt'


def trained_version(ds):
    p = version_stamp(ds)
    return p.read_text(encoding='utf-8').strip() if p.exists() else None


def retire_stale_runs(ds, log=print):
    """Move this dataset's runs and latent cache aside when they were trained on other images
    than the current ones. Returns the moved paths (relative to the workspace)."""
    import time
    cur = images_version(ds)
    if not cur or trained_version(ds) == cur:
        return []
    from .train import run_dirs
    old = trained_version(ds) or 'earlier'
    paths = run_dirs(ROOT / 'models', ds.name) + run_dirs(ROOT / 'results' / 'training', ds.name)
    cache = ROOT / 'results' / 'cache' / f'{ds.name}_latents'
    if cache.exists():
        paths.append(cache)
    dest = ROOT / 'results' / 'retired' / f'{ds.name}_images_{old}'
    moved = []
    for p in paths:
        target = dest / p.relative_to(ROOT)
        if target.exists():
            target = target.with_name(f'{target.name}_{int(time.time())}')
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.rename(target)
        except FileNotFoundError:      # another job moved it first
            continue
        moved.append(p.relative_to(ROOT).as_posix())
    if moved:
        log(f'd2d: the training images of {ds.name} changed; {len(moved)} runs and caches trained on the '
            f'earlier images were moved to {dest} and will be trained again')
    version_stamp(ds).parent.mkdir(parents=True, exist_ok=True)
    version_stamp(ds).write_text(cur, encoding='utf-8')
    return moved


def litevae_finished(ds):
    """The LiteVAE is finished when its _best.pt exists and its history either reached the
    planned epochs or meets the early-stop rule (it stops itself without a final checkpoint)."""
    import json
    name = f'litevae_{ds.name}_v3'
    hist = ROOT / 'results' / 'training' / name / 'training_history.json'
    if not (ROOT / 'models' / name / f'{name}_best.pt').exists() or not hist.exists():
        return False
    history = json.loads(hist.read_text(encoding='utf-8'))
    planned = int(((ds.config().get('training') or {}).get('env') or {}).get('WIDIV_LITEVAE_EPOCHS') or 0)
    return bool(history) and ((planned and int(history[-1]['epoch']) >= planned)
                              or bool(litevae_should_stop(history, types.SimpleNamespace(num_epochs=planned or 1))))


def train_planned(name, which):
    """'both' (LiteVAE, then every planned diffusion run) or 'diffusion' with no DIFFUSION_SIZE
    set (every planned diffusion run). Each run in its own process, since run() patches
    sys.modules for one trainer; finished runs are skipped, so the command can be repeated."""
    import subprocess
    ds = Dataset(name)
    if not ds.config_path.exists():
        raise SystemExit(f'no d2d dataset {name!r} in {ROOT}')
    retire_stale_runs(ds)
    runs = planned_runs(ds)

    def label(size, extra):
        return (size + (f" {extra['WIDIV_SNP_ENCODING']}" if extra.get('WIDIV_SNP_ENCODING') else '')
                + (f" fold {extra['WIDIV_VAL_FOLD']}" if 'WIDIV_VAL_FOLD' in extra else ''))
    print(f"d2d: {len(runs)} planned diffusion run(s) for {name}: {', '.join(label(s, e) for s, e in runs)}"
          + (', after the LiteVAE' if which == 'both' else ''), flush=True)
    steps = ([('litevae', {})] if which == 'both' else []) + [('diffusion', {**e, 'DIFFUSION_SIZE': s}) for s, e in runs]
    for w, extra in steps:
        if w == 'litevae' and litevae_finished(ds):
            print('d2d: LiteVAE already finished; skipping it', flush=True)
            continue
        if w == 'diffusion':
            what = label(extra['DIFFUSION_SIZE'], extra)
            if run_finished(ds, extra['DIFFUSION_SIZE'], extra):
                print(f'd2d: diffusion {what} already finished; skipping it', flush=True)
                continue
            print(f'\nd2d: diffusion {what}', flush=True)
        code = subprocess.call([sys.executable, '-u', '-m', 'd2d.launch_trainer', name, w],
                               env={**os.environ, **{k: str(v) for k, v in extra.items()}})
        if code:
            raise SystemExit(f'd2d: {w} training stopped with exit code {code}; the runs after it were not started')
    # The zip the dashboard's Import results reads, as d2d.train writes it.
    from .train import pack
    pack(ds)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--dry-run']
    dry_flag = len(args) < len(sys.argv) - 1
    if len(args) != 2 or args[1] not in (*TRAINERS, 'both'):
        raise SystemExit('usage: python -m d2d.launch_trainer <dataset> litevae|diffusion|both [--dry-run]')
    if dry_flag:
        dry_run(*args)
    elif args[1] == 'both' or (args[1] == 'diffusion' and not os.environ.get('DIFFUSION_SIZE')):
        train_planned(*args)
    else:
        run(*args)
