# Trains a d2d dataset from start to finish on whatever machine this runs on: this
# computer, a workstation, or a cluster node. From the folder that holds code/ and d2d/:
#
#     python -m d2d.train <dataset>              check the machine, then LiteVAE, then every diffusion size
#     python -m d2d.train <dataset> check        only the machine and data checks
#     python -m d2d.train <dataset> dry-run      setup plus one no-grad batch per model (minutes, trains nothing)
#     python -m d2d.train <dataset> litevae      one step
#     python -m d2d.train <dataset> diffusion
#     python -m d2d.train <dataset> pack         zip the finished runs for the dashboard's Import results
#
# Steps already finished are skipped, and an interrupted step resumes from its newest
# checkpoint, so rerunning the same command is always safe. When everything is done it
# writes d2d_results_<dataset>.zip next to code/ for importing back.
# --force trains even on a machine below the minimum requirements.
import os
import subprocess
import sys
import zipfile

from . import system
from .launch_trainer import litevae_finished, planned_runs, retire_stale_runs, run_finished, version_stamp
from .project import PROJECT_ROOT, ROOT, Dataset


def settings(ds):
    t = ds.config().get('training') or {}
    if not t.get('env'):
        raise SystemExit(f'{ds.name}: the training stage has not run yet, so there are no settings to train with')
    return t['env'], t.get('sizes') or ['medium']





def machine_check(force):
    c = system.check()
    print('\nThis machine against what training needs:')
    for r in c['rows']:
        have = r.get('have_text') or (f"{r['have']:g} {r['unit']}" if r['have'] is not None else 'unknown')
        need = (f"min {r['minimum']:g}, recommended {r['recommended']:g} {r['unit']}"
                if isinstance(r['minimum'], (int, float)) else r['recommended'])
        mark = {'ok': 'ok  ', 'min': 'low ', 'fail': 'FAIL', 'unknown': '?   '}[r['level']]
        print(f"  {mark} {r['key']:<14} {have:<34} ({need})")
    g = c['specs']['gpu']
    if g and g['used_gb'] > 1:
        print(f"  note: {g['used_gb']:g} GB of the GPU is already in use by another program")
    print(f"  {c['time_note']}")
    if c['verdict'] == 'not_recommended':
        msg = 'this machine is below the minimum for training'
        if not force:
            raise SystemExit(f'\nstopped: {msg}. Train elsewhere (Export in the dashboard), or add --force.')
        print(f'\nwarning: {msg}; going on because of --force')
    elif c['verdict'] == 'possible':
        print('\nThis machine meets the minimum but not the recommendation: training works, more slowly.')


def step(env, *args):
    print(f"\n=== python -m {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable, '-u', '-m', *args], cwd=PROJECT_ROOT,
                       env={**os.environ, **env, 'PYTHONUNBUFFERED': '1'})
    if r.returncode:
        raise SystemExit(f'stopped: {args[0]} exited with code {r.returncode}. Rerun the same command to resume.')


def run_dirs(base, name):
    """This dataset's run folders only (not those of a dataset whose name starts the same)."""
    prefixes = [f'litevae_{name}_v3'] + [f'diffusion_{name}_{s}_' for s in ('small', 'medium', 'large')]
    return [p for p in base.glob('*') if p.is_dir() and any(p.name == f or p.name.startswith(f) for f in prefixes)]


PACK_EPOCHS = 6   # per diffusion run, as many as QC renders on its candidate sheet (qc.MAX_CANDIDATES)


def checkpoints_to_pack(mdir):
    """The checkpoints QC and analysis need, not every one saved: _best.pt, the newest, and for a
    diffusion run the epoch QC's rule picks from the history, the lowest validation loss, and a
    spread of saved epochs around and after the pick, up to PACK_EPOCHS."""
    pts = {int(p.stem.rsplit('_', 1)[1]): p for p in mdir.glob('*_epoch_*.pt')}
    keep = set(sorted(pts)[-1:])
    hist = ROOT / 'results' / 'training' / mdir.name / 'training_history.csv'
    if pts and mdir.name.startswith('diffusion_') and hist.exists():
        import pandas as pd
        from . import qc_checks as Q
        try:
            h = pd.read_csv(hist)
        except pd.errors.EmptyDataError:
            h = pd.DataFrame()
        anchors = []
        sel = Q.select_epoch(h) if len(h) else None
        if sel:
            anchors.append(sel[0])
        v = Q.smoothed_val(h) if len(h) else None
        if v is not None:
            saved = h.epoch.isin(list(pts))
            if saved.any():
                anchors.append(int(h.epoch[v[saved].idxmin()]))
        if anchors:
            # The anchors, a neighbour either side of the pick, then later epochs (4/3, 2x, 3x the
            # pick): QC weighs cleaner images against memorisation, and these may look better.
            a, step = anchors[0], Q.SAVE_EVERY
            wanted = anchors + [a - step, a + step, round(a * 4 / 3), 2 * a, 3 * a]
            picks = []
            for w in wanted:
                e = min(pts, key=lambda e: (abs(e - w), e))
                if e not in picks:
                    picks.append(e)
            keep |= set(picks[:PACK_EPOCHS])
    return list(mdir.glob('*_best.pt')) + [pts[e] for e in sorted(keep)]


def pack(ds):
    """The run folders and the checkpoints QC needs (checkpoints_to_pack), as one zip."""
    out = PROJECT_ROOT / f'd2d_results_{ds.name}.zip'
    files = []
    for run in run_dirs(ROOT / 'results' / 'training', ds.name):
        files += [p for p in run.rglob('*') if p.is_file()]
    for mdir in run_dirs(ROOT / 'models', ds.name):
        files += checkpoints_to_pack(mdir)
    if not files:
        raise SystemExit('nothing to pack yet: no training runs for this dataset')
    if version_stamp(ds).exists():      # which training images these runs were trained on
        files.append(version_stamp(ds))
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for p in files:
            z.write(p, 'workspace/' + p.relative_to(ROOT).as_posix())
    print(f'\nwrote {out} ({out.stat().st_size / 1e9:.2f} GB): in the dashboard, Pipeline > Import results')
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    force = '--force' in argv
    argv = [a for a in argv if a != '--force']
    usage = 'usage: python -m d2d.train <dataset> [all|check|dry-run|litevae|diffusion|pack] [--force]'
    if not argv or len(argv) > 2:
        raise SystemExit(usage)
    name, what = argv[0], (argv[1] if len(argv) > 1 else 'all')
    if what not in ('all', 'check', 'dry-run', 'litevae', 'diffusion', 'pack'):
        raise SystemExit(usage)
    ds = Dataset(name)
    if not ds.config_path.exists():
        raise SystemExit(f'no d2d dataset {name!r} in {ROOT}')
    if what == 'pack':
        pack(ds)
        return
    env, sizes = settings(ds)
    print(f'd2d training for {name}: project {PROJECT_ROOT}, sizes {", ".join(sizes)}, '
          f"LiteVAE {env['WIDIV_LITEVAE_EPOCHS']} epochs, diffusion {env['WIDIV_NUM_EPOCHS']} epochs")
    machine_check(force or what in ('check', 'dry-run'))
    step(env, 'd2d.cluster_check', name)
    if what == 'check':
        return
    if what == 'dry-run':
        step({**env, 'DIFFUSION_SIZE': sizes[0]}, 'd2d.launch_trainer', name, 'both', '--dry-run')
        return
    retire_stale_runs(ds)
    if what in ('all', 'litevae'):
        if litevae_finished(ds):
            print('\nLiteVAE already finished; skipping it')
        else:
            step(env, 'd2d.launch_trainer', name, 'litevae')
    if what in ('all', 'diffusion'):
        # Every planned run: each size times each encoding genetics left to compare.
        for size, extra in planned_runs(ds):
            label = size + (f" {extra['WIDIV_SNP_ENCODING']}" if extra.get('WIDIV_SNP_ENCODING') else '')
            if run_finished(ds, size, extra):
                print(f'\ndiffusion {label} already finished; skipping it')
                continue
            step({**env, **extra, 'DIFFUSION_SIZE': size}, 'd2d.launch_trainer', name, 'diffusion')
    if what == 'all':
        pack(ds)
    print('\ndone.')


if __name__ == '__main__':
    main()
