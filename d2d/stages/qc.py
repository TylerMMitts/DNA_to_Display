# Quality control across the whole run: inputs, training, and outputs.
#
#   inputs    what the image stage excluded and why
#   training  every LiteVAE and diffusion run of this dataset, from its history
#             file (qc_checks.py): spikes, collapse, divergence, memorisation,
#             overfitting, convergence
#   outputs   the latest training previews and any generated set, against real
#             training images: flat, off-brightness, mode collapse, copies
#   candidates the saved checkpoints of each diffusion run, rendered for the same
#             held-out lines and seeds at full sampling steps next to real images of
#             those lines, with background noise measured against the real images:
#             the latest previews show the last epoch, which is rarely the one kept
#
# The agent is only consulted when a check fires: it looks at the previews next
# to real images and says what went wrong and what to do (stop and restart from
# an epoch, drop images, pick another checkpoint).
import re

import numpy as np
import pandas as pd

from .. import qc_checks as Q
from ..imaging import contact_sheet
from .base import NOTES, Stage, array, obj, string


class QC(Stage):
    name = 'qc'
    needs = ('images',)
    effort = 'medium'

    def analyze(self, ds):
        out = ds.stage_dir('qc')
        out.mkdir(parents=True, exist_ok=True)
        excluded = ds.stage_dir('images') / 'excluded.csv'
        try:
            inputs = pd.read_csv(excluded).to_dict('records')
        except (FileNotFoundError, pd.errors.EmptyDataError):
            inputs = []
        runs = []
        meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str}) if ds.scaled_metadata_path().exists() else None
        real = [ds.scaled_dir() / f for f in meta.scaled_filename.sample(min(60, len(meta)), random_state=1)] if meta is not None else []
        figures = {}
        for run in Q.find_runs(ds):
            h = Q.load_history(run)
            issues = Q.check_litevae(h) if run['kind'] == 'litevae' else Q.check_diffusion(h)
            previews = Q.latest_previews(run)
            if previews:
                issues += Q.check_images(previews, real, train_real=real)
                figures[run['name']] = contact_sheet(previews + real[:6], out / f"{run['name']}_previews.png",
                                                     labels=[p.stem for p in previews] + ['real'] * len(real[:6]),
                                                     title=f"{run['name']}: latest previews, then real images")
            entry = {'run': run['name'], 'kind': run['kind'], **Q.summary(h, run['kind']), 'issues': issues}
            # Under K-fold validation the folds of one setting look alike: render fold 0 only.
            if run['kind'] == 'diffusion' and meta is not None and _fold_of(run['name']) in (None, 0):
                cand = render_candidates(ds, run, entry, meta, out)
                if cand:
                    entry['candidates'] = cand['table']
                    figures[run['name'] + '_candidates'] = cand['figure']
            runs.append(entry)
        gen = sorted((ds.results_dir / 'analysis' / 'generated').glob('*/*.png'))[:200]
        gen_issues = Q.check_images(gen, real, train_real=real) if gen else []
        return {'excluded_inputs': len(inputs), 'excluded_examples': inputs[:10], 'runs': runs,
                'generated_issues': gen_issues, '_figures': figures}

    def needs_agent(self, ds, report, default):
        bad = [i for r in report['runs'] for i in r['issues'] if i['severity'] in ('warning', 'fail')]
        bad += [i for i in report['generated_issues'] if i['severity'] in ('warning', 'fail')]
        return (True, f'{len(bad)} checks fired') if bad else (False, 'every check passed')

    def digest(self, ds, report):
        return report

    def attachments(self, ds, report):
        bad = {r['run'] for r in report['runs'] if any(i['severity'] != 'info' for i in r['issues'])}
        figs = report.get('_figures', {})
        # The candidate sheet first: it shows the epochs that can be kept, not just the last one.
        return ([p for k, p in figs.items() if k.endswith('_candidates') and k[:-11] in bad]
                + [p for k, p in figs.items() if k in bad])[:2]

    def schema(self, ds, report):
        return obj({
            'verdict': string(enum=['ok', 'warning', 'fail']),
            'issues': array(obj({'check': string(), 'severity': string(enum=['info', 'warning', 'fail']),
                                 'detail': string(), 'action': string()})),
            'recommended_checkpoint': string('Run and epoch to use, e.g. "diffusion_x_medium epoch 210"; '
                                             '"" if none is ready.'),
            'fold_checkpoints': array(string(), 'Under K-fold validation (runs named _fold<k>of<K>): one '
                                      '"run epoch N" per fold of the chosen setting, which the analysis uses to '
                                      'score every line with the model that held it out. [] otherwise.'),
            'notes': NOTES,
        })

    def default_decision(self, ds, report):
        issues = [i for r in report['runs'] for i in r['issues']] + report['generated_issues']
        sev = {i['severity'] for i in issues}
        verdict = 'fail' if 'fail' in sev else 'warning' if 'warning' in sev else 'ok'
        diff = [r for r in report['runs'] if r['kind'] == 'diffusion' and r.get('best_epoch')]
        # Under a K-fold plan, only its fold runs: earlier single hold-out runs of the same dataset
        # were scored on other validation lines and are not comparable.
        if ds is not None and ((ds.config().get('training') or {}).get('validation') or {}).get('scheme') == 'kfold':
            diff = [r for r in diff if _fold_of(r['run']) is not None] or diff
        # Runs of different encodings (genetics `compare`): the one whose genotype helps most on
        # held-out lines wins; denoising loss alone favours whichever memorises best.
        compared = len({_encoding_of(r['run']) for r in diff}) > 1
        # Each run's epoch: the saved checkpoint with the best held-out genotype gain while not
        # memorising (qc_checks.select_epoch); runs without the gains fall back to lowest loss.
        gains = [r for r in diff if r.get('gain_heldout_selected') is not None]
        # K-fold runs: one setting is its folds together, judged by their mean held-out gain; each
        # fold keeps its own selected epoch, and the analysis scores each line with its fold's model.
        groups = {}
        for r in (gains or diff):
            groups.setdefault(_setting(r['run']), []).append(r)
        folds = []
        if gains:
            key = max(groups, key=lambda k: np.mean([r['gain_heldout_selected'] for r in groups[k]]))
            best = max(groups[key], key=lambda r: r['gain_heldout_selected'])
        else:
            best = min(diff, key=lambda r: r['best_val_loss']) if diff else None
            key = _setting(best['run']) if best else None
        epoch = _epoch(best) if best else None
        if best and _fold_of(best['run']) is not None:
            folds = [f"{r['run']} epoch {_epoch(r)}" for r in sorted(groups[key], key=lambda r: _fold_of(r['run']))]
        return {'verdict': verdict, 'issues': issues,
                'recommended_checkpoint': f"{best['run']} epoch {epoch}" if best else '',
                'fold_checkpoints': folds,
                'notes': (f'{len(issues)} issues across {len(report["runs"])} runs; '
                          f'{report["excluded_inputs"]} input images excluded.'
                          + (_kept_note(best, epoch, compared) if gains else '')
                          + (_folds_note(groups[key], folds) if folds and gains else ''))}

    def prompt(self, ds, report):
        return ('Review the training runs and their latest previews against real images. Say '
                'whether each problem is real, what caused it, and the concrete fix (stop and '
                'restart from an epoch, exclude images, choose another checkpoint). Choose the '
                'checkpoint from the candidate sheet (each saved epoch rendered for the same held-out '
                'lines and seeds, real images in the last row) and its background_noise column (1.0 is '
                'as noisy as the real images): among epochs that do not memorise, prefer clean, '
                'realistic images over a slightly higher held-out gain.')

    def apply(self, ds, d):  # noqa: D401
        ds.update_config(qc={'verdict': d['verdict'], 'recommended_checkpoint': d['recommended_checkpoint'],
                             'fold_checkpoints': d.get('fold_checkpoints') or []})
        return {'summary': f"QC {d['verdict']}: {len(d['issues'])} issues", 'verdict': d['verdict']}


CANDIDATE_LINES = 3
CANDIDATE_SEEDS = 2
MAX_CANDIDATES = 6


def background_noise(path):
    """High-frequency energy in the background of an image: mean absolute difference from a
    blurred copy, over pixels whose blurred intensity is near the border median (the backdrop)."""
    import numpy as np
    from PIL import Image, ImageFilter
    im = Image.open(path).convert('L')
    a = np.asarray(im, float)
    blur = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), float)
    edge = np.concatenate([blur[:8].ravel(), blur[-8:].ravel(), blur[:, :8].ravel(), blur[:, -8:].ravel()])
    bg = np.abs(blur - np.median(edge)) < max(8.0, 0.5 * edge.std())
    return float(np.abs(a - blur)[bg].mean()) if bg.sum() > 0.05 * bg.size else float('nan')


def render_candidates(ds, run, entry, meta, out):
    """Saved checkpoints of a diffusion run rendered for the same held-out lines and seeds
    (50 sampling steps) next to real images of those lines, with background noise relative to
    the real images. Images are kept, so a rerun only renders new checkpoints."""
    import re
    import numpy as np
    from ..generate import generate
    from ..project import ROOT
    model_dir = ROOT / 'models' / run['name']
    found = {}
    for c in sorted(model_dir.glob('*.pt')) if model_dir.exists() else []:
        m = re.search(r'_epoch_(\d+)$', c.stem)
        if m:
            found[int(m.group(1))] = c
        elif c.stem.endswith('_best'):
            found.setdefault('best', c)
    if not found:
        return None
    keep = [e for e in (entry.get('selected_epoch'),) if e in found]
    keep += [e for e in sorted(k for k in found if k != 'best') if e not in keep]
    if 'best' in found:
        keep.append('best')
    keep = keep[:MAX_CANDIDATES]
    import torch
    first = torch.load(found[keep[0]], map_location='cpu', weights_only=False)
    lines = [str(g) for g in first.get('val_genotypes', [])][:CANDIDATE_LINES]
    if not lines:
        return None
    rows, labels, table = [], [], []
    base = out / 'candidates' / run['name']
    for e in keep:
        tag = f'epoch_{e}' if e != 'best' else 'best_val'
        d = base / tag
        try:
            generate(ds, found[e], 'validation', CANDIDATE_SEEDS, d, lines=lines)
        except Exception as ex:  # noqa: BLE001  one checkpoint failing must not stop QC
            table.append({'checkpoint': tag, 'error': str(ex)[:200]})
            continue
        imgs = [d / f'{g}_seed{s}.png' for g in lines for s in range(CANDIDATE_SEEDS)]
        rows += imgs
        labels += [f'{tag} {g} s{s}' for g in lines for s in range(CANDIDATE_SEEDS)]
        table.append({'checkpoint': tag, 'epoch': e if e != 'best' else None,
                      'noise': float(np.nanmean([background_noise(p) for p in imgs]))})
    real, real_labels = [], []
    for g in lines:      # real images of the same lines, one per column (repeated if a line has fewer)
        files = list(meta.loc[meta.genotype.astype(str) == g, 'scaled_filename'])
        for s in range(CANDIDATE_SEEDS):
            if files:
                real.append(ds.scaled_dir() / files[s % len(files)])
                real_labels.append(f'real {g}')
    real_noise = float(np.nanmean([background_noise(p) for p in real])) if real else float('nan')
    for r in table:
        if 'noise' in r:
            n = r.pop('noise')
            r['background_noise'] = round(n / real_noise, 2) if real_noise and real_noise == real_noise else None
    rows += real
    labels += real_labels
    fig = contact_sheet(rows, out / f"{run['name']}_candidates.png", labels=labels,
                        cols=CANDIDATE_LINES * CANDIDATE_SEEDS,
                        title=f"{run['name']}: saved checkpoints (rows), same held-out lines and seeds; real images last")
    return {'table': table, 'figure': fig}


def _kept_note(best, epoch, compared):
    from ..qc_checks import MEMORISATION_RATIO
    r = best.get('memorisation_ratio_selected')
    why = ('the best among saved checkpoints that are not memorising' if r is not None and r <= MEMORISATION_RATIO
           else f'no saved checkpoint stays under {MEMORISATION_RATIO}x memorisation, so this is the best one '
                f'within 1% of the lowest validation loss (training lines gain {r:.1f}x as much)' if r is not None
           else 'the best saved checkpoint')
    return (f' Kept {best["run"]} epoch {epoch}: held-out genotype gain {best["gain_heldout_selected"]:.4f}, '
            f'{why}' + (' (encodings compared)' if compared else '') + '.')


def _fold_of(run):
    """The validation fold of a K-fold run (trainer run name ..._fold<k>of<K>...), else None."""
    m = re.search(r'_fold(\d+)of\d+', run)
    return int(m.group(1)) if m else None


def _setting(run):
    """A run's name without its fold: the folds of one setting share it."""
    return re.sub(r'_fold\d+of\d+', '', run)


def _epoch(r):
    return r.get('selected_epoch') or r['best_epoch']


def _folds_note(runs, folds):
    g = [r['gain_heldout_selected'] for r in runs if r.get('gain_heldout_selected') is not None]
    return (f' K-fold validation: this setting’s {len(runs)} fold runs average a held-out gain of '
            f'{np.mean(g):.4f} (range {min(g):.4f} to {max(g):.4f}); the analysis scores each line with the fold '
            'model that held it out.' + ('' if len(folds) == int(re.search(r'of(\d+)', runs[0]['run']).group(1))
                                         else ' Not every fold has finished, so some lines are not scored yet.'))


def _encoding_of(run):
    """The SNP encoding a diffusion run used, from its folder name (the trainer names runs
    diffusion_<dataset>_<size>_<split>_<encoding settings>_vaev3)."""
    for enc in ('hybrid', 'windows', 'qtlonly', 'qtl_only'):
        if enc in run:
            return enc
    return 'pca'
