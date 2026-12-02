# Does d2d find the right segmentation model for a dataset on its own?
#
# For each dataset, the pipeline itself runs (rules backend, no agent, no hand edits):
#   1. intake, images, traits stages (benchmark datasets; the original datasets already ran);
#   2. the mask check imports the dataset's expert masks as references for its 30-image
#      sample (mask_check.reference_from_masks: each mask goes through its image's preparation);
#   3. `python -m d2d.zoo check`: router + every applicable model scored on those references;
#   4. benchmark datasets: the traits stage re-runs, and its rules put the winning model per
#      structure into the recipe (re-measuring every image). Original datasets (thousands of
#      images) skip the full re-measure; the evaluation applies the same recipe to its subset.
# Then, on images NOT in the reference sample (the choice never saw them), traits are measured
# with the pipeline's final recipe and with the generic recipe alone, and compared with the
# same traits computed from the expert masks: Pearson r and median absolute % error.
# Writes results/playground/pipeline_segmentation/<dataset>.json and summary.csv.
#   uv run --offline --locked --extra segmentation python code/session_scripts/pipeline_segmentation_eval.py [datasets]
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import d2d  # noqa: E402,F401
from d2d import mask_check as MC, zoo  # noqa: E402
from d2d.measure import measure_paths  # noqa: E402
from d2d.project import Dataset  # noqa: E402
from d2d.stages.images import render  # noqa: E402

OUT = ROOT / 'results' / 'playground' / ('pipeline_segmentation_' + __import__('os').environ.get('EVAL_TAG', 'run1'))
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(r'E:/D2D/d2d_sources')
PY = [sys.executable, '-m', 'd2d']
MAX_EVAL = 60

STEELE = [6, 7, 8, 9, 10]          # WiDiv/RIL mask labels inside the endodermis: pericycle, stele, phloem, xylem
DATASETS = {
    'bench_bbbc039': dict(label='Fluorescence nuclei (BBBC039)', spec={'subject': None, 'points': {'nuclei': 'instances'}},
                          truth='nuclei'),
    'bench_tnbc': dict(label='H&E histology nuclei (TNBC)', spec={'subject': None, 'points': {'nuclei': 'instances'}},
                       truth='nuclei'),
    'bench_epfl_em': dict(label='EM mitochondria (EPFL)', spec={'subject': None, 'points': {'mitochondria': 'instances'}},
                          truth='mitochondria'),
    'bench_bbbc010': dict(label='C. elegans worms (BBBC010)', spec={'subject': None, 'points': {'worms': 'instances'}},
                          truth='worms'),
    'bench_gmi_rosette': dict(label='Arabidopsis rosettes (GMI)', spec={'subject': [1]}, truth='subject'),
    'bench_stare': dict(label='Retinal vessels (STARE)', spec={'subject': None, 'inner': [1]}, truth='inner'),
    'test_widiv': dict(label='WiDiv simulated roots', spec={'subject': 'foreground', 'inner': STEELE, 'points': {'vessels': [10]}},
                       truth=['subject', 'inner', 'vessels'], original=True),
    'test_ril_v5': dict(label='RIL v5 simulated roots', spec={'subject': 'foreground', 'inner': STEELE, 'points': {'vessels': [10]}},
                        truth=['subject', 'inner', 'vessels'], original=True),
}


def cli(*args, extra=True):
    cmd = PY + list(args)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and 'warn' not in l.lower()][-3:]
    print('   ', ' '.join(args[:3]), '->', ' | '.join(tail)[:300], flush=True)
    if r.returncode:
        raise SystemExit(f'failed: {args}')


def truth_traits(ds, d, iid, meta, index, spec, structures):
    """The traits the structures give, computed from the expert mask placed on the prepared image."""
    src = Path(ds.config()['source'])
    masks = {p.stem: p for p in (src / 'masks').rglob('*') if p.is_file()}
    mp = masks.get(Path(str(meta.loc[iid, 'relpath'])).stem)
    if mp is None:
        return None
    lab = np.asarray(Image.open(mp))
    lab = lab[..., 0] if lab.ndim == 3 else lab
    px = index.loc[iid].get('pixel_size_um', np.nan)
    _, _, placed = render(index.loc[iid, 'source_path'], d, float(px) if pd.notna(px) else 0.0,
                          float(meta.loc[iid].get('scale_factor', 1.0)), label=lab)
    out = {}
    for s in structures:
        if s == 'subject':
            sel = spec.get('subject', 'foreground')
            m = placed > 0 if sel == 'foreground' else np.isin(placed, sel)
            out['subject_area_px'] = float(ndimage.binary_fill_holes(m).sum())
        elif s == 'inner':
            out['inner_area_px'] = float(np.isin(placed, spec['inner']).sum())
        else:
            labels = spec['points'][s]
            inst = placed if labels == 'instances' else ndimage.label(np.isin(placed, labels))[0]
            sizes = np.bincount(np.asarray(inst).ravel())[1:]
            sizes = sizes[sizes > 0]
            out[f'{s}_count'] = float(len(sizes))
            out[f'{s}_mean_area_px'] = float(sizes.mean()) if len(sizes) else 0.0
    return out


def measured_column(trait, recipe, picks, generic_as):
    """Which column of the recipe's measurements holds the trait."""
    if trait == 'subject_area_px':
        return 'area_px'
    if trait == 'inner_area_px':
        return 'inner_area_px'
    s, rest = trait.split('_', 1)
    if any(p['structure'] == s for p in picks) or s in [b['name'] for b in recipe.get('blobs', [])]:
        return f'{s}_{rest}'
    return f'{generic_as.get(s, s)}_{rest}' if generic_as.get(s) else None


def stats(t, m):
    ok = np.isfinite(t) & np.isfinite(m)
    t, m = t[ok], m[ok]
    if len(t) < 3:
        return {'n': int(len(t)), 'r': None, 'median_abs_error_pct': None}
    r = float(np.corrcoef(t, m)[0, 1]) if t.std() and m.std() else None
    err = float(np.median(np.abs(m - t) / np.maximum(np.abs(t), 1e-9) * 100))
    return {'n': int(len(t)), 'r': r, 'median_abs_error_pct': err, 'true_mean': float(t.mean()), 'measured_mean': float(m.mean())}


def run(name):
    spec_all = DATASETS[name]
    ds = Dataset(name)
    print(f'== {name}', flush=True)
    if not spec_all.get('original'):
        if not ds.config_path.exists():
            cli('new', name, '--source', str(SRC / name))
        for st in ('intake', 'images', 'traits'):
            if not (ds.stage_dir(st) / 'result.json').exists():
                cli('run', name, st, '--backend', 'rules', '--auto')
    # Fresh references and comparison (earlier ones used the bounding-box alignment).
    for p in MC.ann_dir(ds).glob('*.npz') if MC.ann_dir(ds).exists() else []:
        p.unlink()
    for p in (zoo.check_path(ds), zoo.fewshot_path(ds)):
        if p.exists():
            p.unlink()
    n_refs = MC.reference_from_masks(ds, spec_all['spec'])
    print(f'    references: {n_refs}', flush=True)
    r = subprocess.run([sys.executable, '-m', 'd2d.zoo', 'check', name], cwd=ROOT, capture_output=True, text=True)
    print('    zoo check:', ' | '.join(l for l in r.stdout.splitlines() if l.strip())[-400:], flush=True)
    if r.returncode:
        print(r.stderr[-1500:])
        raise SystemExit('zoo check failed')
    check = json.loads(zoo.check_path(ds).read_text())
    if not spec_all.get('original'):
        cli('run', name, 'traits', '--backend', 'rules', '--auto')
    recipe = dict((ds.config().get('traits') or {}).get('recipe') or {})
    if spec_all.get('original'):       # what the traits stage would add on its re-run
        recipe = zoo.with_learned(recipe, check.get('learned_blobs') or [])
    picks = recipe.get('zoo') if not spec_all.get('original') else check.get('picks', [])
    recipe_final = dict(recipe, zoo=picks or [])
    if any(p['model'] == 'fewshot_dinov2' for p in picks or []):
        recipe_final['fewshot_path'] = str(zoo.fewshot_path(ds))
    recipe_generic = dict(recipe, zoo=[])
    generic_as = {s: next((x.get('as_blob') for x in rows if x['model'] == 'generic'), None)
                  for s, rows in check.get('scores', {}).items()}

    # Evaluation images: not in the reference sample.
    meta = pd.read_csv(ds.scaled_metadata_path()).set_index('image_id')
    index = pd.read_csv(ds.image_index_path).set_index('image_id')
    refs = {s['image_id'] for s in MC.sample(ds)}
    pool = [i for i in meta.index if i not in refs]
    same = not pool
    if same:
        pool = list(meta.index)
    pool = list(pd.Series(pool).sample(min(MAX_EVAL, len(pool)), random_state=1)) if len(pool) > MAX_EVAL else pool
    d = dict(ds.decision('images') or {})
    d = d.get('decision', d)
    d['canvas_px'] = (ds.config().get('images') or {}).get('canvas_px', d.get('canvas_px'))
    structures = spec_all['truth'] if isinstance(spec_all['truth'], list) else [spec_all['truth']]
    truth = {i: truth_traits(ds, d, i, meta, index, spec_all['spec'], structures) for i in pool}
    pool = [i for i in pool if truth[i]]
    paths = [ds.scaled_dir() / meta.loc[i, 'scaled_filename'] for i in pool]
    m_final = measure_paths(paths, recipe_final)
    m_gen = measure_paths(paths, recipe_generic)
    zoo.release()
    rows = []
    for trait in truth[pool[0]]:
        t = np.array([truth[i][trait] for i in pool], float)
        for which, m, rec in (('pipeline', m_final, recipe_final), ('generic only', m_gen, recipe_generic)):
            col = measured_column(trait, rec, rec.get('zoo') or [], generic_as)
            mv = np.asarray(pd.to_numeric(m[col], errors='coerce'), float) if col in m else np.full(len(pool), np.nan)
            rows.append({'dataset': name, 'label': spec_all['label'], 'trait': trait, 'recipe': which,
                         'column': col, **stats(t, mv)})
    res = {'dataset': name, 'label': spec_all['label'], 'router': check.get('route'), 'image_type': check.get('image_type'),
           'reprepared': check.get('reprepared'), 'erased_by_preparation': check.get('erased_by_preparation'),
           'learned_blobs': check.get('learned_blobs'),
           'scores': check.get('scores'), 'picks': picks, 'references': n_refs, 'eval_images': len(pool),
           'eval_on_reference_images': same, 'traits': rows}
    (OUT / f'{name}.json').write_text(json.dumps(res, indent=1, default=float))
    print(pd.DataFrame(rows)[['trait', 'recipe', 'column', 'n', 'r', 'median_abs_error_pct']].round(3).to_string(index=False), flush=True)
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or list(DATASETS)
    for n in names:
        run(n)
    rows = []
    for p in sorted(OUT.glob('*.json')):
        r = json.loads(p.read_text())
        rows += r['traits']
    pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
    print('done ->', OUT)
