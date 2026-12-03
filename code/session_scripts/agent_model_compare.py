# Same d2d agent tasks, two models: do cheaper agents (Sonnet) decide as well as Opus?
#
#   make     writes compare/task_<model>.json for each task, each pointing at its own
#            compare/decision_<model>.json, so the pipeline's own decisions and state are untouched.
#   report   validates every decision against its schema and compares the models: the fields
#            that decide the outcome, and for genetics the cross-validated trait prediction of the
#            chosen encoding (the stage's own proxy for accuracy).
#   uv run --offline --locked python code/session_scripts/agent_model_compare.py make|report
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from d2d import llm  # noqa: E402
from d2d.project import Dataset, read_json, write_json  # noqa: E402
from d2d.stages.base import get_stage  # noqa: E402

MODELS = ['opus', 'sonnet']
TASKS = [('gsuite_cc', 'genetics'), ('gsuite_do_recla', 'genetics'), ('gsuite_potato', 'genetics'),
         ('gsuite_gloroots', 'genetics'), ('gsuite_gloroots', 'training')]
KEY_FIELDS = {'genetics': ['encoding', 'pca_variance', 'window_size', 'window_pcs', 'compare'],
              'training': ['sizes', 'diffusion_epochs', 'litevae_epochs', 'where', 'compare']}


def task_for(ds, stage):
    """The task exactly as d2d would write it (the stage's prompt, digest, default and schema)."""
    old = read_json(llm.task_path(ds, stage))
    if old:
        return old
    st = get_stage(stage)
    report = read_json(ds.stage_dir(stage) / 'report.json')
    default = st.default_decision(ds, report)
    prompt = (st.prompt(ds, report).strip()
              + '\n\nDigest of the analysis (more with the retrieval tools; ask only for what '
                'you need):\n' + json.dumps(st.digest(ds, report), separators=(',', ':'), default=str)
              + '\n\nThe rule-based answer, which you may keep, change or replace:\n'
              + json.dumps(default, separators=(',', ':')))
    return {'dataset': ds.name, 'stage': stage, 'agent': f'd2d-{stage}', 'workspace': str(ds.root),
            'images': [str(Path(p).resolve()) for p in st.attachments(ds, report)],
            'schema': st.schema(ds, report), 'default_decision': default, 'prompt': prompt}


def make():
    for name, stage in TASKS:
        ds = Dataset(name)
        base = task_for(ds, stage)
        out = ds.stage_dir(stage) / 'compare'
        out.mkdir(exist_ok=True)
        for m in MODELS:
            t = dict(base, status='compare', decision_path=str((out / f'decision_{m}.json').resolve()))
            write_json(out / f'task_{m}.json', t)
        print(name, stage, '->', out)


def cv_of(ds, d):
    """Cross-validated trait prediction (mean r over traits) of the encoding a decision picks."""
    r = read_json(ds.stage_dir('genetics') / 'report.json')
    cv = r.get('trait_cv') or []
    if not cv:
        return None
    if d.get('encoding') == 'windows':
        col = 'windows_tuned' if d.get('window_size') == r.get('window_size_tuned') else 'windows_200'
    elif d.get('encoding') == 'pca':
        col = 'pca_95' if (d.get('pca_variance') or 0) >= 0.9 else 'pca_80'
    else:
        col = 'all_markers'
    vals = [c[col] for c in cv if c.get(col) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def report():
    rows = []
    for name, stage in TASKS:
        ds = Dataset(name)
        out = ds.stage_dir(stage) / 'compare'
        row = {'task': f'{name} {stage}'}
        for m in MODELS:
            t = read_json(out / f'task_{m}.json')
            d = read_json(out / f'decision_{m}.json')
            if d is None:
                row[m] = 'no decision'
                continue
            errs = llm.validate(d, t['schema'])
            row[m] = {k: d.get(k) for k in KEY_FIELDS[stage] if k in d}
            row[m + '_valid'] = not errs
            if stage == 'genetics':
                row[m + '_cv'] = cv_of(ds, d)
        rows.append(row)
        same = isinstance(row.get('opus'), dict) and row.get('opus') == row.get('sonnet')
        print(json.dumps(row, default=str))
        print('   same decision' if same else '   DIFFERENT')
    write_json(ROOT / 'results' / 'playground' / 'agent_model_compare.json', rows)


if __name__ == '__main__':
    {'make': make, 'report': report}[sys.argv[1]]()
