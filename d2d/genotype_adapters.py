# Genotype adapters: agent-written readers for genotype files d2d does not recognise.
#
# Intake reads VCF, HapMap, wide 0/1/2 (or -1/0/1) matrices, wide founder-code matrices and
# long tables of dosages or categories itself. Anything else (PLINK .bed/.bim/.fam, founder
# probability arrays, polyploid dosages, a lab's own text format) gets an adapter: a small
# Python function the intake agent writes after reading the files, which d2d then
#   1. checks statically (only reading libraries; no writing, network, processes or eval),
#   2. runs in its own process with a time limit, reading the source folder only,
#   3. verifies (shape, value ranges, missingness, spot checks the agent read from the raw
#      file by a different route, agreement with a kinship matrix when the dataset has one),
#   4. converts into d2d's genotype table (lines x markers: dosages 0..ploidy or one-hot 0/2, -1 missing).
# A failing check stops intake with the report, so the agent can fix the adapter.
#
# THE CONTRACT (what the agent writes): a module with
#     def load(source):                 # source: pathlib.Path of the dataset folder (read only)
#         return {
#             'lines':   [str, ...],     # one ID per line (genotype), as the images will name them
#             'markers': [str, ...],     # one name per marker (SNP, gene, locus)
#             'values':  array,          # lines x markers; see kind
#             'kind':    'dosage' | 'categorical' | 'probability',
#             #   dosage:       allele counts 0..ploidy, -1 = missing
#             #   categorical:  category labels (founder codes, alleles, haplotypes), None/-1 = missing
#             #   probability:  lines x markers x K floats in [0, 1] (founder probabilities), NaN = missing
#             'ploidy':     2,           # dosage only (optional)
#             'categories': [...],       # probability only: the K labels (e.g. founder names)
#             'chr':  [...], 'pos': [...],   # optional, one per marker (genome order for window encodings)
#             'traits':  {'lines': [...], 'columns': {'name': [float, ...]}},   # optional: phenotypes stored
#                        # with the genotypes (an R file's yield table); one value per line, or several rows
#                        # per line (averaged). Also a pandas DataFrame indexed by line ID.
#             'kinship': {'lines': [...], 'matrix': [[...]]},   # optional: a relatedness matrix stored with
#                        # them (an R file's pedigree matrix), so the kinship cross-check can run.
#         }
# plus, in the intake decision, spot_checks: >= 5 {line, marker, value} the agent read straight
# from the raw file (a grep or a byte offset, not through the adapter).
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_IMPORTS = {'numpy', 'pandas', 'gzip', 'bz2', 'lzma', 'zipfile', 'tarfile', 'csv', 'struct', 're', 'json',
                   'pathlib', 'math', 'collections', 'itertools', 'io', 'functools', 'string', 'typing',
                   'h5py', 'pyarrow', 'scipy', 'rdata'}
FORBIDDEN_CALLS = {'eval', 'exec', 'compile', '__import__', 'globals', 'locals', 'vars', 'getattr', 'setattr',
                   'delattr', 'input', 'breakpoint'}
FORBIDDEN_METHODS = {'to_csv', 'to_parquet', 'to_excel', 'to_pickle', 'to_hdf', 'to_feather', 'write', 'writelines',
                     'write_text', 'write_bytes', 'unlink', 'rmdir', 'mkdir', 'rename', 'touch', 'chmod', 'savez',
                     'save', 'savetxt', 'tofile', 'system', 'popen', 'extractall'}
TIMEOUT = 900


def check_code(code):
    """Problems with an adapter's code, or [] when it is fit to run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f'syntax error: {e}']
    problems = []
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'load' for n in tree.body):
        problems.append('no top-level function load(source)')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split('.')[0] not in ALLOWED_IMPORTS:
                    problems.append(f'import not allowed: {a.name}')
        elif isinstance(n, ast.ImportFrom):
            if (n.module or '').split('.')[0] not in ALLOWED_IMPORTS:
                problems.append(f'import not allowed: {n.module}')
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in FORBIDDEN_CALLS:
                problems.append(f'call not allowed: {f.id}()')
            if isinstance(f, ast.Attribute) and f.attr in FORBIDDEN_METHODS:
                problems.append(f'call not allowed: .{f.attr}()')
            if isinstance(f, ast.Name) and f.id == 'open':
                mode = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == 'mode'), None)
                if isinstance(mode, ast.Constant) and any(c in str(mode.value) for c in 'wax+'):
                    problems.append('open() for writing is not allowed')
        elif isinstance(n, ast.Attribute) and n.attr.startswith('__') and n.attr not in ('__init__', '__name__'):
            problems.append(f'dunder access not allowed: {n.attr}')
    return sorted(set(problems))


_RUNNER = r'''
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location('adapter', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from pathlib import Path
r = mod.load(Path(sys.argv[2]))
if not isinstance(r, dict):
    raise SystemExit('load() must return a dict')
vals = np.asarray(r['values'], dtype=object if r.get('kind') == 'categorical' else float)
meta = {k: v for k, v in r.items() if k != 'values'}
meta['lines'] = [str(x) for x in r['lines']]; meta['markers'] = [str(x) for x in r['markers']]
for k in ('chr', 'pos', 'categories'):
    if k in meta and meta[k] is not None:
        meta[k] = [x if isinstance(x, (int, float)) else str(x) for x in list(meta[k])]


def _num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


t = r.get('traits')
if t is not None:
    if hasattr(t, 'columns') and hasattr(t, 'index'):          # a pandas DataFrame indexed by line
        t = {'lines': list(t.index), 'columns': {c: list(t[c]) for c in t.columns}}
    meta['traits'] = {'lines': [str(x) for x in t['lines']],
                      'columns': {str(c): [_num(x) for x in v] for c, v in t['columns'].items()}}
k = r.get('kinship')
if k is not None:
    if hasattr(k, 'columns') and hasattr(k, 'index'):
        k = {'lines': list(k.index), 'matrix': np.asarray(k, float)}
    meta['kinship'] = {'lines': [str(x) for x in k['lines']],
                       'matrix': [[_num(x) for x in row] for row in np.asarray(k['matrix'], float)]}
if vals.dtype == object:
    vals = np.vectorize(lambda v: '' if v is None or (isinstance(v, float) and v != v) or v == -1 else str(v))(vals).astype(str)
np.save(sys.argv[3], vals, allow_pickle=False)
json.dump(meta, open(sys.argv[4], 'w'))
'''


def run(code, source, workdir):
    """Run an adapter in its own process. Returns its result dict (values as an array)."""
    problems = check_code(code)
    if problems:
        raise ValueError('adapter refused: ' + '; '.join(problems))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / 'genotype_adapter.py').write_text(code)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        runner = Path(tmp) / 'runner.py'
        runner.write_text(_RUNNER)
        vals, meta = Path(tmp) / 'values.npy', Path(tmp) / 'meta.json'
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('ANTHROPIC', 'CLAUDE', 'AWS', 'HF_TOKEN'))}
        r = subprocess.run([sys.executable, '-I', str(runner), str(workdir / 'genotype_adapter.py'), str(source),
                            str(vals), str(meta)], capture_output=True, text=True, timeout=TIMEOUT, env=env, cwd=tmp)
        if r.returncode:
            raise RuntimeError('adapter failed: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:500])
        out = json.loads(meta.read_text())
        out['values'] = np.load(vals, allow_pickle=False)
    return out


def verify(result, spot_checks=(), kinship=None):
    """Deterministic checks of an adapter's output. Returns {'ok': bool, 'checks': [...]}."""
    checks = []

    def add(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})

    lines, markers, v, kind = result['lines'], result['markers'], result['values'], result.get('kind')
    add('kind', kind in ('dosage', 'categorical', 'probability'), f'kind = {kind!r}')
    want = (len(lines), len(markers)) + ((len(result.get('categories') or []),) if kind == 'probability' else ())
    add('shape', tuple(v.shape) == want and len(lines) >= 2 and len(markers) >= 10,
        f'values {tuple(v.shape)}, expected {want}; {len(lines)} lines, {len(markers)} markers')
    add('unique IDs', len(set(lines)) == len(lines) and len(set(markers)) == len(markers),
        f'{len(lines) - len(set(lines))} duplicate lines, {len(markers) - len(set(markers))} duplicate markers')
    if kind == 'dosage':
        ploidy = int(result.get('ploidy') or 2)
        x = v.astype(float)
        ok = np.isfinite(x) & (x >= 0)
        bad = ~(((x == np.round(x)) & (x >= 0) & (x <= ploidy)) | (x == -1) | ~np.isfinite(x))
        add('value range', not bad.any(), f'{int(bad.sum())} values outside 0..{ploidy} (or -1)')
        miss = 1 - ok.mean()
    elif kind == 'categorical':
        miss = float((v == '').mean())
        n_cat = len(set(np.unique(v)) - {''})
        add('value range', 2 <= n_cat <= 64, f'{n_cat} distinct categories')
    elif kind == 'probability':
        x = v.astype(float)
        fin = np.isfinite(x)
        add('value range', bool(((x[fin] >= -1e-6) & (x[fin] <= 1 + 1e-6)).all()), 'probabilities within [0, 1]')
        s = np.nansum(x, axis=2)
        called = np.isfinite(x).all(axis=2)
        dev = float(np.abs(s[called] - 1).max()) if called.any() else 0.0
        add('probabilities sum to 1', dev < 0.02, f'largest deviation {dev:.3f}')
        miss = 1 - called.mean()
    else:
        miss = 1.0
    add('missingness', miss < 0.5, f'{miss:.1%} missing')

    idx_l = {l: i for i, l in enumerate(lines)}
    idx_m = {m: j for j, m in enumerate(markers)}
    n_ok, failures = 0, []
    for sc in spot_checks:
        i, j = idx_l.get(str(sc['line'])), idx_m.get(str(sc['marker']))
        if i is None or j is None:
            failures.append(f"{sc['line']}/{sc['marker']}: not in the output")
            continue
        got = v[i, j]
        if kind == 'probability':
            got = (result.get('categories') or [])[int(np.nanargmax(got))] if np.isfinite(got).any() else ''
        same = str(got) == str(sc['value']) or (_num(got) is not None and _num(got) == _num(sc['value']))
        n_ok += same
        if not same:
            failures.append(f"{sc['line']}/{sc['marker']}: file says {sc['value']}, adapter gives {got}")
    add('spot checks', len(spot_checks) >= 5 and n_ok == len(spot_checks),
        f'{n_ok} of {len(spot_checks)} match (need >= 5)' + (': ' + '; '.join(failures[:5]) if failures else ''))

    if kinship is not None:
        lines_x, _, x, _ = to_matrix(result)
        common = [l for l in lines_x if l in kinship.index and l in kinship.columns]
        if len(common) < 10:
            # IDs that differ by a suffix (MEMA004 vs MEMA004_TC): match on the part before it.
            base = lambda i: str(i).rsplit('_', 1)[0] if '_' in str(i) else str(i)  # noqa: E731
            kinship = kinship.copy()
            kinship.index = [base(i) for i in kinship.index]
            kinship.columns = [base(c) for c in kinship.columns]
            kinship = kinship.loc[~kinship.index.duplicated(), ~kinship.columns.duplicated()]
            common = [l for l in lines_x if l in kinship.index and l in kinship.columns]
        if len(common) < 10:
            add('kinship agreement', True, f'skipped: only {len(common)} lines match the kinship matrix IDs')
        else:
            rows = [lines_x.index(l) for l in common]
            z = x[rows].astype(float)
            z[z < 0] = np.nan
            z = (z - np.nanmean(z, 0)) / (np.nanstd(z, 0) + 1e-9)
            z = np.nan_to_num(z)
            grm = z @ z.T / z.shape[1]
            k = kinship.loc[common, common].to_numpy(float)
            iu = np.triu_indices(len(common), 1)
            r = float(np.corrcoef(grm[iu], k[iu])[0, 1])
            add('kinship agreement', r > 0.2, f'relatedness from the adapter vs the dataset kinship: r {r:.2f} '
                                              f'over {len(common)} lines')
    t = result.get('traits')
    if t is not None:
        cols = t.get('columns') or {}
        n = len(t.get('lines') or [])
        same = all(len(v) == n for v in cols.values())
        filled = [c for c, v in cols.items() if sum(x is not None for x in v) >= 0.5 * max(n, 1)]
        overlap = len(set(t.get('lines') or []) & set(lines)) / max(len(set(t.get('lines') or [])), 1)
        add('traits', bool(cols) and same and bool(filled) and overlap >= 0.5,
            f'{len(cols)} trait columns over {n} rows ({len(filled)} at least half filled); '
            f'{overlap:.0%} of their line IDs are genotyped lines')
    return {'ok': all(c['ok'] for c in checks), 'checks': checks}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def onehot(codes, markers, labels=None):
    """Category codes (lines x markers, -1 missing) -> one 0/2 column per marker and category,
    kept when some lines carry the category and some do not. Returns (columns, x, kept marker index)."""
    nl = codes.shape[0]
    cats = range(int(codes.max()) + 1) if labels is None else range(len(labels))
    blocks, cols, keep = [], [], []
    for k in cats:
        has = codes == k
        n = has.sum(0)
        use = np.flatnonzero((n >= 2) & (n <= nl - 2))
        if not len(use):
            continue
        col = np.where(has[:, use], 2, 0).astype(np.int8)
        col[codes[:, use] < 0] = -1
        blocks.append(col)
        lab = labels[k] if labels is not None else k
        cols += [f'{markers[j]}|{lab}' for j in use]
        keep += list(use)
    x = np.hstack(blocks) if blocks else np.zeros((nl, 0), np.int8)
    return cols, x, np.asarray(keep, int)


def to_matrix(result):
    """An adapter's result as d2d's genotype table: (lines, columns, int8 lines x columns with
    dosages 0..ploidy and -1 missing, snp map). Polyploid dosages keep their range (a tetraploid's
    1 and 3 are different genotypes; the encoders standardise each marker); categories become
    one-hot 0/2 columns; founder probabilities become one column per founder, 2 x p rounded."""
    lines, markers, v, kind = [str(x) for x in result['lines']], [str(x) for x in result['markers']], result['values'], result['kind']
    chr_ = np.asarray(result.get('chr') or [0] * len(markers), dtype=object)
    pos = np.asarray(result.get('pos') or list(range(len(markers))), dtype=object)
    if kind == 'dosage':
        ploidy = int(result.get('ploidy') or 2)
        x = v.astype(float)
        miss = ~np.isfinite(x) | (x < 0)
        x = np.clip(np.round(np.where(miss, 0, x)), 0, ploidy).astype(np.int8)
        x[miss] = -1
        cols, keep = markers, np.arange(len(markers))
    elif kind == 'categorical':
        labels = sorted(set(np.unique(v)) - {''})
        lut = {c: i for i, c in enumerate(labels)}
        codes = np.vectorize(lambda s: lut.get(s, -1))(v).astype(np.int16)
        cols, x, keep = onehot(codes, markers, labels)
    else:
        p = v.astype(float)
        cats = [str(c) for c in result.get('categories') or range(p.shape[2])]
        blocks, cols, keep = [], [], []
        for k, c in enumerate(cats):
            col = np.round(2 * p[:, :, k])
            use = np.flatnonzero(np.nanstd(col, 0) > 0)
            block = np.where(np.isfinite(col[:, use]), col[:, use], -1).astype(np.int8)
            blocks.append(block)
            cols += [f'{markers[j]}|{c}' for j in use]
            keep += list(use)
        x = np.hstack(blocks) if blocks else np.zeros((len(lines), 0), np.int8)
        keep = np.asarray(keep, int)
    snp_map = pd.DataFrame({'snp': cols, 'chr': chr_[keep] if len(keep) else [], 'pos': pos[keep] if len(keep) else []})
    return lines, cols, x, snp_map
