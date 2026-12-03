# The genetic encoding stage: how the genotype matrix becomes the model's gene tokens.
#
# The trainer (code/widiv/train_widiv.py) offers three encodings:
#   pca       standardised dosages -> PCA to a variance target -> MLP -> 8 tokens.
#             Good for diverse panels where traits are spread over many loci.
#   windows   a few PCs for relatedness plus gated windows of neighbouring markers
#             (fixed size or LD blocks), so one locus of large effect keeps its own
#             signal instead of being averaged into a PC.
#   qtl_only  named columns read directly (standardised). For sparse designs such
#             as knockout panels (one gene per line), or very few markers.
#   hybrid    windows plus tokens from an out-of-fold genomic prediction of each
#             line's image (widiv_hybrid_encoding.py): aimed at one-image-per-line
#             datasets, where genotype tokens otherwise also carry the image's noise.
#
# Settings come from the data, not fixed defaults: the window size spans the LD decay
# (about 4 x the marker distance at which median r^2 falls below 0.1, 50-500), and the PCA
# variance target is the one cross-validation favours, stepped down when its PC count
# would exceed half the lines. When two encodings are close (or there are no traits),
# the decision can list them in `compare`: the training stage then trains each (an array
# job) and QC keeps the run whose genotype helps most on held-out lines.
#
# Analysis measures what decides between them: marker count, missingness, minor
# allele frequencies, sparsity (one non-zero column per line means a knockout or
# introgression design), LD decay, the PCA variance spectrum and, when traits
# exist, how well each encoding's features predict the traits in 5-fold
# cross-validation on the training lines (ridge regression: a cheap proxy for
# how much trait signal each encoding keeps).
import numpy as np
import pandas as pd

from ..project import write_json
from .base import NOTES, Stage, array, integer, number, obj, string

CV_FOLDS = 5
MAX_TRAITS = 8


def load_genotypes(ds):
    cache = ds.state_dir / 'genotypes.npz'
    src = ds.genotypes_path
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        c = np.load(cache, allow_pickle=False)
        return list(c['lines']), list(c['snps']), c['x']
    # One line at a time straight into int8, as the trainer reads it: pandas' parser runs out of
    # memory on a few million columns (1.7 million SNPs for 85 Arabidopsis accessions).
    import gzip
    lines, rows = [], []
    with gzip.open(src, 'rt') as f:
        snps = f.readline().rstrip(chr(13) + chr(10)).split(',')[1:]
        for text in f:
            name, rest = text.rstrip(chr(13) + chr(10)).split(',', 1)
            v = np.array(rest.split(','))
            v[np.isin(v, ('', 'NA', 'nan'))] = '-1'
            lines.append(name)
            rows.append(v.astype(np.float32).astype(np.int8))
    x = np.stack(rows) if rows else np.zeros((0, len(snps)), np.int8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, lines=np.array(lines), snps=np.array(snps), x=x)
    return lines, snps, x


def standardise(x):
    xf = x.astype(np.float32)
    miss = xf < 0
    xf[miss] = np.nan
    mean = np.nanmean(xf, axis=0)
    xf = np.where(miss, mean[None], xf)
    sd = xf.std(axis=0)
    keep = sd > 0
    return (xf[:, keep] - mean[keep]) / sd[keep], keep


def cv_r(features, y, folds=CV_FOLDS, seed=0):
    from sklearn.linear_model import RidgeCV
    ok = ~np.isnan(y)
    f, y = features[ok], y[ok]
    if len(y) < 30:
        return np.nan
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.empty(len(y))
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        m = RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(f[train], y[train])
        pred[test] = m.predict(f[test])
    return float(np.corrcoef(pred, y)[0, 1])



def _num(v, missing=np.nan):
    """A report number; NaN is stored as null in JSON and comes back as None."""
    return missing if v is None or (isinstance(v, float) and np.isnan(v)) else v

class Genetics(Stage):
    name = 'genetics'
    needs = ('intake',)
    effort = 'low'

    def analyze(self, ds):
        lines, snps, x = load_genotypes(ds)
        out = ds.stage_dir('genetics')
        out.mkdir(parents=True, exist_ok=True)
        n, p = x.shape
        miss = float((x < 0).mean())
        xf = np.where(x < 0, np.nan, x).astype(np.float32)
        ploidy = max(2, int(np.nanmax(xf))) if np.isfinite(xf).any() else 2   # polyploid dosages run 0..ploidy
        af = np.nanmean(xf, axis=0) / ploidy
        maf = np.minimum(af, 1 - af)
        nonzero_per_line = (x > 0).sum(axis=1)
        sparse = bool(np.median(nonzero_per_line) <= 3 and p > 20)
        z, keep = standardise(x)

        # PCA spectrum on the standardised matrix.
        k = int(min(n - 1, z.shape[1], 400))
        from sklearn.decomposition import PCA
        pca = PCA(n_components=k, svd_solver='randomized', random_state=0).fit(z)
        cum = np.cumsum(pca.explained_variance_ratio_)
        total = float(cum[-1])
        pcs_for = {f'{int(t * 100)}%': int(np.searchsorted(cum, t) + 1) if cum[-1] >= t else None
                   for t in (0.5, 0.8, 0.9, 0.95)}

        # LD decay: r^2 between markers a given number of positions apart.
        snp_map = pd.read_csv(ds.snp_map_path) if ds.snp_map_path.exists() else None
        ld = []
        rng = np.random.default_rng(0)
        for lag in (1, 2, 5, 10, 25, 50, 100):
            if lag >= z.shape[1]:
                break
            j = rng.choice(z.shape[1] - lag, size=min(1500, z.shape[1] - lag), replace=False)
            a, b = z[:, j], z[:, j + lag]
            r = (a * b).mean(axis=0)
            ld.append({'lag_markers': lag, 'median_r2': float(np.median(r ** 2))})

        window_size = tuned_window(ld)

        # Cross-validated prediction of traits from each encoding (training lines only).
        split = pd.read_csv(ds.split_path, dtype={'line': str, 'genotype': str}) if ds.split_path.exists() else None
        test = set(split.line[split.split_random == 'test'].astype(str)) if split is not None else set()
        traits = _line_traits(ds)
        cv = []
        if traits is not None:
            rows = [i for i, l in enumerate(lines) if l not in test and l in traits.index]
            if len(rows) >= 30:
                zt = z[rows]
                feats = {'all_markers': zt}
                pcs = pca.transform(zt)
                # Every target the rule can choose (it steps down to 50% when 80% would need more
                # PCs than half the lines), so the agent can see what a lower target costs.
                for lab, t in (('pca_50', 0.5), ('pca_80', 0.8), ('pca_90', 0.9), ('pca_95', 0.95)):
                    kk = pcs_for.get(f'{int(t * 100)}%') or pcs.shape[1]
                    feats[lab] = pcs[:, :kk]
                for w, lab in ((200, 'windows_200'), (window_size, 'windows_tuned')):
                    if zt.shape[1] >= 4 * w and lab not in feats:
                        wins = [zt[:, s:s + w].mean(axis=1) for s in range(0, zt.shape[1], w)]
                        feats[lab] = np.column_stack([pcs[:, :32]] + [np.column_stack(wins)])
                for trait in traits.columns[:MAX_TRAITS]:
                    y = traits.loc[[lines[i] for i in rows], trait].to_numpy(dtype=float)
                    cv.append({'trait': trait, **{k2: round(cv_r(f, y), 3) for k2, f in feats.items()}})
            pd.DataFrame(cv).to_csv(out / 'encoding_cv.csv', index=False)

        figs = _figures(out, cum, ld)
        return {
            'n_lines': n, 'n_markers': p, 'missing_rate': round(miss, 4),
            'maf_quantiles': {q: round(float(np.nanquantile(maf, q)), 3) for q in (0.1, 0.5, 0.9)},
            'monomorphic': int((~keep).sum()),
            'nonzero_columns_per_line_median': float(np.median(nonzero_per_line)),
            'sparse_design': sparse,
            'pca_variance_captured_by_400': round(total, 3), 'pcs_for_variance': pcs_for,
            'ld_decay': ld, 'window_size_tuned': window_size,
            'images_per_line': _images_per_line(ds), 'has_positions': bool(snp_map is not None and snp_map['pos'].nunique() > 1
                                                  and (snp_map['chr'] != 0).any()),
            'trait_cv': cv,
            '_figures': figs,
        }

    def needs_agent(self, ds, report, default):
        if report['sparse_design'] or report['n_markers'] <= 500:
            return False, 'sparse or very small marker set: the encoding is clear'
        cv = report['trait_cv']
        if cv:
            gap = np.nanmean([_num(c.get('windows_200')) - max(_num(c.get('pca_80'), -1), _num(c.get('pca_95'), -1))
                              for c in cv])
            if not np.isnan(gap) and abs(gap) > 0.05:
                return False, f'cross-validation clearly favours one encoding (gap {gap:+.2f})'
        return True, 'the encodings are close or there are no traits to compare them on'

    def digest(self, ds, report):
        return {k: v for k, v in report.items() if not k.startswith('_')}

    def schema(self, ds, report):
        return obj({
            'encoding': string(enum=['pca', 'windows', 'hybrid', 'qtl_only']),
            'compare': array(string(enum=['pca', 'windows', 'hybrid']),
                             'Encodings to train side by side (an array job) when the evidence cannot separate '
                             'them; QC keeps the run whose genotype helps most on held-out lines. [] to train '
                             'only `encoding`.'),
            'pca_variance': number('PCA variance target, e.g. 0.8 or 0.95 (pca; also the relatedness '
                                   'PCs of windows).'),
            'window_size': integer('Markers per window (windows, fixed windows).'),
            'window_pcs': integer('Relatedness PCs alongside the windows.'),
            'window_sparsity': number('Gate sparsity penalty, e.g. 1e-6.'),
            'window_ld_r2': number('0 for fixed windows; e.g. 0.5 for LD-block windows (needs marker '
                                   'positions).'),
            'notes': NOTES,
        })

    def default_decision(self, ds, report):
        base = {'pca_variance': 0.95, 'window_size': int(report.get('window_size_tuned') or 200), 'window_pcs': 32,
                'window_sparsity': 1e-6, 'window_ld_r2': 0.0, 'compare': []}
        one_image = (report.get('images_per_line') or 2) < 1.5 and report['n_lines'] >= 500
        if report['sparse_design'] or report['n_markers'] <= 500:
            return dict(base, encoding='qtl_only',
                        notes='Each line differs at only a few columns (or there are few markers), so '
                              'every column is read directly instead of through a PCA.')
        cv = report['trait_cv']
        if cv:
            win = np.nanmean([max(_num(c.get('windows_200'), -1), _num(c.get('windows_tuned'), -1)) for c in cv])
            p80 = np.nanmean([_num(c.get('pca_80')) for c in cv])
            p95 = np.nanmean([_num(c.get('pca_95')) for c in cv])
            allm = np.nanmean([_num(c.get('all_markers')) for c in cv])
            target = pca_target(report, 0.8 if p80 >= allm - 0.02 else 0.95)
            # Ridge on encoded features is only a proxy: on the RIL it favoured PCA by 0.05 r, yet the
            # trained windows model was clearly better (0.81 vs PCA). Within 0.10, training decides.
            close = not np.isnan(win) and abs(win - max(p80, p95)) <= 0.10
            compare = (['pca', 'windows'] + (['hybrid'] if one_image else [])) if close else []
            if not np.isnan(win) and win > max(p80, p95) + 0.03:
                return dict(base, encoding='windows', pca_variance=target, compare=compare,
                            notes=f'Windows ({base["window_size"]} markers, from the LD decay) predict traits better '
                                  f'in cross-validation (r {win:.2f} vs PCA {max(p80, p95):.2f}).'
                                  + (' Close enough that PCA is trained alongside.' if compare else ''))
            return dict(base, encoding='pca', pca_variance=target, compare=compare,
                        notes=f'PCA at {target:.0%} variance keeps the trait signal (r {max(p80, p95):.2f}, '
                              f'all markers {allm:.2f}).' + (' Windows are close and trained alongside.' if compare else ''))
        strong_ld = report['ld_decay'] and report['ld_decay'][0]['median_r2'] > 0.5
        compare = ['pca', 'windows'] + (['hybrid'] if one_image else [])
        if strong_ld and report['n_markers'] > 20000:
            return dict(base, encoding='windows', window_ld_r2=0.5 if report['has_positions'] else 0.0,
                        pca_variance=pca_target(report, 0.9), compare=compare,
                        notes='Many markers in strong LD and no traits to compare on: LD-block windows, with PCA '
                              'trained alongside so the held-out result decides.')
        return dict(base, encoding='pca', pca_variance=pca_target(report, 0.9), compare=compare,
                    notes='No traits to compare encodings on: PCA as the default, with windows trained alongside '
                          'so the held-out result decides.')

    def prompt(self, ds, report):
        return ('Choose the genetic encoding for the diffusion model from the genotype statistics '
                'and, when present, the cross-validated trait prediction of each encoding.')

    def apply(self, ds, d):
        env = encoding_env(d, d['encoding'])
        compare = [e for e in dict.fromkeys(d.get('compare') or []) if e != 'qtl_only']
        if compare and d['encoding'] not in compare:
            compare = [d['encoding']] + compare
        if d['encoding'] == 'qtl_only':
            # Every column is read directly: list them as the "QTL" table.
            _, snps, _ = load_genotypes(ds)
            cols = ds.genetic_dir / 'encoder_columns.csv'
            pd.DataFrame({'snp': snps}).to_csv(cols, index=False)
            env['WIDIV_QTL_TABLE'] = str(cols.relative_to(ds.root)).replace('\\', '/')
        ds.update_config(genetics={'encoding': d['encoding'], 'env': env,
                                   'compare': [{'encoding': e, 'env': encoding_env(d, e)} for e in compare]},
                         pipeline={'pca_variance': d['pca_variance']})
        return {'summary': f"encoding {d['encoding']}" + (f"; training compares {', '.join(compare)}" if compare else ''),
                'env': env, 'compare': compare}


def tuned_window(ld):
    """Markers per window: about 4 x the distance at which median r^2 falls below 0.1, so a
    window spans a stretch of linked markers; 50-500 markers."""
    span = next((r['lag_markers'] for r in ld if r['median_r2'] < 0.1), ld[-1]['lag_markers'] * 2 if ld else 50)
    return int(np.clip(round(4 * span / 10) * 10, 50, 500))


def pca_target(report, target):
    """A PCA variance target that does not need more PCs than half the lines (more would let
    the encoder name each line rather than describe it)."""
    pcs = report.get('pcs_for_variance') or {}
    capped = None
    for t in [x for x in (0.95, 0.9, 0.8, 0.5) if x <= target]:
        k = pcs.get(f'{int(t * 100)}%')
        if k is not None and k <= 0.5 * report['n_lines']:
            capped = t
            break
    if capped is None:
        return min(target, 0.8)
    # The cap guards against memorising lines, which cross-validation cannot see; but a capped
    # target that loses the trait signal is worse (GLO-Roots: 50% r -0.03, 80% r 0.17). Then the
    # requested target is kept, as the agents chose when they saw the numbers.
    cv = report.get('trait_cv') or []
    if capped < target and cv:
        def mean_r(col):
            v = [c[col] for c in cv if c.get(col) is not None]
            return float(np.mean(v)) if v else None
        lo = mean_r(f'pca_{int(capped * 100)}')
        scored = [(mean_r(f'pca_{int(t * 100)}'), t) for t in (0.8, 0.9, 0.95) if capped < t <= target]
        scored = [(r, t) for r, t in scored if r is not None]
        if lo is not None and scored:
            r_best, t_best = max(scored)
            if r_best - lo > 0.05:
                return t_best
    return capped


def encoding_env(d, encoding):
    """The trainer's environment for one encoding, from the decision's settings."""
    env = {'WIDIV_SNP_ENCODING': encoding}
    if encoding in ('pca', 'windows', 'hybrid'):
        env['WIDIV_PCA_VARIANCE'] = str(d['pca_variance'])
    if encoding in ('windows', 'hybrid'):
        env.update(WIDIV_WINDOW_SIZE=str(d['window_size']), WIDIV_WINDOW_PCS=str(d['window_pcs']),
                   WIDIV_WINDOW_SPARSITY=str(d['window_sparsity']))
        if d.get('window_ld_r2'):
            env['WIDIV_WINDOW_LD_R2'] = str(d['window_ld_r2'])
    if encoding == 'hybrid':
        env.update(WIDIV_HYBRID_SUMMARY_PCS='256', WIDIV_HYBRID_WINDOW_DROPOUT='0.5')
    return env


def _images_per_line(ds):
    try:
        meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
        return float(meta.groupby('genotype').size().mean())
    except Exception:  # noqa: BLE001
        return None


def _line_traits(ds):
    """Line means of the traits to compare encodings on: imported, else measured."""
    if ds.traits_path.exists():
        t = pd.read_csv(ds.traits_path)
        t['line'] = t['line'].astype(str)
        cols = [c for c in t.columns if c not in ('line', 'image_id') and pd.api.types.is_numeric_dtype(t[c])]   # not an ID column carried along
        return t.groupby('line')[cols].mean() if cols else None
    measured = ds.results_dir / 'traits' / 'real_line_means.csv'
    if measured.exists():
        m = pd.read_csv(measured, index_col=0)
        m.index = m.index.astype(str)
        return m
    return None


def _figures(out, cum, ld):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), dpi=110)
    ax[0].plot(np.arange(1, len(cum) + 1), cum, color='#c98a00')
    for t in (0.8, 0.95):
        ax[0].axhline(t, color='0.7', lw=0.8, ls='--')
    ax[0].set_xlabel('principal components'); ax[0].set_ylabel('variance explained')
    ax[0].set_title('PCA spectrum')
    if ld:
        ax[1].plot([r['lag_markers'] for r in ld], [r['median_r2'] for r in ld], 'o-', color='#2f5bd3')
        ax[1].set_xscale('log')
    ax[1].set_xlabel('markers apart'); ax[1].set_ylabel('median r$^2$'); ax[1].set_title('LD decay')
    fig.tight_layout()
    path = out / 'genetics.png'
    fig.savefig(path)
    plt.close(fig)
    return {'genetics': str(path)}
