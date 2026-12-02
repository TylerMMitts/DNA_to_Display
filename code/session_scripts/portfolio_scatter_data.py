# Portfolio page: the poster scatter as data (same lines, truth, GBLUP and r values).
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from ril_common import OUT, load_tables
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from widiv_paths import WIDIV_GENOTYPE_CACHE, WIDIV_GENOTYPES, WIDIV_RESULTS_DIR
from widiv_snp_encoding import load_widiv_genotypes

GOLD, BLACK, GREY, MUTED = '#F1B82D', '#111111', '#A7A9AC', '#555555'
T = ['mx_n', 'mx_diam_um', 'stele_diam_um', 'cortex_width_um', 'mcs_layers', 'rca_pct']
NAME = {'stele_diam_um': 'Stele diameter', 'mx_n': 'Metaxylem number', 'mx_diam_um': 'Metaxylem diameter',
        'cortex_width_um': 'Cortex width', 'rca_pct': 'Aerenchyma', 'mcs_layers': 'Sclerenchyma'}
CSVNAME = {'stele_diam_um': 'Stele diameter', 'mx_n': 'Metaxylem number', 'mx_diam_um': 'Metaxylem diameter',
           'cortex_width_um': 'Cortex width', 'rca_pct': 'Aerenchyma (RCA)', 'mcs_layers': 'Sclerenchyma (MCS)'}
UNIT = {'stele_diam_um': 'µm', 'mx_n': 'vessels', 'mx_diam_um': 'µm', 'cortex_width_um': 'µm', 'rca_pct': 'liability',
        'mcs_layers': 'liability'}
meta, split = load_tables()
val = pd.read_csv(OUT / 'validation_lines.csv').genotype.tolist()
tr = sorted(g for g in meta.index if g not in set(val))
G = pd.read_csv('E:/D2D/DNA_to_Display/dataset/ril_v5/genetic/answer_key_ril_v5/genetic_values.csv').set_index('line')
P = pd.read_csv(WIDIV_RESULTS_DIR / 'figures' / 'best_model_scatter_points_8valid.csv')

# GBLUP exactly as for the doc (kernel ridge on trained lines' observed phenotypes).
lines, snps, dosage = load_widiv_genotypes(WIDIV_GENOTYPES, WIDIV_GENOTYPE_CACHE)
row_of = {g: i for i, g in enumerate(lines)}
X = dosage[[row_of[g] for g in tr + val]].astype(np.float64)
Z = (X - X[:len(tr)].mean(0)) / (X[:len(tr)].std(0) + 1e-6)
K = Z @ Z.T / Z.shape[1]
lam = pd.read_csv(OUT / 'gblup_baseline.csv').set_index('trait')['lambda']

import json
z = lambda v: (v - v.mean()) / v.std()
out = []
for t in T:
    y = meta.loc[tr, t].to_numpy(float)
    a = np.linalg.solve(K[:len(tr), :len(tr)] + lam[t] * np.eye(len(tr)), y - y.mean())
    gb = pd.Series(y.mean() + K[len(tr):, :len(tr)] @ a, index=val)
    p = P[P.trait == CSVNAME[t]].set_index('line').reindex(val).dropna()
    g = G.loc[p.index, f'g_{t}']
    zg, zb = z(p.generated_mean), z(gb.loc[p.index])
    out.append({'trait': NAME[t], 'unit': UNIT[t], 'n_lines': len(p),
                'r_generated': round(float(np.corrcoef(p.generated_mean, g)[0, 1]), 3),
                'r_gblup': round(float(np.corrcoef(gb.loc[p.index], g)[0, 1]), 3),
                'points': [{'line': l, 'true': round(float(g[l]), 3), 'generated_z': round(float(zg[l]), 3),
                            'gblup_z': round(float(zb[l]), 3)} for l in p.index]})
dst = Path(r'E:/D2D/DNA_to_Display/presentation/portfolio_page/assets/data'); dst.mkdir(parents=True, exist_ok=True)
(dst / 'accuracy_scatter.json').write_text(json.dumps({'note': 'RIL v5 simulated population, 198 validation lines never '
    'used in training; y values standardised so both predictors share an axis', 'traits': out}))
print([(o['trait'], o['r_generated'], o['r_gblup']) for o in out])
