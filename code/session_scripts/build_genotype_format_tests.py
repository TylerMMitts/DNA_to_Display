# Two test datasets for d2d's genotype reading, made from the MexMAGIC founder codes:
#   test_wide_founders   images + founders_wide.csv: one row per line, one column per gene,
#                        values 1-8 (the founder each gene came from). Intake should recognise
#                        it as a founder-code matrix and one-hot encode it, with no agent.
#   test_founder_probs   images + genotypes/founder_probs.npz (lines x genes x 8 founder
#                        probabilities, as a MAGIC haplotype reconstruction gives), lines.txt,
#                        genes.tsv and the MEMA kinship matrix. No format intake reads: the
#                        agent has to write an adapter, which d2d verifies (spot checks, kinship).
# 3,000 genes; images hard-linked from the MexMAGIC source (no extra disk).
#   uv run --offline --locked python code/session_scripts/build_genotype_format_tests.py
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r'E:/D2D/d2d_sources/mexmagic')
OUT = Path(r'E:/D2D/d2d_sources')
KIN = Path(r'E:/D2D/DNA_to_Display/dataset/metadata/kinship_matrix.csv')
N_GENES = 3000
rng = np.random.default_rng(0)

long = pd.read_parquet(SRC / 'MEMA_gene_matrix.parquet')
print('long table', long.shape, list(long.columns))
long['ID'] = long['ID'].astype(str).str.replace('_TC$', '', regex=True)
genes = list(pd.unique(long['gene_model']))[:N_GENES]
sub = long[long['gene_model'].isin(genes)]
wide = sub.pivot_table(index='ID', columns='gene_model', values='value', aggfunc='first')[genes]
print('wide', wide.shape, 'values', sorted(pd.unique(wide.to_numpy().ravel()))[:10])


def images_into(root):
    (root / 'images').mkdir(parents=True)
    for p in sorted((SRC / 'images').iterdir()):
        try:
            os.link(p, root / 'images' / p.name)
        except OSError:
            shutil.copy(p, root / 'images' / p.name)


# 1. Wide founder codes.
r = OUT / 'test_wide_founders'
if r.exists():
    shutil.rmtree(r)
images_into(r)
wide.reset_index().rename(columns={'ID': 'line'}).to_csv(r / 'founders_wide.csv', index=False)

# 2. Founder probabilities in a NumPy archive (a format intake does not read).
r = OUT / 'test_founder_probs'
if r.exists():
    shutil.rmtree(r)
images_into(r)
(r / 'genotypes').mkdir()
codes = wide.to_numpy()
probs = np.zeros(codes.shape + (8,), np.float32)
for k in range(8):
    probs[:, :, k] = (codes == k + 1)
# Reconstruction uncertainty: 10% of calls spread 0.7 / 0.3 over the called founder and another.
unsure = rng.random(codes.shape) < 0.1
other = rng.integers(0, 8, codes.shape)
ii, jj = np.nonzero(unsure & np.isfinite(codes))
for i, j in zip(ii, jj):
    c = int(codes[i, j]) - 1
    o = int(other[i, j]) if int(other[i, j]) != c else (c + 1) % 8
    probs[i, j, c], probs[i, j, o] = 0.7, 0.3
probs[~np.isfinite(codes)] = np.nan
np.savez_compressed(r / 'genotypes' / 'founder_probs.npz', probs=probs)
(r / 'genotypes' / 'lines.txt').write_text('\n'.join(wide.index) + '\n')
pd.DataFrame({'gene': genes, 'order': range(len(genes))}).to_csv(r / 'genotypes' / 'genes.tsv', sep='\t', index=False)
shutil.copy(KIN, r / 'kinship_matrix.csv')
(r / 'README.txt').write_text('founder_probs.npz: array "probs", lines x genes x 8 founder probabilities '
                              '(founders 1-8 in order GOR, JAL, MUS, NAL, PAT, REV, TAB, ZAP). Row order = lines.txt, '
                              'column order = genes.tsv.\n')
for d in ('test_wide_founders', 'test_founder_probs'):
    print(d, sum(1 for _ in (OUT / d / 'images').iterdir()), 'images')
