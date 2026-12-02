# GLO-Roots (LaRue, Lindner et al. 2022, eLife; zenodo 5709166) as a d2d test source with
# genotypes from the 1001 Genomes per-accession VCFs: images + a rhizotron table + trait table
# + a folder of single-sample VCFs, laid out as a lab would hand it over.
# One image per rhizotron, its last time point (the full plant; earlier time points of the same
# root are near duplicates). Files are hard-linked, so the source takes no extra space.
#   uv run --offline --locked python code/session_scripts/build_gloroots_source.py
import os
import shutil
from pathlib import Path

import pandas as pd

RAW = Path('E:/D2D/d2d_sources/gloroots')
VCF = Path('E:/D2D/d2d_sources/arabidopsis_1001/vcf_per_accession')
OUT = Path('E:/D2D/d2d_sources/gsuite_gloroots')


def link(a, b):
    b.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


if __name__ == '__main__':
    if OUT.exists():
        shutil.rmtree(OUT)
    r = pd.read_csv(RAW / 'raw' / 'diversity-rhizotrons.csv')
    r['hours'] = pd.to_numeric(r['hours'], errors='coerce')
    last = r.sort_values('hours').groupby('barcode').tail(1)
    files = {p.name: p for p in (RAW / 'images').rglob('*.tif')}
    last = last[last.image.isin(files)]
    for name in last.image:
        link(files[name], OUT / 'images' / name)
    last.to_csv(OUT / 'rhizotrons.csv', index=False)
    shutil.copy2(RAW / 'raw' / 'diversity-calculated_traits.csv', OUT / 'calculated_traits.csv')
    for v in VCF.glob('*.vcf.gz'):
        link(v, OUT / 'genotypes_1001G' / v.name)
    print(f'{len(last)} images (last time point of each rhizotron), {last.accession.nunique()} accessions, '
          f'{len(list(VCF.glob("*.vcf.gz")))} VCFs')
