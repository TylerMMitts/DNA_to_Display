# Test sources for genotype formats d2d can only read through an agent-written adapter:
# R data files (BGLR, adegenet) and the 1001 Genomes HDF5 SNP matrix. Each source holds the
# file as published plus one flat grey placeholder image per line (intake needs images), except
# GLO-Roots, which keeps its real root images. Writes E:/D2D/d2d_sources/gsuite_<name>/.
#   uv run --offline --locked python code/session_scripts/build_rdata_hdf5_sources.py
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import rdata
from PIL import Image

RAW = Path('E:/D2D/d2d_sources/genotype_formats')
OUT = Path('E:/D2D/d2d_sources')
GREY = Image.fromarray(np.full((64, 64, 3), 128, np.uint8))


def fresh(name):
    d = OUT / f'gsuite_{name}'
    if d.exists():
        shutil.rmtree(d)
    (d / 'images').mkdir(parents=True)
    return d


def images(d, ids):
    for i in ids:
        GREY.save(d / 'images' / f'{i}.png')


def link(a, b):
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


if __name__ == '__main__':
    bglr = RAW / 'raw_BGLR' / 'BGLR' / 'data'
    # Wheat: X has no row names; the line IDs are the row names of Y and A (same order).
    w = rdata.read_rda(bglr / 'wheat.RData')
    d = fresh('wheat')
    shutil.copy2(bglr / 'wheat.RData', d / 'wheat.RData')
    images(d, [str(x) for x in w['wheat.Y'].coords['dim_0'].values])
    m = rdata.read_rda(bglr / 'mice.RData')
    d = fresh('mice_bglr')
    shutil.copy2(bglr / 'mice.RData', d / 'mice.RData')
    images(d, [str(x) for x in m['mice.X'].coords['dim_0'].values])
    ade = RAW / 'raw_adegenet' / 'adegenet' / 'data'
    for name in ('nancycats', 'microbov', 'H3N2'):
        o = rdata.read_rda(ade / f'{name}.rda')[name]
        d = fresh(name.lower())
        shutil.copy2(ade / f'{name}.rda', d / f'{name}.rda')
        images(d, [str(x) for x in o.tab.coords['dim_0'].values])
    # GLO-Roots root images with the 1001 Genomes imputed SNP matrix (HDF5) instead of VCFs.
    h5dir = Path('E:/D2D/d2d_sources/arabidopsis_1001/hdf5')
    if not (h5dir / '1001_SNP_MATRIX').exists():
        with tarfile.open(h5dir / '1001_SNP_MATRIX.tar.gz') as t:
            for member in t.getmembers():       # plain files and folders only, inside h5dir
                target = (h5dir / member.name).resolve()
                if (member.isfile() or member.isdir()) and str(target).startswith(str(h5dir.resolve())):
                    t.extract(member, h5dir)
    src = Path('E:/D2D/d2d_sources/gsuite_gloroots')
    d = OUT / 'gsuite_gloroots_h5'
    if d.exists():
        shutil.rmtree(d)
    (d / 'images').mkdir(parents=True)
    for p in (src / 'images').iterdir():
        link(p, d / 'images' / p.name)
    shutil.copy2(src / 'rhizotrons.csv', d / 'rhizotrons.csv')
    (d / 'genotypes_1001G').mkdir()
    for f in ('imputed_snps_binary.hdf5', 'kinship_ibs_mac5.hdf5', 'README'):
        link(h5dir / '1001_SNP_MATRIX' / f, d / 'genotypes_1001G' / f)
    for name in ('wheat', 'mice_bglr', 'nancycats', 'microbov', 'h3n2', 'gloroots_h5'):
        n = len(list((OUT / f'gsuite_{name}' / 'images').iterdir()))
        print(f'gsuite_{name}: {n} images')
