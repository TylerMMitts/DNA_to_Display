# Test sources for d2d's genotype readers and encoder: each public genotype dataset in its
# native format, plus one placeholder image per line so intake (which needs images) runs.
# The placeholders are flat grey squares: these tests cover intake and genetics only, not
# image preparation or traits. Writes E:/D2D/d2d_sources/gsuite_<name>/.
#   uv run --offline --locked python code/session_scripts/build_genotype_suite.py
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path('E:/D2D/d2d_sources/genotype_formats')
OUT = Path('E:/D2D/d2d_sources')

SETS = {
    # name: (raw folder, files to copy, genotype file whose lines get images, lines are 'columns' or 'rows')
    'maizemagic': ('raw_MaizeMAGIC', ['maize_magic_geno.csv', 'maize_magic_foundergeno.csv', 'maize_magic_pheno.csv',
                                      'maize_magic_pmap.csv', 'maize_magic_crossinfo.csv', 'maize_magic.json'],
                   'maize_magic_geno.csv', 'columns'),
    'arabmagic': ('raw_ArabMAGIC', ['arabmagic_geno.csv', 'arabmagic_foundergeno.csv', 'arabmagic_pheno.csv',
                                    'arabmagic_pmap_tair9.csv', 'arabmagic_tair9.json'], 'arabmagic_geno.csv', 'columns'),
    'do_recla': ('raw_DO_Recla', ['recla_geno.csv', 'recla_foundergeno.csv', 'recla_pheno.csv', 'recla_covar.csv',
                                  'recla_pmap.csv', 'recla.json'], 'recla_geno.csv', 'columns'),
    'bxd': ('raw_BXD', ['bxd_geno.csv', 'bxd_pheno.csv', 'bxd_pmap.csv', 'bxd.json'], 'bxd_geno.csv', 'columns'),
    'cc': ('raw_CC', [f'cc_geno{c}.csv' for c in list(range(1, 20)) + ['X']] + ['cc_covar.csv', 'cc.json'],
           'cc_geno1.csv', 'columns'),
    'potato': ('raw_GWASpoly', ['new_potato_geno.csv', 'new_potato_pheno.csv'], 'new_potato_geno.csv', 'columns'),
}
NON_LINE_COLUMNS = {'marker', 'id', 'chrom', 'chr', 'bp', 'pos'}


def build(name, raw, files, geno, lines_in):
    dst = OUT / f'gsuite_{name}'
    if dst.exists():
        shutil.rmtree(dst)
    (dst / 'images').mkdir(parents=True)
    for f in files:
        shutil.copy2(RAW / raw / f, dst / f)
    head = pd.read_csv(RAW / raw / geno, comment='#', nrows=2)
    lines = [str(c) for c in head.columns if str(c).lower() not in NON_LINE_COLUMNS]
    grey = Image.fromarray(np.full((64, 64, 3), 128, np.uint8))
    for l in lines:
        grey.save(dst / 'images' / f"{l.replace('/', '_')}.png")
    print(f'{name}: {len(lines)} lines, files: {", ".join(files[:3])}{" ..." if len(files) > 3 else ""}')


if __name__ == '__main__':
    for n, args in SETS.items():
        build(n, *args)
