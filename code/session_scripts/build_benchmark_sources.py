# Source folders for running the segmentation benchmarks through d2d as ordinary datasets:
# E:/D2D/d2d_sources/bench_<name>/images/<stem>.<ext> and masks/<stem>.png (same stem), so
# d2d's intake finds the images (it skips paths containing "mask") and the mask check can
# import the masks as references. Images stay in their delivered format where d2d reads it
# (16-bit TIFF, RGBA PNG); EM slices and STARE's gzipped PPMs are written as PNG.
# Up to N images per dataset, chosen with a fixed seed.
#   uv run --offline --locked python code/session_scripts/build_benchmark_sources.py
import gzip
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

B = Path(r'E:/D2D/DNA_to_Display/dataset/segmentation_benchmarks')
OUT = Path(r'E:/D2D/d2d_sources')
N = 80
rng = np.random.default_rng(0)


def pick(paths, n=N):
    paths = sorted(paths)
    return [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]


def folder(name):
    root = OUT / f'bench_{name}'
    if root.exists():
        shutil.rmtree(root)
    (root / 'images').mkdir(parents=True)
    (root / 'masks').mkdir()
    return root


def save_labels(lab, path):
    Image.fromarray(np.asarray(lab).astype(np.uint16)).save(path)


# Fluorescence nuclei: instance labels from the label-coded masks (1 interior, 2 boundary).
r = folder('bbbc039')
for p in pick((B / 'bbbc039' / 'images').glob('*.tif')):
    lab = np.asarray(Image.open(B / 'bbbc039' / 'masks' / f'{p.stem}.png'))[..., 0]
    inst, _ = ndimage.label(lab == 1)
    inst = np.where((inst == 0) & (lab == 2), ndimage.grey_dilation(inst, size=3), inst)
    shutil.copy(p, r / 'images' / p.name)
    save_labels(inst, r / 'masks' / f'{p.stem}.png')

# H&E histology nuclei: binary masks; touching nuclei stay merged (as delivered).
r = folder('tnbc')
root = B / 'tnbc' / 'TNBC_dataset'
for p in sorted(root.glob('Slide_*/*.png')):
    shutil.copy(p, r / 'images' / p.name)
    gt = np.asarray(Image.open(root / p.parent.name.replace('Slide', 'GT') / p.name)) > 0
    save_labels(ndimage.label(gt)[0], r / 'masks' / f'{p.stem}.png')

# C. elegans, brightfield (w2): binary foreground of all worms.
r = folder('bbbc010')
root = B / 'bbbc010'
for f in pick((root / 'BBBC010_v1_foreground').glob('*_binary.png')):
    well = f.name.split('_')[0]
    img = next(root.glob(f'*_{well}_w2_*.tif'))
    shutil.copy(img, r / 'images' / img.name)
    gt = np.asarray(Image.open(f))
    gt = (gt[..., 0] if gt.ndim == 3 else gt) > 0
    save_labels(ndimage.label(gt)[0], r / 'masks' / f'{img.stem}.png')

# FIB-SEM hippocampus: slices of the test stack, mitochondria as connected regions.
r = folder('epfl_em')
im, gt = Image.open(B / 'epfl_em' / 'raw' / 'testing.tif'), Image.open(B / 'epfl_em' / 'raw' / 'testing_groundtruth.tif')
for i in np.linspace(0, im.n_frames - 1, N).round().astype(int):
    im.seek(i)
    gt.seek(i)
    Image.fromarray(np.asarray(im)).save(r / 'images' / f'slice{i:03d}.png')
    save_labels(ndimage.label(np.asarray(gt) > 0)[0], r / 'masks' / f'slice{i:03d}.png')

# Arabidopsis rosettes: 1 plant, 255 its boundary band (counted as plant).
r = folder('gmi_rosette')
root = B / 'gmi_rosette' / 'rosettes'
for p in pick((root / 'SegmentationClassRaw').glob('*.png')):
    shutil.copy(root / 'PNGImages' / p.name, r / 'images' / f'rosette_{p.stem}.png')
    m = np.asarray(Image.open(p))
    save_labels((m > 0).astype(np.uint16), r / 'masks' / f'rosette_{p.stem}.png')

# Retinal fundus: vessels (one observer, A. Hoover), all 20 labelled images.
r = folder('stare')
root = B / 'stare'
for p in sorted((root / 'labels').glob('*.ah.ppm.gz')):
    stem = p.name.split('.')[0]
    Image.open(gzip.open(root / 'images' / f'{stem}.ppm.gz')).convert('RGB').save(r / 'images' / f'{stem}.png')
    save_labels((np.asarray(Image.open(gzip.open(p))) > 0).astype(np.uint16), r / 'masks' / f'{stem}.png')

for d in sorted(OUT.glob('bench_*')):
    print(d.name, len(list((d / 'images').iterdir())), 'images', len(list((d / 'masks').iterdir())), 'masks')
