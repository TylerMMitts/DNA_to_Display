# The segmentation zoo: specialist and general segmenters d2d can measure traits with, how it
# picks one per structure, and the few-shot fallback when none is good enough.
#
#   1. route      SigLIP2 (image-text matching) says what kind of image a dataset holds; the
#                 traits agent sees its guess and confirms or corrects it.
#   2. candidates the installed models that apply to that image type, plus d2d's generic recipe
#                 and the few-shot model.
#   3. score      on the dataset's references (hand annotations or the dataset's own masks,
#                 mask_check.py): IoU for regions, F1 of found/real for instance structures.
#   4. choose     the best per structure goes into the traits recipe (recipe['zoo']); measure.py
#                 then measures that structure with that model, on real and generated images.
#   5. few-shot   DINOv2 patch features + logistic regression, fitted on the references; scored
#                 by 2-fold cross-validation like any other candidate.
#
# Structures are named like the recipe's own: 'subject' (outline), 'inner' (the inner region),
# and instance structures ('vessels', 'cells', ...). Every model writes its weights under
# models/segmentation_zoo (set in d2d/__init__.py). Models whose packages conflict with this
# environment run in their own environment under models/segmentation_zoo/envs (isolated) or
# need a manual step (manual); both are listed with how to install them.
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import ZOO_DIR

IMAGE_TYPES = {
    'cells or nuclei (microscopy)': 'a fluorescence microscope image of cells and nuclei',
    'tissue section (histology)': 'a stained histology tissue section',
    'plant root cross-section': 'a microscope image of a plant root cross-section showing cortex, stele and xylem vessels',
    'whole root system': 'a scan of a whole plant root system with many thin branching roots',
    'whole plant or leaves': 'a photo of a plant with leaves',
    'seed, grain or kernel': 'a photo of a single seed or grain kernel',
    'whole animal X-ray or CT': 'an X-ray image of a whole animal skeleton',
    'insect or small organism': 'a photo of an insect',
    'worm, larva or whole small organism (microscopy)': 'a microscope image of whole worms or larvae',
    'retina or eye (fundus photo)': 'a retinal fundus photograph of the back of the eye with blood vessels',
    'electron microscopy': 'an electron microscope image',
}
ANY = '*'

# name: what it is, which image types, which structures (region or instances), size, source,
# licence, how it is installed. 'in_env' models run inside d2d; the others are listed with the
# step that makes them available.
MODELS = {
    'generic': dict(label="d2d's generic recipe (thresholds, Otsu, local contrast)", image_types=ANY,
                    structures={'subject': 'region', 'inner': 'region'}, size_gb=0, install='builtin', licence='-'),
    'root_yolo': dict(label='Root cross-section segmenter (YOLOv8, this project, validated on MexMAGIC)',
                      image_types=['plant root cross-section'],
                      structures={'subject': 'region', 'inner': 'region', 'vessels': 'instances'},
                      size_gb=0.007, install='in_env', licence='project', source='models/feature_segmentation'),
    'cellpose_sam': dict(label='Cellpose-SAM (cpsam), with CLAHE contrast correction',
                         image_types=['cells or nuclei (microscopy)', 'tissue section (histology)',
                                      'plant root cross-section', 'electron microscopy'],
                         structures={'cells': 'instances'}, size_gb=1.23, install='in_env', licence='BSD-3',
                         source='cellpose (PyPI) + cpsam weights'),
    'sam2_center': dict(label='SAM 2.1 base, prompted at the subject centre', image_types=ANY,
                        structures={'inner': 'region', 'subject': 'region'}, size_gb=0.16, install='in_env',
                        licence='Apache-2.0', source='Ultralytics release sam2.1_b.pt'),
    'fewshot_dinov2': dict(label='Few-shot: DINOv2-small features + logistic regression on your references',
                           image_types=ANY, structures={'subject': 'region', 'inner': 'region'}, size_gb=0.09,
                           install='in_env', licence='Apache-2.0', source='facebook/dinov2-small (Hugging Face)'),
    # Extended tier: their packages conflict with this environment (they pin other numpy/torch
    # versions) or need a manual step. Listed so d2d can say what would apply and how to add it.
    'sam3': dict(label='SAM 3.1, text-prompted ("vessel", "femur")', image_types=ANY, structures={},
                 size_gb=3.4, install='manual', licence="Meta SAM licence (accept on Hugging Face)",
                 how='Accept the licence at huggingface.co/facebook/sam3, run `hf auth login`, then '
                     'python -m d2d.zoo install sam3'),
    'micro_sam': dict(label='micro-SAM 2, automatic instances (SAM 2.1 tuned for microscopy, hvit_t_cells)',
                      image_types=['cells or nuclei (microscopy)', 'electron microscopy', 'tissue section (histology)',
                                   'plant root cross-section'],
                      structures={'cells': 'instances'}, size_gb=0.4, install='isolated', licence='MIT',
                      packages=['micro_sam==2.0.1'], args=['hvit_t_cells'],
                      how='python -m d2d.zoo install micro_sam (its own environment under models/segmentation_zoo/envs)'),
    'omnipose': dict(label='Omnipose (bacteria, elongated cells)', image_types=['cells or nuclei (microscopy)'],
                     structures={'cells': 'instances'}, size_gb=0.03, install='isolated', licence='BSD-3',
                     packages=['omnipose==1.1.4'], args=['bact_phase_omni'],
                     # Windows: dbscan 1.x has no wheel (needs a C++ compiler); omnipose 1.1.4 needs the
                     # older tifffile and ncolor APIs.
                     overrides=['dbscan==0.0.12', 'tifffile<2025', 'ncolor==1.5.3'],
                     how='python -m d2d.zoo install omnipose'),
    'hovernet': dict(label='HoVer-Net (TIAToolbox, PanNuke): nuclei in H&E', image_types=['tissue section (histology)'],
                     structures={'nuclei': 'instances'}, size_gb=0.15, install='isolated', licence='TIAToolbox BSD-3; PanNuke weights CC BY-NC-SA',
                     packages=['tiatoolbox==2.1.0'], args=[], clahe=False,     # needs the stain colours
                     how='python -m d2d.zoo install hovernet'),
    'mitonet': dict(label='MitoNet (empanada): mitochondria in EM', image_types=['electron microscopy'],
                    structures={}, size_gb=0.1, install='manual', licence='BSD-3',
                    how='napari plugin empanada-napari (empanada pins numpy 1.22, Python 3.10 only)'),
    'cellvit_256': dict(label='CellViT-256: nuclei in H&E histology', image_types=['tissue section (histology)'],
                        structures={}, size_gb=0.2, install='manual', licence='check repository',
                        how="weights only from the authors' Google Drive; HoVer-Net covers the same task"),
    'plantseg': dict(label='PlantSeg: plant cells in confocal stacks', image_types=['tissue section (histology)',
                                                                                     'cells or nuclei (microscopy)'],
                     structures={}, size_gb=0.3, install='manual', licence='MIT',
                     how='conda only (conda install -c conda-forge plantseg) or its models from bioimage.io'),
    'aimos': dict(label='AIMOS: mouse organs and skeleton in micro-CT', image_types=['whole animal X-ray or CT'],
                  structures={}, size_gb=0.1, install='manual', licence='check repository',
                  how='3D micro-CT volumes only; code and models from the authors\' GitHub'),
    'dl_rootanatomy': dict(label='DL-RootAnatomy: rice root, stele, late metaxylem (boxes)',
                           image_types=['plant root cross-section'], structures={}, size_gb=0.16, install='manual',
                           licence='check repository', how='rootanatomy.org / GitHub; older TensorFlow model'),
}


ENVS = Path(os.environ['D2D_ZOO_ENVS']) if os.environ.get('D2D_ZOO_ENVS') else ZOO_DIR / 'envs'
RUNNERS = Path(__file__).resolve().parent / 'zoo_runners'
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'


def env_python(name):
    return ENVS / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def available(name):
    m = MODELS[name]
    if m['install'] == 'builtin':
        return True
    if m['install'] == 'isolated':
        return env_python(name).exists() and (ENVS / name / '.d2d_ok').exists()
    if m['install'] != 'in_env':
        return False
    try:
        if name == 'root_yolo':
            from .project import PROJECT_ROOT
            return (PROJECT_ROOT / 'models' / 'feature_segmentation' / 'feature_segmentation_best.pt').exists()
        if name == 'cellpose_sam':
            import cellpose  # noqa: F401
            return True
        if name == 'sam2_center':
            import ultralytics  # noqa: F401
            return (ZOO_DIR / 'sam2.1_b.pt').exists()
        if name == 'fewshot_dinov2':
            import transformers  # noqa: F401
            import sklearn  # noqa: F401
            return _hub_has('facebook/dinov2-small')
    except ImportError:
        return False
    return False


def _hub_has(repo):
    snaps = ZOO_DIR / 'huggingface' / 'hub' / f"models--{repo.replace('/', '--')}" / 'snapshots'
    return snaps.exists() and any(snaps.rglob('*.safetensors'))


def catalogue():
    return [{'name': n, **{k: v for k, v in m.items() if k != 'image_types'},
             'image_types': m['image_types'] if m['image_types'] != ANY else ['any'], 'available': available(n)}
            for n, m in MODELS.items()]


# ---- loading (once per process) ---------------------------------------------------------------
_cache = {}


def _device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _cellpose():
    if 'cp' not in _cache:
        from cellpose import models
        _cache['cp'] = models.CellposeModel(gpu=_device() == 'cuda')
    return _cache['cp']


def _sam():
    if 'sam' not in _cache:
        from ultralytics import SAM
        _cache['sam'] = SAM(str(ZOO_DIR / 'sam2.1_b.pt'))
    return _cache['sam']


def _yolo():
    if 'yolo' not in _cache:
        import sys
        from .project import PROJECT_ROOT
        sys.path.insert(0, str(PROJECT_ROOT / 'code'))
        from ultralytics import YOLO
        from feature_segmentation.evaluation.reconstruction_fidelity_test import segment
        _cache['yolo'] = (YOLO(str(PROJECT_ROOT / 'models' / 'feature_segmentation' / 'feature_segmentation_best.pt')), segment)
    return _cache['yolo']


def _dinov2():
    if 'dino' not in _cache:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        local = _hub_has('facebook/dinov2-small')
        proc = AutoImageProcessor.from_pretrained('facebook/dinov2-small', local_files_only=local)
        model = AutoModel.from_pretrained('facebook/dinov2-small', local_files_only=local).eval().to(_device())
        _cache['dino'] = (proc, model, torch)
    return _cache['dino']


def _siglip():
    if 'siglip' not in _cache:
        import torch
        from transformers import AutoModel, AutoProcessor
        name = 'google/siglip2-base-patch16-224'
        local = _hub_has(name)
        _cache['siglip'] = (AutoProcessor.from_pretrained(name, local_files_only=local),
                            AutoModel.from_pretrained(name, local_files_only=local).eval().to(_device()), torch)
    return _cache['siglip']


# ---- 1. route ---------------------------------------------------------------------------------
def route(paths):
    """Mean SigLIP2 match of each image type over the given images, best first."""
    proc, model, torch = _siglip()
    texts = list(IMAGE_TYPES.values())
    probs = []
    for p in paths:
        img = Image.open(p).convert('RGB')
        inp = proc(text=texts, images=img, padding='max_length', max_length=64, return_tensors='pt').to(_device())
        with torch.no_grad():
            probs.append(torch.sigmoid(model(**inp).logits_per_image)[0].cpu().numpy())
    p = np.mean(probs, 0)
    votes = np.bincount(np.argmax(probs, 1), minlength=len(texts)) / len(probs)
    order = np.argsort(-votes - p * 1e-3)
    keys = list(IMAGE_TYPES)
    return [{'image_type': keys[i], 'votes': float(votes[i]), 'mean_match': float(p[i])} for i in order]


def candidates(image_type, structure, any_type=False):
    """Installed models that apply to this image type and produce this structure (or, for an
    instance structure, any instance output). With any_type (references exist, so scoring
    decides), every installed model competes: a wrong image-type guess must not hide the
    right model."""
    out = []
    for name, m in MODELS.items():
        if not available(name) or name == 'generic':
            continue
        types = m['image_types']
        if not any_type and types != ANY and image_type not in types:
            continue
        kinds = m['structures']
        if structure in kinds or (structure not in ('subject', 'inner') and 'instances' in kinds.values()):
            out.append(name)
    return out


# ---- 2. segment ------------------------------------------------------------------------------
def _clahe(img):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    c = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    return np.repeat(c[..., None], 3, -1)


def segment(name, img, structure, fewshot=None):
    """One structure of one image (uint8 RGB) with one model: a bool mask (region) or an int
    label image (instances)."""
    from .measure import subject as subject_mask
    h, w = img.shape[:2]
    if MODELS[name]['install'] == 'isolated':
        return segment_batch(name, [img])[0]
    if name == 'cellpose_sam':
        big = np.asarray(Image.fromarray(_clahe(img)).resize((max(512, w), max(512, h)), Image.LANCZOS))
        lab, _, _ = _cellpose().eval(big)
        return np.asarray(Image.fromarray(lab.astype(np.int32)).resize((w, h), Image.NEAREST))
    if name == 'root_yolo':
        model, seg_fn = _yolo()
        a = img.astype(np.float32) / 255
        m = subject_mask(a, 0.06)
        crop, (y0, x0, side) = _square_crop(img, m)
        _, masks = seg_fn(model, np.asarray(Image.fromarray(crop).resize((512, 512), Image.LANCZOS)), 0.25, _device(), 4, 2)
        cls = {'subject': 0, 'inner': 1, 'vessels': 2}.get(structure, 2)
        parts = masks.get(cls, [])
        if structure in ('subject', 'inner'):
            u = np.zeros((512, 512), bool)
            for p in parts:
                u |= np.asarray(p, bool)
            return _uncrop(u, (h, w), y0, x0, side)
        lab = np.zeros((512, 512), np.int32)
        for i, p in enumerate(parts, start=1):
            lab[np.asarray(p, bool)] = i
        return _uncrop(lab, (h, w), y0, x0, side)
    if name == 'sam2_center':
        a = img.astype(np.float32) / 255
        m = subject_mask(a, 0.06)
        if structure == 'subject':
            return m
        cy, cx = ndimage.center_of_mass(m) if m.any() else (h / 2, w / 2)
        r = _sam()(Image.fromarray(img), points=[[float(cx), float(cy)]], labels=[1], verbose=False)
        if r[0].masks is None or len(r[0].masks.data) == 0:     # SAM found nothing at the point
            return np.zeros((h, w), bool)
        return np.asarray(Image.fromarray(r[0].masks.data.cpu().numpy()[0].astype(np.uint8)).resize((w, h), Image.NEAREST)) > 0
    if name == 'fewshot_dinov2':
        clf = (fewshot or {}).get(structure)
        if clf is None:
            return np.zeros((h, w), bool)
        m = _fewshot_predict(clf, img)
        return m if structure in ('subject', 'inner') else ndimage.label(m)[0]   # counted: one label per object
    raise ValueError(f'unknown zoo model {name!r}')


def _key(img):
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()


def segment_batch(name, imgs):
    """Instance labels from a model in its own environment: one process for the whole batch
    (it loads the model once), results cached by image content for later segment() calls."""
    store = _cache.setdefault('iso', {})
    todo = [(i, img) for i, img in enumerate(imgs) if (name, _key(img)) not in store]
    if todo:
        with tempfile.TemporaryDirectory(dir=ZOO_DIR) as tmp:
            src, dst = Path(tmp) / 'in', Path(tmp) / 'out'
            src.mkdir()
            for i, img in todo:
                # Contrast-normalised like Cellpose-SAM: these models were trained on
                # microscopy, not on the dim, washed-out tissue some datasets have.
                Image.fromarray(_clahe(img) if MODELS[name].get('clahe', True) else img).save(src / f'{i:05d}.png')
            r = subprocess.run([str(env_python(name)), str(RUNNERS / f'run_{name}.py'), str(src), str(dst),
                                *MODELS[name].get('args', [])], capture_output=True, text=True, env=os.environ.copy())
            if r.returncode:
                raise RuntimeError(f'{name} failed: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:300])
            for i, img in todo:
                store[(name, _key(img))] = np.load(dst / f'{i:05d}.npy')
    return [store[(name, _key(img))] for img in imgs]


def release():
    _cache.pop('iso', None)


def prepare_batch(picks, imgs):
    """Run every isolated model among the picks over all images at once, before measuring."""
    for n in {m for m in models_in(picks) if MODELS.get(m, {}).get('install') == 'isolated'}:
        for k in range(0, len(imgs), 64):
            segment_batch(n, imgs[k:k + 64])


def _square_crop(img, m):
    h, w = img.shape[:2]
    if not m.any():
        return img, (0, 0, max(h, w))
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 * 1.08
    side = int(2 * half)
    y0, x0 = int(cy - half), int(cx - half)
    pad = np.full((side, side, 3), np.median(img[[0, -1]].reshape(-1, 3), 0), np.uint8)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + side, h), min(x0 + side, w)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return pad, (y0, x0, side)


def _uncrop(arr512, shape, y0, x0, side):
    h, w = shape
    mode = Image.NEAREST
    a = np.asarray(Image.fromarray(arr512.astype(np.int32 if arr512.dtype != bool else np.uint8)).resize((side, side), mode))
    out = np.zeros((h, w), a.dtype)
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y0 + side, h), min(x0 + side, w)
    out[sy0:sy1, sx0:sx1] = a[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return out.astype(bool) if arr512.dtype == bool else out


# ---- few-shot: DINOv2 patch features + logistic regression -----------------------------------
PATCH = 14
GRID = 32           # 448 px input, 32 x 32 patches


def _features(img):
    proc, model, torch = _dinov2()
    x = np.asarray(Image.fromarray(img).resize((GRID * PATCH, GRID * PATCH), Image.BICUBIC))
    inp = proc(images=x, return_tensors='pt', do_resize=False, do_center_crop=False).to(_device())
    with torch.no_grad():
        f = model(**inp).last_hidden_state[0, 1:]          # (GRID*GRID, 384), CLS dropped
    return f.reshape(GRID, GRID, -1).cpu().numpy()


def fewshot_fit(images, masks):
    """A logistic regression from DINOv2 patch features to 'in the structure' (share >= 0.5
    of the patch), plus the patch probability map upsampled at prediction."""
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for img, m in zip(images, masks):
        f = _features(img)
        share = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((GRID, GRID), Image.BOX), float) / 255
        X.append(f.reshape(-1, f.shape[-1]))
        y.append((share >= 0.5).ravel())
    X, y = np.vstack(X), np.concatenate(y)
    if y.all() or not y.any():
        return None
    # Whether the structure comes in one piece (a stele, a body) or many (worms, mitochondria,
    # leaves, vessels), and how small a real piece gets, from the references themselves.
    counts, areas = [], []
    for m in masks:
        lab, n = ndimage.label(np.asarray(m, bool))
        counts.append(n)
        if n:
            areas += list(ndimage.sum(np.asarray(m, bool), lab, range(1, n + 1)))
    single = float(np.median(counts)) <= 1
    min_area = 0.5 * float(np.percentile(areas, 10)) if areas else 0.0
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(X, y)
    return {'clf': clf, 'single': single, 'min_area': min_area}


def _fewshot_predict(model, img):
    clf, single, min_area = (model['clf'], model['single'], model['min_area']) if isinstance(model, dict) else (model, True, 0)
    h, w = img.shape[:2]
    f = _features(img)
    p = clf.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(GRID, GRID)
    up = np.asarray(Image.fromarray((p * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), float) / 255
    m = up >= 0.5
    lab, n = ndimage.label(m)
    if n > 1 and single:                                # one connected region: the largest
        m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
        return ndimage.binary_fill_holes(m)
    if n and min_area:                                  # many pieces: drop specks below the smallest real ones
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, np.flatnonzero(sizes >= min_area) + 1)
    return m


# ---- 3. score and 4. choose --------------------------------------------------------------------
def size_range(recipe, structure):
    """(min, max) area in px for an instance structure the recipe defines as a blob."""
    for b in (recipe or {}).get('blobs', []):
        if b['name'] == structure:
            return b['min_area_px'], b['max_area_px']
    return None


def _size_filter(lab, rng):
    """Keep only instances within the recipe's size range for this structure, relabelled."""
    lab = np.asarray(lab)
    if rng is None or not lab.max():
        return lab
    sizes = np.bincount(lab.ravel())
    keep = np.flatnonzero((sizes >= rng[0]) & (sizes <= rng[1]))
    keep = keep[keep > 0]
    out = np.zeros_like(lab)
    out[np.isin(lab, keep)] = np.searchsorted(keep, lab[np.isin(lab, keep)]) + 1
    return out


def _region_score(pred, true):
    inter, union = (pred & true).sum(), (pred | true).sum()
    return float(inter / union) if union else np.nan


def _instance_score(lab, pts):
    lab = np.asarray(lab)
    n = int(lab.max())
    inside = [int(lab[int(round(y)), int(round(x))]) for x, y in pts
              if 0 <= int(round(y)) < lab.shape[0] and 0 <= int(round(x)) < lab.shape[1]]
    # One to one: a detection matches at most one reference point, so a single region
    # covering many structures counts once, not once per structure inside it.
    hit = len({i for i in inside if i})
    recall = hit / len(pts) if pts else np.nan
    precision = hit / n if n else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall and precision else 0.0
    return f1, recall, precision


def references(ds):
    """(image, {'subject': mask?, 'inner': mask?, 'points': {name: [[x, y]]}}) for every
    reference the mask check has: hand annotations first, the dataset's masks otherwise."""
    from . import mask_check as MC
    names = {s['image_id']: s['scaled_filename'] for s in MC.sample(ds)}
    folder = MC.ann_dir(ds)
    out = []
    for iid, fn in names.items():
        img = np.asarray(Image.open(ds.scaled_dir() / fn).convert('RGB'))
        jp, zp = folder / f'{iid}.json', folder / f'{iid}.npz'
        if jp.exists():
            a = json.loads(jp.read_text())
            if a.get('skipped'):
                continue
            ref = {'points': a.get('points') or {}}
            for r in ('subject', 'inner'):
                if a.get(r):
                    ref[r] = MC._mask(a[r], img.shape[:2])
        elif zp.exists():
            z = np.load(zp)
            ref = {'points': json.loads(str(z['points']))}
            if 'sizes' in z.files:
                ref['sizes'] = json.loads(str(z['sizes']))
            ref['objects'] = {k[len('objects_'):]: z[k] for k in z.files if k.startswith('objects_')}
            if z['subject'].size:
                ref['subject'] = z['subject']
            if z['inner'].size:
                ref['inner'] = z['inner']
        else:
            continue
        out.append((iid, img, ref))
    return out


def learned_blobs(refs):
    """Each counted structure's definition, learned from its references instead of the
    recipe's defaults: size range (from the referenced objects' areas) and polarity and
    contrast (each object's centre against its local surroundings). Used by the generic
    recipe as a blob type of that name, and as the size filter for every model's objects.
    Needs object sizes, which dataset masks give; clicks alone give none."""
    out = []
    names = sorted({k for _, _, r in refs for k in (r.get('sizes') or {})})
    for name in names:
        areas = [a for _, _, r in refs for a in (r.get('sizes') or {}).get(name, [])]
        diffs = []
        for _, img, r in refs:
            g = img.astype(np.float32).mean(axis=2) / 255
            local = ndimage.uniform_filter(g, size=25)
            for x, y in (r.get('points') or {}).get(name, [])[:200]:
                yi, xi = int(round(y)), int(round(x))
                if 0 <= yi < g.shape[0] and 0 <= xi < g.shape[1]:
                    diffs.append(float(g[yi, xi] - local[yi, xi]))
        if len(areas) < 5 or not diffs:
            continue
        lo, hi = np.percentile(areas, (5, 95))
        med = float(np.median(diffs))
        out.append({'name': name, 'polarity': 'bright' if med > 0 else 'dark',
                    'min_area_px': int(max(4, 0.5 * lo)), 'max_area_px': int(max(8, 2 * hi)),
                    'contrast': float(np.clip(0.5 * abs(med), 0.03, 0.2))})
    return out


def with_learned(recipe, blobs):
    """The recipe with the learned blob types added (replacing any of the same name)."""
    names = {b['name'] for b in blobs}
    return dict(recipe, blobs=[b for b in recipe.get('blobs', []) if b['name'] not in names] + list(blobs))


def trait_agreement(pairs, trait):
    """How well the trait a model measures agrees with the same trait from the references,
    across images: Pearson r and the median absolute error in % of the reference value.
    The number a user can read: 'its stele areas track mine at r 0.95, 4% off'."""
    a = np.array(pairs, float).reshape(-1, 2)
    a = a[np.isfinite(a).all(1)]
    out = {'trait': trait, 'trait_r': None, 'trait_error_pct': None}
    if len(a) >= 3:
        m, t = a[:, 0], a[:, 1]
        if m.std() > 0 and t.std() > 0:
            out['trait_r'] = float(np.corrcoef(m, t)[0, 1])
        out['trait_error_pct'] = float(np.median(np.abs(m - t) / np.maximum(np.abs(t), 1e-9) * 100))
    return out


def evaluate(ds, image_type, recipe, max_images=30):
    """Score the generic recipe, every applicable installed model and the few-shot model on
    each structure the references cover. Returns {structure: [{model, score, ...}, best first]}."""
    from .measure import measure_array
    refs = references(ds)[:max_images]
    if not refs:
        return {}
    recipe = with_learned(recipe, learned_blobs(refs))
    structures = set()
    for _, _, r in refs:
        structures |= {k for k in ('subject', 'inner') if k in r} | set(r['points'])
    # Few-shot by 2-fold cross-validation: fit on one half, score on the other.
    fs_pred = {}
    counted = sorted({k for _, _, r in refs for k in (r.get('objects') or {})})
    for s in ['subject', 'inner'] + counted:
        have = [(i, img, r[s] if s in ('subject', 'inner') else r['objects'][s]) for i, (_, img, r) in enumerate(refs)
                if (s in r if s in ('subject', 'inner') else s in (r.get('objects') or {}))]
        if len(have) < 6:
            continue
        halves = [have[0::2], have[1::2]]
        for k in (0, 1):
            clf = fewshot_fit([h[1] for h in halves[1 - k]], [h[2] for h in halves[1 - k]])
            for i, img, _ in halves[k]:
                fs_pred[(s, i)] = _fewshot_predict(clf, img) if clf is not None else None
    memo = {}
    for name in {n for st in structures for n in candidates(image_type, st, any_type=True)}:
        if MODELS[name]['install'] == 'isolated':
            try:
                segment_batch(name, [img for _, img, _ in refs])
            except Exception as e:  # noqa: BLE001 - one broken model must not stop the comparison
                print(f'{name}: {e}', flush=True)

    def generic(i, img):
        if i not in memo:
            memo[i] = measure_array(img.astype(np.float32) / 255, dict(recipe, zoo=[]), return_masks=True)[1]
        return memo[i]

    def seg(name, i, img, key):
        if (name, key, i) not in memo:
            memo[(name, key, i)] = segment(name, img, key)
        return memo[(name, key, i)]

    results = {}
    for s in sorted(structures):
        rows = {}
        names = ['generic'] + candidates(image_type, s, any_type=True)
        if s not in ('subject', 'inner') and any(k[0] == s for k in fs_pred) and 'fewshot_dinov2' not in names:
            names.append('fewshot_dinov2')
        blob_names = [b['name'] for b in recipe.get('blobs', [])]
        generic_as = [s] if s in ('subject', 'inner') or s in blob_names else blob_names
        for name in names:
            scores, pairs, sizes = [], [], []   # (measured, reference) count/area and object size per image
            for i, (_, img, r) in enumerate(refs):
                if s in ('subject', 'inner'):
                    if s not in r:
                        continue
                    if name == 'generic':
                        pred = generic(i, img).get(s, np.zeros(img.shape[:2], bool))
                    elif name == 'fewshot_dinov2':
                        pred = fs_pred.get((s, i))
                        if pred is None:
                            continue
                    else:
                        pred = seg(name, i, img, s)
                    scores.append(_region_score(np.asarray(pred, bool), r[s]))
                    pairs.append((float(np.asarray(pred, bool).sum()), float(np.asarray(r[s], bool).sum())))
                else:
                    pts = r['points'].get(s)
                    if not pts:
                        continue
                    if name == 'generic':
                        masks = generic(i, img)
                        # One score per blob type here; the best type is chosen below.
                        per_blob = {}
                        for b in generic_as:
                            lb, nb = ndimage.label(masks[b]) if b in masks else (np.zeros(img.shape[:2], int), 0)
                            ref_size = float(np.mean(r['sizes'][s])) if (r.get('sizes') or {}).get(s) else None
                            per_blob[b] = (_instance_score(lb, pts), (float(nb), float(len(pts))),
                                           ((float(np.bincount(np.asarray(lb).ravel())[1:][np.bincount(np.asarray(lb).ravel())[1:] > 0].mean()) if np.asarray(lb).max() > 0 else 0.0), ref_size))
                        scores.append(per_blob)
                        continue
                    elif name == 'fewshot_dinov2':
                        pred = fs_pred.get((s, i))
                        if pred is None:
                            continue
                        lab = _size_filter(ndimage.label(pred)[0], size_range(recipe, s))
                    elif MODELS[name]['structures'].get(s) == 'instances' or 'instances' in MODELS[name]['structures'].values():
                        key = s if s in MODELS[name]['structures'] else next(k for k, v in MODELS[name]['structures'].items() if v == 'instances')
                        lab = _size_filter(seg(name, i, img, key), size_range(recipe, s))
                    else:
                        continue
                    scores.append(_instance_score(lab, pts))
                    pairs.append((float(len(np.unique(lab)) - (0 in lab)), float(len(pts))))
                    if (r.get('sizes') or {}).get(s):
                        sizes.append(((float(np.bincount(np.asarray(lab).ravel())[1:][np.bincount(np.asarray(lab).ravel())[1:] > 0].mean()) if np.asarray(lab).max() > 0 else 0.0), float(np.mean(r['sizes'][s]))))
            if not scores:
                continue
            if name == 'generic' and s not in ('subject', 'inner'):
                best_b = max(generic_as, key=lambda b: np.nanmean([x[b][0][0] for x in scores]))
                pairs = [x[best_b][1] for x in scores]
                sizes = [x[best_b][2] for x in scores if x[best_b][2][1] is not None]
                scores = [x[best_b][0] for x in scores]
            if s in ('subject', 'inner'):
                v = np.array(scores, float)
                rows[name] = {'model': name, 'score': float(np.nanmean(v)), 'median': float(np.nanmedian(v)),
                              'metric': 'IoU', 'images': int(np.isfinite(v).sum()), **trait_agreement(pairs, 'area')}
            else:
                f, r, p = (np.array([x[j] for x in scores], float) for j in range(3))
                rows[name] = {'model': name, 'score': float(np.nanmean(f)), 'recall': float(np.nanmean(r)),
                              'precision': float(np.nanmean(p)), 'metric': 'F1', 'images': len(scores),
                              **trait_agreement(pairs, 'count')}
                if sizes:
                    sz = trait_agreement(sizes, 'object size')
                    rows[name].update(size_r=sz['trait_r'], size_error_pct=sz['trait_error_pct'])
                if name == 'generic' and s not in blob_names:
                    rows[name]['as_blob'] = best_b
        results[s] = sorted(rows.values(), key=lambda x: -x['score'])
    if fs_pred:          # the few-shot model for real use: fitted on every reference
        fit_and_save_fewshot(ds, refs)
    return results


def fewshot_path(ds):
    return ds.stage_dir('traits') / 'fewshot_dinov2.pkl'


def fit_and_save_fewshot(ds, refs=None):
    import pickle
    refs = refs if refs is not None else references(ds)
    models = {}
    counted = sorted({k for _, _, r in refs for k in (r.get('objects') or {})})
    for s in ['subject', 'inner'] + counted:
        have = [(img, r[s]) for _, img, r in refs if s in r] if s in ('subject', 'inner') else                [(img, r['objects'][s]) for _, img, r in refs if s in (r.get('objects') or {})]
        if len(have) >= 6:
            models[s] = fewshot_fit([h[0] for h in have], [h[1] for h in have])
    fewshot_path(ds).write_bytes(pickle.dumps(models))
    return models


def fewshot_cached(path):
    if not path:
        return None
    if ('fs', path) not in _cache:
        import pickle
        p = Path(path)
        _cache[('fs', path)] = pickle.loads(p.read_bytes()) if p.exists() else None
    return _cache[('fs', path)]


def agreement(row):
    """How well a model's traits track the references: the mean of its r values (count or area,
    and object size when known). None when nothing could be computed."""
    rs = [row.get(k) for k in ('trait_r', 'size_r') if row.get(k) is not None]
    return float(np.mean(rs)) if rs else None


def choose(results, margin=0.03, window=0.05, tie=0.02, size_gain=0.1):
    """Per structure, among the models whose overlap score (IoU or F1) is within `window` of the
    best (overlap alone picked models that outline objects well but count or size them worse than
    a near-equal rival):

    - the main model has the highest trait r (count for objects, area for regions); r values
      within `tie` count as equal and the higher overlap score wins;
    - for objects, `size_model` is the near model whose object sizes track the references best,
      used for mean object size when it beats the main model's size r by `size_gain`. On the
      roots one model counted vessels well (r 0.91) but sized them poorly (0.50) and another the
      reverse (0.45 / 0.96), so one model for both traits gave up one of them.

    The main model is kept only if it is not the generic recipe and beats it by `margin`."""
    def r_of(row, k):
        v = row.get(k)
        return -2.0 if v is None or not np.isfinite(v) else float(v)

    def pick(rows, k):
        best = max(r_of(r, k) for r in rows)
        return max((r for r in rows if r_of(r, k) >= best - tie), key=lambda r: r['score'])

    picks = []
    for s, rows in results.items():
        if not rows:
            continue
        gen = next((r['score'] for r in rows if r['model'] == 'generic'), 0.0)
        top = max(r['score'] for r in rows)
        near = [r for r in rows if r['score'] >= top - window]
        best = pick(near, 'trait_r')
        if best['model'] == 'generic' or best['score'] <= gen + margin:
            continue
        p = {'structure': s, 'model': best['model'], 'size_model': ''}
        if best.get('size_r') is not None:
            sz = pick(near, 'size_r')
            if sz['model'] != best['model'] and r_of(sz, 'size_r') >= r_of(best, 'size_r') + size_gain:
                p['size_model'] = sz['model']
        picks.append(p)
    return picks


def models_in(picks):
    """Every model the picks run (main and size models)."""
    return {m for p in picks for m in (p.get('model'), p.get('size_model')) if m and m != 'generic'}


def check_path(ds):
    return ds.stage_dir('traits') / 'zoo_check.json'


def check(ds, image_type=None):
    """Router plus every candidate scored on the references, saved for the dashboard and
    for the traits stage (which reuses it while the references are unchanged)."""
    import time
    import pandas as pd
    from . import mask_check as MC
    reprepared = None
    spec = ds.config().get('mask_references')
    erased = MC.erased_by_preparation(ds)
    if erased > 0.1 and spec:
        # Preparation painted over much of what the references mark: redo it with the erasing
        # steps (background flattening, main object only) off, then re-import the references
        # onto the new images. Only for dataset-mask references, which can be
        # re-imported; hand annotations were drawn on the images as they are.
        from .stages.base import approve
        d = dict(ds.decision('images') or {})
        d = dict(d.get('decision', d), flatten_background=False, keep_objects='all')
        d['notes'] = (f'Re-prepared without erasing anything: the first preparation painted over {erased:.0%} '
                      'of the referenced structures (background flattening or main-object step), so both '
                      'steps are off; scale, centring and canvas are unchanged.')
        approve(ds, 'images', d)
        for p in MC.ann_dir(ds).glob('*.npz'):
            p.unlink()
        MC.reference_from_masks(ds, spec)
        reprepared = {'erased_before': round(erased, 3), 'erased_after': round(MC.erased_by_preparation(ds), 3)}
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
    paths = [ds.scaled_dir() / f for f in meta.scaled_filename.sample(min(12, len(meta)), random_state=0)]
    routed = route(paths)[:3]
    image_type = image_type or (ds.config().get('traits') or {}).get('image_type') or routed[0]['image_type']
    recipe = (ds.config().get('traits') or {}).get('recipe')
    if not recipe:
        raise ValueError('run the traits stage first: there is no recipe to compare with')
    t = time.time()
    scores = evaluate(ds, image_type, recipe)
    prog = MC.progress(ds)
    out = {'image_type': image_type, 'route': routed, 'scores': scores, 'picks': choose(scores),
           'learned_blobs': learned_blobs(references(ds)), 'reprepared': reprepared,
           'erased_by_preparation': round(erased, 3),
           'seconds': round(time.time() - t), 'references': prog['annotated'] + prog['from_dataset_masks']}
    check_path(ds).parent.mkdir(parents=True, exist_ok=True)
    check_path(ds).write_text(json.dumps(out, indent=1, default=float))
    return out


def saved_check(ds):
    """The saved check if no reference changed since it ran."""
    from .mask_check import ann_dir
    p = check_path(ds)
    if not p.exists():
        return None
    folder = ann_dir(ds)
    newest = max((f.stat().st_mtime for f in folder.glob('*')), default=0) if folder.exists() else 0
    r = json.loads(p.read_text())
    return r if p.stat().st_mtime > newest and 'scores' in r else None


# ---- 5. measure with the chosen models -------------------------------------------------------
def _labels(name, img, s, fewshot, recipe):
    kind = MODELS[name]['structures'].get(s) or ('instances' if s not in ('subject', 'inner') else 'region')
    key = s if s in MODELS[name]['structures'] else next((k for k, v in MODELS[name]['structures'].items()
                                                          if v == kind), s)
    return kind, segment(name, img, key, fewshot=fewshot)


def apply(picks, img_float, masks, out, fewshot=None, recipe=None):
    """Replace the recipe's masks for the chosen structures and recompute their traits. With a
    `size_model`, mean object size comes from that model (or from the recipe, for 'generic')."""
    img = np.round(np.clip(img_float, 0, 1) * 255).astype(np.uint8)   # exact: matches prepare_batch's keys
    subj = masks.get('subject')
    for p in picks:
        s, name = p['structure'], p['model']
        recipe_size = out.get(f'{s}_mean_area_px')
        kind, r = _labels(name, img, s, fewshot, recipe)
        if kind == 'region':
            m = np.asarray(r, bool)
            masks[s] = m
            a = float(m.sum())
            if s == 'subject':
                from .measure import _shape
                out.update(_shape(m))
                subj = m
            else:
                out[f'{s}_area_px'] = a
                out[f'{s}_diameter_px'] = float(2 * np.sqrt(a / np.pi))
                out[f'{s}_share'] = a / float(subj.sum()) if subj is not None and subj.sum() else np.nan
        else:
            lab = _size_filter(r, size_range(recipe, s))
            masks[s] = lab > 0
            sizes = np.bincount(lab.ravel())[1:]
            sizes = sizes[sizes > 0]
            out[f'{s}_count'] = float(len(sizes))
            out[f'{s}_mean_area_px'] = float(sizes.mean()) if len(sizes) else 0.0
            out[f'{s}_area_share'] = float(sizes.sum() / subj.sum()) if subj is not None and subj.sum() else np.nan
            sm = p.get('size_model')
            if sm == 'generic':
                if recipe_size is not None:
                    out[f'{s}_mean_area_px'] = recipe_size
            elif sm:
                _, r2 = _labels(sm, img, s, fewshot, recipe)
                z = np.bincount(_size_filter(r2, size_range(recipe, s)).ravel())[1:]
                z = z[z > 0]
                out[f'{s}_mean_area_px'] = float(z.mean()) if len(z) else 0.0
    return masks, out


def install(name):
    """Create the model's own environment under models/segmentation_zoo/envs with uv. Packages
    come from uv's cache on this drive (.uv-cache), hardlinked, so torch is stored once."""
    import shutil
    m = MODELS[name]
    if m['install'] != 'isolated':
        raise SystemExit(f"{name}: {m.get('how') or 'installed with d2d'}")
    from .project import PROJECT_ROOT
    uv = shutil.which('uv') or str(Path.home() / '.local' / 'bin' / ('uv.exe' if os.name == 'nt' else 'uv'))
    env = dict(os.environ, UV_CACHE_DIR=str(PROJECT_ROOT / '.uv-cache'), UV_PYTHON_INSTALL_DIR=str(ZOO_DIR / 'python'),
               UV_LINK_MODE='hardlink', TMP=str(ZOO_DIR / 'tmp'), TEMP=str(ZOO_DIR / 'tmp'))
    (ZOO_DIR / 'tmp').mkdir(parents=True, exist_ok=True)
    target = ENVS / name
    subprocess.run([uv, 'venv', str(target), '--python', '3.11', '--clear'], check=True, env=env)
    extra = []
    if m.get('overrides'):
        ov = ZOO_DIR / 'tmp' / f'{name}_overrides.txt'
        ov.write_text('\n'.join(m['overrides']) + '\n')
        extra = ['--override', str(ov)]
    subprocess.run([uv, 'pip', 'install', '--python', str(env_python(name)), 'torch==2.6.0', 'torchvision==0.21.0',
                    *m['packages'], *extra, '--index-url', 'https://pypi.org/simple', '--extra-index-url', TORCH_INDEX,
                    '--index-strategy', 'unsafe-best-match'], check=True, env=env)
    (target / '.d2d_ok').write_text('installed by d2d.zoo\n')
    print(f'{name} installed in {target}')


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == 'list':
        for m in catalogue():
            print(f"{m['name']:<16} {'yes' if m['available'] else m['install']:<9} {m['size_gb']:>5.2f} GB  {m['label']}")
    elif len(sys.argv) >= 3 and sys.argv[1] == 'check':
        from .project import Dataset
        r = check(Dataset(sys.argv[2]))
        for st, rows in r['scores'].items():
            print(st, ', '.join(f"{x['model']} {x['score']:.2f}" for x in rows))
        print('use:', r['picks'])
    elif len(sys.argv) >= 3 and sys.argv[1] == 'install':
        if sys.argv[2] not in MODELS:
            raise SystemExit(f'unknown model {sys.argv[2]!r}; see python -m d2d.zoo list')
        install(sys.argv[2])
    else:
        raise SystemExit('usage: python -m d2d.zoo list | check <dataset> | install <model>')
