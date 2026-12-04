# Click-to-segment for the annotation tool, the way Roboflow's smart polygon works: the person
# clicks inside an object (and, to correct it, outside it), SAM 2.1 returns the object's mask,
# and the mask comes back as polygons the tool keeps like hand-drawn outlines.
#
# The image is encoded once (about a second on a 4 GB laptop GPU) and kept, so every further
# click on the same image only runs SAM's small prompt decoder (a few tens of milliseconds).
# One image is held at a time; the tool annotates one image at a time.
import threading

import numpy as np
from PIL import Image

from . import ZOO_DIR

WEIGHTS = ZOO_DIR / 'sam2.1_b.pt'
MIN_PIECE_PX = 16          # pieces of the mask smaller than this are dropped (stray specks),
MIN_PIECE_SHARE = 0.02     # and so are pieces under 2% of the largest one
TOLERANCE_PX = 0.8         # polygon simplification; under a pixel, so the outline follows the mask

_lock = threading.Lock()
_state = {'predictor': None, 'image': None}


def available():
    return WEIGHTS.exists()


def _predictor():
    if _state['predictor'] is None:
        from ultralytics.models.sam import SAM2Predictor
        _state['predictor'] = SAM2Predictor(overrides=dict(
            task='segment', mode='predict', model=str(WEIGHTS), imgsz=1024, conf=0.25,
            save=False, verbose=False))
    return _state['predictor']


def polygons(mask):
    """Outlines of each piece of a boolean mask, as [[x, y], ...] lists in pixel coordinates."""
    from scipy import ndimage
    from skimage.measure import approximate_polygon, find_contours
    out = []
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum(mask, lab, range(1, n + 1)) if n else []
    floor = max(MIN_PIECE_PX, MIN_PIECE_SHARE * max(sizes, default=0))
    for i in range(1, n + 1):
        if sizes[i - 1] < floor:
            continue
        piece = lab == i
        # Padded so a piece touching the edge still gets a closed outline.
        cs = find_contours(np.pad(piece, 1).astype(np.float32), 0.5)
        if not cs:
            continue
        c = approximate_polygon(max(cs, key=len), TOLERANCE_PX) - 1
        if len(c) >= 3:
            out.append([[float(np.clip(x, 0, mask.shape[1])), float(np.clip(y, 0, mask.shape[0]))]
                        for y, x in c[:-1]])
    return out


def segment(path, points=(), labels=(), box=None):
    """SAM's masks for a prompt: clicked points (labels 1 = inside the object, 0 = outside) and/or
    a dragged box [x0, y0, x1, y1] around it. Returns {'candidates': [{polygons, area_px, score}]},
    smallest first; one candidate unless a single click left SAM unsure what was meant."""
    points, labels = list(points or []), list(labels or [])
    if len(points) != len(labels):
        raise ValueError('give one label per point')
    if box is None and not any(int(l) == 1 for l in labels):
        return {'candidates': []}
    with _lock:
        pred = _predictor()
        key = str(path)
        if _state['image'] != key:
            rgb = np.asarray(Image.open(path).convert('RGB'))
            pred.reset_image()
            pred.set_image(np.ascontiguousarray(rgb[:, :, ::-1]))          # ultralytics expects BGR
            _state['image'] = key
        pts = [[float(x), float(y)] for x, y in points]
        lab = [int(l) for l in labels]
        kw = {}
        if pts:
            kw.update(points=[pts], labels=[lab])
        if box is not None:
            x0, y0, x1, y1 = map(float, box)
            kw['bboxes'] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        # One click is ambiguous (a kernel, the ear, all three ears): SAM offers three masks,
        # returned smallest to largest so the tool can step between them, the largest shown
        # first (SAM is often surest of the smallest part, rarely what was meant). Further clicks
        # settle the intent, and then one mask is asked for.
        multi = len(pts) == 1 and box is None
        r = pred(**kw, multimask_output=multi)[0]
    if r.masks is None or not len(r.masks.data):
        return {'candidates': []}
    masks = r.masks.data.cpu().numpy().astype(bool)
    scores = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.ones(len(masks))
    cands, seen = [], []
    for k in np.argsort([m.sum() for m in masks]):
        m = masks[k]
        if not m.any() or any((m ^ s).sum() < 0.02 * max(m.sum(), 1) for s in seen):   # the same mask twice
            continue
        seen.append(m)
        cands.append({'polygons': polygons(m), 'area_px': int(m.sum()), 'score': round(float(scores[k]), 3)})
    return {'candidates': [c for c in cands if c['polygons']]}
