# Examples of every measured trait, one sheet per trait, so a person (or an agent) can see
# whether each measurement is measuring what its name says.
#
# For each trait kept by the traits stage: eight real training images spread from its lowest to
# its highest value, each with the exact region that trait was computed from drawn on it, and
# the value (plus the dataset's own measurement of that image, when it has one) underneath.
# What is drawn follows the trait:
#
#   area, diameters, perimeter, solidity, intensity, texture   the subject region, filled
#   major / minor axis, eccentricity                             the subject and its two axes
#   depth, width                                                 the subject and its bounding box
#   convex area, network density                                 the subject and its convex hull
#   total length                                                 the subject's skeleton
#   tips                                                         the skeleton and its end points
#   inner_*                                                      the inner region
#   <blob>_count                                                 every counted object, outlined
#   <blob>_area_share, _mean_area                                the counted objects, filled
#   zoo structures                                               the model's mask for it
#
# The values come from the measurement table the traits stage wrote for every image
# (results/traits/real_image_traits.csv); only the chosen images are segmented again.
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

from .imaging import contact_sheet
from .measure import measure_array

QUANTILES = (0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1)
GOLD, BLUE, RED, GREEN = (241, 184, 45), (47, 91, 211), (214, 40, 40), (40, 170, 90)


def region_of(name, recipe):
    """(mask name, drawing) for a measured column."""
    base = name
    for suffix in ('_um2', '_um', '_px'):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    for z in recipe.get('zoo') or []:
        if base.startswith(z['structure'] + '_') and z['structure'] not in ('subject', 'inner'):
            return z['structure'], 'objects' if base.endswith('_count') else 'fill'
    for c in recipe.get('custom') or []:
        if base.startswith(c['name'] + '_'):
            return c['name'], 'objects' if base.endswith('_count') else 'fill'
    for b in recipe.get('blobs') or []:
        if base.startswith(b['name'] + '_'):
            return b['name'], 'objects' if base.endswith('_count') else 'fill'
    if base.startswith('inner_'):
        return 'inner', 'fill'
    if base.startswith('root_'):
        return 'subject', 'plugin'
    drawing = {'major_axis': 'axes', 'minor_axis': 'axes', 'eccentricity': 'axes',
               'depth': 'box', 'width': 'box', 'convex_area': 'hull', 'network_density': 'hull',
               'total_length': 'skeleton', 'tips': 'tips'}.get(base, 'fill')
    return 'subject', drawing


def _blend(out, m, colour, alpha=0.45):
    out[m] = (out[m] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


def _outline(out, m, colour):
    edge = ndimage.binary_dilation(m ^ ndimage.binary_erosion(m), iterations=1)
    out[edge] = colour


def draw(a, masks, region, drawing):
    """The image (float RGB 0-1) with the trait's region drawn on it, as a PIL image."""
    out = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    m = masks.get(region)
    subj = masks.get('subject')
    if m is None or not np.asarray(m).any():
        if subj is not None and subj.any():
            _outline(out, subj, GOLD)
        return Image.fromarray(out)
    m = np.asarray(m, bool)
    if drawing == 'objects':
        if subj is not None and subj.any():
            _outline(out, subj, GOLD)
        lab, n = ndimage.label(m)
        _blend(out, m, RED, 0.35)
        _outline(out, m, RED)
        im = Image.fromarray(out)
        return im
    if region == 'subject' and drawing in ('skeleton', 'tips'):
        from skimage.morphology import skeletonize
        _blend(out, m, GOLD, 0.25)
        sk = skeletonize(m)
        out[ndimage.binary_dilation(sk)] = RED
        im = Image.fromarray(out)
        if drawing == 'tips':
            nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant')
            d = ImageDraw.Draw(im)
            for y, x in zip(*np.nonzero((nb == 2) & sk)):
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=BLUE, width=2)
        return im
    colour = BLUE if region == 'inner' else RED if region != 'subject' else GOLD
    if region == 'inner' and subj is not None and subj.any():
        _outline(out, subj, GOLD)
    _blend(out, m, colour, 0.4)
    _outline(out, m, colour)
    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    ys, xs = np.nonzero(m)
    if drawing == 'box':
        d.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=RED, width=2)
    elif drawing == 'hull' and len(xs) >= 3:
        from scipy.spatial import ConvexHull
        pts = np.column_stack([xs, ys])
        try:
            hull = pts[ConvexHull(pts).vertices]
            d.polygon([tuple(map(float, p)) for p in hull], outline=RED, width=2)
        except Exception:  # noqa: BLE001 - degenerate shape
            pass
    elif drawing == 'axes' and len(xs) >= 10:
        cx, cy = xs.mean(), ys.mean()
        ev, vec = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
        for k, colour_ in ((1, RED), (0, BLUE)):
            half = 2 * np.sqrt(max(ev[k], 0))
            dx, dy = vec[0, k] * half, vec[1, k] * half
            d.line([cx - dx, cy - dy, cx + dx, cy + dy], fill=colour_, width=3)
    return im


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'n/a'
    v = float(v)
    return f'{v:.0f}' if abs(v) >= 100 else f'{v:.3g}'


def build(ds, traits=None, recipe=None, per_trait=len(QUANTILES), log=print):
    """Write one example sheet per trait to results/<ds>/traits/examples/ and an index.json the
    dashboard reads. traits and recipe default to what the traits stage decided."""
    cfg = (ds.config().get('traits') or {})
    recipe = recipe or cfg.get('recipe')
    traits = traits if traits is not None else cfg.get('traits')
    if not recipe or not traits:
        raise SystemExit(f'{ds.name}: the traits stage has not been applied yet, so there are no traits to show')
    table = ds.results_dir / 'traits' / 'real_image_traits.csv'
    if not table.exists():
        raise SystemExit(f'{ds.name}: no {table.name}; apply the traits stage first')
    m = pd.read_csv(table, dtype={'line': str})
    out_dir = ds.results_dir / 'traits' / 'examples'
    out_dir.mkdir(parents=True, exist_ok=True)
    from .stages.traits import imported_traits
    imported, imp_cols = imported_traits(ds)
    imp = None
    if imported is not None and 'image_id' in imported:
        imp = imported.set_index('image_id')
    scaled = ds.scaled_dir()
    cache = {}
    index = []
    for t in traits:
        col = t['measured_name']
        if col not in m:
            log(f'  {col}: not in the measurement table, skipped')
            continue
        v = m[['image', col]].dropna()
        if v.empty:
            continue
        v = v.sort_values(col).reset_index(drop=True)
        picks = []
        for q in QUANTILES[:per_trait]:
            i = int(round(q * (len(v) - 1)))
            while i in picks and i + 1 < len(v):
                i += 1
            if i not in picks:
                picks.append(i)
        region, drawing = region_of(col, recipe)
        tiles, labels = [], []
        for k, i in enumerate(picks):
            img = v.image.iloc[i]
            if img not in cache:
                a = np.asarray(Image.open(scaled / img).convert('RGB'), dtype=np.float32) / 255
                _, masks = measure_array(a, recipe, return_masks=True)
                cache[img] = (a, masks)
            a, masks = cache[img]
            p = out_dir / f'_tile_{k}.png'
            draw(a, masks, region, drawing).save(p)
            tiles.append(p)
            lab = f"{_fmt(v[col].iloc[i])} {t.get('unit') or ''}".strip()
            match = t.get('imported_match')
            iid = img.rsplit('.', 1)[0]
            if match and imp is not None and match in imp.columns and iid in imp.index:
                lab += f' | {match} {_fmt(imp.at[iid, match])}'
            labels.append(lab)
        what = {'fill': 'region measured', 'objects': 'each counted object', 'skeleton': 'skeleton measured',
                'tips': 'skeleton and tips counted', 'box': 'extent (bounding box)', 'hull': 'convex hull',
                'axes': 'major (red) and minor (blue) axis',
                'plugin': 'subject outline (the root segmenter draws its own regions)'}[drawing]
        title = f"{t.get('label') or col} ({col}): {what}, lowest to highest"
        safe = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in col)
        sheet = contact_sheet(tiles, out_dir / f'{safe}.png', labels=labels, cols=len(tiles), cell=240, title=title)
        for p in tiles:
            p.unlink(missing_ok=True)
        index.append({'measured_name': col, 'label': t.get('label') or col, 'unit': t.get('unit') or '',
                      'region': region, 'drawing': what, 'imported_match': t.get('imported_match') or '',
                      'path': str(Path(sheet).relative_to(ds.results_dir).as_posix()),
                      'images': [v.image.iloc[i] for i in picks]})
        log(f'  {col}: {len(picks)} examples ({what})')
    (out_dir / 'index.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    return index
