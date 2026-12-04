# How accurately the trait recipe segments, against human annotations.
#
# The traits stage measures every image with a recipe (measure.py): a subject mask, an
# inner region, and small structures ("blobs"). Here a person annotates SAMPLE images in
# the dashboard (Images & traits > Check the masks):
#   - subject and inner region: outlined as polygons
#   - each blob type: one click on every structure of that kind
# stored as dataset/<name>/annotations/<image_id>.json, in the 512 px prepared image's
# pixel coordinates:
#   {"subject": [[[x, y], ...], ...], "inner": [[[x, y], ...]], "points": {"dark_small": [[x, y], ...]}}
# (a list of polygons per region, so a region in pieces can be drawn piece by piece).
#
# Scores, per image and in total:
#   regions  IoU and Dice of the recipe's mask with the annotated one, and the error of
#            the traits each region gives (area, diameter, share) in % of the annotated value
#   blobs    recall: share of clicked structures inside a detected blob; precision: share
#            of detected blobs that contain a click; count error (detected - clicked)
# Written to results/<name>/d2d/traits/mask_check.json; the traits stage shows it to its
# agent when present, and the dashboard shows it on the Images & traits page.
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

SAMPLE = 30


def ann_dir(ds):
    return ds.dataset_dir / 'annotations'


def sample(ds):
    """The images to annotate: SAMPLE training images, one per line, spread over the
    dataset (fixed, so the same set is offered every time)."""
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
    meta['genotype'] = meta.genotype.astype(str)
    split = pd.read_csv(ds.split_path, dtype={'line': str, 'genotype': str})
    test = set(split.line[split.split_random == 'test'].astype(str))
    pool = meta[~meta.genotype.isin(test)].drop_duplicates('genotype')
    pick = pool.sample(min(SAMPLE, len(pool)), random_state=11) if len(pool) else pool
    return pick[['image_id', 'scaled_filename', 'genotype']].to_dict('records')


def structures(ds):
    """What there is to annotate, from the dataset's recipe."""
    r = (ds.config().get('traits') or {}).get('recipe') or {}
    from .custom_traits import defined
    return {'subject': True, 'inner': bool((r.get('inner') or {}).get('enabled')),
            'blobs': [{'name': b['name'], 'polarity': b['polarity'], 'min_area_px': b['min_area_px'],
                       'max_area_px': b['max_area_px']} for b in r.get('blobs', [])],
            'custom': [{'name': t['name'], 'label': t['label'], 'kind': t['kind']} for t in defined(ds)]}


def load(ds, image_id):
    p = ann_dir(ds) / f'{image_id}.json'
    return json.loads(p.read_text()) if p.exists() else None


def save(ds, image_id, ann):
    clean = {'subject': _polys(ann.get('subject')), 'inner': _polys(ann.get('inner')),
             'points': {str(k): [[float(x), float(y)] for x, y in v] for k, v in (ann.get('points') or {}).items()},
             'skipped': bool(ann.get('skipped'))}
    # The person's own traits: outlines per trait, and which traits were annotated on this image
    # (a trait annotated with nothing outlined is absent from the image, not unknown). Traits
    # annotated before and not shown this time are kept.
    from .custom_traits import defined
    names = {t['name'] for t in defined(ds)}
    old = load(ds, image_id) or {}
    custom = {k: v for k, v in (old.get('custom') or {}).items()}
    done = set(old.get('custom_done') or [])
    for k, v in (ann.get('custom') or {}).items():
        if k in names:
            custom[k] = _polys(v)
    done |= {k for k in ann.get('custom_done') or [] if k in names}
    if not clean['skipped']:
        clean['custom'] = {k: v for k, v in custom.items() if v}
        clean['custom_done'] = sorted(done)
    ann_dir(ds).mkdir(parents=True, exist_ok=True)
    (ann_dir(ds) / f'{image_id}.json').write_text(json.dumps(clean))
    return clean


def _polys(v):
    return [[[float(x), float(y)] for x, y in poly] for poly in (v or []) if len(poly) >= 3]


def _mask(polys, shape):
    im = Image.new('L', (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(im)
    for poly in polys:
        d.polygon([tuple(p) for p in poly], fill=1)
    return np.asarray(im, bool)


def _region_traits(m, subject_area):
    a = float(m.sum())
    return {'area': a, 'diameter': float(2 * np.sqrt(a / np.pi)), 'share': a / subject_area if subject_area else np.nan}


def _pct(x, ref):
    return float(abs(x - ref) / ref * 100) if ref else np.nan


def score(ds):
    from .measure import measure_array
    recipe = (ds.config().get('traits') or {}).get('recipe')
    if not recipe:
        raise ValueError('run the traits stage first: there is no recipe to check yet')
    scaled = ds.scaled_dir()
    names = {r['image_id']: r['scaled_filename'] for r in sample(ds)}
    rows = []
    refs = []          # (image_id, {'subject': mask, 'inner': mask or None, 'points': {...}}, source)
    folder = ann_dir(ds)
    for p in sorted(folder.glob('*.json')) if folder.exists() else []:
        ann = json.loads(p.read_text())
        if ann.get('skipped') or p.stem not in names:
            continue
        refs.append((p.stem, ann, 'annotation'))
    for p in sorted(folder.glob('*.npz')) if folder.exists() else []:
        if p.stem not in names or (folder / f'{p.stem}.json').exists():      # a hand annotation wins
            continue
        z = np.load(p)
        refs.append((p.stem, {'subject_mask': z['subject'] if z['subject'].size else None,
                              'inner_mask': z['inner'] if z['inner'].size else None,
                              'points': json.loads(str(z['points']))}, 'dataset masks'))
    for iid, ann, source in refs:
        a = np.asarray(Image.open(scaled / names[iid]).convert('RGB'), dtype=np.float32) / 255
        _, masks = measure_array(a, recipe, return_masks=True)
        row = {'image_id': iid, 'reference': source}
        ref_masks = {'subject': ann.get('subject_mask'), 'inner': ann.get('inner_mask')}
        for region in ('subject', 'inner'):
            if ref_masks[region] is None and ann.get(region):
                ref_masks[region] = _mask(ann[region], a.shape[:2])
        subj_true = ref_masks['subject']
        for region in ('subject', 'inner'):
            t = ref_masks[region]
            if t is None or not t.any() or region not in masks:     # not measured by this recipe: nothing to score
                if region == 'inner' and not (recipe.get('inner') or {}).get('enabled'):
                    continue
            if t is None or not t.any():
                continue
            pmask = masks.get(region, np.zeros_like(t))
            inter, union = float((t & pmask).sum()), float((t | pmask).sum())
            row[f'{region}_iou'] = inter / union if union else np.nan
            row[f'{region}_dice'] = 2 * inter / (t.sum() + pmask.sum()) if (t.sum() + pmask.sum()) else np.nan
            ref_subj = float(subj_true.sum()) if subj_true is not None else float(masks['subject'].sum())
            tt = _region_traits(t, ref_subj)
            pt = _region_traits(pmask, float(masks['subject'].sum()))
            row[f'{region}_area_error_pct'] = _pct(pt['area'], tt['area'])
            row[f'{region}_area_true'], row[f'{region}_area_measured'] = tt['area'], pt['area']
            row[f'{region}_diameter_error_pct'] = _pct(pt['diameter'], tt['diameter'])
            if region == 'inner':
                row['inner_share_error_points'] = float(abs(pt['share'] - tt['share']) * 100)
        for name, pts in (ann.get('points') or {}).items():
            bm = masks.get(name)
            if bm is None:
                continue
            lab, n = ndimage.label(bm)
            inb = [(x, y) for x, y in pts if 0 <= int(round(y)) < lab.shape[0] and 0 <= int(round(x)) < lab.shape[1]]
            hit = {int(lab[int(round(y)), int(round(x))]) for x, y in inb}
            hit.discard(0)
            inside = sum(1 for x, y in inb if lab[int(round(y)), int(round(x))] > 0)
            row[f'{name}_clicked'] = len(pts)
            row[f'{name}_detected'] = int(n)
            row[f'{name}_recall'] = inside / len(pts) if pts else np.nan
            row[f'{name}_precision'] = len(hit) / n if n else np.nan
            row[f'{name}_count_error'] = int(n) - len(pts)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = ds.stage_dir('traits')
    out.mkdir(parents=True, exist_ok=True)
    summary = {'images_scored': len(df), 'sample_size': SAMPLE,
               'references': df.reference.value_counts().to_dict() if len(df) else {}}
    if len(df):
        df.to_csv(out / 'mask_check.csv', index=False)
        for c in df.columns:
            if c in ('image_id', 'reference'):
                continue
            v = pd.to_numeric(df[c], errors='coerce').dropna()
            if len(v):
                summary[c] = {'mean': float(v.mean()), 'median': float(v.median()),
                              'abs_mean': float(v.abs().mean()) if c.endswith('count_error') else None, 'n': int(len(v))}
        summary['verdicts'] = _verdicts(summary)
        # r across images between the trait the recipe measures and the annotated one: area
        # for regions, count for clicked structures. What a user reads as "how accurate".
        from .zoo import trait_agreement
        agree = {}
        for region in ('subject', 'inner'):
            if f'{region}_area_true' in df:
                agree[region] = trait_agreement(df[[f'{region}_area_measured', f'{region}_area_true']].dropna().values, 'area')
        for c in [c for c in df.columns if c.endswith('_clicked')]:
            name = c[:-8]
            agree[name] = trait_agreement(df[[f'{name}_detected', c]].dropna().values, 'count')
        summary['trait_agreement'] = agree
    (out / 'mask_check.json').write_text(json.dumps(summary, indent=1, default=float))
    return summary


def _verdicts(s):
    """Plain words per structure: good (IoU >= 0.8 / recall and precision >= 0.8), usable
    (>= 0.6), poor (below)."""
    out = {}
    for region in ('subject', 'inner'):
        if f'{region}_iou' in s:
            v = s[f'{region}_iou']['mean']
            out[region] = 'good' if v >= 0.8 else 'usable' if v >= 0.6 else 'poor'
    for k in [k for k in s if k.endswith('_recall')]:
        name = k[:-7]
        r, p = s[k]['mean'], (s.get(f'{name}_precision') or {}).get('mean', np.nan)
        v = min(r, p) if p == p else r
        out[name] = 'good' if v >= 0.8 else 'usable' if v >= 0.6 else 'poor'
    return out


def reference_from_masks(ds, spec, images=None):
    """References from masks the dataset ships (one label image per source image, same file
    stem), instead of hand annotations. Each mask goes through exactly the preparation its
    image went through (images.render: rescale, crop, resize, nearest neighbour), so it lines
    up pixel for pixel with the prepared image.
    spec: {'dir': 'masks',
           'subject': [labels] | 'foreground' | None   region the subject outline is scored on
                                                          (default 'foreground'; None = no subject)
           'inner': [labels],                           a region inside the subject
           'points': {'<structure>': [labels] | 'instances'}}
      a structure's points are one point inside each object: each connected region of those
      labels, or with 'instances' each label value of an instance mask (touching objects kept apart).
    images: image_ids to make references for (default: the mask-check sample).
    Writes annotations/<image_id>.npz (subject and inner as rasters, points per structure)."""
    from pathlib import Path
    from .stages.images import render
    from .project import host_path
    src = host_path(ds.config()['source'])
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str}).set_index('image_id')
    index = pd.read_csv(ds.image_index_path, dtype={'line': str, 'genotype': str}).set_index('image_id')
    d = dict(ds.decision('images') or {})
    d = d.get('decision', d)
    d['canvas_px'] = (ds.config().get('images') or {}).get('canvas_px', d.get('canvas_px'))
    masks = {p.stem: p for p in (src / spec.get('dir', 'masks')).rglob('*') if p.is_file()}
    ann_dir(ds).mkdir(parents=True, exist_ok=True)
    ids = images if images is not None else [s['image_id'] for s in sample(ds)]
    if images is None:
        ds.update_config(mask_references=spec)
    made = 0
    for iid in ids:
        if iid not in meta.index:
            continue
        mp = masks.get(Path(str(meta.loc[iid, 'relpath'])).stem)
        if mp is None:
            continue
        lab = np.asarray(Image.open(mp))
        if lab.ndim == 3:
            lab = lab[..., 0]
        px = index.loc[iid].get('pixel_size_um', np.nan)
        _, _, placed = render(index.loc[iid, 'source_path'], d, float(px) if pd.notna(px) else 0.0,
                              float(meta.loc[iid].get('scale_factor', 1.0)), label=lab)
        subj_spec = spec.get('subject', 'foreground')
        subject = (placed > 0 if subj_spec == 'foreground' else np.isin(placed, subj_spec)) if subj_spec else None
        inner = np.isin(placed, spec['inner']) if spec.get('inner') else None
        pts, sizes, regions = {}, {}, {}
        for name, labels in (spec.get('points') or {}).items():
            if labels == 'instances':
                cl, n = placed, int(placed.max())
            else:
                cl, n = ndimage.label(np.isin(placed, labels))
            pts[name], sizes[name] = [], []
            for k in range(1, n + 1):
                m = cl == k
                if m.any():      # a point inside the object (its deepest pixel), not its centroid
                    y, x = np.unravel_index(np.argmax(ndimage.distance_transform_edt(m)), m.shape)
                    pts[name].append([float(x), float(y)])
                    sizes[name].append(float(m.sum()))
            regions[f'objects_{name}'] = np.asarray(cl) > 0
        np.savez_compressed(ann_dir(ds) / f'{iid}.npz',
                            subject=ndimage.binary_fill_holes(subject) if subject is not None else np.zeros(0),
                            inner=inner if inner is not None else np.zeros(0),
                            points=json.dumps(pts), sizes=json.dumps(sizes), source='dataset masks', **regions)
        made += 1
    return made


def erased_by_preparation(ds):
    """Share of the referenced structure pixels (dataset-mask references) that image preparation
    painted over with flat white: the background-flattening and main-object steps erasing what
    the user wants measured. 0 when nothing referenced was erased."""
    from .stages.images import render
    total = erased = 0
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str}).set_index('image_id')
    index = pd.read_csv(ds.image_index_path, dtype={'line': str, 'genotype': str}).set_index('image_id')
    d = dict(ds.decision('images') or {})
    d = d.get('decision', d)
    d['canvas_px'] = (ds.config().get('images') or {}).get('canvas_px', d.get('canvas_px'))
    for p in sorted(ann_dir(ds).glob('*.npz')) if ann_dir(ds).exists() else []:
        if p.stem not in meta.index:
            continue
        z = np.load(p)
        fg = np.zeros((512, 512), bool)
        for k in ('subject', 'inner'):
            if z[k].size:
                fg |= z[k].astype(bool)
        for pts in json.loads(str(z['points'])).values():
            for x, y in pts:
                fg[int(round(y)) % 512, int(round(x)) % 512] = True
        if not fg.any():
            continue
        a = np.asarray(Image.open(ds.scaled_dir() / meta.loc[p.stem, 'scaled_filename']).convert('RGB'))
        # The same preparation with its erasing step switched off: a pixel counts as erased
        # only if that step is what turned it white.
        px = index.loc[p.stem].get('pixel_size_um', np.nan)
        b = np.asarray(render(index.loc[p.stem, 'source_path'], d, float(px) if pd.notna(px) else 0.0,
                              float(meta.loc[p.stem].get('scale_factor', 1.0)), erase=False)[0].convert('RGB'))
        painted = (a >= 254).all(axis=2) & ~(b >= 254).all(axis=2)
        total += int(fg.sum())
        erased += int((fg & painted).sum())
    return erased / total if total else 0.0


def progress(ds):
    smp = sample(ds)
    done = {p.stem for p in ann_dir(ds).glob('*.json')} if ann_dir(ds).exists() else set()
    from_masks = {p.stem for p in ann_dir(ds).glob('*.npz')} if ann_dir(ds).exists() else set()
    res = ds.stage_dir('traits') / 'mask_check.json'
    return {'sample': len(smp), 'annotated': len([s for s in smp if s['image_id'] in done]),
            'from_dataset_masks': len([s for s in smp if s['image_id'] in from_masks]),
            'result': json.loads(res.read_text()) if res.exists() else None, 'structures': structures(ds)}
