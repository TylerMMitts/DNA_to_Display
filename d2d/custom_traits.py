# Traits the person defines, and traits the person removes.
#
# A trait d2d did not think of (the barren tip of an ear, lesions on a leaf, the cortex of a
# root) is defined by name and kind, then annotated: outlined on the mask-check sample images in
# the annotation tool (smart select makes that a click or a box per object). An image saved with
# nothing outlined for the trait counts as not having it, which the model needs as much as the
# images that do. From at least MIN_IMAGES annotated images a few-shot segmenter is learned
# (zoo.fewshot_fit: DINOv2-small patch features and a logistic regression), checked by
# cross-validation on the annotated images it did not learn from, and then measures the trait
# on every image, real and generated, like any other trait: it joins the trait recipe as
# recipe['custom'], so measure.measure_array applies it wherever the recipe is used.
#
#   region    one area per image          <name>_area (px or um2), <name>_share of the subject
#   objects   separate countable things   <name>_count, <name>_mean_area, <name>_area_share
#
# Removing a trait takes it out of the scored traits and remembers it (config traits_removed),
# so re-running the traits stage does not bring it back; it can be restored.
import pickle
import re
import time

import numpy as np
import pandas as pd

MIN_IMAGES = 6
KINDS = ('region', 'objects')


def defined(ds):
    return list(ds.config().get('custom_traits') or [])


def removed(ds):
    return list(ds.config().get('traits_removed') or [])


def model_path(ds, name):
    return ds.stage_dir('traits') / f'custom_{name}.pkl'


def _save(ds, items):
    ds.update_config(custom_traits=items)


def _set(ds, name, **fields):
    items = defined(ds)
    for t in items:
        if t['name'] == name:
            t.update(fields)
    _save(ds, items)


def get(ds, name):
    t = next((t for t in defined(ds) if t['name'] == name), None)
    if t is None:
        raise ValueError(f'no trait {name!r}')
    return t


def _taken(ds):
    """Names a new trait may not use: every structure the recipe measures, and the prefixes of
    the columns it writes, so no column of a new trait can shadow an existing one."""
    recipe = (ds.config().get('traits') or {}).get('recipe') or {}
    names = {'subject', 'inner', 'area', 'mean', 'major', 'minor', 'convex', 'total', 'tips', 'depth', 'width',
             'perimeter', 'equivalent', 'eccentricity', 'solidity', 'network', 'root', 'texture', 'dark', 'bright',
             'points', 'skipped', 'custom', 'custom_done', 'line', 'image'}   # also the annotation files' own keys
    names |= {b['name'] for b in recipe.get('blobs') or []}
    names |= {z['structure'] for z in recipe.get('zoo') or []}
    names |= {t['name'] for t in defined(ds)}
    table = ds.results_dir / 'traits' / 'real_image_traits.csv'
    if table.exists():
        names |= {c.split('_')[0] for c in pd.read_csv(table, nrows=0).columns}
    return names


def add(ds, label, kind, description=''):
    label = ' '.join(str(label).split())[:60]
    if not label:
        raise ValueError('give the trait a name')
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}')
    slug = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')[:32] or 'trait'
    if slug[0].isdigit():
        slug = 't_' + slug
    taken = _taken(ds)
    if slug in taken or slug.split('_')[0] in taken:
        slug = 'my_' + slug
    if slug in taken:
        raise ValueError(f'a trait or structure called {slug!r} already exists: choose another name')
    items = defined(ds) + [{'name': slug, 'label': label, 'kind': kind, 'description': str(description)[:300],
                            'status': 'needs annotations', 'created': time.strftime('%Y-%m-%d %H:%M')}]
    _save(ds, items)
    ds.log('traits', f'custom trait added: {label} ({kind}) as {slug}')
    return items[-1]


def delete(ds, name):
    """Remove a custom trait's definition, its learned model and its columns from the scored
    traits. Its annotations stay in the annotation files, so defining it again reuses them."""
    get(ds, name)
    _save(ds, [t for t in defined(ds) if t['name'] != name])
    model_path(ds, name).unlink(missing_ok=True)
    cfg = ds.config().get('traits') or {}
    if cfg.get('traits') is not None:
        recipe = dict(cfg.get('recipe') or {})
        recipe['custom'] = [c for c in recipe.get('custom') or [] if c['name'] != name]
        if not recipe['custom']:
            recipe.pop('custom')
        ds.update_config(traits={'recipe': recipe,
                                 'traits': [t for t in cfg['traits'] if t.get('custom') != name]})
    ds.update_config(traits_removed=[t for t in removed(ds) if t.get('custom') != name])
    _drop_examples(ds, lambda it: it['measured_name'].startswith(name + '_'))
    ds.log('traits', f'custom trait deleted: {name}')


# ---- annotations -------------------------------------------------------------------------------
def annotations(ds, name):
    """(image uint8, mask) for every sample image annotated for this trait (an image saved with
    the trait's tool left empty: mask all False)."""
    import json
    from PIL import Image
    from . import mask_check as MC
    out = []
    folder = MC.ann_dir(ds)
    for s in MC.sample(ds):
        p = folder / f"{s['image_id']}.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text())
        if a.get('skipped') or name not in (a.get('custom_done') or []):
            continue
        img = np.asarray(Image.open(ds.scaled_dir() / s['scaled_filename']).convert('RGB'))
        out.append((img, MC._mask((a.get('custom') or {}).get(name) or [], img.shape[:2])))
    return out


def annotated_counts(ds):
    """{name: (images annotated, images where the trait is present)}, from the files alone."""
    import json
    from . import mask_check as MC
    folder = MC.ann_dir(ds)
    names = [t['name'] for t in defined(ds)]
    n = {k: [0, 0] for k in names}
    ids = {s['image_id'] for s in MC.sample(ds)} if names else set()
    for p in folder.glob('*.json') if names and folder.exists() else []:
        if p.stem not in ids:
            continue
        a = json.loads(p.read_text())
        if a.get('skipped'):
            continue
        for k in names:
            if k in (a.get('custom_done') or []):
                n[k][0] += 1
                n[k][1] += bool((a.get('custom') or {}).get(k))
    return {k: tuple(v) for k, v in n.items()}


# ---- learning ----------------------------------------------------------------------------------
def _objects(m):
    from scipy import ndimage
    lab, n = ndimage.label(m)
    return lab, n


def _r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def cross_validate(refs, kind, folds=5):
    """Learn on all but one fold of the annotated images, predict the held-out fold; how well
    the learned trait matches the annotations on images it never saw."""
    from .zoo import _fewshot_predict, fewshot_fit
    k = min(folds, len(refs))
    iou, truth, pred = [], [], []
    for f in range(k):
        train = [r for i, r in enumerate(refs) if i % k != f]
        test = [r for i, r in enumerate(refs) if i % k == f]
        model = fewshot_fit([r[0] for r in train], [r[1] for r in train])
        for img, t in test:
            p = _fewshot_predict(model, img) if model is not None else np.zeros_like(t)
            union = (t | p).sum()
            if union:
                iou.append(float((t & p).sum() / union))
            if kind == 'region':
                truth.append(float(t.sum())), pred.append(float(p.sum()))
            else:
                truth.append(float(_objects(t)[1])), pred.append(float(_objects(p)[1]))
    truth, pred = np.array(truth), np.array(pred)
    acc = {'images': len(refs), 'folds': k, 'iou': round(float(np.mean(iou)), 3) if iou else None,
           'r': _r(truth, pred)}
    if kind == 'region':
        ok = truth > 0
        acc['area_error_pct'] = round(float(np.mean(np.abs(pred[ok] - truth[ok]) / truth[ok]) * 100), 1) if ok.any() else None
    else:
        acc['count_error'] = round(float(np.mean(np.abs(pred - truth))), 2)
        acc['mean_count'] = round(float(truth.mean()), 2)
    return acc


def verdict(acc):
    v = acc.get('r') if acc.get('r') is not None else acc.get('iou')
    if v is None:
        return 'unknown'
    return 'good' if v >= 0.8 else 'usable' if v >= 0.6 else 'poor'


def learn(ds, name, log=print):
    """Cross-validate, fit on every annotated image, save the model, then measure all images."""
    t = get(ds, name)
    try:
        _set(ds, name, status='learning', error='')
        refs = annotations(ds, name)
        if len(refs) < MIN_IMAGES:
            raise ValueError(f'annotate at least {MIN_IMAGES} images for this trait first ({len(refs)} so far)')
        present = sum(bool(m.any()) for _, m in refs)
        if not present:
            raise ValueError('no annotated image has the trait outlined: outline it where it appears')
        from .zoo import fewshot_fit
        log(f'{name}: cross-validating on {len(refs)} annotated images')
        acc = cross_validate(refs, t['kind'])
        model = fewshot_fit([r[0] for r in refs], [r[1] for r in refs])
        if model is None:
            raise ValueError('every annotated image is the same (all outlined or none): annotate images '
                             'with and without the trait')
        model_path(ds, name).write_bytes(pickle.dumps(model))
        _set(ds, name, status='measuring', accuracy=acc, verdict=verdict(acc), annotated=len(refs),
             present=present, learned=time.strftime('%Y-%m-%d %H:%M'))
        ds.log('traits', f"custom trait {name} learned from {len(refs)} images: "
               f"cross-validated r {acc.get('r')}, IoU {acc.get('iou')} ({verdict(acc)})")
        measure_all(ds, log=log)
        _set(ds, name, status='learned')
    except Exception as e:  # noqa: BLE001 - shown in the dashboard
        _set(ds, name, status='failed', error=f'{type(e).__name__}: {e}')
        ds.log('traits', f'custom trait {name} failed: {e}', level='warning')
        raise


# ---- measuring ---------------------------------------------------------------------------------
def recipe_entries(ds):
    return [{'name': t['name'], 'kind': t['kind'], 'model_path': str(model_path(ds, t['name']))}
            for t in defined(ds) if model_path(ds, t['name']).exists()]


def _columns(name, kind, um):
    area = f'{name}_area_um2' if um else f'{name}_area_px'
    if kind == 'region':
        return [(area, 'area', 'um2' if um else 'px'), (f'{name}_share', 'share of the subject', 'fraction')]
    mean = f'{name}_mean_area_um2' if um else f'{name}_mean_area_px'
    return [(f'{name}_count', 'count', 'count'), (mean, 'mean size', 'um2' if um else 'px'),
            (f'{name}_area_share', 'area share of the subject', 'fraction')]


def merge(ds, recipe, traits):
    """The recipe and trait list with the learned custom traits added and removed traits left out."""
    recipe = dict(recipe)
    entries = recipe_entries(ds)
    if entries:
        recipe['custom'] = entries
    else:
        recipe.pop('custom', None)
    gone = {t['measured_name'] for t in removed(ds)}
    learned = {e['name'] for e in entries}
    out = [t for t in traits if t['measured_name'] not in gone and (not t.get('custom') or t['custom'] in learned)]
    have = {t['measured_name'] for t in out}
    for t in defined(ds):
        if t['name'] not in learned:
            continue
        for col, what, unit in _columns(t['name'], t['kind'], recipe.get('um_per_px') or 0):
            if col not in have and col not in gone:
                out.append({'measured_name': col, 'label': f"{t['label']} {what}", 'unit': unit,
                            'imported_match': '', 'custom': t['name']})
    return recipe, out


def apply(entries, img_float, masks, out):
    """Measure the custom traits on one image (called by measure.measure_array)."""
    from scipy import ndimage
    from .zoo import _fewshot_predict, fewshot_cached
    img = np.round(np.clip(img_float, 0, 1) * 255).astype(np.uint8)
    subj = masks.get('subject')
    s_area = float(subj.sum()) if subj is not None else 0.0
    for e in entries:
        model = fewshot_cached(e['model_path'])
        name = e['name']
        m = _fewshot_predict(model, img) if model is not None else np.zeros(img.shape[:2], bool)
        masks[name] = m
        a = float(m.sum())
        if e['kind'] == 'region':
            out[f'{name}_area_px'] = a
            out[f'{name}_share'] = a / s_area if s_area else np.nan
        else:
            lab, n = ndimage.label(m)
            sizes = np.bincount(lab.ravel())[1:] if n else np.array([])
            out[f'{name}_count'] = float(n)
            out[f'{name}_mean_area_px'] = float(sizes.mean()) if n else 0.0
            out[f'{name}_area_share'] = a / s_area if s_area else np.nan
    return masks, out


def measure_all(ds, log=print):
    """Re-measure every training image with the current recipe and traits (custom ones included,
    removed ones left out), as the traits stage does, and rebuild the example sheets."""
    from .measure import measure_paths
    cfg = ds.config().get('traits') or {}
    if not cfg.get('recipe'):
        raise ValueError('run the traits stage first')
    recipe, traits = merge(ds, cfg['recipe'], cfg.get('traits') or [])
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
    log(f'measuring {len(meta)} images')
    m = measure_paths([ds.scaled_dir() / f for f in meta.scaled_filename], recipe)
    m.insert(0, 'line', meta.genotype.values)
    out = ds.results_dir / 'traits'
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / 'real_image_traits.csv', index=False)
    cols = [t['measured_name'] for t in traits if t['measured_name'] in m]
    m.groupby('line')[cols].mean().to_csv(out / 'real_line_means.csv')
    ds.update_config(traits={'recipe': recipe, 'traits': traits})
    try:
        from .trait_examples import build
        build(ds, traits, recipe, log=lambda msg: None)
    except Exception as e:  # noqa: BLE001 - a figure; never fail for it
        ds.log('traits', f'trait example sheets failed: {e}', level='warning')
    return m


# ---- removing and restoring --------------------------------------------------------------------
def _drop_examples(ds, which):
    import json
    p = ds.results_dir / 'traits' / 'examples' / 'index.json'
    if p.exists():
        items = json.loads(p.read_text())
        p.write_text(json.dumps([it for it in items if not which(it)], indent=1))


def _line_means(ds):
    """real_line_means.csv for the traits now scored (every column stays in the per-image table)."""
    out = ds.results_dir / 'traits'
    if not (out / 'real_image_traits.csv').exists():
        return
    m = pd.read_csv(out / 'real_image_traits.csv', dtype={'line': str})
    cols = [t['measured_name'] for t in (ds.config().get('traits') or {}).get('traits') or [] if t['measured_name'] in m]
    m.groupby('line')[cols].mean().to_csv(out / 'real_line_means.csv')


def remove_trait(ds, measured_name):
    cfg = ds.config().get('traits') or {}
    traits = cfg.get('traits') or []
    t = next((t for t in traits if t['measured_name'] == measured_name), None)
    if t is None:
        raise ValueError(f'{measured_name} is not a scored trait')
    ds.update_config(traits={'traits': [x for x in traits if x['measured_name'] != measured_name]},
                     traits_removed=removed(ds) + [t])
    _line_means(ds)
    _drop_examples(ds, lambda it: it['measured_name'] == measured_name)
    ds.log('traits', f'trait removed: {measured_name}')


def restore_trait(ds, measured_name):
    gone = removed(ds)
    t = next((t for t in gone if t['measured_name'] == measured_name), None)
    if t is None:
        raise ValueError(f'{measured_name} was not removed')
    cfg = ds.config().get('traits') or {}
    ds.update_config(traits={'traits': (cfg.get('traits') or []) + [t]},
                     traits_removed=[x for x in gone if x['measured_name'] != measured_name])
    _line_means(ds)
    ds.log('traits', f'trait restored: {measured_name} (remake the example sheets to see it)')
