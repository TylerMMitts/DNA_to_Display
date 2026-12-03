# Segmentation and traits: decide what to measure on every image.
#
# Generated images can only be scored by measuring them, so the pipeline always
# needs an image measurement recipe (measure.py), even when the dataset comes
# with traits. Imported traits then do two jobs: they are the truth the
# generated images are compared with, and they validate the recipe (a measured
# trait that tracks an imported one is measuring the right thing).
#
# Analysis runs a broad trial recipe on a sample of training images and reports
# for every candidate measurement how much it varies, how repeatable it is within
# a line (when lines have several images: the between-line share of variance),
# and how well it tracks each imported trait. It draws overlays of the measured
# regions so the agent can see whether "inner region" is a stele or a shadow.
# The decision picks the recipe, names the traits, and says what generated
# images are scored against.
#
# The segmentation zoo (zoo.py) runs here too: SigLIP2 guesses the image type, and when
# the dataset has references (mask-check annotations or its own masks) every applicable
# model is scored on them per structure. The agent confirms the image type and keeps a
# zoo model for a structure only where it beat the classical recipe.
import numpy as np
import pandas as pd

from ..imaging import contact_sheet
from ..measure import DEFAULT_RECIPE, measure_paths, overlay
from ..zoo import IMAGE_TYPES, MODELS, available as zoo_available, choose as zoo_choose, fewshot_path
from .base import NOTES, Stage, array, boolean, integer, number, obj, string

TRIAL_RECIPE = {
    'subject_tolerance': 0.06, 'shape': True, 'intensity': True,
    'inner': {'enabled': True, 'polarity': 'dark'},
    'blobs': [{'name': 'dark_small', 'polarity': 'dark', 'min_area_px': 4, 'max_area_px': 120, 'contrast': 0.10},
              {'name': 'dark_large', 'polarity': 'dark', 'min_area_px': 120, 'max_area_px': 2500, 'contrast': 0.10},
              {'name': 'bright_small', 'polarity': 'bright', 'min_area_px': 4, 'max_area_px': 120, 'contrast': 0.10}],
    'plugin': 'none', 'um_per_px': 0.0,
}
SAMPLE = 300


def between_line_share(df, col):
    """Share of a trait's variance that lies between lines (needs replicate images)."""
    g = df.groupby('line')[col]
    if (g.size() > 1).sum() < 5:
        return np.nan
    total = df[col].var()
    within = g.var().mean()
    return float(max(0.0, 1 - within / total)) if total else np.nan


def _share(c):
    v = c.get('between_line_share')
    return None if v is None or np.isnan(v) else v


class Traits(Stage):
    name = 'traits'
    needs = ('images',)
    effort = 'medium'

    def analyze(self, ds):
        meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
        scaled = ds.scaled_dir()
        sample = meta.sample(min(SAMPLE, len(meta)), random_state=0)
        cfg = ds.config()
        um = _scaled_um_per_px(cfg)
        trial = dict(TRIAL_RECIPE, um_per_px=um)
        # A subject in many pieces (a branched root system): measured as a whole, not by its
        # largest fragment.
        from ..measure import fragmentation
        from ..imaging import open_rgb
        frag = np.array([fragmentation(np.asarray(open_rgb(scaled / f, 512), dtype=np.float32) / 255,
                                       trial['subject_tolerance']) for f in sample.scaled_filename[:24]], float)
        largest_share = float(np.nanmedian(frag[:, 0])) if np.isfinite(frag[:, 0]).any() else np.nan
        piece_width = float(np.nanmedian(frag[:, 1])) if np.isfinite(frag[:, 1]).any() else np.nan
        if largest_share < 0.5 and piece_width < 3.5:      # many thin pieces: a root system
            trial['subject_parts'] = 'all'
        m = measure_paths([scaled / f for f in sample.scaled_filename], trial)
        m.insert(0, 'line', sample.genotype.values)
        out = ds.stage_dir('traits')
        out.mkdir(parents=True, exist_ok=True)
        m.to_csv(out / 'trial_measurements.csv', index=False)

        imported = pd.read_csv(ds.traits_path) if ds.traits_path.exists() else None
        # Measurements only: an ID column carried along (a file name) is not averaged.
        imp_cols = [c for c in (imported.columns if imported is not None else [])
                    if c not in ('line', 'image_id') and pd.api.types.is_numeric_dtype(imported[c])]
        line_means = m.groupby('line').mean(numeric_only=True)
        if imported is not None and 'image_id' in imported:
            imp_line = imported.groupby('line')[imp_cols].mean()
        elif imported is not None:
            imp_line = imported.groupby('line')[imp_cols].mean()
        else:
            imp_line = None

        candidates = []
        for c in [c for c in m.columns if c not in ('line', 'image')]:
            v = m[c].astype(float)
            row = {'trait': c, 'mean': float(v.mean()), 'cv': float(v.std() / abs(v.mean())) if v.mean() else np.nan,
                   'missing': float(v.isna().mean()), 'between_line_share': between_line_share(m, c)}
            if imp_line is not None:
                both = line_means[[c]].join(imp_line, how='inner')
                if len(both) >= 10:
                    r = {t: float(both[c].corr(both[t])) for t in imp_cols}
                    best = max(r, key=lambda t: abs(r[t]) if not np.isnan(r[t]) else -1)
                    row['best_match'] = best
                    row['r_with_best_match'] = r[best]
            candidates.append(row)

        ov = []
        for f in sample.scaled_filename[:12]:
            ov.append(overlay(scaled / f, trial, out / f'overlay_{f}'))
        sheet = contact_sheet(ov, out / 'overlays.png', title='Trial recipe: subject (gold), inner (blue), blobs (red)')
        for p in ov:
            __import__('os').remove(p)

        imported_summary = None
        if imported is not None:
            imported_summary = [{'trait': c, 'n': int(imported[c].notna().sum()), 'mean': float(imported[c].mean()),
                                 'sd': float(imported[c].std())} for c in imp_cols]
        domain = _domain_guess(ds)
        return {
            'zoo': _zoo(ds, sample, scaled),
            'n_measured': int(len(m)), 'um_per_px': um, 'images_per_line': float(meta.groupby('genotype').size().mean()),
            'imported_traits': imported_summary, 'imported_level': ('image' if imported is not None and 'image_id' in imported
                                                                    else 'line' if imported is not None else 'none'),
            'candidates': candidates, 'domain_plugin_available': domain,
            'subject_parts': trial.get('subject_parts', 'largest'),
            'largest_part_share': None if np.isnan(largest_share) else round(largest_share, 3),
            'piece_width_px': None if np.isnan(piece_width) else round(piece_width, 2),
            '_figures': {'overlays': sheet},
        }

    def needs_agent(self, ds, report, default):
        if report['domain_plugin_available'] != 'none':
            return True, 'a domain segmenter could apply; the agent should confirm the image type'
        return True, 'choosing meaningful traits needs a look at the overlays'

    def digest(self, ds, report):
        keep = ('trait', 'cv', 'between_line_share', 'best_match', 'r_with_best_match')
        return {'n_measured': report['n_measured'], 'um_per_px': report['um_per_px'],
                'images_per_line': report['images_per_line'], 'imported_level': report['imported_level'],
                'imported_traits': [t['trait'] for t in (report['imported_traits'] or [])],
                'domain_plugin_available': report['domain_plugin_available'],
                'zoo': report.get('zoo'),
                'candidates': [{k: (round(c[k], 3) if isinstance(c.get(k), float) else c.get(k)) for k in keep if k in c}
                               for c in report['candidates']]}

    def attachments(self, ds, report):
        f = report.get('_figures', {}).get('overlays')
        return [f] if f else []

    def schema(self, ds, report):
        blob = obj({'name': string(), 'polarity': string(enum=['dark', 'bright']),
                    'min_area_px': integer(), 'max_area_px': integer(), 'contrast': number()})
        return obj({
            'recipe': obj({
                'subject_tolerance': number(), 'shape': boolean(), 'intensity': boolean(),
                'subject_parts': string('largest: one solid subject (its largest piece, holes filled). all: a '
                                        'subject in many thin pieces, such as a branched root system: every '
                                        'piece, plus depth, width, convex area and total length.',
                                        enum=['largest', 'all']),
                'inner': obj({'enabled': boolean(), 'polarity': string(enum=['dark', 'bright'])}),
                'blobs': array(blob), 'plugin': string(enum=['none', 'maize_root_cross_section']),
            }),
            'traits': array(obj({'measured_name': string('Column the recipe produces, e.g. inner_diameter_um.'),
                                 'label': string('Readable name, e.g. "Stele diameter".'),
                                 'unit': string(),
                                 'imported_match': string('Imported trait it corresponds to, "" if none.')}),
                            'The traits to report and score, most important first (at most 12).'),
            'image_type': string('What the images show (the router guess in zoo.route, confirmed or corrected).',
                                 enum=list(IMAGE_TYPES) + ['other']),
            'zoo': array(obj({'structure': string('subject, inner, or a blob name'),
                              'model': string(enum=[n for n in MODELS if n != 'generic']),
                              'size_model': string('Model for mean object size when another near model sizes '
                                                   'objects clearly better (zoo.scores size_r); "" for the same model.',
                                                   enum=[''] + list(MODELS))}),
                         'Structures to measure with a zoo model instead of the recipe: only where '
                         'zoo.scores shows that model beating "generic". Empty without scores.'),
            'score_against': string('imported: compare generated line means with the imported traits '
                                    '(the truth); measured: with the same measurement on real images.',
                                    enum=['imported', 'measured']),
            'needs_custom_segmenter': boolean('True if the important structures cannot be measured '
                                              'with this recipe and need an annotated segmentation model.'),
            'notes': NOTES,
        })

    def default_decision(self, ds, report):
        cands = report['candidates']
        # between_line_share is missing (None after the JSON round trip) with one image per line.
        share = _share
        good = [c for c in cands if c['missing'] < 0.1 and (c['cv'] or 0) > 0.03
                and (share(c) is None or share(c) > 0.2)]
        has_imported = any('r_with_best_match' in c for c in cands)
        if has_imported:
            good.sort(key=lambda c: -abs(c.get('r_with_best_match') or 0))
        else:
            good.sort(key=lambda c: -(share(c) or 0))
        # One measurement per underlying trait: with imported traits, the best match for
        # each; otherwise skip any measurement that is 0.95-correlated with one already kept.
        trial = pd.read_csv(ds.stage_dir('traits') / 'trial_measurements.csv')
        chosen, matched = [], set()
        for c in good:
            if has_imported and abs(c.get('r_with_best_match') or 0) > 0.5:
                if c['best_match'] in matched:
                    continue
                matched.add(c['best_match'])
            elif any(abs(trial[c['trait']].corr(trial[k['trait']])) > 0.95 for k in chosen):
                continue
            chosen.append(c)
            if len(chosen) == 12:
                break
        traits = [{'measured_name': c['trait'], 'label': c['trait'].replace('_', ' '),
                   'unit': 'um' if c['trait'].endswith('_um') else 'um2' if c['trait'].endswith('_um2')
                   else 'px' if c['trait'].endswith('_px') else '',
                   'imported_match': c.get('best_match', '') if abs(c.get('r_with_best_match') or 0) > 0.5 else ''}
                  for c in chosen]
        recipe = {k: TRIAL_RECIPE[k] for k in ('subject_tolerance', 'shape', 'intensity', 'inner', 'blobs')}
        recipe['subject_parts'] = report.get('subject_parts', 'largest')
        recipe['plugin'] = report['domain_plugin_available']
        z = report.get('zoo') or {}
        if z.get('learned_blobs'):      # structures defined by the references, not the defaults
            from ..zoo import with_learned
            recipe = with_learned(recipe, z['learned_blobs'])
        route = z.get('route') or []
        return {'recipe': recipe, 'traits': traits,
                'image_type': route[0]['image_type'] if route else 'other',
                'zoo': zoo_choose(z.get('scores') or {}),
                'score_against': 'imported' if report['imported_traits'] else 'measured',
                'needs_custom_segmenter': False,
                'notes': f'Kept {len(traits)} measurements that vary between images and are not missing.'}

    def prompt(self, ds, report):
        return ('Choose what to measure on every image, real and generated. Look at the overlays: '
                'keep measurements whose regions outline real structures, drop ones that trace '
                'noise or background. Prefer traits that vary between lines and that track the '
                'imported traits when there are any. Give each kept trait a readable label. '
                'Confirm or correct the image type the router guessed (zoo.route); where zoo.scores '
                'shows a model segmenting a structure better than "generic", list it in zoo.')

    def apply(self, ds, d):
        meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'line': str, 'genotype': str})
        recipe = dict(d['recipe'], um_per_px=_scaled_um_per_px(ds.config()))
        def usable(m):
            return m == 'generic' or (m in MODELS and zoo_available(m))
        picks = []
        for z in d.get('zoo') or []:
            if z.get('model') in MODELS and zoo_available(z['model']):
                z = dict(z)
                if z.get('size_model') and not usable(z['size_model']):
                    z.pop('size_model')
                picks.append(z)
        if picks:
            recipe['zoo'] = picks
            if any('fewshot_dinov2' in (z['model'], z.get('size_model')) for z in picks):
                recipe['fewshot_path'] = str(fewshot_path(ds))
        m = measure_paths([ds.scaled_dir() / f for f in meta.scaled_filename], recipe)
        m.insert(0, 'line', meta.genotype.values)
        out = ds.results_dir / 'traits'
        out.mkdir(parents=True, exist_ok=True)
        m.to_csv(out / 'real_image_traits.csv', index=False)
        cols = [t['measured_name'] for t in d['traits'] if t['measured_name'] in m]
        m.groupby('line')[cols].mean().to_csv(out / 'real_line_means.csv')
        # What is actually measured: the final recipe's regions, with the chosen segmentation
        # models (the trial overlays show the generic recipe only).
        try:
            stage = ds.stage_dir('traits')
            sample = meta.sample(min(12, len(meta)), random_state=0)
            ov = [overlay(ds.scaled_dir() / f, recipe, stage / f'final_{f}') for f in sample.scaled_filename]
            picks = ', '.join(f"{p['structure']}: {p['model']}" + (f" (size: {p['size_model']})" if p.get('size_model') else '')
                              for p in recipe.get('zoo') or []) or 'generic recipe only'
            contact_sheet(ov, stage / 'final_segmentation.png', title=f'Final segmentation ({picks}): outline gold, inner blue, structures red')
            for p in ov:
                __import__('os').remove(p)
        except Exception as e:  # noqa: BLE001 - a figure; never fail the stage for it
            ds.log('traits', f'final segmentation overlay failed: {e}', level='warning')
        ds.update_config(traits={'recipe': recipe, 'traits': d['traits'], 'score_against': d['score_against'],
                                 'image_type': d.get('image_type', 'other')})
        return {'summary': f'{len(cols)} traits measured on {len(m)} images',
                'traits': cols, 'images': len(m)}


def _scaled_um_per_px(cfg):
    """Pixel size of the 512 px training images, if the source pixel size is known."""
    src = (cfg.get('pipeline') or {}).get('pixel_size_um')
    canvas = (cfg.get('images') or {}).get('canvas_px')
    if src and canvas and cfg.get('images', {}).get('placement') == 'fixed_canvas':
        return float(src) * canvas / 512
    return 0.0


def _domain_guess(ds):
    """'maize_root_cross_section' when the repo's root segmenter exists and the
    images look like round cross-sections; 'none' otherwise."""
    from ..project import PROJECT_ROOT as ROOT
    rep = ds.report('images') or {}
    s = rep.get('subject', {})
    seg = ROOT / 'models' / 'feature_segmentation' / 'feature_segmentation_best.pt'
    # Root cross-sections are round but their outline is irregular (circularity ~0.5).
    if seg.exists() and s.get('circularity_median', 0) > 0.45 and s.get('elongation_median', 9) < 1.3:
        return 'maize_root_cross_section'
    return 'none'


def _zoo(ds, sample, scaled):
    """Router guess and, when references exist, every applicable zoo model scored per
    structure. Never fails the stage: a missing package or GPU is reported instead."""
    from .. import zoo
    out = {'installed': [n for n in zoo.MODELS if zoo.available(n)], 'route': None, 'scores': {}}
    try:
        out['route'] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                        for r in zoo.route([scaled / f for f in sample.scaled_filename[:12]])[:3]]
    except Exception as e:  # noqa: BLE001
        out['route_error'] = f'{type(e).__name__}: {e}'[:200]
    image_type = out['route'][0]['image_type'] if out['route'] else 'other'
    recipe = (ds.config().get('traits') or {}).get('recipe') or TRIAL_RECIPE
    saved = zoo.saved_check(ds)
    try:
        scores = saved['scores'] if saved else zoo.evaluate(ds, image_type, recipe)
        out['learned_blobs'] = saved.get('learned_blobs', []) if saved else zoo.learned_blobs(zoo.references(ds))
        out['scores'] = {s: [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
                         for s, rows in scores.items()}
    except Exception as e:  # noqa: BLE001 - no references yet, or a model failed to load
        out['score_error'] = f'{type(e).__name__}: {e}'[:200]
    if not out['scores']:
        out['note'] = ('No references to score models on: annotate the mask-check sample (or give the '
                       "dataset's masks) and re-run this stage to compare zoo models.")
    return out
