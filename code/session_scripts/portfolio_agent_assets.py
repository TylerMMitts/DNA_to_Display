# Portfolio page assets for the d2d agent software: what it did with the raw IMPC mouse
# X-rays (dataset impc_bcm_raw in the d2d workspace). Reads the workspace only.
# Writes presentation/portfolio_page/assets/agents/:
#   caught/setup_<width>_raw.webp, _prepared.webp   one mouse from each imaging setup, raw
#                                                  JPEG (legend and all) and as d2d prepared it
#   caught/inverted_<k>.webp, sideways.webp,       images the rules excluded
#   caught/duplicate_<pair>_<k>.webp
#   caught/sees_raw.webp, sees_mask.webp            how the image check sees one X-ray: mouse
#                                                  (gold) and legend panel (blue)
#   pipeline.json                                  the seven stages, who decided each, results
#   drift.json                                     mouse size per imaging setup before/after
#                                                  normalisation; brightness per imaging month
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r'E:/D2D/DNA_to_Display')
sys.path.insert(0, str(ROOT))
from d2d.imaging import border_pixels, objects, open_rgb, subject_mask
from d2d.project import Dataset

OUT = ROOT / 'presentation/portfolio_page/assets/agents'
C = OUT / 'caught'
C.mkdir(parents=True, exist_ok=True)
ds = Dataset('impc_bcm_raw')
idx = pd.read_csv(ds.image_index_path).set_index('image_id')
survey = pd.read_csv(ds.stage_dir('images') / 'survey.csv')
survey = survey[survey.ok.astype(bool)].set_index('image_id')
meta = pd.read_csv(ds.scaled_metadata_path()).set_index('image_id')
excluded = pd.read_csv(ds.stage_dir('images') / 'excluded.csv')


def save(im, path, side=512):
    im = im.convert('RGB')
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(path, quality=86, method=6)


# 1. One mouse per imaging setup: raw and prepared.
setups = []
survey['dims'] = survey.width.astype(int).astype(str) + 'x' + survey.height.astype(int).astype(str)
groups = json.loads((ds.stage_dir('images') / 'scale_groups.json').read_text())
for dims, g in sorted(groups['groups'].items(), key=lambda kv: int(kv[0].split('x')[0])):
    cand = survey[(survey.dims == dims) & survey.index.isin(meta.index)]
    i = cand.index[len(cand) // 2]
    w = dims.split('x')[0]
    save(open_rgb(idx.source_path[i]), C / f'setup_{w}_raw.webp', 640)
    save(Image.open(ds.scaled_dir() / meta.scaled_filename[i]), C / f'setup_{w}_prepared.webp')
    setups.append({'image_width_px': int(w), 'images': g['images'], 'median_mouse_size_px': round(g['median_size_px'], 1),
                   'scale_factor': round(g['factor'], 3), 'raw': f'caught/setup_{w}_raw.webp',
                   'prepared': f'caught/setup_{w}_prepared.webp',
                   'has_legend_panel_share': round(float(survey[survey.dims == dims].edge_panel.mean()), 2)})

# 2. What the rules excluded.
inv = excluded[excluded.reason.str.startswith('inverted')]
side = [i for i in inv.image_id if survey.loc[i, 'bg_brightness'] > 0.95]       # the sideways view on white
k = 0
for i in inv.image_id:
    if i in side:
        save(open_rgb(idx.source_path[i]), C / 'sideways.webp', 512)
    else:
        k += 1
        save(open_rgb(idx.source_path[i]), C / f'inverted_{k}.webp', 512)
dups = excluded[excluded.reason.str.startswith('identical')]
pairs = {}
for i in dups.image_id:
    pairs.setdefault(survey.loc[i, 'thumb_hash'], []).append(i)
for p, (h, ids) in enumerate(sorted(pairs.items()), start=1):
    for j, i in enumerate(ids, start=1):
        save(open_rgb(idx.source_path[i]), C / f'duplicate_{p}_{j}.webp', 512)

# 3. How the check sees one X-ray with a legend.
i = survey[(survey.edge_panel == True) & survey.index.isin(meta.index)].index[7]  # noqa: E712
raw = open_rgb(idx.source_path[i], 900)
raw.thumbnail((640, 640))
a = np.asarray(raw, dtype=np.float32) / 255
lab, main, panels = objects(subject_mask(a, np.median(border_pixels(a), axis=0)))
g = a.mean(axis=2)[..., None].repeat(3, axis=2)
over = g.copy()
over[lab == main] = over[lab == main] * 0.45 + np.array([241, 184, 45]) / 255 * 0.55
for p in panels:
    over[lab == p] = over[lab == p] * 0.45 + np.array([78, 123, 232]) / 255 * 0.55
Image.fromarray((g * 255).astype(np.uint8)).save(C / 'sees_raw.webp', quality=88)
Image.fromarray((np.clip(over, 0, 1) * 255).astype(np.uint8)).save(C / 'sees_mask.webp', quality=88)

# 4. Drift: brightness of the mouse per imaging month (raw), size per setup before/after.
cov = pd.read_csv(ds.metadata_dir / 'line_covariates.csv', dtype=str).set_index('line')
survey['month'] = survey.line.astype(str).map(cov['date-of-experiment'])
by_month = survey.groupby('month').agg(images=('subject_mean', 'size'), subject_brightness=('subject_mean', 'median'),
                                       background_brightness=('bg_brightness', 'median'))
by_month = by_month[by_month.images >= 20].round(4)
report = json.loads((ds.stage_dir('images') / 'report.json').read_text())
(OUT / 'drift.json').write_text(json.dumps({
    'note': 'Raw IMPC BCM X-rays. Mouse size is the square root of the detected mouse area in source pixels; '
            'after = after d2d scaled each imaging setup to the largest one.',
    'size_by_setup': setups,
    'brightness_by_month': [{'month': m, **r} for m, r in by_month.to_dict('index').items()],
    'flagged': report.get('drift_flagged', []),
}, indent=1))

# 5. The pipeline run, stage by stage.
state = json.loads((ds.state_dir / 'state.json').read_text())
titles = {'intake': 'Organize the dataset', 'images': 'Image preprocessing', 'traits': 'Segmentation and traits',
          'genetics': 'Genetic encoding', 'training': 'Training setup', 'qc': 'Quality control',
          'analysis': 'Statistical analysis'}
does = {'intake': 'Finds the images, genotype file and tables; maps every image to its line; adds covariates; splits lines into train and test.',
        'images': 'Surveys every image; removes legends; excludes inverted, duplicate and off-view images; corrects drift between imaging setups.',
        'traits': 'Chooses what to measure on every real and generated image.',
        'genetics': 'Chooses how the genotype is encoded for the model.',
        'training': 'Sizes the model and checks the computer against what training needs: trains here, or exports a bundle with directions for a workstation or cluster and imports the results.',
        'qc': 'Watches the training curves for collapse, divergence and memorisation; picks the checkpoint.',
        'analysis': 'Generates images for held-out lines and scores them against the truth and genomic prediction.'}
stages = [{'stage': s, 'title': titles[s], 'does': does[s], 'status': state[s]['status'],
           'decided_by': state[s].get('decision_source', ''), 'result': state[s].get('message', '')}
          for s in titles]
(OUT / 'pipeline.json').write_text(json.dumps({'dataset': 'IMPC BCM mouse X-rays, raw download', 'stages': stages,
                                               'setups': setups}, indent=1))
print('assets written:', sorted(p.name for p in C.iterdir()))

# 6. End to end: this dataset trained (on the university cluster, through d2d's launcher) and
# scored by the pipeline itself. agents/end_to_end.json and agents/end_to_end/pair_<k>_{real,generated}.webp
E2E = OUT / 'end_to_end'
E2E.mkdir(exist_ok=True)
an = ds.results_dir / 'analysis'
acc = pd.read_csv(an / 'trait_accuracy_validation.csv').set_index('trait')
base = pd.read_csv(an / 'baselines_validation.csv').set_index('trait')
extras = json.loads((an / 'extras_validation.json').read_text())
dist = {d['trait']: d for d in extras['distributions']}
earlier = {t['trait']: t for t in json.loads((ROOT / 'presentation/portfolio_page/assets/mouse/mouse.json').read_text())['traits']}
tr = ROOT / 'd2d' / 'workspace' / 'results' / 'training'
vae = pd.DataFrame(json.loads((tr / 'litevae_impc_bcm_raw_v3' / 'training_history.json').read_text()))
dif = pd.read_csv(tr / 'diffusion_impc_bcm_raw_large_random_qtlonly_vaev3' / 'training_history.csv')
summary = json.loads((tr / 'diffusion_impc_bcm_raw_large_random_qtlonly_vaev3' / 'run_summary.json').read_text())
qc = json.loads((ds.stage_dir('qc') / 'decision.json').read_text())
lm = extras['line_matching']
traits = []
for t, r in acc.iterrows():
    traits.append({'trait': t, 'label': r['label'], 'r_generated': round(float(r.r_generated), 3),
                   'r_genomic_prediction': round(float(r.r_genomic_prediction), 3),
                   'r_sex_and_month_only': round(float(base.loc[t, 'r_covariates_only']), 3),
                   'sd_ratio': round(float(r.sd_ratio), 3),
                   'generated_vs_real_histogram_overlap': round(float(dist[t]['histogram_overlap']), 3),
                   'earlier_hand_built_run_r_generated': round(float(earlier[t]['r_generated']), 3) if t in earlier else None})
# Three validation mice: the real X-ray beside the first generated one (seed 0).
meta_v = pd.read_csv(ds.scaled_metadata_path())
gen_dir = an / 'generated' / 'validation'
mice = sorted({p.stem.rsplit('_seed', 1)[0] for p in gen_dir.glob('*_seed0.png')})
pairs = []
for k, g in enumerate([mice[len(mice) * i // 3] for i in range(3)], start=1):
    real = meta_v[meta_v.genotype.astype(str) == g].scaled_filename.iloc[0]
    save(Image.open(ds.scaled_dir() / real), E2E / f'pair_{k}_real.webp', 512)
    save(Image.open(gen_dir / f'{g}_seed0.png'), E2E / f'pair_{k}_generated.webp', 512)
    pairs.append({'real': f'end_to_end/pair_{k}_real.webp', 'generated': f'end_to_end/pair_{k}_generated.webp'})
(OUT / 'end_to_end.json').write_text(json.dumps({
    'dataset': 'IMPC BCM mouse X-rays, raw download (d2d dataset impc_bcm_raw)',
    'what': 'The whole pipeline on raw data: organised, prepared, traits chosen, encoding chosen, trained on the '
            'university cluster through d2d (LiteVAE then diffusion), checked by QC and scored by the analysis stage.',
    'training': {'where': "the university GPU cluster (Hellbender), through d2d's launcher; the project's trainers unchanged",
                 'litevae': {'epochs': int(vae.epoch.max()), 'best_epoch': int(vae.loc[vae.val_loss.idxmin(), 'epoch']),
                             'best_val_loss': round(float(vae.val_loss.min()), 5)},
                 'diffusion': {'size': summary['model_size'], 'unet_parameters': summary['unet_parameters'],
                               'epochs': int(dif.epoch.max()), 'best_epoch': int(dif.loc[dif.val_loss.idxmin(), 'epoch']),
                               'genotype_gain_heldout': round(float(dif.genotype_gain_heldout.iloc[-1]), 4),
                               'genotype_gain_trained': round(float(dif.genotype_gain_trained.iloc[-1]), 4)}},
    'qc': {'verdict': qc['verdict'], 'notes': qc['notes']},
    'analysis': {'validation_mice': int(acc.n_lines.max()), 'images_generated': int(len(list(gen_dir.glob('*.png')))),
                 'seeds_per_mouse': 4, 'test_mice_sealed': 1403,
                 'mean_r_generated': round(float(acc.r_generated.mean()), 3),
                 'mean_r_genomic_prediction': round(float(acc.r_genomic_prediction.mean()), 3),
                 'line_matching': {'top1': round(lm['top1'], 4), 'chance_top1': round(lm['chance_top1'], 4),
                                   'median_rank': lm['median_rank'], 'chance_median_rank': lm['chance_median_rank'],
                                   'mice': lm['lines']},
                 'traits': traits},
    'pairs': pairs,
    'caveat': 'Sex and imaging month carry most of the predictable signal (see r_sex_and_month_only); this shows the '
              'pipeline running end to end on raw data, not new knockout biology. The earlier hand-built run used its '
              'own preparation, 8 seeds and 728 mice, so its numbers are close but not identical.',
}, indent=1))
print('end to end:', acc.r_generated.mean().round(3), 'vs', acc.r_genomic_prediction.mean().round(3))

# 7. Genes: the analysis stage's GWAS (training mice only) and where each hit acts in the
# generated X-rays. agents/genes.json and agents/genes/<k>_map.webp, <k>_example.webp
GD = OUT / 'genes'
GD.mkdir(exist_ok=True)
gm = json.loads((an / 'gene_maps.json').read_text())
labels = gm.get('labels', {})
genes_out = []
for g in gm['genes']:
    k = g['k']
    save(Image.open(an / g['map']), GD / f'{k}_map.webp', 512)
    if g.get('image_example') and (an / 'gene_maps' / g['image_example']).exists():
        save(Image.open(an / 'gene_maps' / g['image_example']), GD / f'{k}_example.webp', 512)
    genes_out.append({
        'gene': None if g.get('control') else g['marker'], 'control': bool(g.get('control')),
        'trait': g.get('trait'), 'trait_label': labels.get(g.get('trait'), g.get('trait')),
        'gwas_p': g.get('p'), 'carriers': g.get('carriers'),
        'gwas_change_sd': g.get('gwas_change_sd_units'), 'generated_change_sd': g.get('generated_change_sd_units'),
        'reproduced': None if g.get('control') else g.get('reproduced'), 'generated_change_p': g.get('generated_change_p'),
        'map_strength_vs_control': g.get('strength_vs_control'),
        'image_pairs': g.get('pairs'), 'map': f'genes/{k}_map.webp',
        'example': f'genes/{k}_example.webp' if (GD / f'{k}_example.webp').exists() else None})
(OUT / 'genes.json').write_text(json.dumps({
    'what': 'For each trait, a GWAS on the real X-rays of the training mice (knockout gene, adjusted for sex and '
            'imaging month) finds the genes most associated with it. Each hit is then switched on in held-out mice '
            'that do not carry it, the X-ray is redrawn from the same noise, and the mean change is mapped '
            '(gold lighter, blue darker, one colour scale for all genes) and measured. A gene counts as reproduced when the '
            'generated change is clear (p < 0.05) and points the same way as the GWAS.',
    'gwas': {k: gm.get(k) for k in ('lines', 'markers_tested', 'bonferroni_p', 'lambda_gc', 'significant_hits')},
    'genes': genes_out,
    'caveat': 'The GWAS uses few carriers per knockout (3 to 20 mice), and a map shows what the model is sensitive '
              'to, not proven biology. The control column (no association) shows the noise level.',
}, indent=1, default=float))
print('genes:', [(g['gene'], g['trait'], g['reproduced']) for g in genes_out])
