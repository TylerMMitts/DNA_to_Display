# Poster figures, revision 3 (2026-11-27), written to presentation/poster_assets:
#   poster_acc_synthetic.png  simulated maize (RIL v5, 198 unseen validation lines): two scatters
#                             with the designed QTLs' heritability, and the other traits' r and QTL h2
#   poster_acc_real.png       real images (IMPC mouse X-rays, 728 held-out mice): two scatters, and
#                             the other traits' r against genomic prediction
#   poster_g2p_synthetic.png  six designed genes: ground-truth map (from the simulated images, no
#                             model) above the map from swapping the gene in generated roots
#   poster_g2p_real.png       real data: where swapping part of the genome changes the generated
#                             image, for a maize root and a mouse
# Reads only results already computed. QTL heritability comes from the simulation's answer key,
# which is used for evaluation only (never a model input).
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'presentation' / 'poster_assets'
PA = ROOT / 'presentation' / 'portfolio_page' / 'assets'
AK = ROOT / 'dataset' / 'ril_v5' / 'genetic' / 'answer_key_ril_v5'
GM = ROOT / 'results' / 'ril_v5' / 'gene_maps'
GOLD, GOLD_EDGE, GREY, INK, MUTED, RULE = '#F1B82D', '#7A5C00', '#A7A9AC', '#1A1A1A', '#5F6062', '#D9D9D9'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 18, 'axes.edgecolor': RULE, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})

# QTL heritability: the QTL's share of genetic variance x the trait's h2 (answer key).
qt = pd.read_csv(AK / 'qtl_and_scan_baseline__qtl.csv')
H2 = pd.read_csv(AK / 'qtl_and_scan_baseline__traits.csv').set_index('trait').h2.to_dict()
QH2 = {(r.qtl, r.trait): r.pct_genetic_variance * H2[r.trait] for r in qt.itertuples()}
TRAIT_KEY = {'Metaxylem number': 'mx_n', 'Metaxylem diameter': 'mx_diam_um', 'Stele diameter': 'stele_diam_um',
             'Cortex width': 'cortex_width_um', 'Sclerenchyma': 'mcs_layers', 'Aerenchyma': 'rca_pct'}
QTL_NAME = {'shared_stele_mx': 'shared gene', 'mx_diam_add': 'additive gene', 'mx_diam_epi': 'interacting gene',
            'rca_linked1': 'linked gene 1', 'rca_linked2': 'linked gene 2', 'lac_q': 'lacuna gene'}


def qtls_of(trait):
    return [(k, v) for (k, t), v in QH2.items() if t == trait]


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor='white')
    plt.close(fig)


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def scatter(ax, true_z, gen_z, base_z, title, r_gen, r_base, base_name, note):
    lim = float(np.nanpercentile(np.abs(np.r_[true_z, gen_z, base_z]), 99.5)) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, ls='--', lw=1)
    ax.scatter(true_z, base_z, s=14, color=GREY, alpha=0.75, linewidths=0)
    ax.scatter(true_z, gen_z, s=18, color=GOLD, edgecolor=GOLD_EDGE, linewidths=0.5, alpha=0.9)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=20, color=INK, loc='left', fontweight='bold', pad=8)
    ax.text(0.03, 0.97, f'Generated r = {r_gen:.2f}', transform=ax.transAxes, fontsize=16, va='top',
            bbox=dict(boxstyle='square,pad=0.25', fc=GOLD, ec='none'))
    ax.text(0.97, 0.03, f'{base_name} r = {r_base:.2f}', transform=ax.transAxes, fontsize=16, ha='right', va='bottom',
            color='white', bbox=dict(boxstyle='square,pad=0.25', fc='#6E7073', ec='none'))
    ax.set_xlabel(note, fontsize=15, color=INK, labelpad=8)


def side_table(ax, title, header, rows, widths):
    ax.axis('off')
    ax.text(0, 1.0, title, fontsize=18, fontweight='bold', color=INK, va='top', transform=ax.transAxes)
    y, step = 0.83, min(0.135, 0.8 / max(len(rows), 1))
    xs = np.cumsum([0] + widths[:-1])
    for x, h in zip(xs, header):
        ax.text(x, y, h, fontsize=14, color=MUTED, va='top', transform=ax.transAxes, fontweight='bold')
    ax.plot([0, 1], [y - 0.07, y - 0.07], color=RULE, lw=1.2, transform=ax.transAxes, clip_on=False)
    for i, row in enumerate(rows):
        yy = y - 0.1 - i * step
        for j, (x, cell) in enumerate(zip(xs, row)):
            ax.text(x, yy, cell, fontsize=16, color=INK if j else INK, va='top', transform=ax.transAxes,
                    fontweight='bold' if j == 1 else 'normal')


# 1. Synthetic: two scatters with QTL h2, the rest on the side.
acc = json.loads((PA / 'data' / 'accuracy_scatter.json').read_text())
traits = {t['trait']: t for t in (acc['traits'] if isinstance(acc, dict) else acc)}
show = ['Cortex width', 'Stele diameter']
fig = plt.figure(figsize=(17.4, 4.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.12, left=0.01, right=0.995, top=0.9, bottom=0.1)
for k, name in enumerate(show):
    t = traits[name]
    p = pd.DataFrame(t['points'])
    q = sorted(qtls_of(TRAIT_KEY[name]), key=lambda kv: -kv[1])
    note = ('QTL h²: ' + ', '.join(f"{QTL_NAME.get(a, a).replace(' gene', '')} {v:.0f}%" for a, v in q) if len(q) <= 2
            else f'QTL h²: {len(q)} genes, {sum(v for _, v in q):.0f}% in total (largest {q[0][1]:.0f}%)')
    scatter(fig.add_subplot(gs[0, k]), z(p['true']), p['generated_z'], p['gblup_z'], name,
            t['r_generated'], t['r_gblup'], 'GBLUP', note)
rows = []
for name in [n for n in traits if n not in show]:
    t = traits[name]
    q = qtls_of(TRAIT_KEY[name])
    h = (f'{sum(v for _, v in q):.0f}% ({len(q)} genes)' if len(q) > 1 else f'{q[0][1]:.0f}%') if q else 'none designed'
    rows.append([name, f"{t['r_generated']:.2f}", f"{t['r_gblup']:.2f}", h])
side_table(fig.add_subplot(gs[0, 2]), 'Other traits', ['Trait', 'r', 'GBLUP r', 'QTL h²'], rows, [0.4, 0.15, 0.2, 0.25])
save(fig, 'poster_acc_synthetic.png')

# 2. Real images: IMPC mouse X-rays.
m = json.loads((PA / 'mouse' / 'mouse.json').read_text())
mt = {t['trait']: t for t in m['traits']}
br = {b['trait']: b for b in m['breakdown']}
show = ['area_px', 'dark_large_area_share']
fig = plt.figure(figsize=(17.4, 4.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.12, left=0.01, right=0.995, top=0.9, bottom=0.1)
for k, key in enumerate(show):
    t = mt[key]
    p = pd.DataFrame(t['points'])
    scatter(fig.add_subplot(gs[0, k]), p['true_z'], p['generated_z'], p['gp_z'], t['label'],
            t['r_generated'], t['r_genomic_prediction'], 'Genomic', f"sex + imaging month alone: r {br[key]['sex_and_month']:.2f}")
rows = [[t['label'].replace(' (with tail)', ''), f"{t['r_generated']:.2f}", f"{t['r_genomic_prediction']:.2f}",
         f"{br[k]['sex_and_month']:.2f}"] for k, t in mt.items() if k not in show]
side_table(fig.add_subplot(gs[0, 2]), 'Other traits', ['Trait', 'r', 'Genomic r', 'Sex + month r'], rows, [0.42, 0.14, 0.2, 0.24])
save(fig, 'poster_acc_real.png')

# 3. Synthetic gene maps: ground truth above generated.
COMP = ['vessels', 'stele', 'aerenchyma', 'outer', 'cortex']
# Ground truth: the original-image maps' arrays went with the D: drive, so each map is cut from
# the rendered figure (RIL_v5_results/06/qtl_tissue_maps_original_images.png, same colour scale).
TRUTH_FIG = np.asarray(Image.open(ROOT / 'RIL_v5_results/06_genotype_to_phenotype_maps/'
                                  'qtl_tissue_maps_original_images.png').convert('RGB'))
TRUTH_COL = {'shared_stele_mx': 0, 'mx_diam_add': 1, 'mx_diam_epi': 2, 'rca_linked1': 3, 'rca_linked2': 4,
             'lac_q': 5, 'ctx_q1': 6}
TRUTH_X = [67, 534, 1001, 1468, 1935, 2402, 2869]          # left edge of each map (347 px), found by component search


def truth_map(key):
    x = TRUTH_X[TRUTH_COL[key]]
    return TRUTH_FIG[205 - 4:552 + 4, x - 4:x + 347 + 4]


G = np.load(GM / 'gene_maps_methods.npz')
cmap = LinearSegmentedColormap.from_list('gainloss', ['#2F5BD3', '#9DB4EE', '#FFFFFF', '#F7D27A', '#C98A00'])
VMAX = 0.25


def outline_of(tmpl):
    root = tmpl.sum(0) > 0.5
    o = np.zeros(root.shape, bool)
    for j in range(5):
        mm = (tmpl.argmax(0) == j) & root
        o |= mm ^ ndimage.binary_erosion(mm)
    return root, o


def render(mp, root, outline):
    d = np.sign(mp) * np.sqrt(np.clip(np.abs(mp) / VMAX, 0, 1))
    rgb = cmap(TwoSlopeNorm(0, -1, 1)(np.where(root, d, 0)))[..., :3]
    rgb[~root] = 1.0
    rgb[outline] = rgb[outline] * 0.55 + 0.45 * np.array([0.55, 0.55, 0.55])
    return rgb


panels = [('shared_stele_mx', 'stele', 'Shared gene', f"stele, h² {QH2[('shared_stele_mx', 'stele_diam_um')]:.0f}%"),
          ('mx_diam_add', 'vessels', 'Vessel-width gene', f"additive, h² {QH2[('mx_diam_add', 'mx_diam_um')]:.0f}%"),
          ('mx_diam_epi', 'vessels', 'Interacting gene', f"A×A, h² {QH2[('mx_diam_epi', 'mx_diam_um')]:.0f}%"),
          ('rca_linked1', 'aerenchyma', 'Aerenchyma gene', f"h² {QH2[('rca_linked1', 'rca_pct')]:.0f}% each (pair)"),
          ('lac_q', 'aerenchyma', 'Lacuna gene', f"blind trait, h² {QH2[('lac_q', 'n_lacunae')]:.0f}%"),
          ('ctx_q1', 'cortex', 'Cortex gene 1', f"h² {QH2[('ctx_q1', 'cortex_width_um')]:.0f}%")]
groot, gout = outline_of(G['template'])
_ys, _xs = np.nonzero(groot)               # crop the generated maps to the root, like the ground truth
_pad = 3
gy0, gy1, gx0, gx1 = _ys.min() - _pad, _ys.max() + _pad + 1, _xs.min() - _pad, _xs.max() + _pad + 1
fig, axes = plt.subplots(2, 6, figsize=(13.9, 5.6))
for c, (key, tissue, title, sub) in enumerate(panels):
    j = COMP.index(tissue)
    axes[0, c].imshow(truth_map(key))
    axes[1, c].imshow(render(G[f'{key}__tissue'][j], groot, gout)[gy0:gy1, gx0:gx1])
    axes[0, c].set_title(f'{title}\n{sub}', fontsize=14, color=INK, loc='center', linespacing=1.25)
    for a in axes[:, c]:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
axes[0, 0].set_ylabel('Ground truth', fontsize=15, fontweight='bold', color=INK)
axes[1, 0].set_ylabel('Generated', fontsize=15, fontweight='bold', color=INK)
fig.subplots_adjust(left=0.035, right=0.995, top=0.86, bottom=0.01, wspace=0.04, hspace=0.04)
save(fig, 'poster_g2p_synthetic.png')

# 4. Real data maps: maize root (MexMAGIC); the mouse comes from the d2d analysis (poster_mouse_map.py).
HEAT = np.array([241, 184, 45]) / 255


def overlay(base_rgb, heat, gamma=0.8):
    """Base image dimmed, heat (0..1) painted in gold."""
    b = np.asarray(base_rgb, float) / 255
    h = np.clip(heat, 0, 1)[..., None] ** gamma
    return np.uint8(np.clip(b * (1 - h) + HEAT * h, 0, 1) * 255)       # background stays white


# Maize root: genome block 36 of 40 swapped in held-out MEMA042 (same noise), chosen from the
# options sheet; the strongest 30% of the change in gold on the dimmed root.
contrib = json.loads((PA / 'contribution' / 'contribution.json').read_text())
blk = next(b for b in contrib['blocks'] if b['id'] == 36)     # chosen from the options sheet (B36)
root = np.asarray(Image.open(PA / 'contribution' / 'root.webp').convert('RGB').resize((512, 512)), float) / 255
sw = np.asarray(Image.open(PA / 'contribution' / blk['image']).convert('RGB').resize((512, 512)), float) / 255
h = ndimage.gaussian_filter(np.abs(sw - root).mean(-1), 4)
lo, hi = np.percentile(h, 70), np.percentile(h, 99.5)       # the strongest 30% of the change
h = np.clip((h - lo) / (hi - lo), 0, 1)[..., None] ** 0.6
Image.fromarray(np.uint8(root * 255)).save(OUT / 'real_root.png')
Image.fromarray(np.uint8(np.clip(root * 0.45 * (1 - h) + np.array([255, 200, 40]) / 255 * h, 0, 1) * 255)).save(OUT / 'real_root_map.png')
print('root block', blk['id'], blk['first_locus'], '-', blk['last_locus'], blk['n_loci'], 'loci')
print('wrote', sorted(p.name for p in OUT.glob('poster_acc_*')) + ['poster_g2p_synthetic.png'])
