# Poster figures for the mentor's revision (2026-11-25), written to presentation/poster_assets:
#   poster_trait_r.png      r per trait, generated vs GBLUP, 198 unseen RIL v5 lines (replaces six scatters)
#   poster_qtl_swap.png     each designed QTL swapped (+-2 cM block) on 48 unseen lines x 2 seeds:
#                           share of the true effect the generated roots reproduce, with 95% intervals
#   poster_mouse_scatter.png  real data: two IMPC traits on 728 held-out mice, generated vs genomic prediction
#   mouse_real.png, mouse_generated.png   one held-out mouse, real and generated X-ray
#   mema_root.png, mema_heat.png          held-out MexMAGIC root, plain and with the genome-block heatmap
# Reads only results already computed (RIL_v5_results/, presentation/portfolio_page/assets/).
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'presentation' / 'poster_assets'
PA = ROOT / 'presentation' / 'portfolio_page' / 'assets'
RIL = ROOT / 'RIL_v5_results'
GOLD, GOLD_EDGE, GREY, INK, MUTED, RULE = '#F1B82D', '#7A5C00', '#A7A9AC', '#1A1A1A', '#5F6062', '#D9D9D9'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 20, 'axes.edgecolor': RULE, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor='white')
    plt.close(fig)


# 1. r per trait (validation lines, as on the stat cards).
acc = json.loads((PA / 'data' / 'accuracy_scatter.json').read_text())
traits = acc['traits'] if isinstance(acc, dict) and 'traits' in acc else acc
rows = [(t['trait'], t['r_generated'], t['r_gblup']) for t in traits]
fig, ax = plt.subplots(figsize=(17.4, 3.7))
x = np.arange(len(rows)); w = 0.36
gen = ax.bar(x - w / 2, [r[1] for r in rows], w, color=GOLD, edgecolor=GOLD_EDGE, linewidth=1, label='Generated images')
gb = ax.bar(x + w / 2, [r[2] for r in rows], w, color=GREY, label='GBLUP (genomic prediction)')
for bars in (gen, gb):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f'{b.get_height():.2f}', ha='center', va='bottom',
                fontsize=21, color=INK)
ax.set_xticks(x, [r[0].replace(' ', chr(10), 1) for r in rows], fontsize=21, color=INK)
ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1.0]); ax.set_ylabel('r with true value', fontsize=19)
fig.legend(handles=[gen, gb], loc='upper right', ncol=2, frameon=False, fontsize=21)
fig.tight_layout(rect=(0, 0, 1, 0.86)); save(fig, 'poster_trait_r.png')

# 2. QTL swap: share of each designed gene's effect reproduced (windows model, block swap).
s = pd.read_csv(RIL / '04_qtl_only_and_qtl_removed_models' / 'qtl_swap_summary.csv')
s = s[s.on_target & (s.model == 'windows') & (s.edit == 'block')]
truth = pd.read_csv(RIL / '05_gwas' / 'gwas_vs_designed_qtl.csv').set_index(['qtl', 'trait'])
names = {'shared_stele_mx': 'Shared gene', 'mx_diam_add': 'Vessel-width gene', 'mx_diam_epi': 'Interacting gene',
         'rca_linked1': 'Aerenchyma gene 1', 'rca_linked2': 'Aerenchyma gene 2'}
names.update({f'ctx_q{k}': f'Cortex gene {k}' for k in range(1, 9)})
tnames = {'stele_diam_um': 'stele diameter', 'mx_n': 'metaxylem number', 'mx_diam_um': 'metaxylem diameter',
          'cortex_width_um': 'cortex width', 'rca_pct': 'aerenchyma'}
q = pd.DataFrame([{'label': f"{names[r.qtl]} → {tnames[r.trait]}", 'pct': truth.loc[(r.qtl, r.trait), 'true_pct_genetic'],
                   'pairs': r.n_pairs, 'y': r.slope_rel, 'lo': r.slope_lo_rel, 'hi': r.slope_hi_rel} for r in s.itertuples()])
q = q.sort_values('pct', ascending=True).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(17.4, 6.15))
ax.axvline(1, color=GOLD_EDGE, ls='--', lw=1.5); ax.axvline(0, color=RULE, lw=1.5)
ax.hlines(q.index, q.lo, q.hi, color=GOLD_EDGE, lw=2.5)
ax.scatter(q.y, q.index, s=150, color=GOLD, edgecolor=GOLD_EDGE, linewidth=1.5, zorder=3)
ax.set_yticks(q.index, q.label, fontsize=20, color=INK)
ax.set_xlim(-0.05, 1.4); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
ax.set_xlabel("share of the gene's true effect reproduced in the generated roots", fontsize=20)
ax.text(1.01, len(q) - 0.35, 'full effect', color=GOLD_EDGE, fontsize=19, va='center')
for i, r in q.iterrows():
    ax.text(1.4, i, f"{r.pct:g}%", ha='right', va='center', fontsize=19, color=MUTED)
ax.text(1.4, len(q) - 0.1, 'gene\'s share of\ngenetic variance', ha='right', va='bottom', fontsize=17, color=MUTED)
ax.set_ylim(-0.6, len(q) + 0.9)
fig.tight_layout(); save(fig, 'poster_qtl_swap.png')
q.to_csv(OUT / 'poster_qtl_swap.csv', index=False)

# 3. Mouse: two traits, held-out mice.
m = json.loads((PA / 'mouse' / 'mouse.json').read_text())
pick = [t for t in m['traits'] if t['trait'] in ('area_px', 'dark_large_area_share')]
fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.25), sharey=True)
for ax, t in zip(axes, pick):
    p = pd.DataFrame(t['points'])
    lim = np.nanpercentile(np.abs(p[['true_z', 'generated_z', 'gp_z']].values), 99.5)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, ls='--', lw=1)
    ax.scatter(p.true_z, p.gp_z, s=8, color=GREY, alpha=0.7, linewidths=0)
    ax.scatter(p.true_z, p.generated_z, s=10, color=GOLD, edgecolor=GOLD_EDGE, linewidths=0.4, alpha=0.85)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(t['label'], fontsize=20, color=INK, loc='left', fontweight='bold')
    ax.text(0.03, 0.97, f"Generated r = {t['r_generated']:.2f}", transform=ax.transAxes, fontsize=17, va='top',
            bbox=dict(boxstyle='square,pad=0.2', fc=GOLD, ec='none'))
    ax.text(0.97, 0.03, f"Genomic r = {t['r_genomic_prediction']:.2f}", transform=ax.transAxes, fontsize=17,
            ha='right', va='bottom', color='white', bbox=dict(boxstyle='square,pad=0.2', fc='#6E7073', ec='none'))
    ax.set_xlabel('real X-ray', fontsize=17)
axes[0].set_ylabel('prediction', fontsize=17)
fig.tight_layout(); save(fig, 'poster_mouse_scatter.png')

hero = next(p for p in m['pairs'] if p['mouse'] == 'M01151')
ims = {k: Image.open(PA / 'mouse' / hero[k]).convert('RGB') for k in ('real', 'generated')}
dark = np.zeros(ims['real'].size[::-1], bool)
for im in ims.values():
    dark |= np.asarray(im.convert('L')) < 235
ys, xs = np.nonzero(dark)
cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * 1.08
box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
for k, im in ims.items():
    im.crop(box).save(OUT / f'mouse_{k}.png')

# 4. MexMAGIC held-out root, plain and with the genome-block heatmap.
root = Image.open(PA / 'contribution' / 'root.webp').convert('RGBA')
heat = Image.open(PA / 'contribution' / 'heatmap_total.png').convert('RGBA').resize(root.size)
root.convert('RGB').save(OUT / 'mema_root.png')
dim = Image.blend(root, Image.new('RGBA', root.size, (0, 0, 0, 255)), 0.35)
Image.alpha_composite(dim, heat).convert('RGB').save(OUT / 'mema_heat.png')
print(q[['pct', 'y', 'lo', 'hi']].round(2).to_string())
print('wrote', sorted(p.name for p in OUT.glob('poster_*')))
