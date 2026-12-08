# SNP encoding option F for WiDiv: a few PCs plus gated windows of SNPs.
#
# Option A (widiv_snp_encoding.py) reduces the 90,790 dosages to about 370 PCs.
# That predicts traits from genome-wide relatedness about as well as GBLUP, but
# keeps little of any single SNP (designed QTL R^2 from the PCs: median 0.32,
# rare QTL 0.06), so a designed gene moved its trait by about 0.4% of its
# designed size in generated roots (results/widiv/qtl_contribution/). This
# encoding keeps every SNP reachable:
#   1. a handful of PCs (n_pcs, 32 by default) carry the population structure,
#      the part of the genotype that says which lines are related;
#   2. the SNPs, in genome order, are cut into windows of window_size
#      neighbouring SNPs that never cross a chromosome boundary (about 460 at
#      200). Each window has its own learned linear map from its standardised
#      dosages to window_dim features, so one SNP can carry a weight of its own;
#   3. each window's features pass through a learned hard-concrete gate (the
#      same gates as latent_diffusion/models/window_encoding.py, Louizos et al.
#      2018). The trainer adds a penalty per gate expected to be open, so a
#      window stays open only if it lowers the denoising error by more than that.
# The PCs and gated window features go through the same MLP as the PCA encoder
# and come out as the same tokens, so the UNet and every sampling path are
# unchanged. The encoder takes raw 0/1/2 dosages (missing = -1) and does the
# standardisation itself, so its "projected" input is the dosage row.
#
# Fitted on training lines only, like option A: the standardisation and the PCs
# never see a test line.
#
# LD windows (ld_r2 set, WIDIV_WINDOW_LD_R2 in train_widiv.py): instead of fixed
# runs of window_size SNPs, the windows are LD blocks found on the fitting lines'
# own genotypes. Walking each chromosome in order, a block keeps taking the next
# SNP while that SNP's r^2 with the block's first SNP is at least ld_r2, so every
# SNP in a block is in LD >= ld_r2 with its anchor. Blocks then follow the
# recombination landscape: long where recombination is rare (around centromeres,
# where hundreds of SNPs carry one haplotype), short where it is frequent. On the
# RIL v5 fitting lines, r^2 >= 0.5 gives 146 blocks of 5-495 SNPs (median 33)
# instead of 50 windows of 200. The dataset ships no LD blocks; nothing but the
# fitting lines' dosages is read to find them.

import math

import numpy as np
import torch
import torch.nn as nn

from latent_diffusion.models.window_encoding import BETA, GAMMA, ZETA
from widiv_snp_encoding import DosagePCAEncoder, DosagePCAProjector, QTLOnlyProjector


# LD blocks along one chromosome. z: (lines, SNPs) standardised dosages of the
# fitting lines, SNPs in genome order. Returns a list of index arrays into z's
# columns, contiguous and covering every SNP once. A block starts at an anchor SNP
# and takes each next SNP while r^2(anchor, next) >= r2; the first SNP that falls
# below starts the next block. Monomorphic SNPs (no variance on the fitting lines)
# carry nothing and stay in the current block.
def ld_blocks(z, r2):
    z = np.asarray(z, dtype=np.float64)
    norm = np.sqrt((z * z).sum(0))
    blocks, start, anchor = [], 0, 0
    for j in range(1, z.shape[1]):
        if norm[j] == 0:
            continue
        if norm[anchor] == 0:               # block so far is monomorphic: j becomes its anchor
            anchor = j
            continue
        r = float(z[:, anchor] @ z[:, j]) / (norm[anchor] * norm[j])
        if r * r < r2:
            blocks.append(np.arange(start, j))
            start = anchor = j
    blocks.append(np.arange(start, z.shape[1]))
    return blocks


# Windows cut at LD troughs, for a diverse panel where LD decays faster than the SNP
# spacing and ld_blocks gives tens of thousands of one-SNP blocks (WiDiv: 78,098 at
# r^2 >= 0.5, 89% single SNPs, against 458 fixed windows). Same number of windows as
# fixed ones of `size` SNPs, but each boundary moves from its even position to the
# weakest LD point near it: the cut between SNPs j-1 and j scores the mean r^2 of every
# pair (a, b) with a in the `span` SNPs before it and b in the `span` after; the lowest
# score within +-40% of a window from the even position wins (a recombination hotspot
# leaves the SNPs either side nearly independent). Windows stay 20-180% of `size`, so
# only where the boundaries fall differs from fixed windows, not how many there are or
# roughly how big. z: (lines, SNPs) standardised dosages of one chromosome in genome order.
def ld_cut_windows(z, size, span=10):
    z = np.asarray(z, dtype=np.float64)
    p = z.shape[1]
    k = math.ceil(p / size)
    if k <= 1:
        return [np.arange(p)]
    norm = np.sqrt((z * z).sum(0))
    norm[norm == 0] = np.inf                        # monomorphic SNPs: r = 0 with everything
    score = np.zeros(p + 1)
    count = np.zeros(p + 1)
    for d in range(1, 2 * span):
        r2 = ((z[:, :-d] * z[:, d:]).sum(0) / (norm[:-d] * norm[d:])) ** 2    # r^2(i, i + d)
        for back in range(max(1, d - span + 1), min(d, span) + 1):
            # pairs (a, b) = (j - back, j - back + d) straddle cut j when b >= j, i.e. d >= back
            j = np.arange(back, p - d + back)
            score[j] += r2[j - back]
            count[j] += 1
    score = np.where(count > 0, score / np.maximum(count, 1), np.inf)
    target = p / k
    reach, floor = 0.4 * target, max(1, int(0.2 * target))
    cuts, prev = [], 0
    for i in range(1, k):
        lo = max(prev + floor, int(round(i * target - reach)))
        hi = min(p - floor * (k - i), int(round(i * target + reach)))
        if hi < lo:
            lo = hi = max(prev + 1, min(int(round(i * target)), p - (k - i)))
        c = lo + int(np.argmin(score[lo:hi + 1]))
        cuts.append(c)
        prev = c
    edges = [0] + cuts + [p]
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


class DosageWindowLayout:
    # The fitted part of option F: dosage standardisation and PCs (a
    # DosagePCAProjector) and the window layout. Plays the projector's role in
    # train_widiv.py: transform() gives the encoder's input, which here is the
    # dosage itself; the encoder holds the numbers that turn it into features.

    kind = 'widiv_dosage_windows'

    def __init__(self, window_size=200, n_pcs=32, ld_r2=None, ld_cuts=False):
        self.window_size = int(window_size)
        self.n_pcs = int(n_pcs)
        # None: fixed windows of window_size SNPs. A number: LD-block windows (ld_blocks).
        self.ld_r2 = None if ld_r2 is None else float(ld_r2)
        # True: as many windows as fixed ones, boundaries moved to LD troughs (ld_cut_windows).
        self.ld_cuts = bool(ld_cuts)
        if self.ld_cuts and self.ld_r2 is not None:
            raise ValueError("ld_cuts and ld_r2 are two different window layouts - set one")
        self.pca = None
        self.windows = None             # one list of matrix columns per window, genome order
        self.window_chromosome = None
        self.snp_names = None
        self.positions = None
        # Optional QTL orthogonalisation: every standardised SNP minus what the
        # QTL genotypes linearly predict of it (qtl_beta, fitted on the training
        # lines), so neither the PCs nor the windows can read the QTL. The QTL
        # columns themselves come out exactly 0.
        self.qtl_columns = None
        self.qtl_beta = None

    # chromosomes, positions: per SNP column of the dosage matrix (from the SNP map).
    # orthogonalize_columns: QTL columns to hide (see qtl_columns above).
    def fit(self, dosage, snp_names, chromosomes, positions, verbose=True, orthogonalize_columns=None):
        self.snp_names = list(snp_names)
        self.pca = DosagePCAProjector(n_components=self.n_pcs).fit(dosage, snp_names, verbose=verbose)
        if orthogonalize_columns is not None and len(orthogonalize_columns):
            cols = np.asarray(orthogonalize_columns, dtype=np.int64)
            z = self.pca._standardize(dosage)
            self.qtl_columns = cols
            self.qtl_beta = np.linalg.lstsq(z[:, cols].astype(np.float64), z.astype(np.float64),
                                            rcond=None)[0].astype(np.float32)
            zr = self.standardized(dosage)
            # The PCs of what is left, so the PCs too say nothing linear about the QTL.
            lam, u = np.linalg.eigh((zr @ zr.T).astype(np.float64))
            order = np.argsort(lam)[::-1][:self.n_pcs]
            s = np.sqrt(np.clip(lam[order], 1e-12, None))
            self.pca.components_ = (u[:, order].T.astype(np.float32) @ zr) / s[:, None].astype(np.float32)
            if verbose:
                print(f"  {len(cols)} QTL orthogonalised out of every SNP (largest value left in a QTL "
                      f"column: {float(np.abs(zr[:, cols]).max()):.1e})")
        chromosomes, positions = np.asarray(chromosomes), np.asarray(positions)
        self.positions = positions.tolist()
        order = np.lexsort((positions, chromosomes))
        self.windows, self.window_chromosome = [], []
        z = self.pca._standardize(dosage) if (self.ld_r2 is not None or self.ld_cuts) else None
        for c in dict.fromkeys(chromosomes[order].tolist()):
            cols = order[chromosomes[order] == c]
            if self.ld_r2 is not None:
                blocks = ld_blocks(z[:, cols], self.ld_r2)
            elif self.ld_cuts:
                blocks = ld_cut_windows(z[:, cols], self.window_size)
            else:
                blocks = [np.arange(s, min(s + self.window_size, len(cols)))
                          for s in range(0, len(cols), self.window_size)]
            for b in blocks:
                self.windows.append(cols[b].tolist())
                self.window_chromosome.append(c)
        if verbose:
            sizes = [len(w) for w in self.windows]
            kind = (f"LD blocks (r^2 >= {self.ld_r2:g} with the block's first SNP) of "
                    f"{min(sizes)}-{max(sizes)} SNPs, median {int(np.median(sizes))}"
                    if self.ld_r2 is not None else
                    f"windows cut at LD troughs, {min(sizes)}-{max(sizes)} SNPs, median "
                    f"{int(np.median(sizes))}" if self.ld_cuts else
                    f"windows of up to {self.window_size} SNPs")
            print(f"  {self.n_windows} {kind} on {len(set(self.window_chromosome))} chromosomes, "
                  f"plus {self.n_pcs} PCs")
        return self

    @property
    def n_windows(self):
        return len(self.windows)

    @property
    def n_snps(self):
        return len(self.snp_names)

    # Standardised dosages as the encoder computes them, QTL orthogonalised out if set.
    def standardized(self, dosage):
        z = self.pca._standardize(np.atleast_2d(dosage))
        if self.qtl_columns is not None:
            z = z - z[:, self.qtl_columns] @ self.qtl_beta
        return z

    # The encoder's input: dosages as int8, columns checked by the caller.
    def transform(self, dosage):
        return np.atleast_2d(np.asarray(dosage)).astype(np.int8)

    # Same call as DosagePCAProjector.project_lines; every line is treated alike here.
    def project_lines(self, dosage, line_names):
        return self.transform(dosage)

    @property
    def output_dim(self):
        return self.n_snps

    # (n_windows, longest window) column indices, padded with n_snps, which
    # points at an extra all-zero column the encoder appends before gathering.
    def gather_index(self):
        width = max(len(w) for w in self.windows)
        return np.array([w + [self.n_snps] * (width - len(w)) for w in self.windows], dtype=np.int64)

    # First and last SNP of each window, for the gate report (save_gate_report).
    def window_bounds(self):
        rows = []
        for i, (w, c) in enumerate(zip(self.windows, self.window_chromosome)):
            rows.append({'window': i, 'chr': c, 'first_snp': self.snp_names[w[0]],
                         'last_snp': self.snp_names[w[-1]], 'start_pos': self.positions[w[0]],
                         'end_pos': self.positions[w[-1]], 'n_snps': len(w)})
        return rows

    # Window index of every SNP column, for finding which window a QTL sits in.
    def window_of_column(self):
        out = np.full(self.n_snps, -1)
        for i, w in enumerate(self.windows):
            out[w] = i
        return out

    def check_columns(self, snp_names):
        if list(snp_names) != self.snp_names:
            raise SystemExit("this genotype matrix's SNP columns differ from the ones the "
                             "window layout was fitted on - refusing to encode it")

    def state_dict(self):
        return {'kind': self.kind, 'window_size': self.window_size, 'n_pcs': self.n_pcs,
                'pca': self.pca.state_dict(), 'windows': self.windows,
                'window_chromosome': self.window_chromosome, 'snp_names': self.snp_names,
                'positions': self.positions, 'qtl_columns': self.qtl_columns, 'qtl_beta': self.qtl_beta,
                'ld_r2': self.ld_r2, 'ld_cuts': self.ld_cuts}

    # The saved windows are used as they are, so a checkpoint loads the same
    # blocks it was trained with whatever ld_blocks would find today.
    @classmethod
    def from_state_dict(cls, state):
        obj = cls(state['window_size'], state['n_pcs'], state.get('ld_r2'), state.get('ld_cuts', False))
        obj.pca = DosagePCAProjector.from_state_dict(state['pca'])
        obj.windows = [list(map(int, w)) for w in state['windows']]
        obj.window_chromosome = list(state['window_chromosome'])
        obj.snp_names = list(state['snp_names'])
        obj.positions = list(state['positions'])
        obj.qtl_columns, obj.qtl_beta = state.get('qtl_columns'), state.get('qtl_beta')
        return obj

    @property
    def n_qtl(self):
        return 0 if self.qtl_columns is None else len(self.qtl_columns)


class GatedDosageWindowEncoder(nn.Module):
    # Dosages (B, n_snps) -> tokens (B, num_tokens, embedding_dim).

    # n_qtl > 0: the layout orthogonalises that many QTL out of the dosages
    # (set_layout fills qtl_index and qtl_beta).
    def __init__(self, n_snps, n_pcs, n_windows, window_width, window_dim=4, embedding_dim=256,
                 num_tokens=8, hidden_dim=512, dropout=0.1, init_open=0.9, n_qtl=0):
        super().__init__()
        self.n_qtl = int(n_qtl)
        if self.n_qtl:
            self.register_buffer('qtl_index', torch.zeros(self.n_qtl, dtype=torch.long))
            self.register_buffer('qtl_beta', torch.zeros(self.n_qtl, int(n_snps)))
        self.n_snps, self.n_pcs, self.n_windows = int(n_snps), int(n_pcs), int(n_windows)
        self.window_width, self.window_dim = int(window_width), int(window_dim)
        self.embedding_dim, self.num_tokens, self.hidden_dim = embedding_dim, num_tokens, hidden_dim
        self.dropout, self.init_open = dropout, init_open
        # Fixed numbers from DosageWindowLayout, saved with the weights so a
        # checkpoint encodes dosages on its own (set_layout fills them once).
        self.register_buffer('snp_mean', torch.zeros(self.n_snps))
        self.register_buffer('snp_scale', torch.ones(self.n_snps))
        self.register_buffer('pca_components', torch.zeros(self.n_pcs, self.n_snps))
        self.register_buffer('window_index', torch.full((self.n_windows, self.window_width), self.n_snps,
                                                        dtype=torch.long))
        # Each window's own map from its SNPs to window_dim features; padding
        # slots read a zero column, so they never contribute. Scaled so a
        # window's features start at about unit spread.
        self.window_weight = nn.Parameter(torch.randn(self.n_windows, self.window_width, self.window_dim)
                                          / math.sqrt(self.window_width))
        self.window_bias = nn.Parameter(torch.zeros(self.n_windows, self.window_dim))
        # One gate per window, as GatedWindowEncoder: starts mostly open.
        self.log_alpha = nn.Parameter(torch.full((self.n_windows,), math.log(init_open / (1 - init_open))))
        # True holds every gate at exactly 1 (the trainer's penalty-free warm-up).
        # Not saved: a loaded checkpoint always uses its learned gates.
        self.force_open = False
        input_dim = self.n_pcs + self.n_windows * self.window_dim
        # The same MLP as DosagePCAEncoder / OneHotSNPEncoder.
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_tokens * embedding_dim),
        )
        self.token_positions = nn.Parameter(torch.randn(1, num_tokens, embedding_dim) * 0.02)

    @classmethod
    def for_layout(cls, layout, **kwargs):
        index = layout.gather_index()
        if getattr(layout, 'n_qtl', 0):
            kwargs = {**kwargs, 'n_qtl': layout.n_qtl}
        return cls(layout.n_snps, layout.n_pcs, layout.n_windows, index.shape[1], **kwargs)

    def set_layout(self, layout):
        pca = layout.pca
        with torch.no_grad():
            self.snp_mean.copy_(torch.as_tensor(pca.mean_))
            self.snp_scale.copy_(torch.as_tensor(pca.scale_))
            self.pca_components.copy_(torch.as_tensor(pca.components_))
            self.window_index.copy_(torch.as_tensor(layout.gather_index()))
            if getattr(layout, 'ld_r2', None) is not None or getattr(layout, 'ld_cuts', False):
                # LD blocks differ in size (5 to hundreds of SNPs); the default init
                # scales every window by the widest, which would leave a 5-SNP block's
                # features near zero. Rescale each to start at about unit spread.
                n = torch.tensor([len(w) for w in layout.windows], dtype=self.window_weight.dtype)
                self.window_weight.mul_(torch.sqrt(self.window_width / n)[:, None, None])
            if self.n_qtl:
                self.qtl_index.copy_(torch.as_tensor(layout.qtl_columns))
                self.qtl_beta.copy_(torch.as_tensor(layout.qtl_beta))
        return self

    # Sampled in training (one draw per batch); deterministic in eval, where a
    # gate whose open probability is low enough is exactly 0.
    def gates(self):
        if self.force_open:
            return torch.ones_like(self.log_alpha)
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / BETA)
        else:
            s = torch.sigmoid(self.log_alpha)
        return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)

    # Expected number of open gates: the L0 penalty, differentiable in log_alpha.
    def expected_open(self):
        return self.open_probability().sum()

    def open_probability(self):
        return torch.sigmoid(self.log_alpha - BETA * math.log(-GAMMA / ZETA))

    # Standardised dosages, missing (-1) as 0, as DosagePCAProjector does.
    def standardize(self, dosage):
        x = dosage.float()
        z = (x - self.snp_mean) / self.snp_scale
        z = torch.where(x < 0, torch.zeros_like(z), z)
        if self.n_qtl:
            z = z - z[:, self.qtl_index] @ self.qtl_beta
        return z

    # Each window's features before its gate, (B, n_windows, window_dim).
    def window_features(self, z):
        padded = torch.cat([z, z.new_zeros(z.shape[0], 1)], dim=1)[:, self.window_index]
        return torch.einsum('bnw,nwd->bnd', padded, self.window_weight) + self.window_bias

    def forward(self, dosage):
        z = self.standardize(dosage)
        pcs = z @ self.pca_components.T
        w = self.window_features(z) * self.gates()[None, :, None]
        x = self.net(torch.cat([pcs, w.flatten(1)], dim=1))
        return x.view(-1, self.num_tokens, self.embedding_dim) + self.token_positions

    def config(self):
        return {'n_snps': self.n_snps, 'n_pcs': self.n_pcs, 'n_windows': self.n_windows,
                'window_width': self.window_width, 'window_dim': self.window_dim,
                'embedding_dim': self.embedding_dim, 'num_tokens': self.num_tokens,
                'hidden_dim': self.hidden_dim, 'dropout': self.dropout, 'init_open': self.init_open,
                # Only when set, so configs of runs from before it still match on resume.
                **({'n_qtl': self.n_qtl} if self.n_qtl else {})}


# Any of the encodings (PCA, windows, hybrid) from a WiDiv diffusion checkpoint, in eval mode, with the
# projector that turns a dosage matrix into the encoder's input:
#     encoder, projector = load_widiv_encoder(ckpt)
#     tokens = encoder(torch.tensor(projector.transform(dosage), dtype=torch.float32))
def load_widiv_encoder(ckpt, device='cpu'):
    state = ckpt['snp_projector']
    if state.get('kind') == 'widiv_dosage_hybrid':
        # Imported here: widiv_hybrid_encoding builds on this module.
        from widiv_hybrid_encoding import HybridDosageEncoder, HybridLayout
        projector = HybridLayout.from_state_dict(state)
        encoder = HybridDosageEncoder(**ckpt['snp_encoder_config'])
    elif state.get('kind') == QTLOnlyProjector.kind:
        projector = QTLOnlyProjector.from_state_dict(state)
        encoder = DosagePCAEncoder(**ckpt['snp_encoder_config'])
    elif state.get('kind') == DosageWindowLayout.kind:
        projector = DosageWindowLayout.from_state_dict(state)
        encoder = GatedDosageWindowEncoder(**ckpt['snp_encoder_config'])
    else:
        projector = DosagePCAProjector.from_state_dict(state)
        encoder = DosagePCAEncoder(**ckpt['snp_encoder_config'])
    encoder.load_state_dict(ckpt['snp_encoder_state_dict'])
    return encoder.to(device).eval(), projector
