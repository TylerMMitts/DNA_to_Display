"""Pre-training check: how much of the image variation can the genotype predict?

Before any diffusion model is trained, this asks the question the trained model's held-out
genotype gain answers afterwards, with a frozen image encoder and a kernel ridge model in place of
the diffusion model. Each image becomes a DINOv2-small embedding; the line means of the embedding's
top principal components are predicted from the genotype by kernel ridge, cross-validated over
lines, the same unit the trainer splits on.

Reported:
- between_line_share: share of embedding variance between lines rather than within (repeatability).
  Low means the images of one line differ about as much as images of different lines.
- heldout_r2: variance-weighted R^2 of held-out line means predicted from genotype.
- heldout_gain: for held-out images, squared distance to the prediction from a wrong held-out
  line's genotype over the distance to the prediction from the right one, minus 1. The analogue
  of the diffusion model's held-out genotype gain.
- fit_gain: the same on the fitting lines themselves; fit_gain / heldout_gain is how much more
  the lines can be told apart once seen, an analogue of the memorisation ratio.
- shared_genotype_share: share of lines whose genotype row is identical to another line's. When
  high, held-out lines are mostly genotypes already seen, and the check (like training) is easy.
"""
import numpy as np

from .zoo import _dinov2, _device


def embed(paths, batch=32, size=448):
    """DINOv2-small CLS embeddings, (n, 384) float32."""
    from PIL import Image
    proc, model, torch = _dinov2()
    out = []
    for i in range(0, len(paths), batch):
        ims = []
        for p in paths[i:i + batch]:
            im = Image.open(p)
            im.draft('RGB', (size, size))
            im = im.convert('RGB')
            im.thumbnail((size, size))
            ims.append(im)
        with torch.no_grad():
            x = proc(images=ims, return_tensors='pt')['pixel_values'].to(_device())
            out.append(model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def dosage_kernel(x):
    """Linear kernel on standardised dosage (missing = -1, imputed with the column mean)."""
    xf = x.astype(np.float32)
    miss = xf < 0
    if miss.any():
        xf[miss] = np.nan
        mean = np.nanmean(xf, axis=0)
        xf = np.where(miss, np.nan_to_num(mean)[None], xf)
    xf -= xf.mean(0)
    sd = xf.std(0)
    keep = sd > 0
    xf = xf[:, keep] / sd[keep]
    return (xf @ xf.T / max(keep.sum(), 1)).astype(np.float64)


def code_kernel(x):
    """Identity-by-state kernel for categorical codes (founder letters): share of matching loci."""
    k = np.zeros((len(x), len(x)))
    for v in np.unique(x):
        if v < 0:
            continue
        b = (x == v).astype(np.float32)
        k += b @ b.T
    return k / x.shape[1]


def _center(k_tr, k_te):
    m = k_tr.mean(0)
    mm = m.mean()
    return k_tr - m[None] - m[:, None] + mm, k_te - m[None] - k_te.mean(1)[:, None] + mm


def _kernel_ridge(k_tr, y, k_te):
    """Kernel ridge with an intercept; penalty chosen by leave-one-out on the fitting lines.
    Returns (predictions on the fitting lines, predictions on the held-out lines)."""
    kc, kte = _center(k_tr, k_te)
    s, u = np.linalg.eigh(kc)
    s = np.clip(s, 0, None)
    mu = y.mean(0)
    yc = y - mu
    uy = u.T @ yc
    best = None
    for a in s.mean() * np.logspace(-3, 3, 13) + 1e-12:
        h = s / (s + a)
        fit = u @ (h[:, None] * uy)
        hd = (u ** 2) @ h
        loo = ((yc - fit) / np.clip(1 - hd, 1e-6, None)[:, None]) ** 2
        if best is None or loo.sum() < best[0]:
            best = (loo.sum(), a, fit)
    _, a, fit = best
    coef = u @ (uy / (s + a)[:, None])
    return mu + fit, mu + kte @ coef


def _gain(e, own, preds, rng, draws=20):
    """sum |e - wrong|^2 / sum |e - own|^2 - 1 over images, wrong drawn among the other lines."""
    true = ((e - preds[own]) ** 2).sum()
    n = len(preds)
    wrong = 0.0
    for _ in range(draws):
        other = (own + rng.integers(1, n, len(own))) % n
        wrong += ((e - preds[other]) ** 2).sum()
    return float(wrong / draws / true - 1)


def signal_check(emb, img_line, lines, kernel, n_pcs=32, folds=5, seed=0, genotypes=None):
    """emb: (n_images, d) embeddings; img_line: index into `lines` per image; kernel: (L, L).
    Lines with no image are dropped."""
    img_line = np.asarray(img_line)
    used = np.unique(img_line)
    remap = -np.ones(len(lines), int)
    remap[used] = np.arange(len(used))
    il = remap[img_line]
    k = kernel[np.ix_(used, used)]
    L = len(used)

    e = emb - emb.mean(0)
    _, sv, vt = np.linalg.svd(e, full_matrices=False)
    n_pcs = min(n_pcs, len(sv), L - 1)
    z = e @ vt[:n_pcs].T                                   # image scores
    counts = np.bincount(il, minlength=L)
    means = np.zeros((L, n_pcs))
    np.add.at(means, il, z)
    means /= counts[:, None]

    # Repeatability: variance between line means (less its sampling noise) over total.
    within = ((z - means[il]) ** 2).sum(0) / max(len(z) - L, 1)
    between = means.var(0, ddof=1) - within * np.mean(1 / counts)
    total = z.var(0, ddof=1)
    between_share = float(np.clip(between.sum() / total.sum(), 0, 1)) if len(z) > L else float('nan')

    rng = np.random.default_rng(seed)
    order = rng.permutation(L)
    fold_of = np.empty(L, int)
    fold_of[order] = np.arange(L) % folds
    pred_cv = np.zeros_like(means)
    fit_gains, fit_r2 = [], []
    for f in range(folds):
        te, tr = np.where(fold_of == f)[0], np.where(fold_of != f)[0]
        fit, pred = _kernel_ridge(k[np.ix_(tr, tr)], means[tr], k[np.ix_(te, tr)])
        pred_cv[te] = pred
        pos = -np.ones(L, int)
        pos[tr] = np.arange(len(tr))
        m = pos[il] >= 0
        fit_gains.append(_gain(z[m], pos[il[m]], fit, rng))
        fit_r2.append(1 - ((means[tr] - fit) ** 2).sum() / ((means[tr] - means[tr].mean(0)) ** 2).sum())
    r2 = 1 - ((means - pred_cv) ** 2).sum() / ((means - means.mean(0)) ** 2).sum()
    # Held-out gain within each fold, so the wrong genotype is also one the fit never saw.
    num = den = 0.0
    for f in range(folds):
        te = np.where(fold_of == f)[0]
        pos = -np.ones(L, int)
        pos[te] = np.arange(len(te))
        m = pos[il] >= 0
        g = _gain(z[m], pos[il[m]], pred_cv[te], rng)
        true = ((z[m] - pred_cv[te][pos[il[m]]]) ** 2).sum()
        num += (g + 1) * true
        den += true
    heldout_gain = float(num / den - 1)
    fit_gain = float(np.mean(fit_gains))

    out = dict(images=int(len(z)), lines=int(L), images_per_line=float(counts.mean()), n_pcs=int(n_pcs),
               between_line_share=between_share, heldout_r2=float(r2), fit_r2=float(np.mean(fit_r2)),
               heldout_gain=heldout_gain, fit_gain=fit_gain,
               fit_over_heldout=float(fit_gain / heldout_gain) if heldout_gain > 0 else float('inf'))
    if genotypes is not None:
        g = np.ascontiguousarray(genotypes[used])
        _, inv, cnt = np.unique(g.view(np.dtype((np.void, g.dtype.itemsize * g.shape[1]))).ravel(),
                                return_inverse=True, return_counts=True)
        out['distinct_genotypes'] = int(len(cnt))
        out['shared_genotype_share'] = float((cnt[inv] > 1).mean())
    return out


# What the check's held-out gain meant on the seven datasets trained so far (Spearman 0.86 with
# the trained model's held-out genotype gain): RIL 0.71 and mice 0.64 trained well; WiDiv 0.18
# found real signal; tassels 0.12, ears 0.08, GLO-Roots 0.06 and MEMA 0.015 gave the model little
# to generalise from. The memorisation analogue (fit / held-out) is weaker: it missed the tassels.
STRONG, WEAK = 0.15, 0.05


def interpret(r):
    g = r['heldout_gain']
    level = 'strong' if g >= STRONG else 'weak' if g >= WEAK else 'little or none'
    text = {'strong': 'The genotype predicts much of how unseen lines look, so expect a clear held-out genotype gain.',
            'weak': 'The genotype predicts unseen lines only faintly, so expect a small held-out gain and a model '
                    'that learns its training lines more than the genetics; more lines would help most.',
            'little or none': 'The genotype barely predicts unseen lines, so expect little held-out gain.'}[level]
    out = f"Signal check before training: {level} (image-embedding gain {g:.2f} on held-out lines). {text}"
    if r.get('shared_genotype_share', 0) > 0.5:
        out += (f" {r['shared_genotype_share']:.0%} of lines share their genotype with another line, so held-out "
                'lines are mostly genotypes already seen: validation will test new individuals, not new genotypes.')
    return level, out


def check_dataset(ds, cap=16, seed=0):
    """Run the check on a d2d dataset whose images stage has written the scaled images (test lines
    left out). Embeddings are cached in the training stage folder, keyed by the image list."""
    import pandas as pd
    from .stages.genetics import load_genotypes
    lines, _, x = load_genotypes(ds)
    meta = pd.read_csv(ds.scaled_metadata_path(), dtype={'genotype': str})
    if ds.split_path.exists():
        split = pd.read_csv(ds.split_path, dtype={'line': str})
        meta = meta[~meta.genotype.isin(set(split.line[split.split_random == 'test']))]
    idx = {l: i for i, l in enumerate(lines)}
    meta = meta[meta.genotype.isin(idx)]
    meta = meta.sample(frac=1, random_state=seed).groupby('genotype').head(cap).sort_index()
    paths = [ds.scaled_dir() / f for f in meta.scaled_filename]
    cache = ds.stage_dir('training') / 'signal_embeddings.npz'
    keys = np.array([p.name for p in paths])
    emb = None
    if cache.exists():
        c = np.load(cache)
        if len(c['keys']) == len(keys) and (c['keys'] == keys).all():
            emb = c['emb']
    if emb is None:
        emb = embed(paths)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, keys=keys)
    r = signal_check(emb, meta.genotype.map(idx).to_numpy(), lines, dosage_kernel(x), genotypes=x)
    r['level'], r['summary'] = interpret(r)
    return r
