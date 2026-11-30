"""Single-matrix linear and closed-form stage methods.

Unsupervised: identity, PCA, LSI. Contrastive DR (L20; need a foreground/background column):
CPCA, PCPCA, CLVM. Supervised DR (L22-L24; need labels): SIR, SAVE, PLS, supervised PCA, NCA.
All are fitted on training rows and applied to every row.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import StageContext, register, to_t
from ..utils import device


def _center(X, tr):
    mu = X[tr].mean(0)
    return X - mu


def _pca_basis(Xc_train: np.ndarray, d: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(Xc_train, full_matrices=False)
    return vt[:d].T


@register("identity", "none", "-", description="Pass the preprocessed features through unchanged.")
def identity(X, ctx: StageContext, **_):
    return X, {}


@register("pca", "linear (unsupervised)", "L2", defaults={"d": 50},
          description="Principal components of the training rows.")
def pca(X, ctx: StageContext, d: int = 50, **_):
    from sklearn.decomposition import PCA

    d = min(d, X.shape[1], len(ctx.train_idx) - 1)
    p = PCA(d, random_state=ctx.seed).fit(X[ctx.train_idx])
    return p.transform(X), {"explained_variance_ratio_sum": float(p.explained_variance_ratio_.sum())}


@register("lsi", "linear (unsupervised)", "L2 (PCA on TF-IDF)", defaults={"d": 50, "drop_first": True},
          description="Latent semantic indexing: truncated SVD of TF-IDF (ATAC); the first component, "
                      "which tracks sequencing depth, is dropped by default; components are standardized.")
def lsi(X, ctx: StageContext, d: int = 50, drop_first: bool = True, **_):
    from sklearn.decomposition import TruncatedSVD

    k = min(d + int(drop_first), X.shape[1] - 1)
    svd = TruncatedSVD(k, random_state=ctx.seed).fit(X[ctx.train_idx])
    Z = svd.transform(X)[:, int(drop_first):]
    Z = (Z - Z[ctx.train_idx].mean(0)) / (Z[ctx.train_idx].std(0) + 1e-6)
    return Z, {"dropped_first_component": drop_first}


# ---------------------------------------------------------------- contrastive DR (L20)

def _fg_bg(X, ctx):
    tr = ctx.train_idx
    g = ctx.groups[tr]
    fg, bg = tr[g == "foreground"], tr[g == "background"]
    if len(fg) < 3 or len(bg) < 3:
        raise ValueError("contrastive DR needs foreground and background samples in the training split")
    return fg, bg


@register("cpca", "contrastive DR", "L20 (Abid et al. 2018)", needs=("groups",), defaults={"d": 10, "alpha": 1.0},
          description="Top eigenvectors of C_fg - alpha C_bg: variation enriched in the foreground.")
def cpca(X, ctx: StageContext, d: int = 10, alpha: float = 1.0, **_):
    fg, bg = _fg_bg(X, ctx)
    mu_f, mu_b = X[fg].mean(0), X[bg].mean(0)
    cf = np.cov((X[fg] - mu_f).T)
    cb = np.cov((X[bg] - mu_b).T)
    w, v = np.linalg.eigh(cf - alpha * cb)
    V = v[:, np.argsort(-w)[:d]]
    return (X - mu_f) @ V, {"top_eigenvalues": np.sort(w)[::-1][:d].round(4).tolist()}


@register("pcpca", "contrastive DR", "L20 (Li et al. 2024)", needs=("groups",), defaults={"d": 10, "gamma": 0.5},
          description="Probabilistic CPCA: closed-form ML loadings W = U_d (L_d - s2 I)^{1/2} of "
                      "C = (sum x x' - gamma sum y y')/(n - gamma m); embeds by the posterior mean.")
def pcpca(X, ctx: StageContext, d: int = 10, gamma: float = 0.5, **_):
    fg, bg = _fg_bg(X, ctx)
    mu = X[ctx.train_idx].mean(0)
    xf, xb = X[fg] - mu, X[bg] - mu
    n, m = len(fg), len(bg)
    if n - gamma * m <= 0:
        raise ValueError(f"pcpca needs n - gamma*m > 0 (n={n}, m={m}, gamma={gamma}); lower gamma")
    C = (xf.T @ xf - gamma * xb.T @ xb) / (n - gamma * m)
    w, v = np.linalg.eigh(C)
    order = np.argsort(-w)
    w, v = w[order], v[:, order]
    s2 = max(float(w[d:].mean()), 1e-6)
    W = v[:, :d] * np.sqrt(np.clip(w[:d] - s2, 1e-8, None))
    M = W.T @ W + s2 * np.eye(d)
    Z = (X - mu) @ W @ np.linalg.inv(M).T   # posterior mean E[z|x] = M^{-1} W' (x - mu)
    return Z, {"sigma2": s2}


@register("clvm", "contrastive DR", "L20 (Severson et al. 2018)", needs=("groups",),
          defaults={"d_shared": 10, "d_fg": 5, "epochs": 300, "lr": 0.05},
          description="Contrastive latent variable model: fg ~ N(mu_x, SS'+WW'+s2 I), bg ~ N(mu_y, SS'+s2 I); "
                      "ML fit by gradient ascent on the exact marginal likelihood (instead of EM); "
                      "representation = posterior mean of the foreground-specific factors t.")
def clvm(X, ctx: StageContext, d_shared: int = 10, d_fg: int = 5, epochs: int = 300, lr: float = 0.05, **_):
    fg, bg = _fg_bg(X, ctx)
    torch.manual_seed(ctx.seed)
    p = X.shape[1]
    xf, xb = to_t(X[fg]), to_t(X[bg])
    mf, mb = xf.mean(0), xb.mean(0)
    cf, cb = torch.cov((xf - mf).T), torch.cov((xb - mb).T)
    S = torch.nn.Parameter(0.1 * torch.randn(p, d_shared, device=device()))
    W = torch.nn.Parameter(0.1 * torch.randn(p, d_fg, device=device()))
    log_s2 = torch.nn.Parameter(torch.zeros((), device=device()))
    opt = torch.optim.Adam([S, W, log_s2], lr=lr)
    eye = torch.eye(p, device=device())

    def nll(C, A, n):  # Gaussian negative log-likelihood per sample (up to constants)
        L = torch.linalg.cholesky(A)
        return 0.5 * (2 * torch.log(torch.diagonal(L)).sum() + torch.cholesky_solve(C, L).diagonal().sum())

    hist = []
    for ep in range(epochs):
        s2 = log_s2.exp()
        loss = nll(cf, S @ S.T + W @ W.T + s2 * eye, len(fg)) * len(fg) + nll(cb, S @ S.T + s2 * eye, len(bg)) * len(bg)
        loss = loss / (len(fg) + len(bg))
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if ctx.deadline.expired():
            break
    with torch.no_grad():
        s2 = log_s2.exp()
        Lmat = torch.cat([S, W], 1)                       # x = mu + [S W][z; t] + e
        M = Lmat.T @ Lmat + s2 * torch.eye(d_shared + d_fg, device=device())
        post = torch.linalg.solve(M, Lmat.T @ (to_t(X) - mf).T).T
        Z = post[:, d_shared:].cpu().numpy()              # foreground-specific factors
    return Z, {"nll_first_last": [round(hist[0], 4), round(hist[-1], 4)], "sigma2": float(s2)}


# ---------------------------------------------------------------- supervised DR (L22-L24)

def _whiten(X, tr, max_dim=50, seed=0):
    """Standardized coordinates z = S^{-1/2}(x - mu); high-dimensional inputs are first reduced to
    `max_dim` principal components so S is well conditioned."""
    Xc = _center(X, tr)
    if X.shape[1] > max_dim:
        V = _pca_basis(Xc[tr], max_dim)
        Xc = Xc @ V
    S = np.cov(Xc[tr].T) + 1e-6 * np.eye(Xc.shape[1])
    w, v = np.linalg.eigh(S)
    Sih = v @ np.diag(w ** -0.5) @ v.T
    return Xc @ Sih


@register("sir", "supervised DR", "L22 (Li 1991)", needs=("labels",), defaults={"d": 10},
          description="Sliced inverse regression with classes as slices: top eigenvectors of "
                      "sum_h p_h zbar_h zbar_h' in whitened coordinates (inputs reduced to 50 PCs first).")
def sir(X, ctx: StageContext, d: int = 10, **_):
    Z = _whiten(X, ctx.train_idx, seed=ctx.seed)
    y = ctx.labels[ctx.train_idx]
    Zt = Z[ctx.train_idx]
    M = sum((y == c).mean() * np.outer(Zt[y == c].mean(0), Zt[y == c].mean(0)) for c in np.unique(y))
    w, v = np.linalg.eigh(M)
    d = min(d, len(np.unique(y)) - 1, Z.shape[1])
    return Z @ v[:, np.argsort(-w)[:d]], {"d_used": d, "note": "SIR recovers at most (#classes - 1) directions"}


@register("save", "supervised DR", "L22 (Cook & Weisberg 1991)", needs=("labels",), defaults={"d": 10},
          description="Sliced average variance estimation: top eigenvectors of sum_h p_h (I - Cov_h)^2 in "
                      "whitened coordinates (inputs reduced to 50 PCs first).")
def save(X, ctx: StageContext, d: int = 10, **_):
    Z = _whiten(X, ctx.train_idx, seed=ctx.seed)
    y = ctx.labels[ctx.train_idx]
    Zt = Z[ctx.train_idx]
    I = np.eye(Z.shape[1])
    M = np.zeros_like(I)
    for c in np.unique(y):
        zc = Zt[y == c]
        if len(zc) < 3:
            continue
        D = I - np.cov(zc.T)
        M += (y == c).mean() * D @ D
    w, v = np.linalg.eigh(M)
    return Z @ v[:, np.argsort(-w)[:min(d, Z.shape[1])]], {}


@register("pls", "supervised DR", "L23", needs=("labels",), defaults={"d": 10},
          description="Partial least squares against one-hot labels (x-scores as the representation).")
def pls(X, ctx: StageContext, d: int = 10, **_):
    from sklearn.cross_decomposition import PLSRegression

    yc, classes = ctx.y_codes()
    Y = np.eye(len(classes))[yc]
    m = PLSRegression(n_components=min(d, X.shape[1]), scale=False).fit(X[ctx.train_idx], Y[ctx.train_idx])
    return m.transform(X), {}


@register("spca", "supervised DR", "L23 (Bair et al. 2006)", needs=("labels",), defaults={"d": 10, "n_features": 200},
          description="Supervised PCA: keep the features most associated with the label (ANOVA F on "
                      "training rows), then PCA on them.")
def spca(X, ctx: StageContext, d: int = 10, n_features: int = 200, **_):
    from sklearn.feature_selection import f_classif

    F, _ = f_classif(X[ctx.train_idx], ctx.labels[ctx.train_idx])
    keep = np.argsort(-np.nan_to_num(F))[:min(n_features, X.shape[1])]
    Z, info = pca(X[:, keep], ctx, d=d)
    return Z, {"n_features_kept": len(keep), **info}


@register("nca", "metric learning", "L24 (Goldberger et al. 2004)", needs=("labels",),
          defaults={"d": 10, "max_train": 3000, "pca_first": 50},
          description="Neighbourhood components analysis (linear metric learning for kNN), on PCA-reduced "
                      "inputs and a training subsample for speed.")
def nca(X, ctx: StageContext, d: int = 10, max_train: int = 3000, pca_first: int = 50, **_):
    from sklearn.neighbors import NeighborhoodComponentsAnalysis

    Xr = pca(X, ctx, d=pca_first)[0] if X.shape[1] > pca_first else X
    rng = np.random.default_rng(ctx.seed)
    tr = ctx.train_idx if len(ctx.train_idx) <= max_train else rng.choice(ctx.train_idx, max_train, replace=False)
    m = NeighborhoodComponentsAnalysis(n_components=min(d, Xr.shape[1]), random_state=ctx.seed, max_iter=100)
    m.fit(Xr[tr], ctx.labels[tr])
    return m.transform(Xr), {"n_train_used": len(tr)}
