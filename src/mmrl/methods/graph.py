"""Graph stage methods (L26): GCN and GAT autoencoders on a kNN graph of the samples (or a spatial
graph from coordinates). Transductive: the graph covers all samples, as in node-embedding methods;
labels are never used. Loss: masked feature reconstruction + edge reconstruction (inner-product
decoder with negative sampling)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import StageContext, register, to_t
from ..utils import device

GRAPH_DEFAULTS = {"d": 32, "hidden": 128, "k": 15, "graph": "knn", "epochs": 200, "lr": 5e-3, "mask": 0.3}


def knn_edges(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetrized kNN edge list (2 x E) without self loops."""
    from sklearn.neighbors import NearestNeighbors

    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nn_.kneighbors(X)
    src = np.repeat(np.arange(len(X)), k)
    dst = idx[:, 1:].ravel()
    e = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], 1)
    return np.unique(e, axis=1)


def build_graph(X, ctx: StageContext, graph: str, k: int):
    if graph == "spatial":
        if ctx.coords is None:
            raise ValueError("graph='spatial' needs coordinates")
        return knn_edges(ctx.coords, k), "spatial kNN"
    Xr = X
    if X.shape[1] > 50:
        from sklearn.decomposition import PCA

        Xr = PCA(50, random_state=ctx.seed).fit(X[ctx.train_idx]).transform(X)
    return knn_edges(Xr, k), "feature kNN (PCA-50)"


class GCNLayer(nn.Module):
    """H' = D^{-1/2}(A + I)D^{-1/2} H W (Kipf & Welling 2017)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, adj):
        return torch.sparse.mm(adj, self.lin(h))


class GATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al. 2018) over an edge list (self loops included)."""

    def __init__(self, d_in, d_out, heads=4):
        super().__init__()
        assert d_out % heads == 0
        self.h, self.dh = heads, d_out // heads
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dh) * 0.1)

    def forward(self, h, edges):
        src, dst = edges
        n = h.shape[0]
        wh = self.lin(h).view(n, self.h, self.dh)
        e = F.leaky_relu((wh[src] * self.a_src).sum(-1) + (wh[dst] * self.a_dst).sum(-1), 0.2)  # E x heads
        # softmax over the incoming edges of each destination node
        emax = torch.full((n, self.h), -1e9, device=h.device).scatter_reduce(0, dst[:, None].expand_as(e), e, "amax")
        w = torch.exp(e - emax[dst])
        denom = torch.zeros(n, self.h, device=h.device).index_add_(0, dst, w)
        alpha = w / denom[dst].clamp_min(1e-12)
        out = torch.zeros(n, self.h, self.dh, device=h.device).index_add_(0, dst, alpha[..., None] * wh[src])
        return out.reshape(n, -1)


def _norm_adj(edges: np.ndarray, n: int) -> torch.Tensor:
    e = np.concatenate([edges, np.stack([np.arange(n), np.arange(n)])], 1)
    deg = np.bincount(e[0], minlength=n).astype(np.float32)
    val = 1 / np.sqrt(deg[e[0]] * deg[e[1]])
    return torch.sparse_coo_tensor(torch.as_tensor(e), torch.as_tensor(val), (n, n)).coalesce().to(device())


def _graph_ae(X, ctx: StageContext, kind: str, d, hidden, k, graph, epochs, lr, mask):
    torch.manual_seed(ctx.seed)
    n = len(X)
    edges, gdesc = build_graph(X, ctx, graph, k)
    x = to_t(X)
    if kind == "gcn":
        adj = _norm_adj(edges, n)
        l1, l2 = GCNLayer(X.shape[1], hidden).to(device()), GCNLayer(hidden, d).to(device())
        enc = lambda h: l2(F.elu(l1(h, adj)), adj)  # noqa: E731
        mods = [l1, l2]
    else:
        e = np.concatenate([edges, np.stack([np.arange(n), np.arange(n)])], 1)
        et = torch.as_tensor(e, device=device())
        l1, l2 = GATLayer(X.shape[1], hidden).to(device()), GATLayer(hidden, d, heads=1 if d % 4 else 4).to(device())
        enc = lambda h: l2(F.elu(l1(h, et)), et)  # noqa: E731
        mods = [l1, l2]
    dec = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, X.shape[1])).to(device())
    params = [p for m in mods + [dec] for p in m.parameters()]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    pos = torch.as_tensor(edges, device=device())
    rng = np.random.default_rng(ctx.seed)
    hist = []
    for ep in range(epochs):
        m = (torch.rand(n, 1, device=device()) < mask).float()       # mask whole node features
        z = enc(x * (1 - m))
        rec = (((dec(z) - x) ** 2).mean(1) * m.squeeze(1)).sum() / m.sum().clamp_min(1)
        sel = torch.as_tensor(rng.choice(pos.shape[1], min(20000, pos.shape[1]), replace=False), device=device())
        ps = pos[:, sel]
        neg = torch.randint(0, n, ps.shape, device=device())
        zn = F.normalize(z, dim=-1)
        lp = F.binary_cross_entropy_with_logits(5 * (zn[ps[0]] * zn[ps[1]]).sum(-1), torch.ones(ps.shape[1], device=device()))
        ln = F.binary_cross_entropy_with_logits(5 * (zn[neg[0]] * zn[neg[1]]).sum(-1), torch.zeros(ps.shape[1], device=device()))
        loss = rec + lp + ln
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if ctx.deadline.expired():
            break
    with torch.no_grad():
        for mm in mods:
            mm.eval()
        Z = enc(x).cpu().numpy()
    return Z, {"graph": gdesc, "n_edges": int(edges.shape[1]), "k": k,
               "history": {"loss_first_last": [round(hist[0], 4), round(hist[-1], 4)], "epochs_run": len(hist)},
               "transductive": True}


@register("gcn", "graph", "L26 (Kipf & Welling 2017)", needs=(), defaults=GRAPH_DEFAULTS,
          description="Two-layer GCN autoencoder on a kNN (or spatial) graph: masked node-feature + edge reconstruction.")
def gcn(X, ctx: StageContext, d=32, hidden=128, k=15, graph="knn", epochs=200, lr=5e-3, mask=0.3, **_):
    return _graph_ae(X, ctx, "gcn", d, hidden, k, graph, epochs, lr, mask)


@register("gat", "graph", "L26 (Velickovic et al. 2018)", needs=(), defaults=GRAPH_DEFAULTS,
          description="Two-layer graph attention autoencoder (4 heads) on a kNN (or spatial) graph.")
def gat(X, ctx: StageContext, d=32, hidden=128, k=15, graph="knn", epochs=200, lr=5e-3, mask=0.3, **_):
    return _graph_ae(X, ctx, "gat", d, hidden, k, graph, epochs, lr, mask)
