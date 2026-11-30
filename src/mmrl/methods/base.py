"""Shared pieces for all methods: the stage-method registry, MLPs, a minibatch training loop, losses.

A *stage method* maps one feature matrix (all samples) to a representation (all samples). It is
fitted on the training rows only, unless it is transductive (graph methods), and receives:
    X (n x p), ctx: StageContext (train/val index, labels, groups, coordinates, seed, deadline)
and returns Z (n x d) plus an info dict (what was fitted, training history).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import Deadline, device


@dataclass
class StageContext:
    train_idx: np.ndarray
    val_idx: np.ndarray
    labels: np.ndarray | None = None        # string labels for all samples
    groups: np.ndarray | None = None        # 'foreground'/'background' for all samples
    coords: np.ndarray | None = None
    seed: int = 0
    deadline: Deadline = field(default_factory=lambda: Deadline(None))

    def y_codes(self) -> tuple[np.ndarray, list[str]]:
        classes = sorted(set(self.labels))
        lut = {c: i for i, c in enumerate(classes)}
        return np.array([lut[c] for c in self.labels]), classes


@dataclass
class MethodSpec:
    name: str
    family: str                 # e.g. "linear", "contrastive DR", "supervised DR", "self-supervised", "graph"
    lecture: str
    fn: Callable
    needs: tuple = ()           # subset of ("labels", "groups", "graph")
    defaults: dict = field(default_factory=dict)
    description: str = ""

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "lecture": self.lecture, "needs": list(self.needs),
                "defaults": self.defaults, "description": self.description}


STAGES: dict[str, MethodSpec] = {}


def register(name, family, lecture, needs=(), defaults=None, description=""):
    def deco(fn):
        STAGES[name] = MethodSpec(name, family, lecture, fn, tuple(needs), defaults or {}, description)
        return fn
    return deco


# ================================================================ networks

def mlp(d_in: int, hidden: int, d_out: int, depth: int = 2, dropout: float = 0.1, bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth - 1):
        layers += [nn.Linear(d, hidden)] + ([nn.BatchNorm1d(hidden)] if bn else []) + [nn.GELU(), nn.Dropout(dropout)]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def augment(x: torch.Tensor, mask: float = 0.3, noise: float = 0.1) -> torch.Tensor:
    """Vector-data augmentation for self-supervised views: random feature masking + Gaussian noise."""
    keep = (torch.rand_like(x) > mask).float()
    return x * keep + noise * torch.randn_like(x) * x.std(0, keepdim=True).clamp_min(1e-3)


# ================================================================ losses

def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP loss) between paired rows of a and b."""
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    logits = a @ b.T / temperature
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t))


def supcon(z: torch.Tensor, y: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020): positives are same-label samples."""
    z = F.normalize(z, dim=-1)
    sim = z @ z.T / temperature
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logprob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    ok = npos > 0
    return -((logprob * pos).sum(1)[ok] / npos[ok]).mean() if ok.any() else z.sum() * 0


def vicreg(a: torch.Tensor, b: torch.Tensor, inv=25.0, var=25.0, cov=1.0) -> torch.Tensor:
    """VICReg (Bardes et al. 2022): invariance (MSE) + variance hinge + covariance decorrelation."""
    def var_term(z):
        return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()

    def cov_term(z):
        z = z - z.mean(0)
        c = (z.T @ z) / (len(z) - 1)
        off = c - torch.diag(torch.diag(c))
        return (off ** 2).sum() / z.shape[1]

    return inv * F.mse_loss(a, b) + var * (var_term(a) + var_term(b)) + cov * (cov_term(a) + cov_term(b))


def barlow(a: torch.Tensor, b: torch.Tensor, lam: float = 5e-3) -> torch.Tensor:
    """Barlow Twins (Zbontar et al. 2021): cross-correlation of standardized embeddings -> identity."""
    a = (a - a.mean(0)) / (a.std(0) + 1e-5)
    b = (b - b.mean(0)) / (b.std(0) + 1e-5)
    c = a.T @ b / len(a)
    on = ((torch.diagonal(c) - 1) ** 2).sum()
    off = (c ** 2).sum() - (torch.diagonal(c) ** 2).sum()
    return on + lam * off


def dcca_loss(a: torch.Tensor, b: torch.Tensor, reg: float = 1e-3) -> torch.Tensor:
    """Deep CCA (Andrew et al. 2013): minus the sum of canonical correlations, i.e. the nuclear norm
    of T = S11^{-1/2} S12 S22^{-1/2} computed on the minibatch."""
    n, d = a.shape
    a, b = a - a.mean(0), b - b.mean(0)
    s11 = a.T @ a / (n - 1) + reg * torch.eye(d, device=a.device)
    s22 = b.T @ b / (n - 1) + reg * torch.eye(d, device=a.device)
    s12 = a.T @ b / (n - 1)

    def inv_sqrt(s):
        w, v = torch.linalg.eigh(s)
        return v @ torch.diag(w.clamp_min(reg).rsqrt()) @ v.T

    t = inv_sqrt(s11) @ s12 @ inv_sqrt(s22)
    return -torch.linalg.svdvals(t).sum()


# ================================================================ training loop

def train_loop(params, step: Callable[[np.ndarray], torch.Tensor], n_train: int, epochs: int, batch_size: int,
               lr: float, deadline: Deadline, seed: int, val_fn: Callable[[], float] | None = None,
               weight_decay: float = 1e-4, patience: int = 10, on_epoch: Callable | None = None) -> dict:
    """Generic minibatch loop: `step(batch_idx)` returns the loss for training rows `batch_idx`
    (positions into the training index). Early stopping on `val_fn` (lower is better) when given;
    stops at the deadline. Returns a history dict."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    hist: dict[str, Any] = {"train_loss": [], "val_loss": [], "epochs_run": 0, "stopped_by_budget": False,
                            "early_stopped": False}
    best, bad, t0 = math.inf, 0, time.time()
    bs = min(batch_size, n_train)
    for ep in range(epochs):
        perm = rng.permutation(n_train)
        tot, nb = 0.0, 0
        for i in range(0, n_train - bs + 1, bs):  # drop last partial batch (batch statistics need size)
            loss = step(perm[i:i + bs])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot, nb = tot + float(loss), nb + 1
            if deadline.expired():
                break
        sched.step()
        hist["train_loss"].append(tot / max(nb, 1))
        hist["epochs_run"] = ep + 1
        if on_epoch:
            on_epoch(ep)
        if val_fn is not None:
            v = float(val_fn())
            hist["val_loss"].append(v)
            if v < best - 1e-4:
                best, bad = v, 0
            else:
                bad += 1
                if bad >= patience:
                    hist["early_stopped"] = True
                    break
        if deadline.expired():
            hist["stopped_by_budget"] = True
            break
    hist["seconds"] = round(time.time() - t0, 1)
    hist["train_loss"] = [round(x, 5) for x in hist["train_loss"]]
    hist["val_loss"] = [round(x, 5) for x in hist["val_loss"]]
    return hist


def to_t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device())


@torch.no_grad()
def embed_all(net: nn.Module, X: np.ndarray, bs: int = 2048) -> np.ndarray:
    net.eval()
    out = [net(to_t(X[i:i + bs])).float().cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)
