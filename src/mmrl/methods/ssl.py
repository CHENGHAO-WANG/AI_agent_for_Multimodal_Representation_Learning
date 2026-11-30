"""Single-modality self-supervised stage methods (L25) on vector features, with augmentation by random
feature masking + Gaussian noise: SimCLR, MoCo, BYOL, SimSiam, and a masked autoencoder.
Encoder: MLP (p -> hidden -> d). Fitted on training rows; validation loss for early stopping."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import StageContext, augment, embed_all, info_nce, mlp, register, to_t, train_loop
from ..utils import device

SSL_DEFAULTS = {"d": 32, "hidden": 256, "depth": 2, "epochs": 100, "batch_size": 256, "lr": 1e-3,
                "mask": 0.3, "noise": 0.1}


def _setup(X, ctx, d, hidden, depth):
    torch.manual_seed(ctx.seed)
    enc = mlp(X.shape[1], hidden, d, depth).to(device())
    Xt, Xv = to_t(X[ctx.train_idx]), to_t(X[ctx.val_idx]) if len(ctx.val_idx) else None
    return enc, Xt, Xv


def _val(loss_fn, Xv, nets):
    def f():
        if Xv is None:
            return 0.0
        for n in nets:
            n.eval()
        with torch.no_grad():
            torch.manual_seed(0)
            return float(loss_fn(Xv[:2048]))
    return f


def _run(X, ctx, loss_fn, nets, enc, Xt, Xv, epochs, batch_size, lr, on_epoch=None):
    params = [p for n in nets for p in n.parameters() if p.requires_grad]

    def step(b):
        for n in nets:
            n.train()
        return loss_fn(Xt[b])

    hist = train_loop(params, step, len(Xt), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                      _val(loss_fn, Xv, nets) if Xv is not None else None, on_epoch=on_epoch)
    return embed_all(enc, X), {"history": hist}


@register("simclr", "self-supervised (contrastive)", "L25 (Chen et al. 2020)", defaults={**SSL_DEFAULTS, "temperature": 0.2},
          description="Two augmented views per sample; NT-Xent (InfoNCE) on a projection head.")
def simclr(X, ctx: StageContext, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3,
           noise=0.1, temperature=0.2, **_):
    enc, Xt, Xv = _setup(X, ctx, d, hidden, depth)
    head = mlp(d, hidden, 64, 2).to(device())

    def loss(x):
        return info_nce(head(enc(augment(x, mask, noise))), head(enc(augment(x, mask, noise))), temperature)

    return _run(X, ctx, loss, [enc, head], enc, Xt, Xv, epochs, batch_size, lr)


@register("moco", "self-supervised (contrastive)", "L25 (He et al. 2020)",
          defaults={**SSL_DEFAULTS, "temperature": 0.2, "queue": 4096, "momentum": 0.99},
          description="Momentum encoder for keys and a queue of past keys as negatives.")
def moco(X, ctx: StageContext, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3,
         noise=0.1, temperature=0.2, queue=4096, momentum=0.99, **_):
    enc, Xt, Xv = _setup(X, ctx, d, hidden, depth)
    head = mlp(d, hidden, 64, 2).to(device())
    k_enc, k_head = copy.deepcopy(enc), copy.deepcopy(head)
    for p in list(k_enc.parameters()) + list(k_head.parameters()):
        p.requires_grad = False
    state = {"queue": F.normalize(torch.randn(queue, 64, device=device()), dim=-1), "ptr": 0}

    def loss(x):
        q = F.normalize(head(enc(augment(x, mask, noise))), dim=-1)
        with torch.no_grad():
            if enc.training:
                for a, b in zip(list(enc.parameters()) + list(head.parameters()),
                                list(k_enc.parameters()) + list(k_head.parameters())):
                    b.mul_(momentum).add_(a.detach(), alpha=1 - momentum)
            k_enc.train(enc.training)
            k_head.train(enc.training)
            k = F.normalize(k_head(k_enc(augment(x, mask, noise))), dim=-1)
        logits = torch.cat([(q * k).sum(1, keepdim=True), q @ state["queue"].clone().T], 1) / temperature
        out = F.cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))
        if enc.training:  # enqueue the newest keys, dequeue the oldest
            i, n = state["ptr"], len(k)
            idx = (torch.arange(n, device=k.device) + i) % queue
            state["queue"][idx] = k
            state["ptr"] = (i + n) % queue
        return out

    return _run(X, ctx, loss, [enc, head], enc, Xt, Xv, epochs, batch_size, lr)


def _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, momentum, use_target):
    enc, Xt, Xv = _setup(X, ctx, d, hidden, depth)
    proj = mlp(d, hidden, 64, 2).to(device())
    pred = mlp(64, hidden, 64, 2).to(device())
    tgt_enc, tgt_proj = copy.deepcopy(enc), copy.deepcopy(proj)
    for p in list(tgt_enc.parameters()) + list(tgt_proj.parameters()):
        p.requires_grad = False

    def neg_cos(p, z):
        return -(F.normalize(p, dim=-1) * F.normalize(z.detach(), dim=-1)).sum(-1).mean()

    def loss(x):
        v1, v2 = augment(x, mask, noise), augment(x, mask, noise)
        p1, p2 = pred(proj(enc(v1))), pred(proj(enc(v2)))
        if use_target:  # BYOL: targets from the momentum (EMA) network
            with torch.no_grad():
                tgt_enc.train(enc.training)
                tgt_proj.train(enc.training)
                z1, z2 = tgt_proj(tgt_enc(v1)), tgt_proj(tgt_enc(v2))
        else:           # SimSiam: targets from the same network with stop-gradient
            z1, z2 = proj(enc(v1)), proj(enc(v2))
        return 0.5 * (neg_cos(p1, z2) + neg_cos(p2, z1))

    def ema(_):
        if use_target:
            with torch.no_grad():
                for a, b in zip(list(enc.parameters()) + list(proj.parameters()),
                                list(tgt_enc.parameters()) + list(tgt_proj.parameters())):
                    b.mul_(momentum).add_(a.detach(), alpha=1 - momentum)

    return _run(X, ctx, loss, [enc, proj, pred], enc, Xt, Xv, epochs, batch_size, lr, on_epoch=ema)


@register("byol", "self-supervised (self-distillation)", "L25 (Grill et al. 2020)",
          defaults={**SSL_DEFAULTS, "momentum": 0.99},
          description="Online network predicts the EMA target network's projection of another view; no negatives.")
def byol(X, ctx: StageContext, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3,
         noise=0.1, momentum=0.99, **_):
    return _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, momentum, True)


@register("simsiam", "self-supervised (non-contrastive)", "L25 (Chen & He 2021)", defaults=SSL_DEFAULTS,
          description="Siamese network with a predictor and stop-gradient; no negatives, no momentum encoder.")
def simsiam(X, ctx: StageContext, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.3,
            noise=0.1, **_):
    return _byol_like(X, ctx, d, hidden, depth, epochs, batch_size, lr, mask, noise, 0.0, False)


@register("mae", "self-supervised (masked reconstruction)", "L25 (He et al. 2022, for vectors)",
          defaults={**SSL_DEFAULTS, "mask": 0.5},
          description="Masked autoencoder for feature vectors: mask a random subset of features, encode, and "
                      "reconstruct the masked features (loss on masked entries only).")
def mae(X, ctx: StageContext, d=32, hidden=256, depth=2, epochs=100, batch_size=256, lr=1e-3, mask=0.5, **_):
    enc, Xt, Xv = _setup(X, ctx, d, hidden, depth)
    dec = mlp(d, hidden, X.shape[1], depth).to(device())

    def loss(x):
        m = (torch.rand_like(x) < mask).float()
        rec = dec(enc(x * (1 - m)))
        return (((rec - x) ** 2) * m).sum() / m.sum().clamp_min(1)

    return _run(X, ctx, loss, [enc, dec], enc, Xt, Xv, epochs, batch_size, lr)
