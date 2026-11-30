"""Fusion methods: combine per-modality representations into a joint representation.

Each returns a FusionResult with the joint embedding (n x d) and, when the method aligns the
modalities in one space, per-modality embeddings (for cross-modal retrieval).

- concat      late fusion: standardized per-modality representations side by side (no alignment)
- zeroshot    pretrained CLIP towers as they are (image/text from the same encoder)
- cca         closed-form regularized CCA (L27)
- dcca        Deep CCA: MLP towers, canonical-correlation loss (L27)
- clip        MLP towers / projection heads, symmetric InfoNCE (L24, L27)
- vicreg      cross-modal VICReg (the modalities are the two views; L25)
- barlow      cross-modal Barlow Twins (L25)
- mvae        product-of-experts multimodal VAE (Wu & Goodman 2018) with count likelihoods
- finetune    fine-tune the last blocks of a pretrained CLIP model on the image-text pairs
Supervised add-ons for trainable methods: `supcon` (weight; L24) and `ce` (weight; classification
head on the joint embedding, as in supervised autoencoders, L23).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import StageContext, barlow, dcca_loss, info_nce, mlp, supcon, to_t, train_loop, vicreg
from ..utils import device


@dataclass
class FusionResult:
    joint: np.ndarray
    per_modality: dict[str, np.ndarray] | None = None
    info: dict = field(default_factory=dict)


FUSIONS = {
    "concat": {"family": "late fusion (baseline)", "lecture": "-", "trainable": False, "defaults": {},
               "description": "Standardize each modality's representation, scale by 1/sqrt(dim), concatenate."},
    "zeroshot": {"family": "pretrained foundation model (baseline)", "lecture": "L27 (CLIP)", "trainable": False,
                 "defaults": {}, "description": "Frozen pretrained CLIP towers; joint = mean of the two unit vectors."},
    "cca": {"family": "correlation (linear)", "lecture": "L27 (Hotelling 1936)", "trainable": False,
            "defaults": {"d": 20, "reg": 1e-3}, "description": "Closed-form regularized CCA; joint = mean of canonical variates."},
    "dcca": {"family": "correlation (deep)", "lecture": "L27 (Andrew et al. 2013)", "trainable": True,
             "defaults": {"d": 20, "hidden": 256, "depth": 2, "epochs": 100, "batch_size": 512, "lr": 1e-3},
             "description": "MLP towers trained to maximize total canonical correlation."},
    "clip": {"family": "contrastive (CLIP-style)", "lecture": "L24, L27 (Radford et al. 2021)", "trainable": True,
             "defaults": {"d": 64, "hidden": 256, "depth": 2, "epochs": 100, "batch_size": 256, "lr": 1e-3,
                          "temperature": 0.07},
             "description": "MLP towers / projection heads trained with symmetric InfoNCE across modalities."},
    "vicreg": {"family": "non-contrastive self-supervised", "lecture": "L25 (Bardes et al. 2022)", "trainable": True,
               "defaults": {"d": 64, "hidden": 256, "depth": 2, "epochs": 100, "batch_size": 256, "lr": 1e-3},
               "description": "Cross-modal VICReg: invariance between the modalities' embeddings + variance + covariance terms."},
    "barlow": {"family": "non-contrastive self-supervised", "lecture": "L25 (Zbontar et al. 2021)", "trainable": True,
               "defaults": {"d": 64, "hidden": 256, "depth": 2, "epochs": 100, "batch_size": 256, "lr": 1e-3},
               "description": "Cross-modal Barlow Twins: cross-correlation of the two embeddings driven to identity."},
    "mvae": {"family": "generative self-supervised (VAE)", "lecture": "VAE chapter; L23 (Wu & Goodman 2018)",
             "trainable": True,
             "defaults": {"d": 20, "hidden": 256, "depth": 2, "epochs": 150, "batch_size": 256, "lr": 1e-3, "beta": 1.0},
             "description": "Product-of-experts VAE: per-modality encoders, PoE posterior, NB (RNA counts), "
                            "Bernoulli (ATAC binary) or Gaussian (other features) decoders; trained on joint and "
                            "single-modality ELBOs so each expert alone embeds into the shared space."},
    "finetune": {"family": "foundation-model fine-tuning", "lecture": "L27 (CLIP)", "trainable": True,
                 "defaults": {"unfreeze_blocks": 2, "epochs": 5, "batch_size": 64, "lr": 1e-5, "head_lr": 1e-4},
                 "description": "Fine-tune the last `unfreeze_blocks` transformer blocks of both towers of the "
                                "pretrained CLIP model (plus projections and temperature) with the CLIP loss."},
}


def _std(Z, tr):
    return (Z - Z[tr].mean(0)) / (Z[tr].std(0) + 1e-6)


def concat(Zs: dict[str, np.ndarray], ctx: StageContext, **_) -> FusionResult:
    blocks = [_std(Z, ctx.train_idx) / np.sqrt(Z.shape[1]) for Z in Zs.values()]
    return FusionResult(np.concatenate(blocks, 1), None, {"dims": {k: v.shape[1] for k, v in Zs.items()}})


def zeroshot(Zs: dict[str, np.ndarray], ctx: StageContext, **_) -> FusionResult:
    a, b = list(Zs.values())
    if a.shape[1] != b.shape[1]:
        raise ValueError("zeroshot needs both modalities embedded by the same pretrained CLIP model")
    na = a / np.linalg.norm(a, axis=1, keepdims=True)
    nb = b / np.linalg.norm(b, axis=1, keepdims=True)
    return FusionResult((na + nb) / 2, dict(zip(Zs, (na, nb))), {})


def cca(Zs: dict[str, np.ndarray], ctx: StageContext, d: int = 20, reg: float = 1e-3, **_) -> FusionResult:
    (ka, A), (kb, B) = list(Zs.items())
    tr = ctx.train_idx
    ma, mb = A[tr].mean(0), B[tr].mean(0)
    Ac, Bc = A - ma, B - mb
    n = len(tr)
    S11 = Ac[tr].T @ Ac[tr] / (n - 1) + reg * np.eye(A.shape[1])
    S22 = Bc[tr].T @ Bc[tr] / (n - 1) + reg * np.eye(B.shape[1])
    S12 = Ac[tr].T @ Bc[tr] / (n - 1)

    def inv_sqrt(S):
        w, v = np.linalg.eigh(S)
        return v @ np.diag(np.clip(w, 1e-10, None) ** -0.5) @ v.T

    i1, i2 = inv_sqrt(S11), inv_sqrt(S22)
    U, s, Vt = np.linalg.svd(i1 @ S12 @ i2)
    d = min(d, len(s))
    W1, W2 = i1 @ U[:, :d], i2 @ Vt[:d].T
    u, v = Ac @ W1, Bc @ W2
    return FusionResult((u + v) / 2, {ka: u, kb: v}, {"canonical_correlations_train": s[:d].round(4).tolist()})


class Towers(nn.Module):
    def __init__(self, dims: dict[str, int], d, hidden, depth, n_classes=0):
        super().__init__()
        self.towers = nn.ModuleDict({k: mlp(p, hidden, d, depth) for k, p in dims.items()})
        self.head = nn.Linear(d, n_classes) if n_classes else None

    def forward(self, xs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: self.towers[k](x) for k, x in xs.items()}


def _supervision(ctx, supcon_w, ce_w):
    if (supcon_w or ce_w) and ctx.labels is None:
        raise ValueError("supcon/ce supervision needs labels")
    if not (supcon_w or ce_w):
        return None, 0
    yc, classes = ctx.y_codes()
    return torch.as_tensor(yc, device=device()), len(classes)


def two_tower(Zs: dict[str, np.ndarray], ctx: StageContext, method: str, d=64, hidden=256, depth=2, epochs=100,
              batch_size=256, lr=1e-3, temperature=0.07, supcon_w: float = 0.0, ce_w: float = 0.0,
              **_) -> FusionResult:
    torch.manual_seed(ctx.seed)
    keys = list(Zs)
    if len(keys) != 2:
        raise ValueError(f"{method} fuses exactly two modalities")
    y, n_classes = _supervision(ctx, supcon_w, ce_w)
    net = Towers({k: Z.shape[1] for k, Z in Zs.items()}, d, hidden, depth, n_classes if ce_w else 0).to(device())
    X = {k: to_t(Z) for k, Z in Zs.items()}
    tr, va = torch.as_tensor(ctx.train_idx, device=device()), torch.as_tensor(ctx.val_idx, device=device())

    def loss_on(rows):
        out = net({k: X[k][rows] for k in keys})
        a, b = out[keys[0]], out[keys[1]]
        if method == "clip":
            L = info_nce(a, b, temperature)
        elif method == "vicreg":
            L = vicreg(a, b)
        elif method == "barlow":
            L = barlow(a, b)
        else:
            L = dcca_loss(a, b)
        if supcon_w:
            L = L + supcon_w * supcon(torch.cat([a, b]), torch.cat([y[rows], y[rows]]))
        if ce_w:
            L = L + ce_w * F.cross_entropy(net.head((a + b) / 2), y[rows])
        return L

    def step(b):
        net.train()
        return loss_on(tr[torch.as_tensor(b, device=device())])

    def val():
        net.eval()
        with torch.no_grad():
            return float(loss_on(va[:max(batch_size, 2)]))

    hist = train_loop(list(net.parameters()), step, len(tr), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                      val if len(va) >= 8 else None)
    net.eval()
    with torch.no_grad():
        outs = {k: torch.cat([net.towers[k](X[k][i:i + 4096]) for i in range(0, len(X[k]), 4096)]).cpu().numpy()
                for k in keys}
    a, b = outs[keys[0]], outs[keys[1]]
    if method == "dcca":  # as in Andrew et al.: linear CCA on the trained towers' outputs gives the shared space
        res = cca({keys[0]: a, keys[1]: b}, ctx, d=a.shape[1])
        res.info = {"history": hist, **res.info}
        return res
    if method == "clip":
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return FusionResult((a + b) / 2, {keys[0]: a, keys[1]: b}, {"history": hist})


# ---------------------------------------------------------------- multimodal VAE (product of experts)

class MVAE(nn.Module):
    def __init__(self, dims_in: dict[str, int], dims_out: dict[str, int], liks: dict[str, str], d, hidden, depth):
        super().__init__()
        self.liks = liks
        self.enc = nn.ModuleDict({k: mlp(p, hidden, 2 * d, depth) for k, p in dims_in.items()})
        self.dec = nn.ModuleDict({k: mlp(d, hidden, p, depth) for k, p in dims_out.items()})
        self.theta = nn.ParameterDict({k: nn.Parameter(torch.zeros(p)) for k, p in dims_out.items()
                                       if liks[k] == "nb"})

    def experts(self, xs):
        out = {}
        for k, x in xs.items():
            h = self.enc[k](x)
            mu, lv = h.chunk(2, -1)
            out[k] = (mu, lv.clamp(-8, 8))
        return out

    @staticmethod
    def poe(experts: list[tuple[torch.Tensor, torch.Tensor]]):
        """Product of Gaussian experts and the N(0, I) prior: precision-weighted mean."""
        mu0 = torch.zeros_like(experts[0][0])
        prec = [torch.ones_like(mu0)] + [torch.exp(-lv) for _, lv in experts]
        mus = [mu0] + [mu for mu, _ in experts]
        P = sum(prec)
        mu = sum(m * p for m, p in zip(mus, prec)) / P
        return mu, -torch.log(P)

    def recon_ll(self, k, z, target, libsize):
        out = self.dec[k](z)
        if self.liks[k] == "nb":
            # negative binomial with mean = library size x softmax(decoder), inverse dispersion exp(theta)
            mean = libsize * torch.softmax(out, -1)
            th = torch.exp(self.theta[k])
            ll = (torch.lgamma(target + th) - torch.lgamma(th) - torch.lgamma(target + 1)
                  + th * (torch.log(th + 1e-8) - torch.log(th + mean + 1e-8))
                  + target * (torch.log(mean + 1e-8) - torch.log(th + mean + 1e-8)))
        elif self.liks[k] == "bernoulli":
            ll = -F.binary_cross_entropy_with_logits(out, target, reduction="none")
        else:
            ll = -0.5 * (out - target) ** 2
        return ll.sum(-1)


def mvae(inputs: dict[str, np.ndarray], targets: dict[str, np.ndarray], liks: dict[str, str], ctx: StageContext,
         d=20, hidden=256, depth=2, epochs=150, batch_size=256, lr=1e-3, beta=1.0, supcon_w=0.0, ce_w=0.0,
         **_) -> FusionResult:
    torch.manual_seed(ctx.seed)
    keys = list(inputs)
    y, n_classes = _supervision(ctx, supcon_w, ce_w)
    net = MVAE({k: v.shape[1] for k, v in inputs.items()}, {k: v.shape[1] for k, v in targets.items()}, liks,
               d, hidden, depth).to(device())
    head = nn.Linear(d, n_classes).to(device()) if ce_w else None
    Xin = {k: to_t(v) for k, v in inputs.items()}
    Xt = {k: to_t(v) for k, v in targets.items()}
    lib = {k: Xt[k].sum(1, keepdim=True) for k in keys if liks[k] == "nb"}
    tr, va = torch.as_tensor(ctx.train_idx, device=device()), torch.as_tensor(ctx.val_idx, device=device())

    def elbo(rows, subset):
        ex = net.experts({k: Xin[k][rows] for k in subset})
        mu, lv = MVAE.poe(list(ex.values()))
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if net.training else mu
        rec = sum(net.recon_ll(k, z, Xt[k][rows], lib[k][rows] if k in lib else None) for k in keys)
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1)
        return (-(rec - beta * kl)).mean(), mu

    def loss_on(rows):
        # joint ELBO plus each single-modality ELBO, so every expert alone maps into the shared space
        L, mu = elbo(rows, keys)
        for k in keys:
            L = L + elbo(rows, [k])[0]
        if supcon_w:
            L = L + supcon_w * supcon(mu, y[rows]) * 100
        if ce_w:
            L = L + ce_w * F.cross_entropy(head(mu), y[rows]) * 100
        return L

    def step(b):
        net.train()
        return loss_on(tr[torch.as_tensor(b, device=device())])

    def val():
        net.eval()
        with torch.no_grad():
            return float(loss_on(va[:1024]))

    params = list(net.parameters()) + (list(head.parameters()) if head else [])
    hist = train_loop(params, step, len(tr), epochs, batch_size, lr, ctx.deadline, ctx.seed,
                      val if len(va) >= 8 else None, patience=15)
    net.eval()
    with torch.no_grad():
        n = len(next(iter(Xin.values())))
        J, P = [], {k: [] for k in keys}
        for i in range(0, n, 4096):
            ex = net.experts({k: Xin[k][i:i + 4096] for k in keys})
            J.append(MVAE.poe(list(ex.values()))[0].cpu().numpy())
            for k in keys:
                P[k].append(MVAE.poe([ex[k]])[0].cpu().numpy())
    return FusionResult(np.concatenate(J), {k: np.concatenate(v) for k, v in P.items()},
                        {"history": hist, "likelihoods": liks})


# ---------------------------------------------------------------- fine-tuning a pretrained CLIP model

def _blocks(model, tower):
    """Transformer blocks of a CLIP tower, for both open_clip layouts (BiomedCLIP: timm ViT + HF BERT)."""
    if tower == "image":
        v = model.visual
        return list(v.trunk.blocks) if hasattr(v, "trunk") else list(v.transformer.resblocks)
    if hasattr(model, "text"):
        t = model.text
        return list(t.transformer.encoder.layer) if hasattr(t.transformer, "encoder") else list(t.transformer.resblocks)
    return list(model.transformer.resblocks)


def _heads(model):
    """Parameters after the blocks (norms, poolers, projections) that are trained with the blocks."""
    names = ("visual.head", "visual.trunk.norm", "visual.trunk.fc_norm", "visual.ln_post", "visual.proj",
             "text.proj", "text.pooler", "ln_final", "text_projection", "logit_scale")
    return [p for n, p in model.named_parameters() if n.startswith(names) or n == "logit_scale"]


def finetune(images: list[bytes], texts: list[str], encoder: str, ctx: StageContext, unfreeze_blocks=2, epochs=5,
             batch_size=64, lr=1e-5, head_lr=1e-4, supcon_w=0.0, ce_w=0.0, keys=("image", "text"),
             **_) -> FusionResult:
    from ..features import image_tensor, load_clip, tokenize

    torch.manual_seed(ctx.seed)
    model, pre, tok = load_clip(encoder)
    model = model.to(device())
    for p in model.parameters():
        p.requires_grad = False
    blocks = _blocks(model, "image")[-unfreeze_blocks:] + _blocks(model, "text")[-unfreeze_blocks:] if unfreeze_blocks else []
    block_params = [p for b in blocks for p in b.parameters()]
    head_params = _heads(model)
    for p in block_params + head_params:
        p.requires_grad = True
    y, n_classes = _supervision(ctx, supcon_w, ce_w)
    head = nn.Linear(512, n_classes).to(device()) if ce_w else None
    groups = [{"params": block_params, "lr": lr}, {"params": head_params + (list(head.parameters()) if head else []),
                                                   "lr": head_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=device().type == "cuda")
    tr = ctx.train_idx
    rng = np.random.default_rng(ctx.seed)

    def encode(rows, grad):
        with torch.set_grad_enabled(grad), torch.autocast(device().type, dtype=torch.float16,
                                                          enabled=device().type == "cuda"):
            a = model.encode_image(image_tensor([images[i] for i in rows], pre).to(device()))
            b = model.encode_text(tokenize([texts[i] for i in rows], tok, encoder).to(device()))
        return a.float(), b.float()

    def loss_on(rows, grad):
        a, b = encode(rows, grad)
        scale = model.logit_scale.exp().clamp(max=100)
        L = info_nce(a, b, 1 / scale)
        if supcon_w:
            yr = y[torch.as_tensor(rows, device=device())]
            L = L + supcon_w * supcon(torch.cat([a, b]), torch.cat([yr, yr]))
        if ce_w:
            L = L + ce_w * F.cross_entropy(head(F.normalize(a, dim=-1) + F.normalize(b, dim=-1)),
                                           y[torch.as_tensor(rows, device=device())])
        return L

    hist = {"train_loss": [], "val_loss": [], "epochs_run": 0, "stopped_by_budget": False,
            "trainable_parameters_m": round(sum(p.numel() for p in block_params + head_params) / 1e6, 2)}
    va = ctx.val_idx[:512]
    with torch.no_grad():  # epoch 0 = the pretrained model; fine-tuning must beat it on validation
        model.eval()
        hist["val_loss_pretrained"] = round(float(np.mean([float(loss_on(va[j:j + batch_size], False))
                                                           for j in range(0, len(va) - batch_size + 1, batch_size)]
                                                          or [0.0])), 5)
    best = [p.detach().clone() for p in block_params + head_params]
    hist["best_epoch"] = 0
    hist["val_loss"].append(hist["val_loss_pretrained"])
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - batch_size + 1, batch_size):
            L = loss_on(perm[i:i + batch_size], True)
            opt.zero_grad()
            scaler.scale(L).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            tot, nb = tot + float(L), nb + 1
            if ctx.deadline.expired():
                break
        hist["train_loss"].append(round(tot / max(nb, 1), 5))
        model.eval()
        with torch.no_grad():
            hist["val_loss"].append(round(float(np.mean([float(loss_on(va[j:j + batch_size], False))
                                                         for j in range(0, len(va) - batch_size + 1, batch_size)]
                                                        or [0.0])), 5))
        hist["epochs_run"] = ep + 1
        # keep the trainable weights of the best validation epoch (fine-tuning overfits quickly)
        if hist["val_loss"][-1] <= min(hist["val_loss"]):
            best = [p.detach().clone() for p in block_params + head_params]
            hist["best_epoch"] = ep + 1
        if ctx.deadline.expired():
            hist["stopped_by_budget"] = True
            break
    with torch.no_grad():
        for p, b in zip(block_params + head_params, best):
            p.copy_(b)
    model.eval()
    A, B = [], []
    with torch.no_grad():
        n = len(images)
        for i in range(0, n, 128):
            a, b = encode(list(range(i, min(n, i + 128))), False)
            A.append(F.normalize(a, dim=-1).cpu().numpy())
            B.append(F.normalize(b, dim=-1).cpu().numpy())
    A, B = np.concatenate(A), np.concatenate(B)
    for p in model.parameters():
        p.requires_grad = False
    model.cpu()
    from ..features import _MODEL_CACHE

    _MODEL_CACHE.pop(encoder, None)  # weights changed: do not reuse for frozen features
    torch.cuda.empty_cache()
    return FusionResult((A + B) / 2, {keys[0]: A, keys[1]: B}, {"history": hist, "encoder": encoder})
