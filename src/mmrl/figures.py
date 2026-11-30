"""Figures: UMAP scatter, confusion matrix, per-class bars, retrieval curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MAX_POINTS = 6000


def _umap(Z: np.ndarray, seed: int) -> np.ndarray:
    import umap

    return umap.UMAP(n_neighbors=15, min_dist=0.3, metric="cosine", random_state=seed).fit_transform(Z)


def _scatter(ax, U, lab, title):
    cats = sorted(set(lab))
    cmap = plt.get_cmap("tab20" if len(cats) > 10 else "tab10")
    for i, c in enumerate(cats):
        m = lab == c
        ax.scatter(U[m, 0], U[m, 1], s=3, color=cmap(i % cmap.N), label=str(c), rasterized=True)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    if len(cats) <= 25:
        ax.legend(markerscale=4, fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)


def umap_plot(Z: np.ndarray, y: np.ndarray, out: Path, title: str, seed: int = 0, y2: np.ndarray | None = None,
              title2: str = "") -> None:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(Z)) if len(Z) <= MAX_POINTS else np.sort(rng.choice(len(Z), MAX_POINTS, replace=False))
    U = _umap(Z[idx], seed)
    ncol = 2 if y2 is not None else 1
    fig, axes = plt.subplots(1, ncol, figsize=(6.5 * ncol, 5))
    axes = np.atleast_1d(axes)
    _scatter(axes[0], U, np.asarray(y)[idx], title)
    if y2 is not None:
        _scatter(axes[1], U, np.asarray(y2)[idx], title2)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def confusion(cm: np.ndarray, classes: list[str], out: Path, title: str) -> None:
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.45 * len(classes) + 3, 0.45 * len(classes) + 2.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def grouped_bars(values: dict[str, dict[str, float]], out: Path, title: str, ylabel: str) -> None:
    """values: series name -> {category: value}."""
    series = list(values)
    cats = list(next(iter(values.values())))
    x = np.arange(len(cats))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(cats) + 2) + 2, 4))
    for i, s in enumerate(series):
        ax.bar(x + i * w - 0.4 + w / 2, [values[s].get(c, 0) for c in cats], w, label=s)
    ax.set_xticks(x, cats, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    # outside the axes: bars near 1.0 fill the top of the plot, where an inside legend would cover them
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def recall_curves(curves: dict[str, list[float]], ks: list[int], out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, r in curves.items():
        ax.plot(ks, r, marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (both directions)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
