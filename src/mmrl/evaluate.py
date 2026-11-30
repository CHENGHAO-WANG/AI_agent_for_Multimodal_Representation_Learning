"""Representation metrics on an evaluation split (validation for selection, test after selection;
classifiers and kNN references fitted on train).

- clustering:     k-means with k = #classes on test embeddings -> ARI, NMI; silhouette (cosine) of the
                  reference labels; Leiden-free so results are deterministic and fast
- classification: 15-NN accuracy (train -> test, cosine) and a logistic-regression linear probe
                  (balanced accuracy, macro F1)
- retrieval:      cross-modal Recall@1/5/10 and median rank in both directions on up to 1000 test pairs;
                  label-consistent retrieval (top-1 shares the query's label); alignment gap
                  (mean cosine of matched pairs minus that of random pairs)
- prediction:     cross-modal prediction: ridge from one modality's embedding to the other's features
                  (R^2 on test), when requested
Objective scores combine the metrics on a [0, 1] scale (higher is better).
"""

from __future__ import annotations

import numpy as np

N_RETRIEVAL = 1000
OBJECTIVE_METRICS = {
    "clustering": {"ari": 0.4, "nmi": 0.4, "silhouette01": 0.2},
    "classification": {"knn_acc": 0.5, "probe_balanced_acc": 0.5},
    "retrieval": {"recall_at_1": 0.2, "recall_at_5": 0.3, "recall_at_10": 0.3, "label_match_at_1": 0.2},
    "prediction": {"prediction_r2_clipped": 1.0},
}


def _norm(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def pair_ranks(S: np.ndarray) -> np.ndarray:
    """0-based rank of each query's true match (the diagonal of S), counting ties pessimistically:
    every other item scoring at least as high as the true match is ranked ahead of it, so a
    collapsed (constant) embedding gets the worst rank, not the best."""
    diag = np.diag(S)[:, None]
    return (S >= diag).sum(1) - 1


def label_metrics(Z: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int = 0) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, f1_score,
                                 normalized_mutual_info_score, silhouette_score)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    out = {}
    Zn = _norm(Z)
    k = len(np.unique(y[tr]))
    km = KMeans(k, n_init=10, random_state=seed).fit(Zn[te])
    out["ari"] = float(adjusted_rand_score(y[te], km.labels_))
    out["nmi"] = float(normalized_mutual_info_score(y[te], km.labels_))
    if len(np.unique(y[te])) > 1:
        out["silhouette"] = float(silhouette_score(Zn[te], y[te], metric="cosine"))
        out["silhouette01"] = (out["silhouette"] + 1) / 2
    knn = KNeighborsClassifier(15, metric="cosine").fit(Zn[tr], y[tr])
    out["knn_acc"] = float((knn.predict(Zn[te]) == y[te]).mean())
    sc = StandardScaler().fit(Z[tr])
    lr = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(sc.transform(Z[tr]), y[tr])
    pred = lr.predict(sc.transform(Z[te]))
    out["probe_balanced_acc"] = float(balanced_accuracy_score(y[te], pred))
    out["probe_macro_f1"] = float(f1_score(y[te], pred, average="macro"))
    return out


def retrieval_metrics(A: np.ndarray, B: np.ndarray, te: np.ndarray, y: np.ndarray | None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = te if len(te) <= N_RETRIEVAL else np.sort(rng.choice(te, N_RETRIEVAL, replace=False))
    a, b = _norm(A[idx]), _norm(B[idx])
    S = a @ b.T
    out = {"n_pairs": int(len(idx))}
    ranks = {}
    for name, M in (("a2b", S), ("b2a", S.T)):
        ranks[name] = pair_ranks(M)  # 0 = matched item ranked first
    r = np.concatenate([ranks["a2b"], ranks["b2a"]])
    for k in (1, 5, 10):
        out[f"recall_at_{k}"] = float((r < k).mean())
        for name in ranks:
            out[f"recall_at_{k}_{name}"] = float((ranks[name] < k).mean())
    out["median_rank"] = float(np.median(r) + 1)
    out["chance_recall_at_1"] = 1 / len(idx)
    if y is not None:
        yy = y[idx]
        out["label_match_at_1"] = float(np.mean([(yy[S.argmax(1)] == yy).mean(), (yy[S.argmax(0)] == yy).mean()]))
    off = S[~np.eye(len(idx), dtype=bool)]
    out["alignment_gap"] = float(np.diag(S).mean() - off.mean())
    return out


def prediction_metrics(Zsrc: np.ndarray, Ytgt: np.ndarray, tr: np.ndarray, te: np.ndarray) -> dict:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    m = Ridge(alpha=1.0).fit(Zsrc[tr], Ytgt[tr])
    r2 = float(r2_score(Ytgt[te], m.predict(Zsrc[te]), multioutput="variance_weighted"))
    return {"prediction_r2": r2, "prediction_r2_clipped": max(0.0, min(1.0, r2))}


def score(metrics: dict, objective: str) -> float | None:
    w = OBJECTIVE_METRICS[objective]
    vals = [(metrics.get(k), v) for k, v in w.items()]
    vals = [(x, v) for x, v in vals if x is not None]
    if not vals:
        return None
    return float(sum(x * v for x, v in vals) / sum(v for _, v in vals))
