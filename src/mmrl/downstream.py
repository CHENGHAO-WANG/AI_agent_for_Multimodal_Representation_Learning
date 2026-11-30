"""Downstream analyses with the selected representation(s), run by `finalize`:

- embeddings export (joint and per-modality, with the sample table)
- clustering: Leiden on the joint kNN graph of all samples; agreement with the reference labels;
  cluster composition; marker genes per cluster when an RNA-count modality exists; UMAP
- classification: linear probe (train -> test) per-class F1 for the selected model and every
  baseline candidate, confusion matrix
- retrieval (aligned models): Recall@k curves for all aligned candidates; label match@k;
  qualitative image->caption examples when a text modality exists
- prediction (if requested): cross-modal prediction R^2 from the metrics
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import figures
from .evaluate import _norm, pair_ranks
from .pipeline import ALIGNING, BASELINE_FUSIONS, Run


def _emb(run: Run, name: str):
    d = np.load(run.path / "models" / name / "embeddings.npz")
    return d["joint"], {k[5:]: d[k] for k in d.files if k.startswith("mod__")}


def export_embeddings(run: Run, names: set[str], ds) -> dict:
    out = run.f("embeddings", "obs.csv")
    obs = ds.obs.copy()
    obs["split"] = ds.split
    obs.to_csv(out)
    files = {}
    for n in names:
        Z, per = _emb(run, n)
        np.save(run.f("embeddings", f"{n}__joint.npy"), Z)
        files[n] = [f"embeddings/{n}__joint.npy"]
        for k, v in per.items():
            np.save(run.f("embeddings", f"{n}__{k}.npy"), v)
            files[n].append(f"embeddings/{n}__{k}.npy")
    return {"sample_table": "embeddings/obs.csv", "files": files}


def clustering(run: Run, name: str, ds, seed: int) -> dict:
    import anndata as ad
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    Z, _ = _emb(run, name)
    a = ad.AnnData(np.asarray(Z, np.float32))
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X", metric="cosine", random_state=seed)
    sc.tl.leiden(a, resolution=1.0, random_state=seed, flavor="igraph", n_iterations=2, directed=False)
    cl = a.obs["leiden"].astype(str).to_numpy()
    res = {"model": name, "method": "Leiden (resolution 1.0) on the 15-NN cosine graph of the joint embedding, all samples",
           "n_clusters": int(len(set(cl)))}
    y = ds.labels()
    if y is not None:
        res["ari_all_samples"] = float(adjusted_rand_score(y, cl))
        res["nmi_all_samples"] = float(normalized_mutual_info_score(y, cl))
        tab = pd.crosstab(cl, y)
        comp = []
        for c in sorted(tab.index, key=lambda s: -tab.loc[s].sum()):
            row = tab.loc[c]
            comp.append({"cluster": c, "size": int(row.sum()), "majority_label": str(row.idxmax()),
                         "purity": round(float(row.max() / row.sum()), 3)})
        res["composition"] = comp
        # label -> how many clusters it is split over (>= 20% of the label's samples)
        split = {}
        for lab in tab.columns:
            col = tab[lab] / tab[lab].sum()
            split[str(lab)] = int((col >= 0.2).sum())
        res["labels_split_over_clusters"] = split
    rna = next((m for m, v in ds.modalities.items() if v.kind == "rna_counts"), None)
    if rna and ds.modalities[rna].feature_names:
        g = ad.AnnData(ds.modalities[rna].X.astype(np.float32))
        g.var_names = pd.Index(ds.modalities[rna].feature_names).astype(str)
        g.var_names_make_unique()
        sc.pp.normalize_total(g, target_sum=1e4)
        sc.pp.log1p(g)
        g.obs["cluster"] = pd.Categorical(cl)
        sc.tl.rank_genes_groups(g, "cluster", method="t-test", n_genes=5)
        names = g.uns["rank_genes_groups"]["names"]
        res["marker_genes_top5"] = {c: [str(x) for x in names[c]] for c in names.dtype.names}
    figures.umap_plot(Z, y if y is not None else cl, run.f("figures", "final_umap.png"),
                      f"{name}: reference labels" if y is not None else f"{name}: Leiden clusters", seed,
                      y2=cl if y is not None else None, title2="Leiden clusters")
    np.save(run.f("embeddings", f"{name}__leiden.npy"), cl)
    res["figure"] = "figures/final_umap.png"
    return res


def classification(run: Run, name: str, plan: dict, ds, seed: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler

    y = ds.labels()
    tr, te = ds.idx("train"), ds.idx("test")
    classes = sorted(set(y))
    compare = [name] + [c["name"] for c in plan["candidates"]
                        if c["name"] != name and (run.path / "models" / c["name"] / "embeddings.npz").exists()
                        and (((c.get("fusion") or {}).get("method", "concat") in BASELINE_FUSIONS) or c.get("early_fusion"))]
    per_class, summary = {}, {}
    for n in compare:
        Z, _ = _emb(run, n)
        sc = StandardScaler().fit(Z[tr])
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Z[tr]), y[tr])
        pred = lr.predict(sc.transform(Z[te]))
        f1 = f1_score(y[te], pred, labels=classes, average=None, zero_division=0)
        per_class[n] = {c: round(float(v), 3) for c, v in zip(classes, f1)}
        summary[n] = {"balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
                      "macro_f1": float(f1_score(y[te], pred, average="macro"))}
        if n == name:
            figures.confusion(confusion_matrix(y[te], pred, labels=classes), classes,
                              run.f("figures", "confusion.png"), f"{name}: linear probe on test")
    figures.grouped_bars(per_class, run.f("figures", "per_class_f1.png"),
                         "Per-class F1 of a linear probe (test)", "F1")
    test_counts = pd.Series(y[te]).value_counts().to_dict()
    return {"model": name, "classifier": "logistic regression (class-balanced) on standardized embeddings",
            "compared_with": compare[1:], "summary": summary, "per_class_f1": per_class,
            "test_counts": {str(k): int(v) for k, v in test_counts.items()},
            "figures": ["figures/confusion.png", "figures/per_class_f1.png"]}


def retrieval(run: Run, name: str, plan: dict, ds, seed: int) -> dict:
    te = ds.idx("test")
    metrics = run.json("metrics.json", {})
    ks = [1, 5, 10, 20, 50]
    curves = {}
    rng = np.random.default_rng(seed)
    idx = te if len(te) <= 1000 else np.sort(rng.choice(te, 1000, replace=False))
    y = ds.labels()
    label_match = {}
    for c in plan["candidates"]:
        n = c["name"]
        if (c.get("fusion") or {}).get("method", "concat") not in ALIGNING or c.get("early_fusion"):
            continue
        if not (run.path / "models" / n / "embeddings.npz").exists():
            continue
        _, per = _emb(run, n)
        if len(per) != 2:
            continue
        a, b = (_norm(v[idx]) for v in per.values())
        S = a @ b.T
        r = np.concatenate([pair_ranks(S), pair_ranks(S.T)])
        curves[n] = [float((r < k).mean()) for k in ks]
        if y is not None:
            yy = y[idx]
            top = np.argsort(-S, 1)[:, :10]
            label_match[n] = {f"at_{k}": float((yy[top[:, :k]] == yy[:, None]).mean()) for k in (1, 5, 10)}
    figures.recall_curves(curves, ks, run.f("figures", "retrieval_recall.png"),
                          f"Cross-modal retrieval on {len(idx)} test pairs (chance@1 = {1 / len(idx):.4f})")
    res = {"model": name, "n_pairs": int(len(idx)), "ks": ks, "recall_curves": curves,
           "label_match": label_match, "figure": "figures/retrieval_recall.png",
           "metrics_selected": {k: v for k, v in metrics.get(name, {}).items() if k.startswith(("recall", "median"))}}
    txt = next((m for m, v in ds.modalities.items() if v.kind == "text"), None)
    img = next((m for m, v in ds.modalities.items() if v.kind == "image"), None)
    if txt and img:
        _, per = _emb(run, name)
        if img in per and txt in per:
            a, b = _norm(per[img][idx]), _norm(per[txt][idx])
            S = a @ b.T
            ex = []
            for q in rng.choice(len(idx), 4, replace=False):
                top = np.argsort(-S[q])[:3]
                ex.append({"query_image": str(ds.obs.index[idx[q]]),
                           "true_caption": _clip_text(ds.modalities[txt].X[idx[q]]),
                           "rank_of_true_caption": int(pair_ranks(S)[q]) + 1,
                           "top3_captions": [_clip_text(ds.modalities[txt].X[idx[t]]) for t in top]})
            res["examples_image_to_text"] = ex
    return res


def _clip_text(s: str, n: int = 300) -> str:
    """Shorten a caption for the report at a word boundary, marking the cut with an ellipsis."""
    s = str(s)
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0].rstrip(",;:") + " …"


def run_all(run: Run, plan: dict) -> dict:
    ds = run.dataset()
    seed = run.info["seed"]
    sel = plan["selected"]
    primary = sel[plan["objective"]["primary"]]
    names = set(sel.values())
    out = {"selected": sel, "embeddings": export_embeddings(run, names, ds), "analyses": {}}
    out["analyses"]["clustering"] = clustering(run, sel.get("clustering", primary), ds, seed)
    if ds.labels() is not None:
        out["analyses"]["classification"] = classification(run, sel.get("classification", primary), plan, ds, seed)
    ret_model = sel.get("retrieval") or next(
        (c["name"] for c in plan["candidates"] if c["name"] == primary and (c.get("fusion") or {}).get("method") in ALIGNING), None)
    if ret_model or any((c.get("fusion") or {}).get("method") in ALIGNING for c in plan["candidates"]):
        out["analyses"]["retrieval"] = retrieval(run, ret_model or primary, plan, ds, seed)
    if "prediction" in sel:
        m = run.json("metrics.json")[sel["prediction"]]
        out["analyses"]["prediction"] = {"model": sel["prediction"], "r2": m.get("prediction_r2"),
                                         "target": m.get("prediction_target")}
    return out


def summary(res: dict) -> dict:
    a = res["analyses"]
    s = {"selected": res["selected"], "embedding_files": res["embeddings"]["files"]}
    if "clustering" in a:
        c = a["clustering"]
        s["clustering"] = {k: c.get(k) for k in ("model", "n_clusters", "ari_all_samples", "nmi_all_samples",
                                                 "labels_split_over_clusters")}
        s["clustering"]["low_purity_clusters"] = [x for x in c.get("composition", []) if x["purity"] < 0.6]
    if "classification" in a:
        s["classification"] = a["classification"]["summary"]
    if "retrieval" in a:
        s["retrieval"] = {"recall_curves(k=1,5,10,20,50)": a["retrieval"]["recall_curves"],
                          "label_match": a["retrieval"]["label_match"]}
    if "prediction" in a:
        s["prediction"] = a["prediction"]
    s["figures"] = "figures/final_umap.png, confusion.png, per_class_f1.png, retrieval_recall.png (when applicable)"
    return s
