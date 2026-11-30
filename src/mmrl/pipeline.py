"""Run steps exposed by the CLI. Claude (via the plugin skill) calls them in order:

    init -> plan -> train -> evaluate -> [refine -> evaluate] -> select -> finalize -> report

Each step reads and writes files in the run directory, appends its decisions to `decisions.json`,
and records itself in `commands.json` so `replay` can re-execute the run without the agent.
A candidate is a pipeline: per-modality preprocessing -> per-modality stage method -> fusion
(or early fusion: concatenated preprocessed features -> one stage method).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import evaluate as E
from .data import Dataset, load_dataset, profile_dataset
from .features import ENCODERS, FeatureStore, options_for
from .methods import FUSIONS, STAGES, StageContext
from .methods import fusion as FU
from .utils import Deadline, home_dir, read_json, seed_everything, write_json

OBJECTIVES = tuple(E.OBJECTIVE_METRICS)
TRAIN_SHARE = 0.75          # fraction of the budget reserved for training all candidates
SECONDARY_WEIGHT = 0.5
PREFER_ONE_MARGIN = 0.03
ALIGNING = ("zeroshot", "cca", "dcca", "clip", "vicreg", "barlow", "mvae", "finetune")
BASELINE_FUSIONS = ("concat", "zeroshot")
# fusions accepted as the plan's required baseline: closed-form linear CCA is the aligning baseline
# when retrieval or prediction is primary and no pretrained image-text model applies
PLAN_BASELINES = BASELINE_FUSIONS + ("cca",)


class PlanError(ValueError):
    pass


# ================================================================ run bookkeeping

class Run:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "run.json").exists():
            raise FileNotFoundError(f"Not a run directory: {self.path}")
        self.info = read_json(self.path / "run.json")

    def f(self, *parts) -> Path:
        p = self.path.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def dataset(self) -> Dataset:
        return Dataset.load(self.path / "dataset.pkl")

    def plan(self) -> dict:
        p = self.path / "plan.json"
        if not p.exists():
            raise PlanError("No plan yet; run `mmrl plan` first")
        return read_json(p)

    def save_plan(self, plan: dict) -> None:
        write_json(self.path / "plan.json", plan)

    def json(self, name: str, default=None):
        p = self.path / name
        return read_json(p) if p.exists() else default

    def log_decision(self, step: str, decision: str, rationale: str = "", data: Any = None) -> None:
        log = self.json("decisions.json", [])
        log.append({"time": _now(), "step": step, "decision": decision, "rationale": rationale,
                    **({"data": data} if data is not None else {})})
        write_json(self.path / "decisions.json", log)

    def log_command(self, cmd: str, args: dict) -> None:
        log = self.json("commands.json", [])
        log.append({"cmd": cmd, "args": args})
        write_json(self.path / "commands.json", log)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


# ================================================================ registry

def registry() -> dict:
    return {"stage_methods": [s.describe() for s in STAGES.values()],
            "fusion_methods": [{"name": k, **{kk: vv for kk, vv in v.items()}} for k, v in FUSIONS.items()],
            "encoders": ENCODERS,
            "objectives": {k: v for k, v in E.OBJECTIVE_METRICS.items()}}


# ================================================================ init

def init_run(data: str, objective: str | None = None, label: str | None = None, group: str | None = None,
             budget: float = 30.0, seed: int = 0, no_questions: bool = False, home: str | None = None,
             run_dir: str | None = None, dataset: Dataset | None = None) -> dict:
    """Load and profile the data and create the run directory. `dataset` (used by replay) is a saved
    snapshot that replaces loading `data` from its source."""
    seed_everything(seed)
    ds = dataset if dataset is not None else load_dataset(data, seed, home, label, group)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(run_dir) if run_dir else home_dir(home) / "runs" / f"{ds.name}_{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    info = {"data": data, "objective_text": objective, "label": label, "group": group, "budget_minutes": budget,
            "seed": seed, "no_questions": no_questions, "created": _now(), "dataset_name": ds.name,
            "home": str(home_dir(home).resolve())}
    write_json(path / "run.json", info)
    ds.save(path / "dataset.pkl")
    prof = profile_dataset(ds)
    write_json(path / "profile.json", prof)
    run = Run(path)
    run.log_command("init", {k: info[k] for k in ("data", "objective_text", "label", "group", "budget_minutes",
                                                     "seed", "no_questions")})
    run.log_decision("profile", "modalities: " + ", ".join(f"{k} ({v['kind']})" for k, v in prof["modalities"].items()),
                     "determined by the loader from the data format", {"labeled": prof["labeled"]})
    flags = []
    if not prof["labeled"]:
        flags.append("no labels: classification cannot be evaluated; clustering is scored without reference labels")
    if prof.get("imbalance_ratio_max_over_min", 1) > 20:
        flags.append(f"strong class imbalance (max/min = {prof['imbalance_ratio_max_over_min']})")
    if "labels_source" in ds.meta and "WNN" not in ds.meta.get("labels_source", ""):
        pass
    return {"run_dir": str(path), "profile": prof, "flags": flags,
            "applicable_inputs": {"labels": prof["labeled"], "groups": prof["has_foreground_background"],
                                  "coordinates": prof["has_coordinates"]},
            "registry_hint": "run `mmrl registry` for methods, defaults and needs"}


# ================================================================ plan

def _validate_candidate(c: dict, ds: Dataset, prof: dict) -> list[str]:
    err = []
    name = c.get("name")
    if not name or not str(name).replace("_", "").replace("-", "").isalnum():
        err.append(f"candidate name {name!r} must be alphanumeric with _ or -")
    mods = c.get("modalities") or list(ds.modalities)
    bad = [m for m in mods if m not in ds.modalities]
    if bad:
        return err + [f"{name}: unknown modalities {bad}; available {list(ds.modalities)}"]
    for m, o in (c.get("preprocess") or {}).items():
        if m not in ds.modalities:
            err.append(f"{name}: preprocess for unknown modality {m!r}")
            continue
        try:
            options_for(ds.modalities[m], o)
        except (ValueError, KeyError) as e:
            err.append(f"{name}: preprocess {m}: {e}")
    fusion = (c.get("fusion") or {}).get("method", "concat")
    stage = c.get("stage") or {}
    if c.get("early_fusion"):
        s = stage.get("joint") or {}
        if s.get("method") not in STAGES:
            err.append(f"{name}: early_fusion needs stage.joint.method from {list(STAGES)}")
        stage_methods = [s.get("method")]
    else:
        if fusion not in FUSIONS:
            err.append(f"{name}: unknown fusion {fusion!r}; choose from {list(FUSIONS)}")
        stage_methods = []
        for m in mods:
            meth = (stage.get(m) or {}).get("method", "identity")
            if meth not in STAGES:
                err.append(f"{name}: unknown stage method {meth!r} for {m}")
            stage_methods.append(meth)
        if fusion in ALIGNING and len(mods) != 2:
            err.append(f"{name}: fusion {fusion!r} needs exactly two modalities")
        kinds = {ds.modalities[m].kind for m in mods}
        if fusion in ("finetune", "zeroshot"):
            if kinds != {"image", "text"}:
                return err + [f"{name}: {fusion} needs an image and a text modality"]
            encs = {options_for(ds.modalities[m], (c.get("preprocess") or {}).get(m))["encoder"] for m in mods}
            if len(encs) != 1:
                err.append(f"{name}: {fusion} needs both modalities from the same encoder, got {encs}")
            if fusion == "zeroshot" and any(x != "identity" for x in stage_methods):
                err.append(f"{name}: zeroshot uses the pretrained embeddings directly (stage methods must be identity)")
    for meth in stage_methods:
        spec = STAGES.get(meth)
        if not spec:
            continue
        if "labels" in spec.needs and not prof["labeled"]:
            err.append(f"{name}: {meth} needs labels; the dataset has none")
        if "groups" in spec.needs and not prof["has_foreground_background"]:
            err.append(f"{name}: {meth} needs a foreground/background column; the dataset has none "
                       "(pass --group <column> at init if one exists)")
    for m in mods:
        p = ((stage.get(m) or {}).get("params") or {})
        if p.get("graph") == "spatial" and not prof["has_coordinates"]:
            err.append(f"{name}: spatial graph for {m} needs coordinates")
    sup = c.get("supervision") or {}
    if (sup.get("supcon") or sup.get("ce")) and not prof["labeled"]:
        err.append(f"{name}: supervision needs labels")
    if (sup.get("supcon") or sup.get("ce")) and not FUSIONS.get(fusion, {}).get("trainable") and not c.get("early_fusion"):
        err.append(f"{name}: supervision applies only to trainable fusions (dcca, clip, vicreg, barlow, mvae, finetune)")
    if not c.get("rationale"):
        err.append(f"{name}: missing rationale")
    return err


def serves(c: dict, ds: Dataset) -> list[str]:
    """Objectives a candidate can serve: retrieval and prediction need modality embeddings in one space."""
    out = ["clustering", "classification"] if ds.label else ["clustering"]
    fusion = (c.get("fusion") or {}).get("method", "concat")
    if not c.get("early_fusion") and fusion in ALIGNING:
        out += ["retrieval", "prediction"]
    return out


def set_plan(run: Run, plan_file: str) -> dict:
    plan = read_json(plan_file)
    ds, prof = run.dataset(), run.json("profile.json")
    obj = plan.get("objective") or {}
    if obj.get("primary") not in OBJECTIVES:
        raise PlanError(f"objective.primary must be one of {OBJECTIVES}")
    sec = obj.get("secondary") or []
    if any(s not in OBJECTIVES for s in sec):
        raise PlanError(f"objective.secondary must be a subset of {OBJECTIVES}")
    if "classification" in [obj["primary"]] + sec and not prof["labeled"]:
        raise PlanError("classification needs labels; the dataset has none")
    if "prediction" in [obj["primary"]] + sec:
        pr = obj.get("prediction") or {}
        if pr.get("source") not in ds.modalities or pr.get("target") not in ds.modalities:
            raise PlanError("prediction objective needs objective.prediction = {source: <modality>, target: <modality>}")
    cands = plan.get("candidates") or []
    if not 2 <= len(cands) <= 10:
        raise PlanError("plan needs 2-10 candidates")
    names = [c.get("name") for c in cands]
    if len(set(names)) != len(names):
        raise PlanError("candidate names must be unique")
    errs = [e for c in cands for e in _validate_candidate(c, ds, prof)]
    if errs:
        raise PlanError("; ".join(errs))
    for c in cands:
        c["serves"] = serves(c, ds)
        if obj["primary"] not in c["serves"] and c.get("partial") and set(sec) & set(c["serves"]):
            continue  # explicitly partial: competes only for the secondary objectives it serves
        if obj["primary"] not in c["serves"]:
            raise PlanError(f"{c['name']} cannot serve the primary objective {obj['primary']!r} "
                            f"(serves {c['serves']}); retrieval/prediction need an aligning fusion {ALIGNING}; "
                            "set \"partial\": true to keep it for a secondary objective only")
    if not any(((c.get("fusion") or {}).get("method", "concat") in PLAN_BASELINES) or c.get("early_fusion")
               for c in cands):
        raise PlanError("include at least one baseline (concat / unimodal / early fusion / zeroshot, or linear cca "
                        "when retrieval or prediction is primary) so gains can be judged")
    tf = [float(c.get("time_fraction", 1 / len(cands))) for c in cands]
    if sum(tf) > 1.0001:
        raise PlanError(f"time fractions sum to {sum(tf):.2f} > 1")
    for c, t in zip(cands, tf):
        c["time_fraction"] = t
    plan["candidates"] = cands
    write_json(run.f("inputs", "plan.json"), read_json(plan_file))
    run.save_plan(plan)
    run.log_command("plan", {"plan_file": "inputs/plan.json"})
    run.log_decision("objective", f"primary={obj['primary']}, secondary={sec}", obj.get("interpretation", ""))
    for q in plan.get("questions") or []:
        run.log_decision("question", f"{q.get('question')} -> {q.get('answer')}", f"answered by {q.get('answered_by', 'user')}")
    for k, v in (plan.get("rationales") or {}).items():
        run.log_decision(f"plan:{k}", k, v)
    for c in cands:
        run.log_decision("candidate", f"{c['name']}: {describe_candidate(c)}", c["rationale"])
    for na in plan.get("not_applicable") or []:
        run.log_decision("method considered", f"{na.get('method')}: not used", na.get("reason", ""))
    return {"ok": True, "candidates": [{"name": c["name"], "pipeline": describe_candidate(c), "serves": c["serves"]}
                                       for c in cands]}


def describe_candidate(c: dict) -> str:
    stage = c.get("stage") or {}
    if c.get("early_fusion"):
        s = stage.get("joint") or {}
        return f"early fusion: concat({', '.join(c.get('modalities') or ['all'])}) -> {s.get('method')}"
    mods = c.get("modalities") or list(stage) or ["all"]
    parts = [f"{m}:{(stage.get(m) or {}).get('method', 'identity')}" for m in mods]
    sup = c.get("supervision") or {}
    s = " + ".join(f"{k}={v}" for k, v in sup.items() if v)
    return f"[{', '.join(parts)}] -> {(c.get('fusion') or {}).get('method', 'concat')}" + (f" (+{s})" if s else "")


# ================================================================ train

def _ctx(ds: Dataset, seed: int, deadline: Deadline) -> StageContext:
    return StageContext(ds.idx("train"), ds.idx("val"), ds.labels(),
                        ds.obs[ds.group].astype(str).to_numpy() if ds.group else None, ds.coords, seed, deadline)


def _stage(run: Run, fs: FeatureStore, X: np.ndarray, key: str, method: str, params: dict, ctx: StageContext):
    """Run (or load from cache) a stage method on a feature matrix."""
    spec = STAGES[method]
    p = {**spec.defaults, **(params or {})}
    h = hashlib.md5(json.dumps([key, method, p, ctx.seed], sort_keys=True).encode()).hexdigest()[:10]
    f = run.f("features", f"stage_{method}_{h}.npz")
    if f.exists():
        d = np.load(f, allow_pickle=True)
        return d["Z"], json.loads(str(d["info"])) | {"cached": True}
    Z, info = spec.fn(X, ctx, **p)
    info = {"method": method, "params": p, **info}
    np.savez_compressed(f, Z=np.asarray(Z, np.float32), info=json.dumps(info, default=str))
    return np.asarray(Z, np.float32), info


def train_candidate(run: Run, c: dict, seconds: float) -> dict:
    ds = run.dataset()
    seed = run.info["seed"]
    seed_everything(seed)
    t0 = time.time()
    fs = FeatureStore(run.path, ds)
    ctx = _ctx(ds, seed, Deadline(seconds))
    mods = c.get("modalities") or list(ds.modalities)
    pre = c.get("preprocess") or {}
    stage = c.get("stage") or {}
    fusion = (c.get("fusion") or {}).get("method", "concat")
    fparams = {**FUSIONS.get(fusion, {}).get("defaults", {}), **((c.get("fusion") or {}).get("params") or {})}
    sup = c.get("supervision") or {}
    rec: dict[str, Any] = {"preprocessing": {}, "stages": {}}
    feats = {}
    if fusion != "finetune" or c.get("early_fusion"):
        for m in mods:
            X, desc = fs.get(m, pre.get(m))
            feats[m] = X
            rec["preprocessing"][m] = {"options": options_for(ds.modalities[m], pre.get(m)), "steps": desc["steps"],
                                       "n_features": int(X.shape[1])}
    ctx.deadline = Deadline(seconds)  # the budget covers training, not the shared (cached) preprocessing
    if c.get("early_fusion"):
        s = stage.get("joint") or {}
        X = np.concatenate([(feats[m] - feats[m][ctx.train_idx].mean(0)) / (feats[m][ctx.train_idx].std(0) + 1e-6)
                            / np.sqrt(feats[m].shape[1]) for m in mods], 1)
        Z, info = _stage(run, fs, X, "early:" + ",".join(mods) + json.dumps(pre, sort_keys=True), s["method"],
                         s.get("params"), ctx)
        rec["stages"]["joint"] = info
        res = FU.FusionResult(Z, None, {})
    elif fusion == "finetune":
        img = next(m for m in mods if ds.modalities[m].kind == "image")
        txt = next(m for m in mods if ds.modalities[m].kind == "text")
        enc = options_for(ds.modalities[img], pre.get(img))["encoder"]
        rec["preprocessing"] = {
            img: {"options": {"encoder": enc}, "steps": [f"{enc} image transform (resize, center crop, normalize)"]},
            txt: {"options": {"encoder": enc}, "steps": [f"{enc} tokenizer (context {ENCODERS[enc]['context_length']})"]}}
        res = FU.finetune(ds.modalities[img].X, ds.modalities[txt].X, enc, ctx, supcon_w=sup.get("supcon", 0.0),
                          ce_w=sup.get("ce", 0.0), keys=(img, txt), **fparams)
    else:
        Zs = {}
        for m in mods:
            s = stage.get(m) or {"method": "identity"}
            Zs[m], info = _stage(run, fs, feats[m], f"{m}:{json.dumps(options_for(ds.modalities[m], pre.get(m)), sort_keys=True)}",
                                 s.get("method", "identity"), s.get("params"), ctx)
            rec["stages"][m] = info
        if fusion == "concat":
            res = FU.concat(Zs, ctx)
        elif fusion == "zeroshot":
            res = FU.zeroshot(Zs, ctx)
        elif fusion == "cca":
            res = FU.cca(Zs, ctx, **fparams)
        elif fusion in ("dcca", "clip", "vicreg", "barlow"):
            res = FU.two_tower(Zs, ctx, fusion, supcon_w=sup.get("supcon", 0.0), ce_w=sup.get("ce", 0.0), **fparams)
        elif fusion == "mvae":
            targets, liks = {}, {}
            for m in mods:
                kind = ds.modalities[m].kind
                if kind == "rna_counts":
                    targets[m], liks[m] = fs.counts_for(m, pre.get(m)), "nb"
                elif kind == "atac_counts":
                    targets[m], liks[m] = fs.counts_for(m, pre.get(m)), "bernoulli"
                else:
                    targets[m], liks[m] = feats[m], "gaussian"
            res = FU.mvae(Zs, targets, liks, ctx, supcon_w=sup.get("supcon", 0.0), ce_w=sup.get("ce", 0.0), **fparams)
        else:
            raise PlanError(f"unknown fusion {fusion}")
    out = run.f("models", c["name"], "embeddings.npz")
    arrays = {"joint": res.joint.astype(np.float32)}
    for k, v in (res.per_modality or {}).items():
        arrays[f"mod__{k}"] = v.astype(np.float32)
    np.savez_compressed(out, **arrays)
    rec.update({"name": c["name"], "pipeline": describe_candidate(c), "fusion": fusion, "fusion_params": fparams,
                "supervision": sup, "fusion_info": res.info, "joint_dim": int(res.joint.shape[1]),
                "aligned_modalities": list(res.per_modality or {}), "seconds": round(time.time() - t0, 1),
                "budget_seconds": round(seconds, 1), "stopped_by_budget": _truncated(rec, res.info)})
    write_json(run.f("models", c["name"], "train.json"), rec)
    return rec


def _truncated(rec: dict, finfo: dict) -> bool:
    """True when a training loop (stage or fusion) was cut short by the time budget."""
    hists = [finfo.get("history") or {}] + [(s.get("history") or {}) for s in rec["stages"].values()]
    return any(h.get("stopped_by_budget") for h in hists)


def train(run: Run, names: list[str] | None = None) -> dict:
    plan = run.plan()
    budget_s = run.info["budget_minutes"] * 60 * TRAIN_SHARE
    todo = [c for c in plan["candidates"] if (names is None and not (run.path / "models" / c["name"] / "train.json").exists())
            or (names and c["name"] in names)]
    out = {}
    for c in todo:
        try:
            r = train_candidate(run, c, budget_s * c["time_fraction"])
            out[c["name"]] = {"seconds": r["seconds"], "joint_dim": r["joint_dim"],
                              "aligned": r["aligned_modalities"], "stopped_by_budget": r["stopped_by_budget"]}
        except Exception as e:  # one failing candidate must not stop the others
            out[c["name"]] = {"error": f"{type(e).__name__}: {e}"}
            run.log_decision("train", f"{c['name']} failed", str(e))
    run.log_command("train", {"names": names})
    return {"trained": out}


# ================================================================ evaluate

def candidate_metrics(run: Run, c: dict, ds: Dataset, split: str, fs: FeatureStore) -> dict:
    """Metrics of one trained candidate on `split` ('val' for selection, 'test' after selection);
    classifiers, kNN references and prediction models are fitted on the training split."""
    seed = run.info["seed"]
    obj = run.plan()["objective"]
    objectives = [obj["primary"]] + (obj.get("secondary") or [])
    y = ds.labels()
    tr, ev = ds.idx("train"), ds.idx(split)
    d = np.load(run.path / "models" / c["name"] / "embeddings.npz")
    Z = d["joint"]
    m: dict[str, Any] = {"split": split, "n_eval": int(len(ev))}
    if y is not None:
        m.update(E.label_metrics(Z, y, tr, ev, seed))
    else:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        lab = KMeans(10, n_init=10, random_state=seed).fit_predict(Z[ev])
        m["silhouette01"] = (float(silhouette_score(Z[ev], lab, metric="cosine")) + 1) / 2
    per = {k[5:]: d[k] for k in d.files if k.startswith("mod__")}
    if len(per) == 2:
        a, b = list(per)
        m.update(E.retrieval_metrics(per[a], per[b], ev, y, seed))
        m["retrieval_direction_a2b"] = f"{a}->{b}"
        if "prediction" in objectives:
            from sklearn.decomposition import PCA

            pr = obj["prediction"]
            tgt, _ = fs.get(pr["target"], (c.get("preprocess") or {}).get(pr["target"]))
            tgt50 = PCA(min(50, tgt.shape[1]), random_state=seed).fit(tgt[tr]).transform(tgt)
            m.update(E.prediction_metrics(per[pr["source"]], tgt50, tr, ev))
            m["prediction_target"] = f"{pr['source']} embedding -> {pr['target']} features (PCA-50)"
    m["scores"] = {o: E.score(m, o) for o in objectives if o in c["serves"]}
    return m


def evaluate(run: Run, names: list[str] | None = None) -> dict:
    """Score candidates on the VALIDATION split; these scores drive refinement and selection. The test
    split is evaluated once, by `finalize`, after selection."""
    from . import figures

    ds, plan = run.dataset(), run.plan()
    seed = run.info["seed"]
    y = ds.labels()
    obj = plan["objective"]
    objectives = [obj["primary"]] + (obj.get("secondary") or [])
    metrics = run.json("metrics.json", {})
    fs = FeatureStore(run.path, ds)
    for c in plan["candidates"]:
        n = c["name"]
        if names and n not in names:
            continue
        if not (run.path / "models" / n / "embeddings.npz").exists():
            continue
        metrics[n] = candidate_metrics(run, c, ds, "val", fs)
        if y is not None:
            Z = np.load(run.path / "models" / n / "embeddings.npz")["joint"]
            figures.umap_plot(Z, y, run.f("figures", f"umap_{n}.png"), f"{n}: joint embedding", seed)
    # combined score: primary + half of each secondary; candidates that cannot serve the primary are excluded
    for n, m in metrics.items():
        s = m["scores"]
        if s.get(obj["primary"]) is None:
            m["combined"] = None
            continue
        # a candidate that cannot serve a requested secondary objective scores 0 on it
        w = [(s[obj["primary"]], 1.0)] + [(s.get(o) or 0.0, SECONDARY_WEIGHT) for o in obj.get("secondary") or []]
        m["combined"] = sum(a * b for a, b in w) / sum(b for _, b in w)
    write_json(run.path / "metrics.json", metrics)
    ranking = sorted([n for n in metrics if metrics[n].get("combined") is not None],
                     key=lambda n: -metrics[n]["combined"])
    per_obj = {o: sorted([n for n in metrics if metrics[n]["scores"].get(o) is not None],
                         key=lambda n: -metrics[n]["scores"][o]) for o in objectives}
    scores = {"ranking": ranking, "per_objective_ranking": per_obj,
              "combined": {n: metrics[n].get("combined") for n in metrics}}
    write_json(run.path / "scores.json", scores)
    run.log_command("evaluate", {"names": names})
    keep = ("ari", "nmi", "silhouette", "knn_acc", "probe_balanced_acc", "recall_at_1", "recall_at_10",
            "label_match_at_1", "alignment_gap", "prediction_r2", "combined")
    return {"metrics": {n: {k: round(v, 4) for k, v in m.items() if k in keep and isinstance(v, (int, float))}
                        | {"scores": {o: (round(v, 4) if v is not None else None) for o, v in m["scores"].items()}}
                        for n, m in metrics.items()},
            "ranking": ranking, "per_objective_ranking": per_obj, "split": "val",
            "figures": sorted(str(p.name) for p in (run.path / "figures").glob("umap_*.png"))}


# ================================================================ refine / select / note

def refine(run: Run, refine_file: str) -> dict:
    plan = run.plan()
    if plan.get("refinement_done"):
        raise PlanError("the single refinement round was already used")
    spec = read_json(refine_file)
    ds, prof = run.dataset(), run.json("profile.json")
    new = spec.get("candidates") or []
    if not 1 <= len(new) <= 3:
        raise PlanError("refinement takes 1-3 candidates")
    existing = {c["name"] for c in plan["candidates"]}
    errs = [e for c in new for e in _validate_candidate(c, ds, prof)]
    errs += [f"{c['name']}: name already used" for c in new if c["name"] in existing]
    errs += [f"{c['name']}: needs refined_from (an existing candidate)" for c in new if c.get("refined_from") not in existing]
    if errs:
        raise PlanError("; ".join(errs))
    for c in new:
        c["serves"] = serves(c, ds)
        c["time_fraction"] = float(c.get("time_fraction", 0.15))
    plan["candidates"] += new
    plan["refinement_done"] = True
    plan["refinement_reason"] = spec.get("reason", "")
    run.save_plan(plan)
    write_json(run.f("inputs", "refine.json"), spec)
    run.log_decision("refinement", ", ".join(f"{c['name']} (from {c['refined_from']})" for c in new),
                     spec.get("reason", ""))
    budget_s = run.info["budget_minutes"] * 60 * TRAIN_SHARE
    out = {}
    for c in new:
        try:
            r = train_candidate(run, c, budget_s * c["time_fraction"])
            out[c["name"]] = {"seconds": r["seconds"], "stopped_by_budget": r["stopped_by_budget"]}
        except Exception as e:
            out[c["name"]] = {"error": f"{type(e).__name__}: {e}"}
    run.log_command("refine", {"refine_file": "inputs/refine.json"})
    return {"trained": out, "next": "run `mmrl evaluate` to score the refined candidates"}


def select(run: Run, name: str | None, rationale: str, assign: dict | None = None) -> dict:
    plan = run.plan()
    metrics = run.json("metrics.json")
    scores = run.json("scores.json")
    if not metrics:
        raise PlanError("evaluate first")
    obj = plan["objective"]
    objectives = [obj["primary"]] + (obj.get("secondary") or [])
    cands = {c["name"]: c for c in plan["candidates"]}
    chosen = name or (scores["ranking"][0] if scores["ranking"] else None)
    if chosen not in metrics:
        raise PlanError(f"unknown or unevaluated candidate {chosen!r}")
    sel = {}
    for o in objectives:
        if assign and o in assign:
            if assign[o] not in metrics or o not in cands[assign[o]]["serves"]:
                raise PlanError(f"{assign[o]} cannot serve {o}")
            sel[o] = assign[o]
        elif o in cands[chosen]["serves"]:
            best = scores["per_objective_ranking"][o][0]
            gap = metrics[best]["scores"][o] - metrics[chosen]["scores"][o]
            sel[o] = best if (not name and gap > PREFER_ONE_MARGIN) else chosen
        else:
            sel[o] = scores["per_objective_ranking"][o][0]
    plan["selected"] = sel
    run.save_plan(plan)
    run.log_decision("select", ", ".join(f"{o}: {c}" for o, c in sel.items()), rationale)
    run.log_command("select", {"name": name, "rationale": rationale, "assign": assign})
    return {"selected": sel}


def note(run: Run, step: str, decision: str, rationale: str) -> None:
    run.log_decision(step, decision, rationale)
    run.log_command("note", {"step": step, "decision": decision, "rationale": rationale})


# ================================================================ finalize (downstream analyses)

def finalize(run: Run) -> dict:
    from . import downstream

    plan = run.plan()
    if not plan.get("selected"):
        raise PlanError("select first")
    res = downstream.run_all(run, plan)
    # held-out test metrics, computed once after selection, for every evaluated candidate
    ds = run.dataset()
    fs = FeatureStore(run.path, ds)
    evaluated = run.json("metrics.json", {})
    test = {c["name"]: candidate_metrics(run, c, ds, "test", fs) for c in plan["candidates"] if c["name"] in evaluated}
    write_json(run.path / "test_metrics.json", test)
    res["test_metrics_file"] = "test_metrics.json"
    write_json(run.path / "downstream.json", res)
    run.log_command("finalize", {})
    keep = ("ari", "nmi", "knn_acc", "probe_balanced_acc", "recall_at_1", "recall_at_10", "prediction_r2")
    return {"downstream": downstream.summary(res),
            "test_metrics_selected": {n: {k: round(v, 4) for k, v in test[n].items() if k in keep}
                                      for n in set(plan["selected"].values())},
            "note": "test metrics for every candidate are in test_metrics.json (selection used the validation split)"}
