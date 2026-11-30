"""Unit tests for closed-form methods, losses and plan validation (tiny synthetic data)."""

import json

import numpy as np
import pytest
import torch

from mmrl.data import make_synthetic
from mmrl.evaluate import retrieval_metrics
from mmrl.methods import STAGES, StageContext
from mmrl.methods.base import dcca_loss, info_nce
from mmrl.methods.fusion import cca
from mmrl.utils import Deadline


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(0, n=300)


def _ctx(ds):
    return StageContext(ds.idx("train"), ds.idx("val"), ds.labels(), ds.obs["group"].to_numpy(), ds.coords, 0,
                        Deadline(30))


def test_every_stage_method_runs(ds):
    X = ds.modalities["m1"].X
    for name, spec in STAGES.items():
        p = {**spec.defaults}
        if "epochs" in p:
            p["epochs"] = 3
        Z, _ = spec.fn(X, _ctx(ds), **p)
        assert Z.shape[0] == ds.n and np.isfinite(Z).all(), name


def test_cpca_alpha_zero_is_pca(ds):
    """CPCA with alpha = 0 recovers the foreground PCA subspace (Remark 20.1)."""
    X = ds.modalities["m1"].X.astype(float)
    ctx = _ctx(ds)
    Z, _ = STAGES["cpca"].fn(X, ctx, d=3, alpha=0.0)
    fg = ctx.train_idx[ctx.groups[ctx.train_idx] == "foreground"]
    Xc = X[fg] - X[fg].mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    P = (X - X[fg].mean(0)) @ vt[:3].T
    # same subspace: projecting one onto the other loses nothing
    coef, *_ = np.linalg.lstsq(Z, P, rcond=None)
    assert np.allclose(Z @ coef, P, atol=1e-6)


def test_cca_recovers_shared_signal():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 2))
    A = np.c_[z, rng.normal(size=(500, 5))]
    B = np.c_[z @ [[1, 0.5], [0.2, 1]], rng.normal(size=(500, 5))]
    ctx = StageContext(np.arange(400), np.arange(400, 450))
    res = cca({"a": A, "b": B}, ctx, d=2)
    assert min(res.info["canonical_correlations_train"]) > 0.99


def test_losses_prefer_aligned_pairs():
    torch.manual_seed(0)
    a = torch.randn(64, 8)
    assert info_nce(a, a, 0.1) < info_nce(a, torch.randn(64, 8), 0.1)
    assert dcca_loss(a, a @ torch.randn(8, 8)) < dcca_loss(a, torch.randn(64, 8))


def test_retrieval_perfect_and_chance():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 16))
    m = retrieval_metrics(A, A, np.arange(200), None)
    assert m["recall_at_1"] == 1.0
    m = retrieval_metrics(A, rng.normal(size=(200, 16)), np.arange(200), None)
    assert m["recall_at_10"] < 0.2


def test_plan_rejects_inapplicable_methods(tmp_path):
    from mmrl import pipeline as P

    r = P.init_run("synthetic", run_dir=str(tmp_path / "r"), budget=1)
    run = P.Run(r["run_dir"])
    bad = {"objective": {"primary": "retrieval"}, "candidates": [
        {"name": "c1", "rationale": "x", "fusion": {"method": "concat"}},
        {"name": "c2", "rationale": "x", "fusion": {"method": "clip"}}]}
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(P.PlanError, match="cannot serve the primary objective"):
        P.set_plan(run, str(f))
    bad["candidates"][0] = {"name": "c1", "rationale": "x", "fusion": {"method": "zeroshot"}}
    f.write_text(json.dumps(bad))
    with pytest.raises(P.PlanError, match="image and a text"):
        P.set_plan(run, str(f))


def test_retrieval_ties_count_against_the_candidate():
    """A collapsed (constant) embedding must not get perfect retrieval through ties."""
    A = np.ones((20, 8))
    m = retrieval_metrics(A, A, np.arange(20), None)
    assert m["recall_at_1"] == 0.0 and m["median_rank"] == 20


def test_cca_is_an_accepted_baseline_for_retrieval_only(tmp_path):
    from mmrl import pipeline as P

    r = P.init_run("synthetic", run_dir=str(tmp_path / "r"), budget=1)
    plan = {"objective": {"primary": "retrieval"}, "candidates": [
        {"name": "cca", "rationale": "linear aligning baseline", "fusion": {"method": "cca"}},
        {"name": "clip", "rationale": "x", "fusion": {"method": "clip"}}]}
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(plan))
    assert P.set_plan(P.Run(r["run_dir"]), str(f))["ok"]
