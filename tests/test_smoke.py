"""End-to-end smoke test: every CLI step on synthetic data, then replay without the agent."""

import json

import pytest

from mmrl.cli import MARKER, main


def _run(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr().out
    res = json.loads(out.split(MARKER)[-1])
    assert code == 0, res
    return res


PLAN = {
    "objective": {"primary": "clustering", "secondary": ["retrieval", "prediction"],
                  "prediction": {"source": "m2", "target": "m1"}, "interpretation": "smoke"},
    "rationales": {"strategy": "smoke test"},
    "not_applicable": [{"method": "cVI", "reason": "not implemented"}],
    "candidates": [
        {"name": "concat", "rationale": "baseline", "stage": {"m1": {"method": "pca", "params": {"d": 8}},
                                                             "m2": {"method": "pca", "params": {"d": 8}}}},
        {"name": "uni", "rationale": "unimodal", "modalities": ["m1"], "fusion": {"method": "concat"}},
        {"name": "early_pls", "rationale": "early fusion", "early_fusion": True,
         "stage": {"joint": {"method": "pls", "params": {"d": 4}}}},
        {"name": "clip", "rationale": "contrastive", "fusion": {"method": "clip", "params": {"epochs": 3}},
         "supervision": {"supcon": 0.2}},
        {"name": "mvae", "rationale": "vae", "stage": {"m1": {"method": "cpca", "params": {"d": 5}}},
         "fusion": {"method": "mvae", "params": {"epochs": 3}}},
    ],
}


def test_cli_end_to_end_and_replay(tmp_path, capsys):
    run = str(tmp_path / "runs" / "syn")
    _run(capsys, "init", "--data", "synthetic", "--objective", "smoke", "--budget", "2", "--run-dir", run)
    pf = tmp_path / "plan.json"
    pf.write_text(json.dumps(PLAN))
    _run(capsys, "plan", "--run", run, "--file", str(pf))
    tr = _run(capsys, "train", "--run", run)
    assert all("error" not in v for v in tr["trained"].values()), tr
    ev = _run(capsys, "evaluate", "--run", run)
    assert set(ev["ranking"]) == {c["name"] for c in PLAN["candidates"]}
    rf = tmp_path / "refine.json"
    rf.write_text(json.dumps({"reason": "smoke", "candidates": [
        {"name": "vicreg", "refined_from": "clip", "rationale": "variant", "fusion": {"method": "vicreg",
                                                                                     "params": {"epochs": 2}}}]}))
    _run(capsys, "refine", "--run", run, "--file", str(rf))
    _run(capsys, "evaluate", "--run", run)
    _run(capsys, "note", "--run", run, "--step", "check", "--decision", "ok")
    sel = _run(capsys, "select", "--run", run, "--rationale", "smoke")
    assert "clustering" in sel["selected"]
    assert ev["split"] == "val" and not (tmp_path / "runs" / "syn" / "test_metrics.json").exists()
    fin = _run(capsys, "finalize", "--run", run)
    test = json.loads((tmp_path / "runs" / "syn" / "test_metrics.json").read_text())
    assert set(test) == set(ev["ranking"]) | {"vicreg"} and all(m["split"] == "test" for m in test.values())
    assert fin["test_metrics_selected"]
    nf = tmp_path / "nar.json"
    nf.write_text(json.dumps({k: "x" for k in ("summary", "objective_interpretation", "preprocessing", "strategy",
                                                "encoders_and_objectives", "evaluation", "downstream",
                                                "conclusions", "limitations")}))
    rep = _run(capsys, "report", "--run", run, "--narrative", str(nf), "--export", "smoke_report")
    assert (tmp_path / "outputs").exists() and rep["exported_to"]
    rp = _run(capsys, "replay", run, "--dst", str(tmp_path / "runs" / "syn_replay"))
    a = json.loads((tmp_path / "runs" / "syn" / "metrics.json").read_text())
    b = json.loads((tmp_path / "runs" / "syn_replay" / "metrics.json").read_text())
    for n in a:
        assert a[n]["combined"] == pytest.approx(b[n]["combined"], abs=1e-6), n
    assert rp["commands"] > 5
