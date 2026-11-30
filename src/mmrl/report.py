"""Render the final analysis report (Markdown + self-contained HTML + PDF).

Factual sections come from run artifacts (profile, plan, training records, metrics, downstream
results, decision log). Interpretive sections come from `narrative.json`, written by the agent.
"""

from __future__ import annotations

import base64
import datetime
import json
import re
import shutil
from pathlib import Path

from .utils import read_json, write_json

NARRATIVE_KEYS = ("summary", "objective_interpretation", "preprocessing", "strategy", "encoders_and_objectives",
                  "evaluation", "downstream", "conclusions", "limitations")

METRIC_ROWS = ["ari", "nmi", "silhouette", "knn_acc", "probe_balanced_acc", "probe_macro_f1", "recall_at_1",
               "recall_at_5", "recall_at_10", "median_rank", "label_match_at_1", "alignment_gap", "prediction_r2"]


def validate_narrative(nar: dict) -> list[str]:
    return [k for k in NARRATIVE_KEYS if not nar.get(k)]


def _fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return "" if v is None else str(v)


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_fmt(c).replace("|", "/").replace("\n", " ") for c in r) + " |" for r in rows]
    return "\n".join(out)


def _bullets(items) -> str:
    if isinstance(items, str):
        return items
    return "\n".join(f"- {i}" for i in items)


def _fig(run_path: Path, rel: str, caption: str) -> str:
    return f"\n![{caption}]({rel})\n\n*{caption}*\n" if (run_path / rel).exists() else ""


def render(run, narrative_file: str | None = None) -> Path:
    p = run.path
    if narrative_file:
        nar = read_json(narrative_file)
        missing = validate_narrative(nar)
        if missing:
            raise ValueError(f"narrative is missing: {missing}")
        write_json(run.f("inputs", "narrative.json"), nar)
    else:
        nar = run.json("inputs/narrative.json") or {}
    info, prof, plan = run.info, run.json("profile.json"), run.plan()
    metrics, scores = run.json("metrics.json", {}), run.json("scores.json", {})
    down, dec = run.json("downstream.json", {}), run.json("decisions.json", [])
    obj = plan["objective"]
    sel = plan.get("selected") or {}
    L: list[str] = []
    L.append(f"# Multimodal representation learning report: {info['dataset_name']}\n")
    L.append(_table(["Item", "Value"], [
        ["Data", info["data"]], ["Modalities", ", ".join(f"{k} ({v['kind']})" for k, v in prof["modalities"].items())],
        ["Samples", prof["n_samples"]], ["User objective", info.get("objective_text") or "(none given)"],
        ["Interpreted objective", f"primary: {obj['primary']}; secondary: {', '.join(obj.get('secondary') or []) or '-'}"],
        ["Selected representation(s)", "; ".join(f"{o}: {c}" for o, c in sel.items()) or "-"],
        ["Budget (min)", info["budget_minutes"]], ["Seed", info["seed"]], ["Created", info["created"]]]))
    L.append("\n## 1. Summary\n\n" + nar.get("summary", ""))

    # -- data
    L.append("\n## 2. Data and modalities\n")
    rows = []
    for k, v in prof["modalities"].items():
        rows.append([k, v["kind"], {kk: vv for kk, vv in v.items() if kk not in ("kind", "examples")}])
    L.append(_table(["Modality", "Kind", "Profile"], rows))
    L.append("\n" + _table(["Property", "Value"], [
        ["Split sizes", prof["split_sizes"]], ["Labels", prof.get("label_column", "none")],
        ["Classes", prof.get("n_classes", "-")], ["Imbalance (max/min)", prof.get("imbalance_ratio_max_over_min", "-")],
        ["Foreground/background column", prof["has_foreground_background"]],
        ["Spatial coordinates", prof["has_coordinates"]],
        ["Source", prof["meta"].get("source", "")], ["Label source", prof["meta"].get("labels_source", "-")]]))
    if prof.get("class_counts_train"):
        L.append("\nTraining class counts:\n\n" + _table(["Class", "Count"], list(prof["class_counts_train"].items())))

    # -- objective
    L.append("\n## 3. Objective\n\n" + nar.get("objective_interpretation", ""))
    for q in plan.get("questions") or []:
        L.append(f"\n- Asked: *{q.get('question')}* -> **{q.get('answer')}** ({q.get('answered_by', 'user')})")

    # -- preprocessing
    L.append("\n## 4. Preprocessing\n\n" + nar.get("preprocessing", ""))
    from .features import ENCODERS

    rows: dict[tuple, list] = {}
    for c in plan["candidates"]:
        t = run.json(f"models/{c['name']}/train.json")
        if not t:
            continue
        for m, d in t.get("preprocessing", {}).items():
            opts, steps = d.get("options"), list(d.get("steps", []))
            if opts is None and steps and steps[0].split()[0] in ENCODERS:
                # fine-tuning records (older runs) name the encoder only in the step text
                opts = {"encoder": steps[0].split()[0]}
            key = (m, json.dumps(opts, sort_keys=True))
            if key not in rows:
                rows[key] = [m, opts or "", steps, d.get("n_features", "")]
            else:
                # same modality and options seen before (e.g. the fine-tuning input next to the frozen
                # features of the same encoder): add only the new steps, one row per setting
                rows[key][2] += [s for s in steps if s not in rows[key][2]]
                rows[key][3] = rows[key][3] or d.get("n_features", "")
    if rows:
        L.append("\n" + _table(["Modality", "Options", "Steps", "Features"],
                               [[m, o, "; ".join(s), n] for m, o, s, n in rows.values()]))

    # -- strategy
    L.append("\n## 5. Representation learning strategy\n\n" + nar.get("strategy", ""))
    from .pipeline import describe_candidate

    L.append("\n" + _table(["Candidate", "Pipeline", "Serves", "Refined from", "Rationale"],
                           [[c["name"], describe_candidate(c), ", ".join(c.get("serves", [])), c.get("refined_from", ""),
                             c.get("rationale", "")] for c in plan["candidates"]]))
    L.append("\n### Encoders and training objectives\n\n" + nar.get("encoders_and_objectives", ""))
    rows = []
    for c in plan["candidates"]:
        t = run.json(f"models/{c['name']}/train.json")
        if not t:
            continue
        stages = "; ".join(f"{m}: {s.get('method')} {_fmt({k: v for k, v in (s.get('params') or {}).items()})}"
                           for m, s in t.get("stages", {}).items())
        h = (t.get("fusion_info") or {}).get("history") or {}
        rows.append([c["name"], stages or "-", f"{t['fusion']} {_fmt(t.get('fusion_params') or {})}",
                     h.get("epochs_run", ""), t["joint_dim"], t["seconds"], t.get("stopped_by_budget")])
    L.append("\n" + _table(["Candidate", "Stage methods (params)", "Fusion (params)", "Epochs", "Dim", "Train s",
                            "Stopped by budget"], rows))
    na = plan.get("not_applicable") or []
    if na:
        L.append("\nMethods considered and not used:\n\n" + _table(["Method", "Reason"],
                                                                     [[x.get("method"), x.get("reason")] for x in na]))

    # -- evaluation
    L.append("\n## 6. Evaluation of the learned representations\n")
    names = list(metrics)
    if names:
        L.append("Validation-split metrics, used for refinement and selection (classifiers and kNN references fitted "
                 "on the training split; retrieval on up to 1000 validation pairs; trainable candidates also used the "
                 "validation split for early stopping). Held-out test metrics follow in section 7.\n\n" + _table(
                     ["Metric"] + names, [[r] + [metrics[n].get(r) for n in names] for r in METRIC_ROWS
                                          if any(r in metrics[n] for n in names)]))
        objs = [obj["primary"]] + (obj.get("secondary") or [])
        L.append("\nObjective scores (0-1, higher is better; combined = primary + half weight for each secondary; "
                 "empty = the candidate cannot serve that objective and counts 0 in the combined score):\n\n" + _table(
                     ["Candidate"] + objs + ["Combined"],
                     [[n] + [metrics[n]["scores"].get(o) for o in objs] + [metrics[n].get("combined")] for n in names]))
        L.append(f"\nRanking: {', '.join(scores.get('ranking', []))}\n")
        L.append("\n" + nar.get("evaluation", "") + "\n")
        for n in names:
            L.append(_fig(p, f"figures/umap_{n}.png", f"UMAP of the joint embedding: {n}"))

    # -- downstream
    L.append("\n## 7. Downstream analyses\n")
    test = run.json("test_metrics.json", {})
    if test:
        tn = list(test)
        L.append("### Held-out test evaluation\n\nComputed once after selection; the test split played no part in "
                 "training, refinement or selection.\n\n" + _table(
                     ["Metric"] + tn, [[r] + [test[n].get(r) for n in tn] for r in METRIC_ROWS
                                       if any(r in test[n] for n in tn)]))
        objs = [obj["primary"]] + (obj.get("secondary") or [])
        L.append("\nTest objective scores:\n\n" + _table(["Candidate"] + objs,
                                                       [[n] + [test[n]["scores"].get(o) for o in objs] for n in tn]))
    a = down.get("analyses", {})
    if "clustering" in a:
        c = a["clustering"]
        L.append(f"\n### Clustering (model: `{c['model']}`)\n\n{c['method']}: {c['n_clusters']} clusters" +
                 (f"; ARI {c['ari_all_samples']:.3f}, NMI {c['nmi_all_samples']:.3f} against the reference labels."
                  if "ari_all_samples" in c else "."))
        if c.get("composition"):
            mk = c.get("marker_genes_top5") or {}
            head = ["Cluster", "Size", "Majority label", "Purity"] + (["Top marker genes"] if mk else [])
            L.append("\n" + _table(head, [[x["cluster"], x["size"], x["majority_label"], x["purity"]] +
                                          ([", ".join(mk.get(x["cluster"], []))] if mk else [])
                                          for x in c["composition"]]))
        L.append(_fig(p, "figures/final_umap.png", "Selected representation: reference labels and Leiden clusters"))
    if "classification" in a:
        c = a["classification"]
        L.append(f"\n### Classification (model: `{c['model']}`)\n\n{c['classifier']}; compared with "
                 f"{', '.join(c['compared_with']) or 'no baselines'}.\n")
        L.append(_table(["Representation", "Balanced accuracy", "Macro F1"],
                        [[n, v["balanced_accuracy"], v["macro_f1"]] for n, v in c["summary"].items()]))
        cls = list(next(iter(c["per_class_f1"].values())))
        L.append("\nPer-class F1 (test counts in brackets):\n\n" + _table(
            ["Class"] + list(c["per_class_f1"]),
            [[f"{k} ({c['test_counts'].get(k, 0)})"] + [c["per_class_f1"][n][k] for n in c["per_class_f1"]] for k in cls]))
        L.append(_fig(p, "figures/per_class_f1.png", "Per-class F1 of a linear probe"))
        L.append(_fig(p, "figures/confusion.png", "Confusion matrix (row-normalized), selected representation"))
    if "retrieval" in a:
        c = a["retrieval"]
        L.append(f"\n### Cross-modal retrieval\n\n{c['n_pairs']} test pairs; Recall@k averaged over both directions "
                 f"(chance@1 = {1 / max(c['n_pairs'], 1):.4f}).\n")
        if c["recall_curves"]:
            L.append(_table(["Candidate"] + [f"R@{k}" for k in c["ks"]] + ["Label match@1", "@5", "@10"],
                            [[n] + r + [c["label_match"].get(n, {}).get(f"at_{k}") for k in (1, 5, 10)]
                             for n, r in c["recall_curves"].items()]))
        for ex in c.get("examples_image_to_text", []):
            L.append(f"\n- Image `{ex['query_image']}` (true caption ranked {ex['rank_of_true_caption']}): "
                     f"true: *{ex['true_caption']}*; top-1 retrieved: *{ex['top3_captions'][0]}*")
        L.append(_fig(p, "figures/retrieval_recall.png", "Recall@k of the aligned candidates"))
    if "prediction" in a:
        c = a["prediction"]
        L.append(f"\n### Cross-modal prediction\n\n{c['target']}: R^2 = {_fmt(c['r2'])} (model `{c['model']}`).")
    emb = down.get("embeddings", {})
    if emb:
        L.append("\nLearned representations are saved as: " + "; ".join(
            f"`{f}`" for fs in emb.get("files", {}).values() for f in fs) + f" (sample table `{emb.get('sample_table')}`).")
    L.append("\n" + nar.get("downstream", ""))

    L.append("\n## 8. Conclusions\n\n" + _bullets(nar.get("conclusions", "")))
    L.append("\n## 9. Limitations\n\n" + _bullets(nar.get("limitations", "")))
    L.append("\n## Appendix: decision log\n")
    L.append(_table(["Step", "Decision", "Rationale"], [[e["step"], e["decision"], e.get("rationale", "")] for e in dec]))
    md = "\n".join(L) + "\n"
    (p / "report.md").write_text(md, encoding="utf-8")
    (p / "report.html").write_text(to_html(md, p, info["dataset_name"]), encoding="utf-8")
    to_pdf(md, p, info["dataset_name"], p / "report.pdf")
    return p / "report.md"


CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1000px;margin:2em auto;padding:0 16px;
line-height:1.5;color:#1d1d1f;background:#fff}
table{border-collapse:collapse;margin:.8em 0;font-size:.88em;display:block;overflow-x:auto}
th,td{border:1px solid #d0d0d5;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f3f3f6} img{max-width:100%} h1{font-size:1.7em} h2{border-bottom:1px solid #ddd;padding-bottom:.2em}
code{background:#f3f3f6;padding:1px 4px;border-radius:3px}
"""


def _inline_images(body: str, base: Path, max_w: float | None = None, max_h: float | None = None) -> str:
    """Replace relative PNG sources by base64 data. With `max_w`/`max_h` (points), also set an
    explicit size that fits the box, for renderers without CSS max-width (the PDF engine)."""

    def inline(m):
        f = base / m.group(1)
        if not f.exists():
            return m.group(0)
        data = f.read_bytes()
        attr = f'src="data:image/png;base64,{base64.b64encode(data).decode()}"'
        if max_w and data[:8] == b"\x89PNG\r\n\x1a\n":
            # PNG header: width and height are big-endian integers at bytes 16-24; 1 px = 0.75 pt at 96 dpi
            w, h = int.from_bytes(data[16:20], "big") * 0.75, int.from_bytes(data[20:24], "big") * 0.75
            s = min(1.0, max_w / w, (max_h or h) / h)
            attr += f' width="{w * s:.0f}" height="{h * s:.0f}"'
        return attr

    return re.sub(r'src="([^"]+\.png)"', inline, body)


def to_html(md: str, base: Path, title: str) -> str:
    """Markdown -> HTML with figures inlined as base64 so the file is self-contained."""
    import markdown

    body = _inline_images(markdown.markdown(md, extensions=["tables"]), base)
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{title} report</title><style>{CSS}</style>"
            f"</head><body>{body}</body></html>")


# Print layout for the PDF: landscape A4 because the metric tables are wide; xhtml2pdf supports
# only a subset of CSS (no max-width, no overflow), so figures get explicit sizes instead. Long tables
# break across pages with a repeated header row. The text font is DejaVu Sans (shipped with matplotlib),
# because the built-in PDF fonts lack glyphs the report uses (Greek letters, math signs, bullets).
PDF_CSS = """
@font-face{font-family:DejaVu;src:url("%(regular)s")}
@font-face{font-family:DejaVu;src:url("%(bold)s");font-weight:bold}
@page{size:a4 landscape;margin:1.4cm}
body{font-family:DejaVu;font-size:9pt;line-height:1.35;color:#1d1d1f}
h1{font-size:17pt} h2{font-size:13pt;border-bottom:1px solid #bbb;padding-bottom:2pt;margin-top:14pt}
h3{font-size:11pt}
table{margin:4pt 0}
th,td{border:0.5pt solid #b0b0b8;padding:2pt 3pt;font-size:7pt;text-align:left;vertical-align:top}
th{background-color:#eeeef2}
code{font-family:DejaVu;background-color:#f3f3f6}
ul{list-style-type:none;margin-left:0;padding-left:8pt}
"""
PDF_CONTENT_PT = (842 - 2 * 40, 595 - 2 * 40 - 40)  # usable width and figure height on landscape A4


def _size_columns(m: re.Match) -> str:
    """Give a PDF table column widths proportional to the mean text length of its cells (xhtml2pdf
    otherwise splits the width equally, squeezing long-text columns such as rationales into tall,
    narrow cells), and repeat its header row after a page break."""
    table = m.group(0)
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    cells = [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S) for r in rows]
    k = max((len(c) for c in cells), default=0)
    if k == 0:
        return table
    texts = [[re.sub(r"<[^>]+>", "", c[j]).strip() for c in cells if j < len(c)] for j in range(k)]
    # Minimum width: the longest unbreakable word of the column (~4.3 pt per character at the 7 pt
    # table font, bold headers included, plus cell padding)
    min_pt = [8 + 4.3 * max((len(w) for t in col for w in t.split()), default=1) for col in texts]
    # Remaining width is shared in proportion to the mean body text length, damped (power 0.8) so one
    # very long column does not starve the others
    want = [max(1.0, min(400.0, sum(len(t) for t in col[1:]) / max(len(col) - 1, 1))) ** 0.8 for col in texts]
    spare = max(0.0, PDF_CONTENT_PT[0] - sum(min_pt))
    widths = [m_ + spare * w_ / sum(want) for m_, w_ in zip(min_pt, want)]
    pct = [100 * x / sum(widths) for x in widths]
    head = rows[0]
    sized = head
    for j, cell in enumerate(re.findall(r"<th[^>]*>", head)):
        sized = sized.replace(cell, f'<th width="{pct[j]:.1f}%">', 1) if j < k else sized
    table = table.replace(head, sized, 1)
    return table.replace("<table>", '<table repeat="1">', 1)


def to_pdf(md: str, base: Path, title: str, out: Path) -> Path:
    """Markdown -> PDF (xhtml2pdf) with the figures embedded; raises if the conversion fails."""
    import markdown
    from xhtml2pdf import pisa

    from matplotlib import font_manager

    fonts = {k: Path(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=w),
                                           fallback_to_default=False)).as_uri()
             for k, w in (("regular", "normal"), ("bold", "bold"))}
    body = _inline_images(markdown.markdown(md, extensions=["tables"]), base, *PDF_CONTENT_PT)
    body = re.sub(r"<table>.*?</table>", _size_columns, body, flags=re.S)
    # xhtml2pdf draws list markers from a built-in symbol font that renders "•" as a wrong glyph;
    # its markers are switched off in PDF_CSS and a bullet in the text font is prepended instead
    # Loose lists wrap each item in <p>, which would put the bullet on a line of its own: unwrap first
    body = re.sub(r"<li>\s*<p>(.*?)</p>\s*</li>", r"<li>\1</li>", body, flags=re.S)
    body = body.replace("<li>", "<li>•&nbsp;&nbsp;")
    html = (f"<html><head><meta charset='utf-8'><title>{title} report</title><style>{PDF_CSS % fonts}</style>"
            f"</head><body>{body}</body></html>")
    with open(out, "wb") as fh:
        status = pisa.CreatePDF(html, dest=fh, encoding="utf-8")
    if status.err:
        raise RuntimeError(f"PDF conversion reported {status.err} error(s)")
    return out




def export(run, name: str) -> Path:
    """Copy the report and its artifacts (not cached features or model weights) to
    <home>/outputs/<name>_<YYYYmmdd-HHMMSS>/, with the report files named <name>.md/.html/.pdf.
    `outputs/` sits next to the `runs/` folder holding the run."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"export name must be a plain name without path separators, got {name!r}")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = run.path.resolve().parent.parent / "outputs" / f"{name}_{stamp}"
    dst.mkdir(parents=True)
    for item in ("figures", "embeddings", "inputs"):
        if (run.path / item).exists():
            shutil.copytree(run.path / item, dst / item)
    for f in ("run.json", "profile.json", "plan.json", "decisions.json", "commands.json", "metrics.json",
              "scores.json", "test_metrics.json", "downstream.json"):
        if (run.path / f).exists():
            shutil.copy(run.path / f, dst / f)
    for c in (run.path / "models").glob("*/train.json"):
        (dst / "training").mkdir(exist_ok=True)
        shutil.copy(c, dst / "training" / f"{c.parent.name}.json")
    for ext in ("md", "html", "pdf"):
        if (run.path / f"report.{ext}").exists():
            shutil.copy(run.path / f"report.{ext}", dst / f"{name}.{ext}")
    return dst
