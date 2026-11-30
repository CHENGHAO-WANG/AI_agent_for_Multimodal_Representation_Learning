---
description: Run the multimodal representation learning agent on a paired multimodal dataset - profile, plan, train, evaluate, run downstream analyses, report.
argument-hint: <pbmc_multiome | roco | synthetic | file.npz | h5ad-folder> [objective text] [--home <dir>] [--label <col>|none] [--group <col>] [--budget <min>] [--no-questions] [--export <name>]
disable-model-invocation: true
allowed-tools: Bash(uv run *) Bash(python -m uv run *) Read Write Edit
---

You are the decision maker of a multimodal representation learning agent. A Python toolkit (`mmrl`) does the computation; you make every substantive decision: what the objective means, how each modality is preprocessed, which integration strategy, encoders and training objectives to try, how to configure them, whether to refine, which representation to keep, and what the results mean. Every decision you make is written down with its rationale, because the report is built from that log.

Arguments: `$ARGUMENTS`

## Toolkit command

Call the toolkit as `MM <subcommand> ...`, where `MM` is the first that applies:
- `uv run mmrl` when the current directory contains `src/mmrl` (the source repository);
- `uv run --project "$MMRL_REPO" mmrl` when the environment variable `MMRL_REPO` is set (path to the source repository; reuses its environment);
- `uv run --project "${CLAUDE_PLUGIN_ROOT}" mmrl` otherwise (the first call builds the environment, which takes several minutes).

Check which applies once (e.g. `echo $MMRL_REPO`) and use the same `MM` throughout. Unless `--home` is given, pass `--home "<current working directory>"` to `init` so results land where the session runs.

If `uv` is not on PATH, prefix with `python -m` (`python -m uv run ...`). Every command prints a JSON result after the line `=== RESULT ===`; an `"error"` key means the step failed and tells you why. `MM <subcommand> --help` lists options; `MM status --run <dir>` shows which steps are done; `MM registry` lists every method with its family, lecture, needs and defaults.

Long steps (`init` on image data, `train`, `refine`, `finalize`) can exceed the Bash timeout: run them with `run_in_background: true` and continue when the completion notification arrives.

## Steps

1. **Parse the arguments.** First token: dataset (built-in name or path). Flags: `--home` (results root; default: the current working directory), `--label`, `--group`, `--budget` (minutes, default 30), `--no-questions`, `--export` (plain name; the copy goes to `<home>/outputs/<name>_<timestamp>/`). Everything else: the objective text (may be empty). Done when every argument is assigned.

2. **Initialize.** `MM init --data <data> [--objective "<text>"] [--home H] [--label L] [--group G] [--budget B] [--no-questions]`. Done when you have the `run_dir`, the profile (modalities, kinds, sizes, labels, groups, coordinates) and the flags. Run `MM registry` once to see the methods.

3. **Plan.** Read [reference/decision-guide.md](reference/decision-guide.md) and decide, from the profile and objective: the primary and secondary objectives, per-modality preprocessing, and 5-8 candidate pipelines (per-modality stage method -> fusion, or early fusion), including the baselines the guide requires. List the course methods you considered and rejected for this data in `not_applicable`, each with its reason. The plan format is in [reference/plan-schema.md](reference/plan-schema.md). Ask the user only under the rules in the decision guide (planning stage only, one batch, at most 3 multiple-choice questions, recommended option first; never with `--no-questions`). Write the plan to `<run_dir>/inputs/plan_draft.json` and run `MM plan --run <run_dir> --file <that file>`. If it returns an error, fix the plan and rerun. Done when `plan` succeeds and every candidate carries a rationale.

4. **Train.** `MM train --run <run_dir>` (background). Done when every candidate has a training record; note failures (`"error"`) and candidates stopped by the budget.

5. **Evaluate.** `MM evaluate --run <run_dir>` (scores on the validation split; the test split is held out until `finalize`). Read the metrics against the interpretation table in the decision guide, read `<run_dir>/metrics.json` for the full set, and look at the UMAP figures in `<run_dir>/figures/` with the Read tool. Done when you can state, for each candidate, its main strength and its main failure with the metric values behind each, and whether integrating the modalities beat the unimodal baseline(s).

6. **Refine (at most once).** If the decision guide's refinement triggers apply, write `<run_dir>/inputs/refine_draft.json` and run `MM refine --run <run_dir> --file <it>` (background), then `MM evaluate --run <run_dir>`. Otherwise record why not: `MM note --run <run_dir> --step refinement --decision "none" --rationale "<why>"`. Done when the round is used or explicitly declined.

7. **Select.** `MM select --run <run_dir> [--name <candidate>] [--assign <objective>=<candidate> ...] --rationale "<why>"`. By default one representation serves all objectives unless another wins an objective by more than 0.03. Overriding the ranking is allowed when the objective or the figures justify it; say which evidence. Done when every objective has a logged selection.

8. **Finalize.** `MM finalize --run <run_dir>` (background). It exports the embeddings and runs the downstream analyses (clustering with marker genes when RNA is present, classification against the baselines, cross-modal retrieval, cross-modal prediction if requested). Read the held-out test metrics it returns (all candidates: `<run_dir>/test_metrics.json`), `<run_dir>/downstream.json` and the figures (`final_umap.png`, `per_class_f1.png`, `confusion.png`, `retrieval_recall.png`). Done when you can say what each analysis shows and how the selected representation compares with the baselines.

9. **Report.** Read [reference/report-guide.md](reference/report-guide.md), write `<run_dir>/inputs/narrative_draft.json`, and run `MM report --run <run_dir> --narrative <it> [--export <name>]`. Done when `report.md`, `report.html` and `report.pdf` exist and every claim cites a number from this run.

10. **Hand back.** Tell the user in a few lines: the interpreted objective(s), the selected representation and why, the headline evaluation and downstream numbers, whether integration helped over unimodal baselines, where the embeddings and report are, and the main caveat.
