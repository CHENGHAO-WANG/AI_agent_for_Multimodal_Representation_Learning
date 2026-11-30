# Project notes: mmrl — an AI agent for multimodal representation learning

Agreed 2026-11-23/29 (grilling session). Course project (BIOS 774, Project 3); deadline
2026-11-30 23:59 EST. Requirements: `project_requirments.txt`. The 4-page course report is
out of scope here. Status: implemented; both demo datasets verified end to end with development runs (2026-11-29); the user runs the final demos.

## Purpose
Given a multimodal dataset and a free-text objective, an agent decides how the modalities
should be integrated: it profiles the data, chooses per-modality preprocessing, composes and
configures representation-learning pipelines, trains or fine-tunes them, evaluates the
representations, runs downstream analyses, and writes a report. Every requirement in
`project_requirments.txt` must be met; methods are chosen by the requirements and the course
(lectures L20-L27), not by whether they suit the two demo datasets.

## Architecture (follows the sibling project genagent)
- **Claude Code plugin `mmrl`** (decision maker): one skill,
  `/mmrl:run <data> [objective] [--home <dir>] [--budget <min>] [--no-questions] [--export <name>]`.
  `SKILL.md` holds the steps; `reference/` holds the decision guide, plan schema, report guide.
  Claude makes every decision; there is no rule-based planner.
- **Python toolkit `mmrl`** (deterministic, JSON in / JSON out): `init → plan → train →
  evaluate → [refine → evaluate] → select → finalize → report`, plus `note`, `status`, `replay`,
  `registry`. Scaffolding (CLI protocol, run directory, logs, report renderer, export) adapted
  from genagent.
- **Decision log** `decisions.json` + `commands.json`; `mmrl replay` re-executes a run without Claude.

## Locations
- No results inside the repo. Home = `--home`, else the session's working directory; it holds
  `runs/`, `outputs/` and `data_cache/` (`MMRL_DATA_CACHE` overrides the cache).
- Raw downloads are shared in the cache; each run stores its own preprocessed matrices and
  cached features so `replay` does not depend on the cache.

## Datasets (demos; the user runs them)
- 10x Multiome PBMC 10k (RNA + ATAC); cell-type labels from GLUE's preprocessed RNA h5ad
  (joined by barcode), else marker-based annotation.
- ROCOv2 subset (radiology image + caption; a few HF parquet shards); imaging-modality label
  derived from the 7 curated modality CUIs.
- A synthetic built-in (`synthetic`) with labels, a foreground/background column and
  coordinates, for tests.

## Objectives
Free text → one primary objective + optional secondary: `clustering`, `classification`,
`retrieval`, `prediction` (cross-modal prediction; first to cut). At most 3 multiple-choice
questions during planning; `--no-questions` accepts defaults.

## Candidates are pipelines
Per-modality stage → fusion stage; early fusion (concatenate inputs, then one single-matrix
method) is the degenerate case. The plan validator checks each combination (input needs:
labels, foreground/background groups, graph/coordinates, raw inputs).

### Methods — Tier A (multimodal core)
Baselines `concat` (per-modality PCA/LSI concatenated), `unimodal`, `zeroshot` (pretrained
CLIP); fusion `cca`, `dcca`, `clip` (symmetric InfoNCE; on frozen features or fine-tuning the
last blocks of the pretrained model), `vicreg`, `barlow`, product-of-experts `mvae`;
supervised add-ons SupCon and a cross-entropy head.

### Methods — Tier B (per-modality / single-matrix stage)
PCA, LSI; contrastive DR: CPCA, PCPCA, CLVM (need a foreground/background column);
supervised linear: SIR, SAVE, PLS, supervised PCA, NCA; SSL: SimCLR, MoCo, BYOL, SimSiam,
masked autoencoder; graph: GCN and GAT autoencoders on a kNN or spatial graph.

### Methods — Tier C (recognized in the decision guide, not implemented)
CPLVM, contrastive VAE, cVI, LMNN, LINE / random-walk embeddings, VLMs, from-scratch BERT/ViT.

## Encoders
ROCO: BiomedCLIP or OpenCLIP ViT-B/16 (LAION-2B), frozen features cached; fine-tuning unfreezes
the last blocks. PBMC: log-normalized HVGs or PCA (RNA), TF-IDF/LSI (ATAC), MLP width/depth.

## Evaluation and downstream
Clustering (ARI, NMI, silhouette), kNN accuracy and linear probe, cross-modal Recall@k,
modality alignment gap, UMAPs; unimodal baselines show whether integration helps. No Optuna:
the agent sets hyperparameters; one refinement round. Cut order: cross-modal prediction →
LoRA (use last-block unfreezing) → refinement round. Never cut: multimodal VAE, fine-tuning,
baselines, evaluation, ≥2 downstream analyses, report, replay.

## Outputs
`--export generated_report_N` → `<home>/outputs/generated_report_N_<timestamp>/` with
`generated_report_N.md/.html/.pdf`, embeddings, `metrics.json`, `plan.json`,
`decisions.json`, figures.

## Engineering
Python 3.12, uv + `uv.lock`, CUDA torch (cu130); RTX 3060 Ti 8 GB, 16 GB RAM. Default budget
30 min per run. Few unit tests + a smoke test (synthetic data through every CLI step and replay).
Windows: DataLoader `num_workers=0`.
