# Plan format

`MM plan --run <run_dir> --file <plan.json>` validates and stores the plan. Fields:

```json
{
  "objective": {
    "primary": "clustering | classification | retrieval | prediction",
    "secondary": ["retrieval"],
    "prediction": {"source": "atac", "target": "rna"},
    "interpretation": "how the user's words were read"
  },
  "questions": [{"question": "...", "answer": "...", "answered_by": "user | default"}],
  "rationales": {
    "preprocessing": "why these per-modality steps",
    "strategy": "why these integration strategies for this data and objective",
    "encoders": "why these encoders / stage methods",
    "objectives": "why these training objectives (losses) and supervision",
    "budget": "how time is split"
  },
  "not_applicable": [{"method": "cpca", "reason": "no foreground/background column"}],
  "candidates": [
    {
      "name": "concat_pca_lsi",
      "rationale": "late-fusion baseline",
      "modalities": ["rna", "atac"],
      "preprocess": {"rna": {"n_hvg": 2000, "scale": true}, "atac": {"n_peaks": 20000}},
      "stage": {"rna": {"method": "pca", "params": {"d": 50}},
                "atac": {"method": "lsi", "params": {"d": 50}}},
      "fusion": {"method": "concat"},
      "time_fraction": 0.02
    },
    {
      "name": "clip_pca_lsi",
      "rationale": "...",
      "preprocess": {"rna": {"n_hvg": 2000}, "atac": {"n_peaks": 20000}},
      "stage": {"rna": {"method": "pca", "params": {"d": 50}}, "atac": {"method": "lsi", "params": {"d": 50}}},
      "fusion": {"method": "clip", "params": {"d": 64, "epochs": 150, "batch_size": 512, "temperature": 0.07}},
      "supervision": {"supcon": 0.0, "ce": 0.0},
      "time_fraction": 0.15
    },
    {
      "name": "early_sir",
      "rationale": "supervised linear early-fusion baseline",
      "early_fusion": true,
      "stage": {"joint": {"method": "pls", "params": {"d": 20}}},
      "time_fraction": 0.02
    }
  ]
}
```

Rules enforced by `plan`:
- 2-10 candidates with unique alphanumeric names (`_` and `-` allowed); each needs a `rationale`.
- `modalities` defaults to all; a single modality with fusion `concat` is a unimodal candidate.
- `stage.<modality>.method` defaults to `identity`; stage methods with `needs` (labels, groups) are rejected when the dataset lacks them; `graph: "spatial"` needs coordinates.
- Aligning fusions (`zeroshot`, `cca`, `dcca`, `clip`, `vicreg`, `barlow`, `mvae`, `finetune`) take exactly two modalities; `zeroshot`/`finetune` need an image and a text modality with the same encoder; `zeroshot` needs identity stages.
- `supervision` only on trainable fusions and only with labels.
- Every candidate must serve the primary objective (retrieval and prediction need an aligning fusion), unless it sets `"partial": true` and serves a secondary objective; a partial candidate (e.g. a unimodal baseline when retrieval is primary) is scored on what it serves and left out of the combined ranking.
- At least one baseline (`concat`, unimodal, `zeroshot`, early fusion, or closed-form `cca`, the aligning baseline when retrieval or prediction is primary).
- `time_fraction`s sum to at most 1 (default: equal split).

Refinement (`MM refine --run <run_dir> --file <refine.json>`), once per run:

```json
{"reason": "why", "candidates": [{"name": "clip_t005", "refined_from": "clip_pca_lsi", "rationale": "...", "...": "same fields as a plan candidate"}]}
```
