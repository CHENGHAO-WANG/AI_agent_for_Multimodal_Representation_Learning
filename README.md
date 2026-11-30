# mmrl: an AI agent for multimodal representation learning

Given a paired multimodal biomedical dataset and a free-text objective, the agent profiles the modalities, chooses per-modality preprocessing, composes and configures representation-learning pipelines (per-modality stage method -> fusion), trains or fine-tunes them, evaluates the learned representations, runs downstream analyses (clustering, classification, cross-modal retrieval, cross-modal prediction), and writes a report explaining its decisions.

It is a **Claude Code plugin** (Claude makes the decisions) on top of a **Python toolkit** (`mmrl`, which does the computation). Design notes: [plans/notes.md](plans/notes.md).

## Methods available to the agent

| Role | Methods |
|---|---|
| Fusion (multimodal) | `concat` (late fusion), `zeroshot` (pretrained CLIP), `cca`, `dcca` (Deep CCA), `clip` (symmetric InfoNCE), `vicreg`, `barlow` (cross-modal Barlow Twins), `mvae` (product-of-experts VAE with NB/Bernoulli likelihoods), `finetune` (last blocks of BiomedCLIP / OpenCLIP) |
| Supervision add-ons | SupCon, cross-entropy head |
| Stage methods (one modality, or early fusion) | `pca`, `lsi`; contrastive DR `cpca`, `pcpca`, `clvm`; supervised `sir`, `save`, `pls`, `spca`, `nca`; self-supervised `simclr`, `moco`, `byol`, `simsiam`, `mae`; graph `gcn`, `gat` |
| Pretrained encoders | BiomedCLIP (PubMedBERT + ViT-B/16), OpenCLIP ViT-B/16 (LAION-2B) |

`uv run mmrl registry` lists every method with its lecture, needs and defaults.

## Setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with a CUDA 13 driver (CPU works but is slow), Claude Code.

```sh
uv sync                 # .venv with CUDA PyTorch and all dependencies from uv.lock
uv run pytest           # optional: unit + smoke tests
```

Install the plugin from this repository (inside Claude Code):

```
/plugin marketplace add <path-to-this-repo>
/plugin install mmrl@mmrl-marketplace
```

To run from another folder without building a second environment inside the plugin cache, point the plugin at this repository: set `MMRL_REPO=<path-to-this-repo>` (e.g. `setx MMRL_REPO D:\...\AI_agent_for_Multimodal_Representation_Learning` on Windows, then restart the terminal).

## Usage (single command)

Start Claude Code in the folder where results should go (or pass `--home`) and type:

```
/mmrl:run <data> [objective text] [--home <dir>] [--label <col>|none] [--group <col>] [--budget <minutes>] [--no-questions] [--export <name>]
```

Examples:

```
/mmrl:run pbmc_multiome identify cell types from joint RNA and chromatin accessibility --export generated_report_1
/mmrl:run roco learn a joint image-caption space for retrieving radiology reports, and classify the imaging modality --export generated_report_2
/mmrl:run data/my_multiome_folder cluster the cells
```

- `<data>`: built-ins `pbmc_multiome` (10x Multiome PBMC 10k, RNA + ATAC, cell types from GLUE's annotation), `roco` (ROCOv2 subset, radiology image + caption, imaging-modality label), `synthetic`; or an `.npz` with arrays `mod__<name>` (optional `kind__<name>`, `label`, `group`, `coords`, `split`), or a folder of `.h5ad` files sharing sample names (one modality per file). Built-ins download on first use.
- Results go to `<home>/runs/<dataset>_<timestamp>/`; `--export <name>` copies the report (`<name>.md/.html/.pdf`), embeddings, metrics, plan and decision log to `<home>/outputs/<name>_<timestamp>/`. Downloads are cached in `<home>/data_cache/` (override with `MMRL_DATA_CACHE`). `<home>` defaults to the current directory.

## Re-running without the agent

Every run logs the toolkit commands and the agent's plan, refinement and narrative, so it can be re-executed deterministically without Claude:

```sh
uv run mmrl replay <home>/runs/<run-id> --dst <home>/runs/<run-id>_replay
```
