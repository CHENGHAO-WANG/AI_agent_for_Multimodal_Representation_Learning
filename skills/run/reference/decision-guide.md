# Decision guide

Reference for the planning, evaluation, refinement and selection steps. These are defaults with reasons; depart from them when the profile or the results argue otherwise, and log why.

## 1. Interpreting the objective

| User says (examples) | Objective | Needs |
|---|---|---|
| "cell types", "clusters", "subpopulations", "structure", "explore", nothing | `clustering` | labels used only as a reference if present |
| "classify", "predict the label/diagnosis/modality", "annotate" | `classification` | labels |
| "retrieve", "search", "match image and report", "find the caption", "align the modalities" | `retrieval` | an aligning fusion |
| "predict RNA from ATAC", "impute one modality", "translate" | `prediction` | an aligning fusion; set `objective.prediction = {source, target}` |

The goal the user's wording leads with is the primary objective; list the others in `objective.secondary`. With no objective, use `clustering` primary, plus `retrieval` secondary when an aligning fusion is planned (it shows whether the modalities were actually integrated). Classification is a natural secondary whenever labels exist.

## 2. Per-modality preprocessing (`preprocess.<modality>`)

| Kind | Default | When to change |
|---|---|---|
| `rna_counts` | library-size normalize, log1p, 2000 HVGs, z-score | 1000-3000 HVGs; fewer for small n (< 2000 cells); `scale: false` for the multimodal VAE input is not needed (its likelihood uses raw counts of the same HVGs anyway) |
| `atac_counts` | binarize, top 20000 most open peaks, TF-IDF | 10000-30000 peaks; always follow with `lsi` (drop the first component: it tracks sequencing depth) |
| `numeric` | standardize | - |
| `image` / `text` | frozen `biomedclip` features | `openclip_vitb16` (general domain) as a comparison when the question "does a domain-specific foundation model help?" matters; both towers must use the same encoder for `zeroshot` and `finetune` |

Explain each choice in `rationales.preprocessing` (sparsity, depth, domain of the images).

## 3. Integration strategy

A candidate is **per-modality stage -> fusion**, or **early fusion** (standardized features concatenated -> one stage method).

**Required baselines** (they make every gain interpretable):
- `concat` of per-modality PCA (RNA, numeric) / LSI (ATAC) / frozen features (image, text): late fusion without alignment.
- At least one **unimodal** candidate (`modalities: [<one>]`, fusion `concat`): usually the more informative modality; both when the plan has room. Without it the report cannot say whether integration helped. When retrieval or prediction is primary, a unimodal candidate cannot serve it: mark it `"partial": true` so it is scored on the secondary objectives (e.g. classification) only.
- For image-text data, `zeroshot` (pretrained CLIP as is).
- When retrieval or prediction is primary on omics or numeric data, closed-form `cca` on PCA/LSI is the aligning baseline (the plan validator accepts it as the required baseline); keep `concat` and unimodal candidates as `"partial": true` when there is a secondary objective they can serve.

**Choosing fusion methods**

| Situation | Good candidates | Why |
|---|---|---|
| Two omics modalities (RNA + ATAC), thousands of cells | `cca` on PCA/LSI (linear, closed form); `clip` or `vicreg` with MLP towers on PCA/LSI; `mvae` with count likelihoods | CCA captures shared linear signal cheaply; contrastive/VICReg learn nonlinear alignment; the VAE keeps modality-specific information and uses proper count models |
| Image + text with a pretrained CLIP | `zeroshot`; `clip` projection heads on frozen features; `finetune` (last 1-2 blocks) | zero-shot is the floor; heads adapt cheaply; fine-tuning adapts the representations themselves (most expensive) |
| Few paired samples (< 1000) | `cca`, `concat`, small `dcca` | deep fusions overfit |
| Labels exist and the objective is classification | add `supervision: {supcon: 0.2-0.5}` or `{ce: 0.2-0.5}` to one trainable candidate, and keep an unsupervised twin | shows what labels buy; SupCon (L24) shapes the geometry, CE (supervised-autoencoder idea, L23) targets the decision boundary |
| Retrieval is primary | aligning fusions only (`zeroshot`, `cca`, `dcca`, `clip`, `vicreg`, `barlow`, `mvae`, `finetune`) | `concat`/early fusion have no shared space |
| Modalities of very different information content | `mvae` (each expert can be weak) or unimodal of the strong modality | contrastive alignment is limited by the weaker modality |

Contrastive (`clip`) needs large batches (256+) and a low temperature (0.05-0.1). `vicreg` and `barlow` need no negatives and tolerate smaller batches; `dcca` needs batch >> d (use d <= 20). `mvae` uses NB for RNA counts and Bernoulli for binarized ATAC; it is the most expensive omics fusion (time_fraction 0.25+).

**Stage methods** (single matrix; `MM registry` lists all with their needs)

| Family (lecture) | Methods | Use when |
|---|---|---|
| linear | `pca`, `lsi` | default reduction before fusion (50 dims) |
| contrastive DR (L20) | `cpca`, `pcpca`, `clvm` | a foreground/background column exists (`--group`) and the question is what is enriched in the foreground |
| supervised DR (L22-L24) | `sir`, `save` (classes as slices; at most #classes-1 directions for SIR), `pls`, `spca`, `nca` | labels exist and the objective is classification; good in early fusion as a supervised linear baseline |
| self-supervised (L25) | `simclr`, `moco`, `byol`, `simsiam`, `mae` | a nonlinear per-modality representation is wanted before fusion, or for a unimodal SSL baseline; augmentation = feature masking + noise |
| graph (L26) | `gcn`, `gat` | coordinates exist (`graph: spatial`), or neighbourhood structure matters (`graph: knn`); transductive |

Stage outputs feed fusion: keep their dimension moderate (20-64). Avoid stacking two learned stages unless you can say why.

**Course methods that are not implemented** (Tier C). Name them in `not_applicable` when their conditions hold, with the reason they were not used:
- CPLVM, contrastive VAE, cVI (L20): count-based / nonlinear contrastive DR; would apply to count data with a foreground/background split. Not implemented; `clvm`/`cpca` are the available substitutes.
- LMNN (L24): metric learning; `nca` is the available substitute.
- LINE, DeepWalk/node2vec (L26): node embeddings of a given graph without features; `gcn`/`gat` cover feature graphs.
- Vision-language models (L27, e.g. LLaVA, Flamingo): generative, image-conditioned text; not a representation objective here and too large for 8 GB.
- Training BERT/ViT from scratch (L27): pretrained encoders are strictly better at this data scale.

Also list implemented methods you deliberately left out when the reason is informative (e.g. contrastive DR without a group column; SIR when unlabeled).

## 4. Hyperparameters and budget

- Defaults (`MM registry`) are reasonable starting points. Typical: joint dimension 32-64 (`clip`, `vicreg`, `barlow`), 10-20 (`cca`, `dcca`, `mvae`); epochs 100-200 for MLP fusions on ~10k samples (early stopping on validation loss); `finetune`: 3-6 epochs, `lr` 1e-5 for blocks, 1e-4 for projections, batch 64, `unfreeze_blocks` 1-2.
- `time_fraction` per candidate (sum <= 1) splits 75% of the budget; closed-form candidates need ~0.02; `finetune` and `mvae` need the most. Frozen image/text features are computed once per encoder and shared.
- Set `d` and `epochs` explicitly in each candidate and justify unusual values.

## 5. Asking the user

Ask only at the planning step, in one AskUserQuestion batch of at most 3 questions, recommended option first, and only when the answer changes the plan:
- the objective wording gives no order between goals that need different candidates;
- several plausible label columns, or a column that might be a foreground/background split;
- an expensive option (fine-tuning) that would take most of the budget.
Record questions and answers in `questions`. Under `--no-questions`, take the recommended option and record `answered_by: "default"`.

## 6. Reading the metrics

`evaluate` scores every candidate on the **validation** split (selection and refinement use these numbers); `finalize` reports the **test** split once, after selection, for all candidates. Quote test numbers as the final performance and validation numbers when explaining decisions.

| Metric | Meaning | Reference points |
|---|---|---|
| `ari`, `nmi` | k-means (k = #classes) on validation embeddings vs labels | > 0.6 good for many fine-grained classes; compare with `concat` |
| `silhouette` | cosine silhouette of the labels | > 0.1 already reasonable on high-dimensional data; supervised candidates inflate it |
| `knn_acc`, `probe_balanced_acc` | 15-NN and linear-probe accuracy, train -> test | the probe is the fairest comparison across dimensions |
| `recall_at_k` | cross-modal retrieval of the exact pair (both directions, up to 1000 pairs; ties count against the candidate) | chance@1 = 1/n_pairs; omics pairs are hard to retrieve exactly (many near-identical cells), so read `label_match_at_1` too |
| `alignment_gap` | matched minus random-pair cosine | > 0.2 means the spaces are aligned |
| `prediction_r2` | ridge from one modality's embedding to the other's PCA-50 features | > 0 beats predicting the mean |

**Caveats to state.** PBMC cell types come from Seurat WNN, which used both RNA and ATAC: joint representations are favoured by construction, so a multimodal gain over RNA alone should be judged with that in mind. ROCO's imaging-modality label is derived from UMLS concepts that often appear in the caption words ("CT", "MRI"), so text-side classification is close to keyword matching; image-side and retrieval results are the informative ones. BiomedCLIP was pretrained on PMC-15M figure-caption pairs from PubMed Central, the same source as ROCO, so its zero-shot retrieval on ROCO is likely inflated by pretraining overlap; adaptation (heads, fine-tuning) may not beat it, and that is a finding, not a failure. Fine-tuning restores the best validation epoch (epoch 0 = pretrained); `best_epoch: 0` in the training record means fine-tuning did not help on validation.

## 7. Refinement (at most one round, 1-3 candidates)

Trigger when one applies:
- the best candidate does not beat the `concat` baseline on the primary score by > 0.02;
- a trainable candidate stopped by the budget, or its validation loss was still falling;
- training collapsed (alignment gap near 0, silhouette near 0, or `ari` far below `concat`);
- one trainable family clearly wins and a variant (dimension, temperature, supervision weight, unfreezing depth) is a cheap and informative test.

Each refinement candidate names `refined_from` and changes few things, each with a reason.

## 8. Selection

Default: the top combined score. Prefer the simpler candidate when two are within 0.01. Prefer an unsupervised representation for clustering/exploration unless the user asked for classification (supervised ones look better on label metrics by construction). Use `--assign` when another candidate wins an objective by a clear margin.
