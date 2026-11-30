# Writing the report narrative

`MM report` builds the factual sections (data profile, preprocessing table, candidate table, training table, metric and score tables, UMAPs, downstream tables and figures, decision log, methods considered) from the run files. You write the interpretive sections as JSON; every key is required.

```json
{
  "summary": "4-6 sentences: data and objective, the integration strategy selected and why, the headline evaluation and downstream numbers, whether integration beat the unimodal baselines, the main caveat",
  "objective_interpretation": "how the user's words were read (primary/secondary), questions asked and answers",
  "preprocessing": "per modality: the steps chosen and why (sparsity, depth, domain), and what was considered",
  "strategy": "how the agent decided to integrate the modalities: the candidates, what each tests, which course methods were not applicable and why",
  "encoders_and_objectives": "encoders (MLP towers, pretrained CLIP towers, stage methods) and training objectives (InfoNCE, VICReg, CCA, ELBO, SupCon/CE) with the key hyperparameters and why",
  "evaluation": "per candidate: strengths and failures with metric values; baselines vs learned; unimodal vs multimodal; refinement and its effect; why the selected representation wins",
  "downstream": "what each downstream analysis shows: clusters vs labels (purity, split/merged types, marker genes), per-class classification vs baselines, retrieval vs chance and examples, prediction",
  "conclusions": ["3-6 bullet conclusions, each tied to a number from this run"],
  "limitations": ["limitations of this run and of the system"]
}
```

Write for a biomedical data scientist deciding which representation to use. Ground every claim in this run's numbers (metric and value). Markdown inside strings is rendered.

Checklist (cover each that applies):
- **Validation vs test**: decisions were made on validation metrics; report final performance from the held-out test table, and mention any candidate whose rank changes between the two.
- **Integration value**: compare the selected multimodal representation with the best unimodal candidate on the same metric; call a difference under ~0.02 inconclusive (single seed, one split).
- **Alignment vs content**: a high retrieval score with a low clustering score (or the reverse) means the shared space captures what the modalities share, not everything each contains.
- **Supervised candidates**: label metrics are inflated by construction; say so when comparing with unsupervised ones.
- **Label caveats**: PBMC labels derived from both modalities (WNN); ROCO modality labels derivable from caption keywords.
- **Rare classes**: name classes with few test samples whose per-class F1 cannot be judged.
- **Foundation models**: zero-shot vs adapted (heads / fine-tuning): what adaptation bought and at what cost (training seconds).
- **Recommendation**: which representation to use for which downstream purpose (exploration, annotation, retrieval), and what to try next.
