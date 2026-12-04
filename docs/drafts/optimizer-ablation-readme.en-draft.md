<!-- English draft of reports/optimizer_ablation/README.md (origin/main d87f370). Translate in place on main after Teo/Nick OK. Numbers unchanged. -->

# Optimizer Ablation: 32 Additional Development Fits

**Follow-up validation:** The [27 paired evaluations across three folds and
three seeds](../optimizer_validation/README.md) show no supported advantage
of the selected new recipe or of isolated clipping within that recipe.
The +1.75-point main effect reported here applies to the original fold 0
and the averaged parameter range; it is not general evidence of quality.
The existing API default model stays selected.

[Study design and usage](../../src/studies/optimizer_ablation/README.md).
Full 2⁴ design with two seeds: clipping, learning rate, AdamW weight decay,
warmup. Qwen LoRA, 159 fit / 81 development articles from existing train fold 0.
No new test evaluation and no change to the default model.

**32/32 fits completed and validated**, 26 November 2026, 12:52 CET.
[Final analysis with interpretation of the parameter effects](interpretation-v1.md).
The protocol frozen before the first fit and the training code are unchanged.
All evidence is on `main`; the local MLflow experiment is named
`article-optimizer-ablation-v1` (experiment ID 2).

Effects apply to this split, the two seeds and the tested value ranges.
They do not show general optimality or a causal explanation. AdamW is the same
optimizer in all conditions; only its weight decay varies.

## Evidence and analysis

- [Frozen protocol](protocol-v1.json): all 32 conditions, seeds,
  data split and hashes fixed before the first fit.
- [Results table](results-v1.md) and [machine-readable state](summary-v1.json):
  complete state of all 32 finished fits.
- [Validation record for all 32 fits](validation-v1.json): hashes, stored
  predictions, recomputed metrics and MLflow status.
- `runs/`: immutable configurations, metrics and MLflow identifiers.
- `predictions/`: stored development labels and model predictions, no raw texts.
- `telemetry/`: gradient norms, learning rates and actual adapter changes.

Each of the 16 combinations was run with both seeds. The paired
main effects and all six two-factor interactions are complete.
The [interpretation](interpretation-v1.md) covers language and seed differences,
telemetry, limitations and practical conclusions. MLflow holds configuration, metrics
and artifacts per run; its database and the model weights stay local.
