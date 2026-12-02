<!--
English draft of main's reports/optimizer_validation/README.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-02. Not yet applied to main.
To apply: copy over reports/optimizer_validation/README.md on main and delete this comment.
Relative links assume the file sits in reports/optimizer_validation/.
MLFLOW_PUBLIC_URL is a placeholder for the public MLflow address (temporary quick tunnel on main).
Tables and numbers are copied unchanged from main.
-->
# Optimizer validation: result and model decision

**Follow-up clipping control completed:** The [complete matched runs](../clipping_control/README.md) add the seven without-clipping fits of the existing recipe that were missing before. Both recipes are now compared with and without clipping in isolation, each over three folds and three seeds: existing recipe +0.32 F1 percentage points [−2.13; +2.61], new recipe −0.61 [−3.43; +1.75] on the mean DE/EN headline value, each as with minus without clipping. No robust positive evidence. The original 27 results below are kept and describe the comparison scope at that time.

A positive clipping effect is not shown in this extended check.
The new overall recipe shows no demonstrated advantage; the existing API default remains the recommendation.

**27/27 evaluations completed: 21 new fits and six existing fits reused exactly.** Three grouped folds, three fixed seeds, 240 train articles in 235 semantic groups. No repeated final test, no automatic model switch.

The mean DE/EN out-of-fold (OOF) value is 0.7483 for the existing recipe and 0.7310 for the new candidate: a difference of -1.73 F1 percentage points. Clipping alone in the new recipe gives -0.61 points compared with no clipping. Uncertainty intervals and individual seeds are listed below.

The earlier mean clipping advantage of +1.75 points comes from a single fold and averages over several other parameter settings. The current control tests clipping on the specific new recipe that was selected, over more folds and one additional seed. The findings cover different comparison scopes; no general clipping advantage can be derived from them.

**What was compared:** The existing recipe and the new candidate both use clipping 1.0. They differ in learning rate, weight decay and warmup. Comparing the new recipe with and without clipping isolates the clipping switch.

![Paired optimizer validation](optimizer-validation-v1.svg)

## Pooled out-of-fold quality

For each seed and recipe, all 240 held-out predictions from the three folds are pooled first. Only then is macro-F1 computed. The table below averages the three fixed seed values. The DE/EN value weights both languages equally.

| Recipe | DE/EN macro-F1 | DE | EN | JA |
|---|---:|---:|---:|---:|
| Existing recipe | 0.7483 | 0.7296 | 0.7671 | 0.7842 |
| New candidate | 0.7310 | 0.7227 | 0.7394 | 0.7636 |
| New recipe without clipping | 0.7371 | 0.7227 | 0.7516 | 0.7822 |

## Paired differences

Absolute F1 percentage points; positive values favour the new candidate. Intervals are conditional 95% group bootstrap intervals with 2000 fixed draws, not confirmation intervals corrected for selection bias.

| Comparison | DE/EN Δ [interval] | DE Δ | EN Δ | JA Δ |
|---|---:|---:|---:|---:|
| New overall recipe − existing recipe | -1.73 [-5.59; +1.03] | -0.69 | -2.77 | -2.06 |
| New recipe with − without clipping | -0.61 [-3.43; +1.75] | +0.00 | -1.22 | -1.86 |

| Seed | Overall recipe Δ DE/EN (pp) | Clipping Δ DE/EN (pp) |
|---|---:|---:|
| 20261110 | -1.59 | -1.49 |
| 20261111 | -0.28 | -0.09 |
| 20261112 | -3.33 | -0.25 |

## Check outside the selection fold

Fold 0 had already been used to select the recipe. Pooling only the remaining folds 1 and 2 gives the following seed-averaged differences. These reused train data are not an independent final test either.

| Comparison | DE/EN Δ (pp) | DE Δ | EN Δ | JA Δ |
|---|---:|---:|---:|---:|
| Overall recipe | -3.42 | -1.43 | -5.40 | -2.01 |
| Clipping | -1.49 | +0.00 | -2.98 | -4.29 |

## Decision rule fixed in advance

| Rule for the new overall recipe | Met |
|---|---|
| At least +1 pp on the mean DE/EN value | no |
| No negative DE/EN difference in any of the three seeds | no |
| No language loses more than 1 pp on average | no |

Support for clipping requires, at the same time, a positive mean DE/EN difference, positive DE/EN differences in all three seeds and a positive lower conditional bootstrap bound. Not meeting the rule is not proof that clipping has no effect; it means the positive evidence is not robust enough under this rule.

## What this means for the saved model

The already trained adapter `article-qwen-lora-optimizer-v1` works technically and can still be run optionally via `article_qwen_lora_optimizer_v1`. This check did not change its weights. What was measured is the training recipe in 159/160/161-article fits; the F1 values above are not a directly measured independent test score of the adapter trained on all 240 articles.

The result is also not a recommendation to switch off clipping in the existing default across the board: its without-clipping variant was not tested over all folds here. The isolated clipping control applies to the new recipe; the existing overall recipe stays ahead of both new variants on the CV point estimate.

The original selection and the earlier shared test are kept. Test values are not replaced after the fact. Independent quality evidence for the full-train adapter requires a separately planned fresh evaluation.

## What clipping affects technically

All fits use AdamW. The earlier factor comparison studies its weight decay, not a comparison with a different optimizer family.

Here, clipping limits the joint L2 norm of the accumulated LoRA gradients before the AdamW step. The logged gradient value is the norm before clipping. [PyTorch 2.11: clip_grad_norm_](https://docs.pytorch.org/docs/2.11/generated/torch.nn.utils.clip_grad_norm_.html).

AdamW uses running first and second gradient moments and a separate weight decay step. A smaller gradient is therefore no guarantee of a correspondingly smaller parameter change or higher F1. The measured update norms and clipping shares are diagnostics; they do not prove the mechanism behind a quality difference. [PyTorch 2.11: AdamW](https://docs.pytorch.org/docs/2.11/generated/torch.optim.AdamW.html).

| Recipe | Mean share of clipped steps | Mean update L2 norm |
|---|---:|---:|
| Existing recipe | 95.8% | 0.04040 |
| New candidate | 95.0% | 0.02298 |
| New recipe without clipping | 0.0% | 0.02263 |

## Evidence and limitations

- [Fixed protocol](protocol-v1.json), [amendment before the first training step](engineering-amendment-v1.json), [complete results](summary-v1.json), [separate verification](verification-v1.json).
- [Public original MLflow · validation](MLFLOW_PUBLIC_URL/#/experiments/4), [full-train model run](MLFLOW_PUBLIC_URL/#/experiments/3/runs/5230309ca351479980869ef61fc239f0).
- [All fold values as CSV](fold-results-v1.csv), [HTTP / operational check](operational-verification-v1.json), [check script](../../scripts/check_optimizer_validation.py), [report generator](../../scripts/render_optimizer_validation.py).
- `runs/`, `predictions/` and `telemetry/` contain all 27 evaluations; six point to their original fits. No raw articles or model weights in git.
- One additional failed MLflow setup entry has zero training steps and no predictions. It is not an extra fit and is kept as execution history.
- Small, reused sample; project results already known; recipe selected on fold 0; three fixed seeds and overlapping training sets. No independent fold/seed samples, no p-values, no causal claim about the mechanism.
- The group bootstrap resamples the same semantic groups jointly for all arms and seeds. It describes conditional article uncertainty, not the total uncertainty from recipe selection and model training.
