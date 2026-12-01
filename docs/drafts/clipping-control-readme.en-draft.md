<!--
English draft of main's reports/clipping_control/README.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-01. Not yet applied to main.
To apply: copy over reports/clipping_control/README.md on main and delete this comment.
Relative links assume the file sits in reports/clipping_control/.
MLFLOW_PUBLIC_URL is a placeholder for the public MLflow address (temporary quick tunnel on main).
Tables and numbers are copied unchanged from main.
-->
# Gradient clipping: complete matched runs

**7/7 new fits, 30/30 complete pairs.**

[Interpretation and wording for the professor](interpretation-v1.md) · [Independent verification](verification-v1.json).

Every run with clipping gets an otherwise identical counterpart without clipping. Learning rate, AdamW weight decay, warmup, seed, data split, LoRA and training length stay the same. Existing exactly matching fits are reused; no measurement is invented or overwritten.

The first 32-fit series already contains 16 pairs. The later CV covers two recipes with nine pairs each; four pairs overlap with the first series. In total there are 30 distinct pairs / 60 fits: 53 existing and seven new. Only seven without-clipping fits of the existing recipe were missing.

**Sign everywhere: with minus without clipping. Positive values favour clipping.** F1 differences are in absolute percentage points.

## Same recipes, each with and without clipping

| Recipe | Learning rate | Weight decay | Warmup | Clipping levels |
|---|---:|---:|---:|---|
| Existing recipe | 0.0001 | 0.01 | 0.1 | 1.0 / off |
| New recipe | 0.00005 | 0 | 0 | 1.0 / off |

Three grouped train folds and three fixed seeds (20261110/11/12). Per seed, the three held-out folds are pooled over all 240 articles, then macro-F1 is computed. The main value is the equally weighted DE/EN mean; Japanese is reported separately. No mean across the two recipes as a supposedly general clipping effect.

## Complete paired CV results

| Recipe | DE/EN with | DE/EN without | Δ DE/EN [95% interval] (pp) | Δ DE | Δ EN | Δ JA |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.7483 | 0.7451 | +0.32 [-2.13; +2.61] | -0.72 | +1.36 | +0.99 |
| candidate | 0.7310 | 0.7371 | -0.61 [-3.43; +1.75] | +0.00 | -1.22 | -1.86 |

| Recipe | Seed | Δ DE/EN (pp) |
|---|---:|---:|
| baseline | 20261110 | +0.00 |
| baseline | 20261111 | -0.23 |
| baseline | 20261112 | +1.19 |
| candidate | 20261110 | -1.49 |
| candidate | 20261111 | -0.09 |
| candidate | 20261112 | -0.25 |

### Without the earlier selection fold 0

| Recipe | Δ DE/EN (pp) | Δ DE | Δ EN | Δ JA |
|---|---:|---:|---:|---:|
| baseline | +0.30 | -0.29 | +0.90 | -1.31 |
| candidate | -1.49 | +0.00 | -2.98 | -4.29 |

The fixed rule for positive clipping evidence requires a positive mean main value, positive main-value differences in all three seeds, and a positive lower conditional bootstrap bound.

- baseline: rule not met.
- candidate: rule not met.

Not meeting the positive-evidence rule does not prove that clipping has no effect or is generally harmful. This exploratory study does not automatically change the API default.

## All original factor pairs

These 16 pairs were already complete before the new task. Fold 0 only, two seeds; do not count them together with the CV as independent samples.

| Seed | LR | Decay | Warmup | Δ DE/EN (pp) |
|---:|---:|---:|---:|---:|
| 20261110 | 0.0001 | 0.01 | 0.1 | +0.00 |
| 20261110 | 0.0001 | 0 | 0.1 | +0.00 |
| 20261110 | 0.0001 | 0 | 0 | +0.00 |
| 20261110 | 5e-05 | 0 | 0 | +0.00 |
| 20261110 | 0.0001 | 0.01 | 0 | +0.00 |
| 20261110 | 5e-05 | 0 | 0.1 | +0.00 |
| 20261110 | 5e-05 | 0.01 | 0.1 | +5.23 |
| 20261110 | 5e-05 | 0.01 | 0 | +0.00 |
| 20261111 | 0.0001 | 0.01 | 0.1 | +2.91 |
| 20261111 | 0.0001 | 0.01 | 0 | +1.29 |
| 20261111 | 5e-05 | 0.01 | 0 | +5.71 |
| 20261111 | 0.0001 | 0 | 0 | +1.29 |
| 20261111 | 0.0001 | 0 | 0.1 | -1.03 |
| 20261111 | 5e-05 | 0 | 0.1 | +5.23 |
| 20261111 | 5e-05 | 0 | 0 | +2.16 |
| 20261111 | 5e-05 | 0.01 | 0.1 | +5.23 |

## Evidence, operation and limits

- [Protocol frozen before training started](protocol-v1.json), [current complete matching](summary-v1.json), [pair list as CSV](pairs-v1.csv).
- [First 32 fits](../optimizer_ablation/README.md), [earlier three-recipe validation](../optimizer_validation/README.md). Their results stay unchanged.
- New MLflow experiment: `article-gradient-clipping-controls-v1`; every new run links its original clipping partner. [Public original MLflow](MLFLOW_PUBLIC_URL/#/experiments).
- Exploratory extension planned after earlier results were known. No independent confirmation; small, reused training sample. 2000 paired group-bootstrap draws describe conditional uncertainty, not a selection correction and not all training variation.
- Full-train adapters without held-out data are not CV pairs. No new access to the 691-article final test. No change to existing weights or to the serving selection.
- Fits run one at a time with a training lock and a fresh process. The inference API may pause for this and is restarted afterwards. MLflow and its public read access stay available. The machine must stay switched on.
