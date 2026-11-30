<!--
English draft of main's reports/clipping_control/interpretation-v1.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-11-30. Not yet applied to main.
To apply: copy over reports/clipping_control/interpretation-v1.md on main, fix relative links
(they assume the file sits in reports/clipping_control/) and delete this comment.
MLFLOW_PUBLIC_URL is a placeholder for the public MLflow address (temporary quick tunnel on main).
-->
# What we do with the clipping result

The clipping question is answered for the studied design: **no robust positive
quality evidence and no reason to replace the existing default model.** All seven
additional fits succeeded; the complete matching covers 30 distinct pairs / 60 fits.
53 of them are existing, exactly matching fits. Four pairs belong to both
evaluation views and are not counted as additional independent evidence.

## Comparison for the presentation

Within a pair, fit/development data, seed, learning rate, AdamW weight decay,
warmup, LoRA and three epochs stay identical. Only the global clipping threshold
switches between 1.0 and off. The CV below compares both recipes separately over
three grouped folds and three fixed seeds. First pool all 240 held-out predictions
per seed, then compute F1 and average the three seed values. The headline score is
the equally weighted mean of DE and EN macro-F1.

| Recipe | DE/EN with clipping | DE/EN without clipping | With minus without (F1 pp) | Conditional 95% interval (pp) |
|---|---:|---:|---:|---:|
| Existing recipe | 0.7483 | 0.7451 | +0.32 | [−2.13; +2.61] |
| New recipe | 0.7310 | 0.7371 | −0.61 | [−3.43; +1.75] |

For the existing recipe the three seed differences are +0.00 / −0.23 / +1.19
points, so the small positive mean is not consistently positive. For the new
recipe all three differences are negative, but there too the conditional interval
includes zero. The predefined rule for positive clipping evidence is not met for
either recipe. This is not proof of no effect, equivalence or general harm.

Do not hide the per-language values: existing recipe DE −0.72, EN +1.36,
JA +0.99 points; new recipe DE +0.00, EN −1.22, JA −1.86. These point values are
not established general language effects either. The [full evaluation](README.md)
contains all language intervals in [summary-v1.json](summary-v1.json), every seed,
the control without selection fold 0 and the original 16 factor pairs.

For the professor this can be phrased as:

> We isolated gradient clipping with otherwise identical training runs with and
> without clipping. For the existing recipe the mean difference is +0.32, for the
> new recipe −0.61 F1 percentage points. Both conditional uncertainty intervals
> include zero. On our data, no reliable quality advantage is shown, so we keep
> the existing default model.

## Consequence for the project

1. **Keep the default model.** The selected adapter and its clipping setting of
   1.0 stay as they are. This is a decision to keep the existing state, not proof
   that clipping is needed for it. The small exploratory differences do not
   justify a new model switch.
2. **Present the ablation as a completed experiment.** Protocol, pair list,
   MLflow histories and the verified results document what was studied. The
   earlier mean advantage of +1.75 points applies to fold 0 over eight parameter
   settings and two seeds. It must not be presented as a general clipping
   advantage or as the same comparison as the extended CV.
3. **No further runs just to search for a positive result.** If a better model
   becomes the goal later, it needs a new, justified hypothesis and separate
   evaluation. This task studies clipping; no further full-train model is needed for it.

Clipping does limit large gradients in these runs. But the telemetry also shows
finite values and successful completion for the compared no-clipping fits. So we
claim neither a stability gain proven here nor proven protection against training
failures. A bounded gradient norm alone does not guarantee better classification.

## Evidence and limits

- [Protocol frozen before the seven new fits](protocol-v1.json),
  [results](summary-v1.json), [30 unique pairs as CSV](pairs-v1.csv),
  [independent verification of all 60 fits and both bootstrap analyses](verification-v1.json).
- [Original MLflow · seven new controls](MLFLOW_PUBLIC_URL/#/experiments/5).
  Each run contains its clipping partner and the complete evaluation as an
  artefact under `clipping-comparison-v1/`. Existing runs keep their IDs.
- Exploratory extension planned after results were known; same small train
  sample. Overlapping fits and three fixed seeds are not independent samples.
  The 2000 paired semantic group bootstrap draws are conditional on these
  articles and fits; they do not correct selection bias and do not capture the
  full training uncertainty.
- No new final test. The values evaluate training recipes in 159/160/161-article
  fits; they are not an independent test score of a saved full-train adapter.
  Weights, serving selection and original test reports are kept. The inference
  API was restarted after completion.

This editorial interpretation complements the automatically generated results
report. The frozen training and evaluation code is not changed for it.
