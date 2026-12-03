<!--
English draft of main's reports/optimizer_candidate/README.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-03. Not yet applied to main.
To apply: copy over reports/optimizer_candidate/README.md on main and delete this comment.
Relative links assume the file sits in reports/optimizer_candidate/.
MLFLOW_PUBLIC_URL is a placeholder for the public MLflow address (temporary quick tunnel on main).
-->
# New model version from the optimizer ablation

**Fit completed and technically verified:** 45 steps, 240 train articles,
199 offline tests passed. Direct DE/EN/JA inference, real FastAPI requests
and browser selection checked.

**Follow-up recipe validation completed:** [27 paired fold/seed evaluations](../optimizer_validation/README.md) show no demonstrated advantage of the new recipe. DE/EN out-of-fold (OOF): 0.7310 instead of 0.7483 for the existing recipe. The candidate stays technically runnable but does not become the API default. This is recipe cross-validation, not an independent test score of the 240-article adapter.

**[Open this model run publicly in MLflow](MLFLOW_PUBLIC_URL/#/experiments/3/runs/5230309ca351479980869ef61fc239f0)**
· [Public access and availability](../../docs/mlflow-presentation.md).

Local original view: [model run](http://127.0.0.1:5000/#/experiments/3/runs/5230309ca351479980869ef61fc239f0)
· [Experiment 3](http://127.0.0.1:5000/#/experiments/3)
· [MLflow home](http://127.0.0.1:5000/).
These links work while the local instance on the tower is running.
GitHub does not host the MLflow database.

Separate, exploratory Qwen LoRA candidate with the identifier
**`article-qwen-lora-optimizer-v1`**. It uses the recipe derived from all 32 fits
and all 240 existing train articles. The existing API default model
and the original test study are kept.

- [Model card and limitations](model-card-v1.md).
- [Protocol frozen before the fit](protocol-v1.json).
- [Training result and MLflow identifier](result-v1.json).
- [Telemetry of all 45 optimization steps](telemetry-v1.json).
- [Technical inference check with synthetic examples](smoke-v1.json).
- [Final verification](verification-v1.json).
- [Extended recipe CV and model decision](../optimizer_validation/README.md).
- [Repeated technical HTTP/operations check after validation](../optimizer_validation/operational-verification-v1.json).
- [Source code, usage and reproduction](../../src/studies/optimizer_candidate/README.md).
- [Underlying 32-fit ablation](../optimizer_ablation/interpretation-v1.md).

The earlier development score of 0.7742 rates the recipe selection on the old
159/81 split. It is **not a quality score of this new artifact**. All former
development articles are now train articles. A new independent evaluation
is still pending; the old final test is not reused for it.
