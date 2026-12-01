<!--
English draft of main's docs/mlflow-presentation.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-01. Not yet applied to main.
To apply: copy over docs/mlflow-presentation.md on main and delete this comment.
Relative links assume the file sits in docs/.
MLFLOW_PUBLIC_URL is a placeholder for the public MLflow address (temporary quick tunnel on main).
-->
# Public MLflow access

**[Open MLflow](MLFLOW_PUBLIC_URL/#/experiments)**

This link opens the existing MLflow instance on the tower through a public,
read-only gateway. There is no extra results database, no reordered experiments
and no newly imported runs. Original run IDs, start times, parameters, metrics,
histories and artifacts stay identical. New local results become visible
through the same gateway.

| Original experiment | Public link |
|---|---|
| article-sentiment-second-path | [Experiment 1](MLFLOW_PUBLIC_URL/#/experiments/1) |
| article-optimizer-ablation-v1 | [Experiment 2](MLFLOW_PUBLIC_URL/#/experiments/2) |
| article-optimizer-candidate-v1 | [Experiment 3](MLFLOW_PUBLIC_URL/#/experiments/3) |
| article-optimizer-validation-v1 | [Experiment 4](MLFLOW_PUBLIC_URL/#/experiments/4) |
| article-gradient-clipping-controls-v1 | [Experiment 5 · new runs without clipping](MLFLOW_PUBLIC_URL/#/experiments/5) |
| New full-train candidate | [Original model run](MLFLOW_PUBLIC_URL/#/experiments/3/runs/5230309ca351479980869ef61fc239f0) |

At the check before the additional clipping controls started on 26 Nov 2026,
the original instance held five experiments, including the empty default
experiment, and 187 stored runs: 131 in experiment 1, 33 in experiment 2, one
in experiment 3 and 22 in experiment 4. The new validation consists of 21 new
fits and six exactly reused older fits; the six keep their old IDs from
experiment 2. One additional setup failure in experiment 4 has zero training
steps and no predictions. It is kept as execution history.
The completed factor study still consists of 32 fits.
[Conclusion and model decision](../reports/optimizer_validation/README.md).

The subsequently requested [clipping counterpart runs](../reports/clipping_control/README.md)
are in experiment 5: seven new fits without clipping, each linked to its
original clipping partner and with its own comparison metrics. Together with
53 existing fits, all 30 distinct pairs / 60 fits are complete and
independently checked. The full pair list, analysis and verification are
attached to each of the seven new runs as artifacts under `clipping-comparison-v1/`.
No existing fits were imported as new training runs. The final check shows six
experiments including default and 194 stored runs: the 187 above plus seven
successful controls in experiment 5.
The inference API has been restarted; the existing default model stays selected.

Clipping changes the mean DE/EN OOF value by +0.32 F1 percentage points for the
existing recipe and −0.61 for the new recipe. Both conditional 95% intervals
include zero.
[Result and interpretation](../reports/clipping_control/interpretation-v1.md).

The interface is the same MLflow version. Browser-dependent settings such as
table columns, filters and language may differ on other devices.
Public create, edit, upload and delete are blocked.

## Availability

The tower, local MLflow on port 5000, the read-only gateway on port 5002 and the
tunnel must be running. The free [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
is temporary; its link can change after a tunnel restart.
GitHub does not host the database. Viewers need no installation.

[Start guide for the gateway](../src/studies/mlflow_presentation/README.md).
Without a running server, the [optimizer reports](../reports/optimizer_ablation/README.md)
and the [model card](../reports/optimizer_candidate/README.md) stay readable on GitHub.
