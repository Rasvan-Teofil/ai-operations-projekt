# Static MLflow Fallback for the Presentation (draft)

Status: draft on `daily-refinement`, 2026-12-14. Purpose: the public MLflow and demo links on `main` are Cloudflare quick tunnels that change or die on restart (both unreachable on 11 and 14 Dec). This list shows where the MLflow evidence can be shown **without** the tower.

All paths are on `origin/main` (`854929c`). GitHub does not host `mlflow.db`; run IDs below are the original MLflow IDs written into committed JSON files.

## Experiments and committed evidence

| Exp. | MLflow experiment | Runs (26 Nov reconciliation) | Committed run IDs / evidence | Static figure |
|---|---|---|---|---|
| 1 | `article-sentiment-second-path` | 131 | `reports/development/runs.json` (18 runs, `run_id`), `reports/local_llm/mlflow_evidence.json` (MiniLM `e2ab0f52…`, LinearSVC `a3859fbf…`, Qwen3-4B `6c07d33f…`), `reports/expanded_news_v4/cv.json`, `reports/common_data_v3/trained.json` | `reports/development/development_curve.png`, `reports/development/branch_comparison.png`, `reports/llm_adaptation_v5/comparison.png`, `reports/local_llm/comparison.png` |
| 2 | `article-optimizer-ablation-v1` | 33 | `reports/optimizer_ablation/runs/run-01..32.json` (32 fits, each with `mlflow_run_id`, config, metrics, confusion matrix) | none committed; table in `reports/optimizer_ablation/results-v1.md` |
| 3 | `article-optimizer-candidate-v1` | 1 | `reports/optimizer_candidate/result-v1.json` (run `5230309ca351479980869ef61fc239f0`) | model card `reports/optimizer_candidate/model-card-v1.md` |
| 4 | `article-optimizer-validation-v1` | 22 (+1 setup failure) | `reports/optimizer_validation/runs/*.json` (27 fits: 21 new + 6 reused from Exp. 2, same IDs) | `reports/optimizer_validation/optimizer-validation-v1.png` |
| 5 | `article-gradient-clipping-controls-v1` | 7 | `reports/clipping_control/runs/*.json` (7 no-clip fits, each linked to its clipping partner), `pairs-v1.csv` (30 pairs / 60 fits) | none committed; numbers in `reports/clipping_control/README.md` |

Total at final reconciliation: 6 experiments incl. Default, 194 stored runs.

## Gaps for presentation day

- No MLflow UI screenshot of the current instance is on `main`. The only UI screenshots are archived pitch-era ones (`docs/archive/main-before-full-article/source/docs/mlflow/01–03*.png`, 30 Oct, old store `./mlruns`, experiment `article-sentiment-comparison`: run 1 LinearSVC vs run 2 on the shared SEntFiN audit, 0.45/0.43 → 0.73/0.66 EN/DE). They are not from the current tower instance, so label them as pitch-era evidence.
- Missing: one screenshot each of (a) the experiment list with run counts, (b) Exp. 4 or 5 compare view, (c) run `5230309c…` parameters/metrics page. Needs the tower running (Nick).
- Optional: export the run table per experiment to CSV (`mlflow.search_runs`) and commit it under `reports/mlflow_export/`.

## Suggested slide/demo order without tower

1. Run 1 vs run 2 story: archived screenshots `01_comparison_runs.png` / `03_sentfin_compare_runs.png`.
2. Current state: `development_curve.png` → `optimizer-validation-v1.png` → model card of run `5230309c…`.
3. Clipping control: the result sentence from `reports/clipping_control/README.md` (both 95% intervals include zero, no model change).
4. Live MLflow only as a bonus if the tunnel is up.
