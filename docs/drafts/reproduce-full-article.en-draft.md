<!--
English draft of main's docs/reproduce-full-article.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-02. Not yet applied to main.
To apply: copy over docs/reproduce-full-article.md on main and delete this comment.
Relative links assume the file sits in docs/. Commands and numbers are copied unchanged from main.
-->
# Reproducing the full-article study

Current working branch `main`, Python 3.12 and an existing CUDA environment. The
measurement runs were produced on `second-path`; this historical identifier is kept. Data,
API cache, weights and the MLflow database are local and gitignored. A clone
contains evidence and code, but no model weights or raw articles yet.
The original reports and test predictions are never overwritten.

## Check existing results

```bash
source .venv/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.next_stage_reproduce --name review-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider
```

The first command validates frozen training data and code. It starts no
training and reads no test data. Version bindings are in
`reports/next_stage/development-protocol-v1.json`, `engineering-amendment-v1.json`
and `final-candidates-v1.json`. The original git commit describes the
starting state; the additional code hash binds the runtime files that were not yet
committed at that time. New documentation and application code do not change this measurement history.

## Restore training data

```bash
python -m src.next_stage_restore
```

This network access downloads only the stored Wikinews revisions,
rebuilds `full-article-v5` and checks all byte hashes before writing.
It uses annotations that were already published, creates no model labels and
no new splits. Changed MediaWiki template rendering can produce different text even for an old
revision: in that case the script aborts. Exactly identical data requires
the original local raw data / API cache; hash mismatches are
not patched to fit.

## Re-run development explicitly

```bash
nvidia-smi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.next_stage_reproduce --name replication-01 --execute
```

This starts 24 train-internal evaluations in separate directories
`reports/next_stage/reproduction/replication-01/` and
`models/next_stage/reproduction/replication-01/`. New MLflow runs use the
reproduction namespace. Existing names are rejected without `--resume`.
`--resume` only continues incomplete conditions of this new namespace.
The original's additional three-seed study is documented separately;
the driver does not claim to repeat all 27 runs automatically.

## Final test and results report

The final test set was collected after the candidates were fixed, read twice,
checked for rights and known event links, and then frozen:
691 articles, DE273/EN118/JA300, 658 observed groups. All 856 raw cases stay
permanently reserved for testing. 41 class disagreements between the team's own reviews and
four cases that remain unresolvable are listed in the complete annotation record.
Excluded raw cases are not turned into train data afterwards.

`final-test-v1/test-manifest.json` binds texts, references, source order,
group, quality and protection files. `final-test-evaluation.lock` prevents
a second test evaluation. The four original prediction files are stored
locally under `models/next_stage/final-predictions/`; one successful prediction was
saved per model and input. Warm-up used train data only. No
repeated test inference for latency measurement and no model selection after the fact.

```bash
# Only from the predictions already saved; no model calls:
python -m src.next_stage_test_report
```

This report computes per-class values, per-language values, error lists,
reference ambiguity and 2000 paired bootstrap draws over whole observed
groups. It reads existing MLflow training costs; it does not train or optimise
anything. Original references stay unchanged. The report is reproducible;
a new run of test inference is not a regular reproduction step.

## Application

```bash
nvidia-smi
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Identify any existing listener first; do not start a second service.
`models/serving_selected.json` names the Qwen LoRA profile selected before the test.
The API aliases `article_frozen_v1`, `article_minilm_v1`,
`article_qwen_zero_v1` and `article_qwen_lora_v1` select the four frozen
artifacts. The original default selection is kept as a backup.
Model cards and new evidence are stored outside the hashed model folders.

Full-article Qwen accepts at most 4096 article tokens and rejects longer
inputs. MiniLM aggregates all 128-token chunks at feature level.
Historical Qwen / MiniLM profiles keep their own truncation and
aggregation rules. Maximum 20000 characters; URL fetching still checks SSRF,
robots and access restrictions. Sentence colours are additional predictions, not
causal explanations, and not part of the measured article accuracy.

The metrics were measured against references originally created with AI support.
The project owner then reviewed the data and confirmed it on
14 November 2026. [Review status](data/project-review.md) and
[original sources](data/README.md) are documented separately; labels, measurements
and frozen provenance records stay unchanged. Archive population,
length limit and possible pre-training overlap limit transferability.

## View local MLflow

```bash
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
```

Only start it if port 5000 is free. The existing database is kept.
The unused background job execution is switched off: its Huey consumers
started in this environment with a missing entry path. Tracking and
viewing the 88 historical and 43 new runs still work;
the study does not use this server job feature. Redirect process output to
`runtime/logs/`. This is independent of model inference on port 8000.
