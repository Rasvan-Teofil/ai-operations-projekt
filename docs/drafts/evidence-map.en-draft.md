<!--
Draft evidence map for the examiner. Prepared on daily-refinement, 2026-12-10, based on main @ d87f370.
Grading areas: the five equally weighted areas (20% each, "Evidence over polish") from the lecture, as recorded in the team's Notion project page.
Complements docs/course-completion-audit.md (14 Nov). That audit is partly outdated: it says 189 tests (README now: 212)
and does not cover the optimizer ablation, optimizer validation and clipping control studies from 26 Nov.
-->
# Evidence map (grading area → evidence on `main`)

Motto of the grading: *Evidence over polish.* Five areas, 20% each.

## 1. Problem framing and dataset choice (20%)

| What to show | Evidence |
|---|---|
| Problem and stakeholders: Newsrooms, PR & Communications, Analysts; sentiment of full news articles (text or URL) | `README.md`, `docs/project-overview.md` |
| Prediction target: `negative` / `neutral` / `positive`, headline metric = mean DE/EN macro-F1, JA separate | `README.md`, `docs/course-completion-audit.md` |
| Data and split: 240 train articles (DE 78 / EN 71 / JA 91), fresh test of 691 (DE 273 / EN 118 / JA 300), group split, test lock | `docs/data/README.md`, `reports/next_stage/final-test-v1/test-manifest.json`, `docs/data/project-review.md` |

## 2. Baseline vs. improved model (20%)

| What to show | Evidence |
|---|---|
| Improvement story, run 1 → run 2: SEntFiN EN macro-F1 0.4524 (TF-IDF + LinearSVC) → 0.7293 (fine-tuned MiniLM v2) | `docs/archive/project-history-through-v5.md`, `docs/archive/main-before-full-article/README.md` |
| Final comparison on one test set (DE/EN macro-F1): frozen128 0.5150, minilm128 0.5928, qwen-zero 0.7796, qwen-lora 0.8218 | `reports/next_stage/comparison-v1.md` + `.json` |
| Own fine-tuning: MiniLM full fine-tune, Qwen3-4B LoRA (rank 8, q_proj/v_proj) | `src/next_stage_experiment.py`, `docs/qwen-code-walkthrough.md`, `reports/next_stage/model-cards-v1.md` |
| Selection before the test, on train-internal OOF results | `reports/next_stage/final-candidates-v1.json`, `reports/next_stage/development-summary.md` |
| Follow-up experiments with an honest negative result: no robust optimizer or clipping gain, default kept | `reports/optimizer_ablation/README.md`, `reports/optimizer_validation/README.md`, `reports/clipping_control/README.md` + `interpretation-v1.md` |

## 3. MLflow evidence (20%)

| What to show | Evidence |
|---|---|
| Run IDs of the four final candidates | `reports/next_stage/comparison-v1.json` |
| Optimizer study, candidate runs, clipping controls | MLflow experiments 2 and 3, `article-gradient-clipping-controls-v1` |
| Access and scope of the public read-only view | `docs/mlflow-presentation.md`, `src/tracking.py` |

## 4. Minimal FastAPI local deployment (20%)

| What to show | Evidence |
|---|---|
| `/predict` (text or URL), `/analyze`, `/health`, `/models`, browser UI, model aliases | `app/main.py`, `app/schemas.py`, `app/static/` |
| Valid/invalid requests and failure handling (422/403/502/503) | `README.md` ("Run locally"), `tests/` |
| Repo layout from the lecture: `data/`, `notebooks/`, `src/`, `models/`, `app/`, README, `requirements.txt` | `docs/repository-structure.md`, `scripts/check_layout.py` |

## 5. Final presentation and explanation quality (20%)

| What to show | Evidence |
|---|---|
| Presentation path through the repo | `docs/presentation-guide.md` |
| Reproduction and verification (212 offline tests) | `docs/reproduce-full-article.md`, `reports/next_stage/verification-final-v1.json` |
| Limits stated openly: small EN neutral class (14), one source archive, AI-assisted labels with project review, JA LoRA slightly below zero-shot, no public deployment | `README.md` ("What follows from this"), `docs/languages/japanese.md`, `docs/public-hosting.md` |

## Open before submission

- Stable MLflow access (tunnel URL changes on restart) or a static export of the cited runs (area 3).
- Update `docs/course-completion-audit.md` (test count, 26 Nov studies) or replace it with this map.
- English versions of the German files linked above (see `docs/translation-checklist.md`).
