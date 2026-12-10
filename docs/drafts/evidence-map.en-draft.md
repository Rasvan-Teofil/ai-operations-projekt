<!--
Draft evidence map for the examiner. Prepared on daily-refinement, 2026-12-10, based on main @ d87f370.
Complements docs/course-completion-audit.md (14 Nov). That audit is partly outdated: it says 189 tests (README now: 212)
and does not cover the optimizer ablation, optimizer validation and clipping control studies from 26 Nov.
Grading areas below are from the team's recorded milestones and lecture notes, not from an official rubric
(no official rubric is in the repo). Confirm the areas with Teo before applying.
-->
# Evidence map (grading area → evidence on `main`)

| Grading area | What to show | Evidence on `main` | MLflow |
|---|---|---|---|
| Business problem and stakeholders | Newsrooms, PR & Communications, Analysts; 3-class sentiment for full news articles | `README.md`, `docs/project-overview.md` | – |
| Prediction target | `negative` / `neutral` / `positive`, one label per article (DE/EN headline metric, JA separate) | `README.md`, `docs/course-completion-audit.md` | – |
| Data and split | 240 train articles (DE 78 / EN 71 / JA 91), fresh test of 691 (DE 273 / EN 118 / JA 300), group split, test lock | `docs/data/README.md`, `reports/next_stage/final-test-v1/test-manifest.json`, `docs/data/project-review.md` | – |
| Baseline vs. improved model (20%) | Run 1 → run 2 story (SEntFiN EN 0.4524 → 0.7293, archived) and the final four-model comparison: frozen128 0.5150, minilm128 0.5928, qwen-zero 0.7796, qwen-lora 0.8218 (DE/EN macro-F1) | `reports/next_stage/comparison-v1.md` + `.json`, `docs/archive/project-history-through-v5.md`, `docs/archive/main-before-full-article/README.md` | Run IDs in `reports/next_stage/comparison-v1.json` |
| Own fine-tuning | MiniLM full fine-tune and Qwen3-4B LoRA (rank 8, q_proj/v_proj) | `src/next_stage_experiment.py`, `docs/qwen-code-walkthrough.md`, `reports/next_stage/model-cards-v1.md` | Same run IDs |
| Model selection before test | Qwen LoRA chosen on train-internal OOF results, not on the test set | `reports/next_stage/final-candidates-v1.json`, `reports/next_stage/development-summary.md` | – |
| Further experiments (honest negative result) | 32-fit optimizer ablation, 27 paired validations, 30 clipping pairs: no robust gain, default kept | `reports/optimizer_ablation/README.md`, `reports/optimizer_validation/README.md`, `reports/clipping_control/README.md` + `interpretation-v1.md` | Experiments 2 and 3, `article-gradient-clipping-controls-v1` |
| Experiment tracking | Immutable run IDs, parameters, metrics, artefacts | `docs/mlflow-presentation.md`, `src/tracking.py` | Public read-only view (temporary tunnel, see open point) |
| Repo structure (lecture template) | `data/`, `notebooks/`, `src/`, `models/`, `app/`, README, `requirements.txt` | `docs/repository-structure.md`, `scripts/check_layout.py` | – |
| Deploy-ready code and API | FastAPI `/predict`, `/analyze`, browser UI, model aliases | `app/main.py`, `app/schemas.py`, `app/static/` | – |
| Tests and reproduction | 212 offline tests, layout/integration checks, reproduction guide | `tests/`, `docs/reproduce-full-article.md`, `reports/next_stage/verification-final-v1.json` | – |
| Limits | Small EN neutral class (14), one source archive, AI-assisted labels with project review, no public deployment | `README.md` ("What follows from this"), `docs/public-hosting.md`, `docs/languages/japanese.md` | – |

## Open before submission

- Stable MLflow access (tunnel URL changes on restart) or a static export of the cited runs.
- Update `docs/course-completion-audit.md` (test count, 26 Nov studies) or replace it with this map.
- English versions of the German files linked above (see `docs/translation-checklist.md`).
