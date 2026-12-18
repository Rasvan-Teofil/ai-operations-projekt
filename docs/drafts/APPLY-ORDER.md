# Apply Order: Moving All English Drafts to `main` in One PR

Status: ready for Teo & Nick (synced to `origin/main` @ `3b68b67`, 2026-12-18).
Rule: translate originals in place on `main`, remove draft header comments (`<!-- ... -->`), and do not commit `docs/drafts/` to `main`.

Create one branch from `origin/main` (e.g. `docs/english-in-place`) and apply the three stages below in order so every anchor, pointer, and generated report resolves cleanly.

## Stage 1 — Core entry points & MLflow anchor (apply first)

Apply these together because later files link to `README.md#mlflow` and `docs/mlflow-static-fallback.md`.

| # | Draft on `daily-refinement` | Target path on `main` | Dependencies / notes |
|---|---|---|---|
| 1 | `docs/drafts/mlflow-static-fallback.md` | `docs/mlflow-static-fallback.md` | New file; commit before updating README link |
| 2 | `docs/drafts/README.en-draft.md` | `README.md` | Keep `<a id="mlflow"></a>`; replace `MLFLOW_PUBLIC_URL` with live tunnel or remove broken link; fix fallback link to `docs/mlflow-static-fallback.md`; already has live Vercel URL |
| 3 | `docs/drafts/mlflow-presentation.en-draft.md` | `docs/mlflow-presentation.md` | Replace hard-coded quick-tunnel URLs using `docs/drafts/tunnel-link-pointer.md` (`../README.md#mlflow`) |
| 4 | `docs/drafts/project-overview.en-draft.md` | `docs/project-overview.md` | Remove header comment |
| 5 | `docs/drafts/presentation-guide.en-draft.md` | `docs/presentation-guide.md` | Remove header comment |
| 6 | `docs/drafts/reproduce-full-article.en-draft.md` | `docs/reproduce-full-article.md` | Remove header comment |
| 7 | `docs/drafts/next-stage-part1.en-draft.md` + `next-stage-part2.en-draft.md` | `docs/next-stage.md` | Concatenate part 1 (lines 1–148) + part 2 (lines 149–277) into one file |
| 8 | `docs/drafts/repository-structure.en-draft.md` | `docs/repository-structure.md` | Synced to `3b68b67` (includes `deploy/`) |
| 9 | `docs/drafts/docs-readme.en-draft.md` | `docs/README.md` | Remove header comment |
| 10 | `docs/drafts/course-completion-audit.en-draft.md` | `docs/course-completion-audit.md` | Re-run the checks noted in the file on Nick's CUDA machine if updating timestamps |
| 11 | `docs/drafts/evidence-map.en-draft.md` | `docs/evidence-map.md` | Optional new index mapping the five 20% grading areas |

## Stage 2 — Secondary docs, study READMEs & archive notes

| # | Draft on `daily-refinement` | Target path on `main` | Dependencies / notes |
|---|---|---|---|
| 12 | `docs/drafts/contributing.en-draft.md` | `CONTRIBUTING.md` | Remove header comment |
| 13 | `docs/drafts/public-hosting.en-draft.md` | `docs/public-hosting.md` | Synced to `3b68b67` (includes Vercel + HF Space update) |
| 14 | `docs/drafts/japanese.en-draft.md` | `docs/languages/japanese.md` | Remove header comment |
| 15 | `docs/drafts/data-readme.en-draft.md` | `data/README.md` | Links to `docs/data/*` (translated in Stage 3) |
| 16 | `docs/drafts/src-readme.en-draft.md` | `src/README.md` | Remove header comment |
| 17 | `docs/drafts/reports-readme.en-draft.md` | `reports/README.md` | Remove header comment |
| 18 | `docs/drafts/next-stage-reports-readme.en-draft.md` | `reports/next_stage/README.md` | Remove header comment |
| 19 | `docs/drafts/requirements-readme.en-draft.md` | `requirements/README.md` | Remove header comment |
| 20 | `docs/drafts/optimizer-ablation-readme.en-draft.md` | `reports/optimizer_ablation/README.md` | Remove header comment |
| 21 | `docs/drafts/optimizer-candidate-readme.en-draft.md` | `reports/optimizer_candidate/README.md` | Use `../../README.md#mlflow` pointer |
| 22 | `docs/drafts/optimizer-candidate-model-card.en-draft.md` | `reports/optimizer_candidate/model-card-v1.md` | Remove header comment |
| 23 | `docs/drafts/optimizer-validation-readme.en-draft.md` | `reports/optimizer_validation/README.md` | Use `../../README.md#mlflow` pointer (also update generator in Stage 3) |
| 24 | `docs/drafts/clipping-control-readme.en-draft.md` | `reports/clipping_control/README.md` | Use `../../README.md#mlflow` pointer (also update generator in Stage 3) |
| 25 | `docs/drafts/clipping-interpretation.en-draft.md` | `reports/clipping_control/interpretation-v1.md` | Use `../../README.md#mlflow` pointer |
| 26 | `docs/drafts/archive-notes.en-draft.md` | Top of 3 archive files | Prepend one-line English note to `docs/archive/next-stage-before-final-release.md`, `project-history-through-v5.md`, `main-before-full-article/README.md` |
| 27 | *(manual cleanup)* | `models/README.md` | Merge/remove the legacy German `# Lokale Modellartefakte` block below the new English section |
| 28 | *(manual, no generator)* | `reports/next_stage/model-cards-v1.md`, `reports/model_comparison.md` | Translate in place; keep numbers and run IDs untouched |

## Stage 3 — Generator strings & regeneration (run on Nick's machine or offline)

Edit generator templates **before** regenerating so outputs are not overwritten back to German (full line list in `docs/drafts/generator-german-strings.md` and `docs/drafts/tunnel-link-pointer.md`):

1. `scripts/render_optimizer_validation.py` (line 71): emit `../../README.md#mlflow` pointer instead of hard-coded tunnel URL.
2. `src/studies/clipping_control/runner.py` (line 391 + report text): emit `../../README.md#mlflow` pointer and English headings matching `clipping-control-readme.en-draft.md`.
3. `scripts/build_source_catalog.py`: translate template strings, then regenerate `docs/data/README.md` and `docs/data/*.md`.
4. `src/development_report.py`, `src/next_stage_report.py`, `src/next_stage_test_report.py`: translate report strings, then regenerate their Markdown outputs.

## Final verification before opening the PR

```bash
python scripts/check_layout.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider
```

Confirm:
- `git diff` shows only prose/link changes; all metric values, run IDs, and provenance hashes are unchanged.
- No `trycloudflare.com` URLs remain outside `README.md`.
- No `docs/drafts/` files are included in the PR.
