# Translation Checklist for `main` (German → English)

Status: draft, 2026-11-24, updated 2026-12-18. Synced to `origin/main` at `3b68b67` (PRs #23–#28). See `docs/drafts/APPLY-ORDER.md` for the single-PR apply sequence.
Nothing translated yet. Waiting for Teo's OK (and coordination with Nick, who owns most of these files).

Rule: translate originals in place, no parallel English copies. German example sentences for model tests, German article titles/quotes in data, and official institution names stay.

Method: files ranked by count of common German function words (heuristic, `git show origin/main:<file>`). Counts in brackets.

## A. Prose docs (translate by hand)

Priority 1, examiner reads these first:
- [ ] `README.md` (43) — draft ready: `docs/drafts/README.en-draft.md` (synced to 3b68b67 on 18 Dec: Vercel + HF Space live URL, CPU MiniLM default, `<a id="mlflow"></a>` anchor; only MLflow URL remains a placeholder)
- [ ] `docs/project-overview.md` (31) — draft ready: `docs/drafts/project-overview.en-draft.md`
- [ ] `docs/presentation-guide.md` (25) — draft ready: `docs/drafts/presentation-guide.en-draft.md` (based on d87f370)
- [ ] `docs/reproduce-full-article.md` (55) — draft ready: `docs/drafts/reproduce-full-article.en-draft.md` (based on d87f370)
- [ ] `docs/next-stage.md` (171) — both drafts ready: `docs/drafts/next-stage-part1.en-draft.md` (lines 1–148) and `docs/drafts/next-stage-part2.en-draft.md` (lines 149–277)
- [ ] `docs/repository-structure.md` (39) — draft ready: `docs/drafts/repository-structure.en-draft.md` (synced to 3b68b67 on 18 Dec)
- [ ] `docs/README.md` (12) — draft ready: `docs/drafts/docs-readme.en-draft.md` (based on d87f370)
- [ ] `docs/mlflow-presentation.md` (new on main, 26 Nov) — draft ready: `docs/drafts/mlflow-presentation.en-draft.md` (based on d87f370; public MLflow URL as placeholder)
- [ ] `reports/clipping_control/README.md` + `interpretation-v1.md` (new, 26 Nov; contains the professor quote) — both drafts ready: `docs/drafts/clipping-control-readme.en-draft.md` and `docs/drafts/clipping-interpretation.en-draft.md` (based on d87f370)
- [ ] `reports/optimizer_validation/README.md` (new, 26 Nov) — draft ready: `docs/drafts/optimizer-validation-readme.en-draft.md` (based on d87f370; public MLflow URL as placeholder)
- [ ] `reports/optimizer_candidate/README.md` + `model-card-v1.md` (new, 26 Nov) — both drafts ready: `docs/drafts/optimizer-candidate-readme.en-draft.md` and `docs/drafts/optimizer-candidate-model-card.en-draft.md` (based on d87f370)
- [ ] `reports/optimizer_ablation/README.md` (new, 26 Nov) — draft ready: `docs/drafts/optimizer-ablation-readme.en-draft.md` (based on d87f370)
- [ ] `docs/course-completion-audit.md` (already English, outdated 14 Nov state) — update draft: `docs/drafts/course-completion-audit.en-draft.md` (11 Dec; checks to re-run on Nick's machine)

Priority 2:
- [ ] `CONTRIBUTING.md` (28) — draft ready: `docs/drafts/contributing.en-draft.md` (based on d87f370)
- [ ] `docs/public-hosting.md` (32) — draft ready: `docs/drafts/public-hosting.en-draft.md` (synced to 3b68b67 on 18 Dec)
- [ ] `docs/languages/japanese.md` (31) — draft ready: `docs/drafts/japanese.en-draft.md` (based on d87f370)
- [ ] `data/README.md` (18) — draft ready: `docs/drafts/data-readme.en-draft.md` (based on d87f370; links to generated German `docs/data/*` pages, see section B)
- [ ] `src/README.md` (10) — draft ready: `docs/drafts/src-readme.en-draft.md` (based on d87f370)
- [ ] `reports/README.md` (8) — draft ready: `docs/drafts/reports-readme.en-draft.md` (based on d87f370)
- [ ] `reports/next_stage/README.md` (4) — draft ready: `docs/drafts/next-stage-reports-readme.en-draft.md` (based on d87f370)
- [ ] `requirements/README.md` (6) — draft ready: `docs/drafts/requirements-readme.en-draft.md` (based on d87f370)
- [ ] `models/README.md` (mixed EN/DE since PR #23: new English top section above old German `# Lokale Modellartefakte` block — remove/merge German duplicate when applying)
- [x] `deploy/README.md`, `docs/cpu-minilm-retrain.md`, `app/static/index.html` (added/updated in English in PRs #23–#28)

Archive (low priority, stays German with a one-line English note on top; notes drafted in `docs/drafts/archive-notes.en-draft.md`, 2026-12-09):
- [ ] `docs/archive/next-stage-before-final-release.md` (66)
- [ ] `docs/archive/project-history-through-v5.md` (61)
- [ ] `docs/archive/main-before-full-article/README.md` (14)

## B. Generated files (translate the generator strings, then regenerate)

Do not edit the output by hand, it would be overwritten. Line-by-line work list: `docs/drafts/generator-german-strings.md` (2026-12-10).

| Generator | German outputs |
|---|---|
| `scripts/build_source_catalog.py` (37) | `docs/data/README.md`, `docs/data/{version}-{language}.md` (e.g. `v4-de.md` 164, `test-de.md` 144, `v3-de.md` 89, `v5-de.md` 68, `train-de.md` 45, `excluded-test.md` 50, `project-review.md` 24; the `-en`/`-ja` pages share the same German template text) |
| `src/studies/clipping_control/runner.py` (new) | `reports/clipping_control/README.md` (hand draft exists, use it as source text for the generator strings) |
| `src/development_report.py` (28) | `reports/development/branch_comparison.md` (20), `reports/development/development.md` (8) |
| `src/next_stage_report.py` (11) | `reports/next_stage/development-summary.md` (11) |
| `src/next_stage_test_report.py` (8) | `reports/next_stage/comparison-v1.md` (10), parts of `error-analysis-v1.json` |
| no live generator on main (translate by hand) | `reports/next_stage/model-cards-v1.md` (15), `reports/model_comparison.md` (7) |

Check after regeneration: metrics and hashes unchanged (`git diff --stat` only text lines), tests pass (`pytest`).

## C. Probably keep (data, not documentation)

- `reports/*/source_manifest.json`, `reports/next_stage/final-test-v1/group-review.json`, `reports/next_stage/pilot/group-review-v1.json`: German article titles, incident names, review notes. Titles stay. Free-text review notes: decide with Nick (changing them may break provenance hashes).
- `licenses/notices/wikinews-full-article-v1-ATTRIBUTION.txt`: licence/attribution text of German sources, keep.
- `docs/archive/main-before-full-article/source/**`: frozen archive code, keep.

## Open questions

- Who translates what (Nick wrote most of main)?
- One PR per block (A1, A2, B) is easier to review than one large PR.
