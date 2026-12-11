<!--
Update draft of main's docs/course-completion-audit.md (main @ 854929c, 10 Dec 2026).
Prepared on daily-refinement on 2026-12-11. Not yet applied to main.
Only changed sections are shown; all other sections of the 14 Nov audit stay as they are.
Not re-verified by a fresh run: the 212-test count is taken from main's README. Re-run the checks on
Nick's machine before applying and replace the dates/numbers with the actual results.
-->

# Course completion audit (update to the 14 Nov version)

## Header (replace)

**Scope:** AI Operations, current project state on `main` (`854929c`), reviewed on
14 November 2026 and updated on DD December 2026 for the 26 November development
studies and the live demo. Grading areas are mapped in the evidence map
(`docs/evidence-map.md`, draft: `docs/drafts/evidence-map.en-draft.md`).

## Requirements table (changed rows only)

| Requirement | Status | Evidence on `main` |
|---|---|---|
| Own fine-tuning | Complete, extended | Full MiniLM fine-tuning and Qwen LoRA in `src/next_stage_experiment.py`; 32-fit optimizer ablation in `reports/optimizer_ablation/` |
| Pre-test model selection | Complete, confirmed | `reports/next_stage/final-candidates-v1.json`; candidate `article-qwen-lora-optimizer-v1` checked in `reports/optimizer_validation/` (27 paired evaluations, DE/EN OOF 0.7310 vs. 0.7483) and not selected |
| Controlled comparison of one training setting | Complete (new row) | `reports/clipping_control/` (30 pairs / 60 fits; clipping effect +0.32 pp [−2.13; +2.61] existing recipe, −0.61 pp [−3.43; +1.75] new recipe, both intervals include zero) |
| MLflow tracking and immutable run identities | Complete; public view temporary | Run IDs in `reports/next_stage/comparison-v1.json`; experiments 2–5 for the 26 Nov studies; public access via a temporary tunnel (`docs/mlflow-presentation.md`) |
| Automated verification | Complete for the Git-visible state | 212 offline tests plus layout, integration and source-catalog checks (README, 26 Nov state) |
| Public deployment | Live demo, temporary; not confirmed as a course requirement | MiniLM on CPU via the QNN tower and a Cloudflare quick tunnel (README, `854929c`). This is a disclosed deployment variant; the selected research model (Qwen LoRA) is served only locally. `docs/public-hosting.md` |

## Verified technical baseline (add after the 14 Nov list)

The 26 November studies did not change the frozen final test, its predictions
or the API default. Re-run before final sign-off and record here:

- `python scripts/check_layout.py`
- `python scripts/check_main_integration.py`
- `python scripts/build_source_catalog.py --check`
- `python -m pytest -q -p no:cacheprovider` (expected: 212 passed)

## Inputs still required (changes)

1. **Rubric:** the five equally weighted grading areas from the lecture are now
   recorded in the team's notes and mapped in the evidence map. Item resolved
   once the evidence map is on `main`.
4. **Deployment target:** a public CPU demo with MiniLM exists while the tower
   runs. Open: whether a stable URL (or a static MLflow export) is needed for
   the final presentation.
