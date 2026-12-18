<!--
English draft of main's docs/repository-structure.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-03. Not yet applied to main.
To apply: copy over docs/repository-structure.md on main and delete this comment.
Relative links assume the file sits in docs/.
-->
# Project structure and permanent storage

Since 12 November 2026 this is the active structure of `main`. The current
application, the DE/EN/JA study, tests and evidence are integrated here. The entire
previous main branch stays [archived byte for byte](archive/main-before-full-article/README.md).

The lecture template is traceable in the repository: commit
[`6d1356a`](https://github.com/Rasvan-Teofil/ai-operations-projekt/commit/6d1356aa114e370eda3fb3971325608325ba9ead),
branch `cursor/official-layout-4237`, README section "Repository structure".
`origin/main` also contains this mapping. The layout below roughly follows
this template; existing studies remain separate comparison groups.

```text
ai-operations-projekt/
├── README.md                 # Entry point, verified current state, start commands
├── CONTRIBUTING.md           # Storage rules, checks and immutable evidence
├── requirements.txt          # Shared Python dependencies
├── requirements/             # CUDA, evaluation, LLM/LoRA, tower lock
├── data/                     # Provenance notes; raw texts/splits ignored locally
├── notebooks/                # Read-only exploration of existing result files
├── src/                      # Data, features, training, evaluation, serving
│   └── studies/              # New studies as separate packages from now on
├── models/                   # Local weights/adapters, not in Git
├── app/
│   ├── main.py               # FastAPI routes, model selection and serialization
│   ├── schemas.py            # Pydantic input/output contract
│   └── static/               # Browser view, scripts and styles
├── tests/                    # Offline contract, security and method tests
├── reports/                  # Measured, versioned results; index in README
├── docs/                     # Methods, reproduction, demo path and archive
├── licenses/                 # Inventory, exact licence texts and attribution
├── scripts/                  # Maintenance tools, no model implementations
├── deploy/                   # Optional free hosting (Vercel + HF Space); not a study
└── .github/                  # CI and review template
```

The template roles `src/data.py` and `src/features.py` correspond here to
`prepare.py`/`next_stage_collect.py`/`next_stage_prepare.py` and
`tokenization.py`/`aggregation.py`/`inference.py` respectively. `src/train.py` and
`src/evaluate.py` remain in place. For the new full-article study,
`next_stage_experiment.py`, `next_stage_final.py` and
`next_stage_test_report.py` are the version-bound concrete drivers.
No meaningless placeholder modules are created just to imitate file names.

## Implemented

- Five additional dependency files moved unchanged to `requirements/`;
  `requirements.txt` stays the entry point. Current install references corrected.
- 49 local process logs moved to `runtime/logs/archived-2026-11-11/`.
  The whole local runtime area is ignored. A running process can keep
  writing to a log descriptor it already opened.
- HTTP schemas moved out of `app/main.py` into `app/schemas.py`.
- Topic indexes added for source code, reports, documentation, data and models;
  historical logs remain findable. The notebook view only reads results.
- File placement secured by `CONTRIBUTING.md`, the PR template and a CI layout check.
  New study modules belong in `src/studies/<study>/`.

## Why some old paths are kept

Frozen source modules, data, model and report paths are part of hash bindings,
command calls, citations and MLflow provenance. A purely cosmetic move would
break this evidence. The current flat `src/*.py` modules and old baseline reports
in the `reports/` root are therefore explicitly inventoried as legacy.
New loose files there are rejected by the layout check. The structure is navigable
without introducing a second model implementation or conflicting copies.

The local MLflow database stays where it is: the running service and its
existing paths depend on it. Weights, raw texts, logs and the database are not
added to Git. No file content was deleted.
All moves are listed with byte hashes in the
[storage record](../reports/next_stage/repository-reorganization-v1.json).

## Maintenance

`deploy/` is an allowlisted add-on for the free Vercel and Hugging Face demo. It is not part of the lecture study layout, and nothing from `app/`, `src/`, `reports/`, or `tests/` was moved into it.

Before a commit, run `python scripts/check_layout.py` and the relevant tests.
For a new study, create a new namespace under code, reports, local data and
local models, and update the respective index. Do not overwrite existing results.
An intentional change to the template must be visible in review with a reason
and an updated baseline.
