<!-- English draft of src/README.md, origin/main d87f370. Translate in place on main after Teo/Nick OK. -->

# Source Code Navigation

| Role in the template | Existing implementation |
|---|---|
| Load and prepare data | `prepare.py`, `news_data.py`, `next_stage_collect.py`, `next_stage_prepare.py` |
| Features and context | `tokenization.py`, `aggregation.py`, `inference.py`, `article.py` |
| Training and tracking | `train.py`, `tracking.py`, `next_stage_experiment.py` |
| Evaluation | `evaluate.py`, `next_stage_final.py`, `next_stage_test_report.py` |
| Inference | `serving.py`, `inference.py`, `local_llm.py` |
| HTTP and UI | `../app/main.py`, `../app/schemas.py`, `../app/static/` |

`news_*` belongs to the historical v3–v5 studies; `next_stage_*` to the
frozen full-article study. Old prefixed modules are kept because of import and
hash bindings. Details and run commands are in the versioned
reports and in `../docs/reproduce-full-article.md`.

New studies go into a package under `studies/<name>/`, not into another loose
prefixed series in this directory. Change shared runtime modules only with matching
contract checks; frozen measurements keep their code identity.
