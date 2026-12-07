<!-- English draft of CONTRIBUTING.md, origin/main d87f370. Translate in place on main after Teo/Nick OK. -->

# Contributing

The [project structure](docs/repository-structure.md) follows the lecture template.
The root directory holds the entry point and central configuration. Dependencies
live under `requirements/`, method descriptions under `docs/`, measured
results in their own study folder under `reports/`.

New studies are implemented as `src/studies/<name>/` with a clear
CLI entry point and their own README. Existing frozen modules stay at their
hashed location; do not start another series of loose prefixed files under `src/`.
Application logic belongs in `app/`, the HTTP contract in `app/schemas.py`.
Notebooks may explore and present; training and data processing belong
in importable modules. Maintenance commands live under `scripts/`.

Raw texts, credentials, weights, local databases and process logs stay
ignored. Write new logs directly to `runtime/logs/`. Run `nvidia-smi` before any GPU work;
keep the existing CUDA environment. Shared base packages via
`requirements.txt`, extras via `requirements/requirements-*.txt`. No
CPU-only Torch install on the training tower through an unintended dependency update.

New data needs source, revision, date, transformation, rights decision,
text hash and annotation provenance. Mark AI self-checks as such.
Keep train-internal development, final candidates and the fresh test separate in time.
Do not later use test-reserved cases, including excluded raw cases, for training.
Synthetic variants always share the group of
their original and do not belong in the real main test. Never overwrite or
reinterpret historical comparison groups and measurement files after the fact.

Before committing:

```bash
python scripts/check_layout.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider
```

For new measurements, freeze the protocol, selection rule, exact inputs and dependencies
before evaluation, use new MLflow identifiers and update the report indexes.
Use separate reproduction namespaces for re-measurements.
An exception to the layout baseline must be justified in the PR. No
automatic re-annotation, no retraining and no test repetition by CI.

The presentable overall state belongs on `main`, including the current application,
language overview, measurement reports and getting-started guide. Development branches are
working tools. Do not rewrite historical branch names in frozen evidence.
Before merging, also run `python scripts/check_main_integration.py`; the
former main branch is kept byte-identical under `docs/archive/main-before-full-article/source/`
and is not wired in as an active second application.

Generate readable source lists from the public metadata:
`python scripts/build_source_catalog.py`; CI checks them with `--check`.
Do not change original reference labels, source revisions or text hashes in the process.
Document later human data reviews as a separate step with date, role, actual scope and
evidence of provenance. No after-the-fact
reinterpretation of the original annotation or of the measurement procedure at the time.

Personal machine diagnostics, hardware inventories and private system maintenance notes
stay exclusively local under the ignored `runtime/`. They belong neither
in study reports nor in PR titles or PR descriptions. Public evidence
is limited to the methods, metrics and
reproduction details needed for the experiments.
