# Draft: keep temporary tunnel links in the README only

Status: draft for Teo/Nick, not applied to `main`.

## Why

Quick-tunnel hostnames (`*.trycloudflare.com`) change on every tunnel restart. On `main` they are hard-coded in 4 secondary docs and 2 generators. After a restart every place must be edited, and the generators write the old host back into the reports on the next render.

## Places on `main` (854929c)

| File | Line | Change |
|---|---|---|
| `docs/mlflow-presentation.md` | 3, 13-18 | Replace URLs with the pointer below; keep experiment names and run ID `5230309ca351479980869ef61fc239f0` as plain text |
| `reports/clipping_control/README.md` | 79 | Pointer |
| `reports/clipping_control/interpretation-v1.md` | 73 | Pointer |
| `reports/optimizer_candidate/README.md` | 9 | Pointer, keep run ID |
| `reports/optimizer_validation/README.md` | 87 | Pointer |
| `scripts/render_optimizer_validation.py` | 71 | Emit pointer instead of URL (generates line 87 above) |
| `src/studies/clipping_control/runner.py` | 391 | Emit pointer instead of URL (generates clipping README line 79) |

The README (lines 7, 9, 68, 112) stays the single place with live links.

## Pointer line (paste-ready)

```markdown
MLflow: see the current public link in the [README](../../README.md#mlflow) (temporary tunnel; experiment `<name>`, run `<run_id>`). Static fallback: committed JSON/CSV in this folder.
```

For `docs/mlflow-presentation.md` use `../README.md#mlflow`. The anchor resolves: `docs/drafts/README.en-draft.md` has an explicit `<a id="mlflow"></a>` above `## Open MLflow` (17 Dec), independent of the heading text. Apply it together with the English README; the German README on `main` has no such anchor.

## Effect

- One edit per tunnel restart (README only).
- Reports stay valid evidence when the tunnel is down (run IDs and figures remain).
- Removes German link labels from 6 files in the same step.
