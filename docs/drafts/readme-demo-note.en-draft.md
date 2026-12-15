# README Note: Live Demo, Selected Model and Fallback (draft)

Status: draft on `daily-refinement`, 2026-12-15. Not applied to `main`. Proposed place: `README.md` on main, directly under the quick links (replaces the "Public application" paragraph). Wording is meant to be pasted as-is.

---

> **About the public links.** The live demo and the public MLflow view run on the team's local GPU tower behind temporary Cloudflare quick tunnels. These addresses change on every restart and are only reachable while the tower is running; they may be offline when you read this.
>
> **Demo model vs. selected model.** For speed and cost, the live demo serves the fine-tuned **MiniLM** on CPU (DE/EN macro-F1 0.5928, about 3.66 ms per article). The model selected by the study and used as the local API default is **Qwen LoRA** (DE/EN macro-F1 0.8218, about 184 ms per article on an RTX 5060 Ti). Demo outputs therefore show the deployment path, not the best model's quality.
>
> **Without the tower.** All MLflow evidence is also in the repository: every run of experiments 2–5 stores its original MLflow run ID in committed JSON files, and the static figures and model cards are listed in [`docs/mlflow-static-fallback.md`](docs/mlflow-static-fallback.md).

---

## Notes for applying

- Numbers are from the full-article results table in `README.md` on `854929c` (minilm128 and qwen-lora rows).
- `docs/mlflow-static-fallback.md` exists only on `daily-refinement` (as `docs/drafts/mlflow-static-fallback.md`); move it to `docs/` together with this note, or drop the last sentence.
- If stable URLs or a static export replace the tunnels, delete the first paragraph and keep the other two.
- Keep only one place on main with the tunnel links (now five: README, `docs/mlflow-presentation.md`, three report READMEs) and point the others here.
