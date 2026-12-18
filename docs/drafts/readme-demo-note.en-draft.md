# Draft README note: Live demo vs. research-selected model

Status: draft for Teo/Nick (synced to `main` @ `3b68b67`, 2026-12-18). Ready to fold into `README.md` on `main`.

## Suggested replacement for the quick-access line in `README.md`

Replace the dead trycloudflare link (`https://sept-struggle-items-quest.trycloudflare.com/`) on line 9 of `main`'s `README.md` with:

```markdown
**Quick links:** **[Live frontend (Vercel + HF Space)](https://ai-operations-projekt-vercel.vercel.app/)** · [Local app](http://127.0.0.1:8000/) · [FastAPI docs](http://127.0.0.1:8000/docs) · **[MLflow and model history](#mlflow)**
```

## Suggested note under Public application

```markdown
**Public live demo:** [ai-operations-projekt-vercel.vercel.app](https://ai-operations-projekt-vercel.vercel.app/) runs the fine-tuned CPU MiniLM (`article_minilm_v1`, DE/EN macro-F1 **0.5928**) on a free Hugging Face Docker Space behind Vercel (see [deploy/README.md](deploy/README.md)). The research-selected model remains **Qwen3-4B LoRA** (`article_qwen_lora_v1`, DE/EN macro-F1 **0.8218**), which requires local CUDA weights.
```
