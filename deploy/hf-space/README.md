---
title: Article sentiment
emoji: 📰
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Article sentiment API

CPU FastAPI service for the HHN AI Operations news-sentiment demo. It serves the fine-tuned MiniLM when `HF_MODEL_REPO` points at that artifact, and the pinned base encoder otherwise. Qwen LoRA is not part of this image.

Hugging Face reads this front matter only when this file is the Space repository README. See `../README.md` for the one-time setup. The image listens on port 7860.
