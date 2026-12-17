# Retrain the CPU MiniLM on a laptop

This retrains `article_minilm_v1` and writes `models/next_stage/final/minilm128`. That is the folder a Hugging Face Space loads when `HF_MODEL_REPO` points at it. The original fit was CUDA bf16 on another machine. This run is float32 on CPU, so the weights will not be byte-for-byte the same, and the DE/EN macro-F1 will not land on 0.5928 exactly. The recipe is the one in `src/next_stage_experiment.fit_encoder`: seed 20261110, 3 epochs, AdamW at 2e-5, weight decay 0.01, gradient clip 1, groups of 16 articles, 128-token chunks, mean of the chunk vectors, then a linear head.

The article text is not in Git. `data/next_stage/` is ignored. The revisions, titles, and text hashes are in `reports/next_stage/train-provenance-v1.jsonl`. `python -m src.next_stage_restore` downloads those Wikinews revisions and stops if a page no longer matches its hash. If that happens, the original files are only on the machine that built the study. They were never committed.

The frozen test of 691 articles is also absent as text. Its membership and second-pass labels are in `reports/next_stage/final-test-v1/`. The script downloads those revisions only when you score the model, and it does not write the frozen test lock.

Qwen LoRA is not part of this command. The existing LoRA trainer calls CUDA and `nvidia-smi` directly, inside files the study hashes. A free-GPU notebook would mean a second trainer, so it is not included.

## Git Bash on Windows

Python 3.11 is the `python` on your PATH. From the clone:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m src.next_stage_restore
python scripts/cpu_minilm_retrain.py
```

The last command trains all 240 articles for 3 epochs, logs a run in the local `mlflow.db`, saves the artifact, then downloads the test pages and prints DE, EN, and JA macro-F1. The number to compare with the old MiniLM is the DE/EN mean. A stopped run continues from the last finished epoch; the checkpoint is `models/next_stage/cpu-retrain/minilm128.pt`.

Four threads are used unless you set `OMP_NUM_THREADS`.

Upload, after `hf auth login`, with the same layout the Space expects:

```bash
hf upload YOUR-USER/article-sentiment-minilm128 models/next_stage/final/minilm128 .
```

Or, with the environment variable set:

```bash
HF_MODEL_REPO=YOUR-USER/article-sentiment-minilm128 python scripts/cpu_minilm_retrain.py --upload
```

`--upload` on a finished artifact skips training and only uploads.

A short check that does not score the test:

```bash
python scripts/cpu_minilm_retrain.py --limit 2 --epochs 1 --output models/next_stage/cpu-smoke --no-evaluate
```

Do not upload that smoke folder.
