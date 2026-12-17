# Free hosting

The course tree stays where it is. This folder is only the hosting add-on. Local use is still:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The research-selected model remains Qwen LoRA. The Space runs the CPU MiniLM path from the demo: the fine-tuned artifact when you upload it, otherwise the pinned base encoder, which the API labels as a prototype.

Hugging Face Docker Spaces build a Dockerfile at the **root of the Space repository**. This course repo keeps that Dockerfile at `deploy/hf-space/Dockerfile` so the lecture layout is unchanged. The steps below publish a Space from that file without moving it on `main`.

## 1. Accounts and tokens

1. A Hugging Face account and a Vercel account.
2. A Hugging Face token with **read** access to the model repo and, if the Space is private, permission to call the Space. Create it at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Do not put the token in Git, in the frontend, or in a screenshot. It is a Space secret only when the model repo is private, and a Vercel environment variable only when the Space is private.

## 2. Upload the fine-tuned MiniLM once

From the machine that already has `models/next_stage/final/minilm128` (the folder with `artifact.json`, `encoder/`, `tokenizer/`, and `head.pt`):

```bash
hf auth login
hf repo create article-sentiment-minilm128 --repo-type model
hf upload YOUR-USER/article-sentiment-minilm128 models/next_stage/final/minilm128 .
```

That upload is the weight transfer. It is not a commit in this Git repository. If you cannot upload the fine-tune yet, skip this step and leave `HF_MODEL_REPO` unset. The container then downloads the pinned base encoder and says so in `/health`.

## 3. Create the Space

1. [New Space](https://huggingface.co/new-space): SDK **Docker**, template **Blank**, hardware **CPU basic** (2 vCPU, 16 GB RAM, free).
2. Visibility: **public** if the browser may call it directly, or **private** if only Vercel should call it.
3. From a clone of this repo, publish the Space without adding a root Dockerfile to the course branch:

```bash
git remote add space https://huggingface.co/spaces/YOUR-USER/article-sentiment
git checkout -B space-export
cp deploy/hf-space/Dockerfile Dockerfile
cp deploy/hf-space/README.md README.md
git add Dockerfile README.md
git commit -m "Publish the CPU Space image"
git push space space-export:main
git checkout -
git branch -D space-export
```

The password for `space` is the Hugging Face write token. The `space-export` commit exists only so the Space root has a Dockerfile. Delete that branch locally when the push finishes; do not merge it into `main`.

4. Space **Settings → Variables and secrets**:

| Name | Kind | Value |
|---|---|---|
| `HF_MODEL_REPO` | variable | `YOUR-USER/article-sentiment-minilm128`, or leave unset for the base-encoder fallback |
| `HF_MODEL_REVISION` | variable | optional commit or branch of that model repo |
| `HF_TOKEN` | secret | only if the model repo is private |
| `SENTIMENT_CORS_ORIGINS` | variable | `https://YOUR-PROJECT.vercel.app` (required for a public Space called from the browser; omit for a private Space) |

The first start downloads the weights and loads the encoder. Expect a cold start of a few minutes, then article calls on the order of the CPU timings in the README.

## 4. Connect Vercel

1. Import this Git repository. Set the project **Root Directory** to `deploy/vercel`.
2. Environment variables:

| Name | Private Space | Public Space |
|---|---|---|
| `SENTIMENT_FRONTEND_MODE` | `proxy` | `direct` |
| `HF_SPACE_URL` | `https://YOUR-USER-article-sentiment.hf.space` | the same public URL |
| `HF_TOKEN` | the read token | leave unset |

`proxy` makes the browser call `/api/hf/...` on Vercel. The function adds `Authorization: Bearer $HF_TOKEN` and does not return the token. `direct` writes the Space URL into the built page and does not use a token.

3. Deploy. Open the Vercel URL, paste an article, and check that the result names the model.

## What stays the same

`app/`, `src/`, `tests/`, `reports/`, and the local uvicorn command are unchanged in role. `SENTIMENT_CORS_ORIGINS` is empty in local use, so the API does not add CORS headers. The frozen study files are not part of this change.
