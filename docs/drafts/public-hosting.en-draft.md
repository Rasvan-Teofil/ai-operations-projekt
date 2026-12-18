<!-- English draft of docs/public-hosting.md, origin/main d87f370. Translate in place on main after Teo/Nick OK. -->

# Public Hosting Without the Tower

**Update (17 Dec 2026):** a separate, optional hosting path now lives in [deploy/README.md](../deploy/README.md) and is live at https://ai-operations-projekt-vercel.vercel.app/. It serves the CPU MiniLM demo (`article_minilm_v1`) on a free Hugging Face Docker Space and Vercel. It does not change the frozen measurements, and Qwen LoRA remains the research-selected model. The notes below are the earlier hosting review.

**As of 12 November 2026. Budget: €0. No public deployment URL yet.**

The goal is a public web page for lecturers and other visitors. A browser
sends input to an externally operated service; the private tower should not
have to be switched on for this. GitHub is the entry point and holds the source
code, but it does not run the GPU model itself as a permanently public application.

The existing local FastAPI application works. Its currently selected
Qwen LoRA model requires a CUDA GPU with BF16 in the frozen runtime code;
CPU fallback is explicitly disabled. Running only one model reduces
the scope but does not remove this hardware requirement. There is no
measured CPU or quantized deployment replacement for this artifact yet.

## Free option checked and current obstacle

[Hugging Face ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) can
provide shared GPU time for a demo. According to the current documentation,
personal accounts with a confirmed email address that are older than
30 days can run up to two such Spaces for free. SDK support is
limited to Gradio; the existing FastAPI application therefore cannot be moved
unchanged into this free offer as a Docker Space.
Queues and daily quotas apply; continuous operation is not guaranteed.

As reported, no suitable account exists yet, and no Hugging Face account is
signed in here. This route is therefore not deployable at the moment.
The regular [Docker Space variant](https://huggingface.co/docs/hub/en/spaces-overview)
requires a paid plan according to the current documentation and does not meet the
€0 budget. No paid resources were created.

## Further options, not yet confirmed as available

- A free university/project server with a suitable GPU
  could run the same FastAPI application and the unchanged default model.
  No such server has been promised or set up yet.
- A smaller CPU model might run on scarcer resources.
  That would be an explicitly labelled different model choice. MiniLM scores
  a lower DE/EN main metric in the existing test; there is no silent replacement
  of the selected Qwen LoRA model.
- Browser inference or quantization would be new deployment variants. They are
  neither implemented nor equivalent to the existing model quality.

The existing measurements and the one-time final test will not be changed or
reused for selection because of a hosting decision. A public service only needs
the default model, its required base weights and the adapter. Historical weights,
raw datasets and MLflow do not need to be distributed publicly for this.
Provenance and applicable notices are preserved.
