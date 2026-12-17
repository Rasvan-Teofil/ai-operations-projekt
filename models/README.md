# Local model artifacts

Weights stay out of Git. The CPU demo default is `next_stage/final/minilm128` when that folder is present (`article_minilm_v1`). Qwen LoRA stays selectable through `SENTIMENT_MODEL=article_qwen_lora_v1`, `SENTIMENT_MODEL=serving`, or `SENTIMENT_ARTIFACT`. If neither the fine-tuned MiniLM folder nor a serving-selection file is available, `minilm_base/` can hold the pinned base encoder. The API then uses class prototypes and says that the fine-tuned head is not installed. The API does not download weights.

# Lokale Modellartefakte

Gewichte und Adapter sind ignoriert. Aktuelle Modellkarten: `../reports/next_stage/model-cards-v1.md`. Die vier eingefrorenen Kandidaten liegen lokal unter `next_stage/final/`. Keine weiteren Dateien in gehashte Artefaktordner schreiben. Standardauswahl in `serving_selected.json`, vorherige Auswahl gesichert. Neue Studien und Reproduktionen bekommen eigene Verzeichnisse.

Der aus der Optimizer-Ablation abgeleitete Kandidat liegt separat unter
`optimizer_candidate/v1/` (Adapter und Inferenzprofil) und teilt die Basisgewichte
in `local_llm/`. Modellkarte und Nachweise:
[Optimizer-Kandidat](../reports/optimizer_candidate/README.md). Er ersetzt
`serving_selected.json` nicht und hat keinen unabhängigen Qualitätswert.
