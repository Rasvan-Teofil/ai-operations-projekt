# Article Sentiment

**AI Operations · Hochschule Heilbronn · M.Sc. Wirtschaftsinformatik · Wintersemester 2026/27**

Medienbeobachtung für native deutsche, englische und japanische Nachrichten: vollständigen Text oder genau eine HTTP(S)-URL als `negative`, `neutral` oder `positive` klassifizieren. **Der aktuelle Projektstand liegt vollständig auf `main`.** Frühere Studien bleiben im Archiv erhalten.

**[MLflow öffentlich öffnen](https://aquarium-markers-messaging-specialists.trycloudflare.com/#/experiments)** · [Zugänge und Einordnung](docs/mlflow-presentation.md). Der Tower muss für diesen vorübergehenden Zugang weiterlaufen.

**Schnellzugriff:** **[Live-Frontend](https://sept-struggle-items-quest.trycloudflare.com/)** · [Anwendung auf dem Tower](http://127.0.0.1:8000/) · [FastAPI-Dokumentation](http://127.0.0.1:8000/docs) · **[MLflow und Modellhistorie](#mlflow-öffnen)**

## Stand · 14. November 2026

Die Vollartikelstudie ist abgeschlossen: 27 Train-interne Entwicklungsauswertungen, vier Fits auf denselben 240 Train-Artikeln und ein gemeinsamer frischer Test mit **691 Artikeln: DE273, EN118, JA300**. Qwen LoRA wurde vor Erhebung des Tests gewählt und bleibt das Forschungsmodell. Der CPU-Demo-Standard der lokalen API ist MiniLM (`article_minilm_v1`), sobald das Artefakt lokal liegt.

**Projektseitig geprüfte Referenzen**: Der Projektverantwortliche hat die erstellten beziehungsweise klassifizierten Daten geprüft und am 14. November 2026 bestätigt. Die ursprüngliche KI-unterstützte Annotation und der spätere Review sind im [Prüfnachweis](docs/data/project-review.md) getrennt dokumentiert. Der Hauptwert gewichtet DE- und EN-macro-F1 je zur Hälfte; JA bleibt separat. Keine künstliche Auffüllung des englischen Tests.

| Methode | DE/EN-macro-F1 | DE | EN | JA | warme ms/Artikel | vollständige MiB |
|---|---:|---:|---:|---:|---:|---:|
| frozen128 | 0.5150 | 0.5281 | 0.5019 | 0.6257 | 3.72 | 240.73 |
| minilm128 | 0.5928 | 0.4734 | 0.7122 | 0.5655 | 3.66 | 240.73 |
| qwen-zero | 0.7796 | 0.7508 | 0.8085 | 0.8143 | 172.33 | 7687.49 |
| qwen-lora | 0.8218 | 0.7612 | 0.8825 | 0.8132 | 184.26 | 7698.77 |

- **[Daten und Originalquellen öffnen](docs/data/README.md)** · [Prüfstatus](docs/data/project-review.md)
- [Ergebnisse mit Unsicherheit, Kosten und Laufkennungen](reports/next_stage/comparison-v1.md) · [vollständiges JSON](reports/next_stage/comparison-v1.json)
- [Modellkarten und Grenzen](reports/next_stage/model-cards-v1.md) · [unveränderte Referenzen und Fehlerfälle](reports/next_stage/error-analysis-v1.json)
- [Reproduzieren](docs/reproduce-full-article.md) · [Projektstruktur und Dateiplatzierung](docs/repository-structure.md)
- [Quellen und Lizenzen](licenses/README.md) · [Inventar](licenses/inventory.json)
- [Historische Studien und Befehle](docs/archive/project-history-through-v5.md) · [Phasenprotokoll](docs/next-stage.md)

## Sprachen: Deutsch, Englisch und Japanisch

| Sprache | Native Train-Artikel | Native Testartikel | Qwen-LoRA-Macro-F1 |
|---|---:|---:|---:|
| Deutsch / German | 78 | 273 | 0.7612 |
| Englisch / English | 71 | 118 | 0.8825 |
| **Japanisch / Japanese / 日本語** | **91** | **300** | **0.8132** |

Japanisch ist implementiert und wurde separat ausgewertet. Es handelt sich um
native japanische Vollartikel, keine übersetzten DE/EN-Testtexte.
[Japanisch: Daten, Ergebnisse, Bedienung und Grenzen](docs/languages/japanese.md).
DE/EN bleiben die vorab festgelegte Hauptkennzahl; JA wird nicht nachträglich
zur Hauptkennzahl hinzugenommen.

## Projekt direkt von main erklären

1. [Problem, Zielgruppe und Aufbau](docs/project-overview.md).
2. [Aktuelle Ergebnisse einschließlich Japanisch](reports/next_stage/comparison-v1.md).
3. [Projektstruktur nach Vorlesungsvorlage](docs/repository-structure.md).
4. [Vorführungsleitfaden](docs/presentation-guide.md) und [Reproduktion](docs/reproduce-full-article.md).
5. [Quellen und Lizenzen](licenses/README.md), [Prüfnachweise](reports/next_stage/verification-final-v1.json)
   und [ursprünglicher main-Stand](docs/archive/main-before-full-article/README.md).
6. [Englischer Code-Walkthrough für Qwen und das beste Modell](docs/qwen-code-walkthrough.md)
   sowie [Abschlussaudit der Kursanforderungen](docs/course-completion-audit.md).

Alle verlinkten Dateien, die aktuelle Anwendung und ihre Tests liegen auf diesem
Hauptzweig. `second-path` bleibt nur als historische Entwicklungskennung in
Messprotokollen und MLflow erhalten. Für die Präsentation ist kein Branchwechsel nötig.

**Zusätzliche Entwicklungsstudie abgeschlossen:** [32 Qwen-LoRA-Fits zu Clipping, AdamW-Weight-Decay, Lernrate und Warmup](reports/optimizer_ablation/README.md). Auf dem ursprünglichen Fold 0 und gemittelt über den untersuchten Parameterbereich lag der Clipping-Effekt bei +1,75 F1-Prozentpunkten; Sprach-, Seed- und Wechselwirkungseffekte stehen in der [Abschlussauswertung](reports/optimizer_ablation/interpretation-v1.md). Alle 32 Fits und MLflow-Nachweise sind geprüft. Die endgültige Testauswertung und Serving-Auswahl bleiben unverändert.

**Neue Kandidatenversion:** [Qwen LoRA aus der Optimizer-Ablation](reports/optimizer_candidate/README.md), frischer Fit auf allen 240 Train-Artikeln mit Clipping 1,0, Lernrate 0,00005, ohne Warmup und Weight Decay. Optionaler API-Alias `article_qwen_lora_optimizer_v1`; eigene Modellkennung und MLflow-Historie. Ein unabhängiger Qualitätsvergleich steht aus. Dieser Kandidat ersetzt weder das Forschungsmodell Qwen LoRA noch den CPU-Demo-Standard MiniLM.

**Erweiterte Validierung abgeschlossen:** [27 gepaarte Auswertungen über drei Folds und drei Seeds](reports/optimizer_validation/README.md). Das neue Rezept liegt im mittleren DE/EN-OOF-Wert bei **0,7310 gegenüber 0,7483** für das bisherige Rezept (−1,73 F1-Prozentpunkte). Clipping allein im neuen Rezept ergibt −0,61 Punkte; das bedingte 95%-Intervall umfasst null. **Kein belegter Vorteil; der bisherige API-Standard bleibt ausgewählt.** Alle 27 Nachweise und die 2000 Gruppen-Bootstrap-Ziehungen wurden separat nachgerechnet. Keine erneute Abschlusstest-Auswertung.

**Clipping-Vergleich abgeschlossen:** [30 vollständige Paare / 60 verschiedene Fits](reports/clipping_control/README.md), darunter sieben neue Ohne-Clipping-Gegenläufe und 53 exakt passende vorhandene Fits. Innerhalb jedes Paars unterscheiden sich ausschließlich die Clipping-Einstellungen. Im mittleren DE/EN-OOF-Hauptwert ergibt mit minus ohne Clipping beim bisherigen Rezept **+0,32 F1-Prozentpunkte [−2,13; +2,61]**, beim neuen Rezept **−0,61 [−3,43; +1,75]**. Beide bedingten 95%-Intervalle umfassen null: **kein robuster positiver Qualitätsnachweis für Clipping, kein Modellwechsel.** Alle 60 Fits und beide Gruppen-Bootstrap-Auswertungen sind unabhängig nachgerechnet. [Nachweise in MLflow · Experiment 5](https://aquarium-markers-messaging-specialists.trycloudflare.com/#/experiments/5).

**Öffentliche Anwendung:** [Live-Demo auf dem QNN-Tower](https://sept-struggle-items-quest.trycloudflare.com/) mit MiniLM auf der CPU. Die Demo ist erreichbar, solange der Tower und sein Cloudflare-Tunnel laufen. [MLflow ist öffentlich erreichbar](docs/mlflow-presentation.md) und zeigt direkt die lokale Originalinstanz. Kostenloses Hosting ohne Tower ist eine separate, noch offene
Bereitstellungsaufgabe; eine GitHub-Seite allein führt das Modell nicht aus.
[Hostingstand und kostenfreie Optionen](docs/public-hosting.md).

## Was daraus folgt

Qwen LoRA erzielt die höchste Übereinstimmung im gleichgewichteten DE/EN-Hauptwert. Die gepaarte 95%-Bootstrapspanne der Differenz zu Qwen Zero liegt bei [0,0070; 0,0826], bedingt auf diesen Quellenbestand und die festen Referenzlabels. Das ist kein Nachweis von 95% Genauigkeit. Auf Japanisch liegt LoRA geringfügig unter Zero-Shot; MiniLMs Verbesserung gilt ebenfalls nicht für jede Sprache.

Das angepasste MiniLM benötigt hier etwa 3,66 statt 184,26 warme ms/Artikel und rund 241 statt 7699 MiB. Diese Größen enthalten eigenständig benötigte Basisgewichte und Adapter. Zeiten enthalten Tokenisierung, Transfer, gesamten Kontext und Aggregation; Modellladen und URL-Abruf sind ausgenommen. GPU: RTX 5060 Ti, Batch 1.

Die Trainingsmenge 240 ist kein belegtes Optimum: die kleine Mengenkurve war nicht gesättigt. 3000 war eine Obergrenze, 6000 bleibt spätere Forschung. Ein einzelnes Archiv, begrenzte direkte Zitate, maximal 20000 Zeichen/4096 Qwen-Artikeltokens, unvollständige Erkennung semantischer Verbindungen und mögliche Vortrainingsüberschneidungen begrenzen die Übertragbarkeit. Die projektseitige Prüfung ist dokumentiert; eine zusätzliche verblindete Doppelannotation mit gemessener Annotatorenübereinstimmung wurde nicht protokolliert.

## Daten und Testsperre

Train: DE78/EN71/JA91 nach zwei Lesedurchgängen, Rechte- und Ereignisprüfung. Im frischen Test-Quellenrahmen wurden 856 Artikel erhoben und jeweils zweimal vollständig gelesen. 41 Klassenabweichungen wurden vor Modellvorhersagen begründet; beide Originalprüfungen bleiben erhalten. Vier weiterhin unauflösbare Annotationen sowie offene Rechte, Quellformprobleme und geschützte Ereignisverbindungen sind dokumentiert ausgeschlossen. Ausschlussgründe können sich überlappen. Ganze Gruppen werden gemeinsam behandelt.

691 Fälle in 658 beobachteten Gruppen bleiben nach vorab festgelegter Quellenreihenfolge und Sprachobergrenze. Die englische 1500-Seiten-Stichprobenquelle war erschöpft; dies bedeutet nicht, dass es weltweit zu wenige englische Nachrichten gibt. Quellenverluste und Sprach-/Klassenhäufigkeiten stehen im [Test-Manifest](reports/next_stage/final-test-v1/test-manifest.json). Keine Klassenbalance, Textumstellungen, Duplikate oder synthetischen Testfälle. Alle 856 Rohfälle bleiben dauerhaft Test-reserviert.

Vier Kandidaten × 691 erfolgreiche gespeicherte Testvorhersagen, kein erneuter Testdurchlauf zur Zeitmessung und keine nachträgliche Optimierung. Warmups nutzen nur Train. Unsicherheit und Fehleranalyse verwenden dieselben gespeicherten Vorhersagen. Die historischen acht Schutzdateien, alten Berichte und MLflow-Läufe bleiben erhalten; v1–v5 und Vollartikelwerte werden nicht zu einer Fortschrittskurve verbunden.

## Run locally

The API default is the CPU demo: the full-article MiniLM fine-tune (`article_minilm_v1`) when `models/next_stage/final/minilm128` is on disk. On the frozen test its equal-weight DE/EN macro-F1 is **0.5928** (DE 0.4734, EN 0.7122, JA 0.5655). It encodes every 128-token chunk, averages those vectors, and scores `negative`, `neutral`, and `positive` with a linear head. It does not generate text. The process keeps the loaded weights in memory.

Qwen3-4B-Instruct-2507 + LoRA (`article_qwen_lora_v1`) remains the research-selected model (DE/EN macro-F1 **0.8218** on the same test). It needs the local CUDA weights. Request it with `?model=article_qwen_lora_v1` or `SENTIMENT_MODEL=article_qwen_lora_v1`. `SENTIMENT_MODEL=serving` restores `models/serving_selected.json`. `SENTIMENT_ARTIFACT` still selects one artifact directory. If the MiniLM folder is missing and that serving file exists, the API keeps the serving file, so an existing GPU checkout does not switch until the MiniLM artifact is copied in.

Python 3.11, from the repository root. Install PyTorch from the CPU index on a laptop. Do not add that CPU build to `requirements.txt`; the training machine keeps its CUDA install.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
py -3.11 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Linux or macOS, create the environment with `python3.11 -m venv .venv`, activate it with `source .venv/bin/activate`, then run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Open http://127.0.0.1:8000/ . Startup does not train and does not download weights. Use one worker so the model is not loaded twice.

Weights are gitignored. Copy `models/next_stage/final/minilm128` (encoder, tokenizer, `head.pt`, `artifact.json`) from the machine that trained it. If neither that folder nor a serving-selection file is present, the API can load the pinned base encoder from `models/minilm_base` and score it against three class prototypes. That fallback is not the evaluated fine-tune. The page says so. Download it only when you need a classifier before the project weights are copied:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', local_dir='models/minilm_base', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'])"
```

```bash
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"Das Unternehmen meldet einen Gewinneinbruch."}'
```

Exactly one of `text` or `url`. Optional query aliases include `article_frozen_v1`, `article_minilm_v1`, `article_qwen_zero_v1`, `article_qwen_lora_v1`, and `article_qwen_lora_optimizer_v1`. Historical models stay selectable. `/predict` still returns `label`, three normalized `scores`, the actual `model_version`, `input_policy`, and a URL excerpt. It also returns `model_id`, `model_name`, `model_role`, `model_note`, `latency_ms` (model time only), a `language` guess (`de` / `en` / `ja` / `und`), and `published_comparison` with the frozen 0.5928 and 0.8218 scores. Scores are not calibrated. `/analyze` adds sentence labels with the original offsets, at most 80 sentences, and `influence` (that sentence’s highest class score). Colours are extra predictions, not causal word explanations.

A `.txt` upload fills the text box. A `.csv` upload scores up to eight rows in the browser, one `/predict` call per row. Use a column named `text`, or the first column.

Full-article Qwen rejects more than 4096 article tokens and does not cut the middle. MiniLM averages every 128-token chunk. The base-encoder fallback uses the same chunk length. Historical Qwen keeps its 3072-token head-and-tail rule, and historical MiniLM profiles keep their own aggregation.

On the recorded RTX 5060 Ti comparison, warm MiniLM inference was 3.66 ms/article with loading excluded. On this CPU-only check (PyTorch 2.16 CPU, 4 threads, model already loaded), `/predict` reported a median model time of 7.2 ms for a one-sentence German item, 63 ms for a 564-word article, and 190 ms for an 1,880-word article. Those timings use the pinned base encoder because the fine-tuned checkpoint is not in Git. The fine-tune adds a linear head on the same 128-token chunks, so its CPU cost should be close to this. It is a compute figure, not a new quality score.

Free hosting for the same CPU path is described in [deploy/README.md](deploy/README.md): the page on Vercel, the API in a Hugging Face Docker Space. That setup does not replace this local command or the research-selected Qwen LoRA model. A CPU retrain of the MiniLM artifact, for a machine that does not have the original weights, is in [docs/cpu-minilm-retrain.md](docs/cpu-minilm-retrain.md).

Modellunabhängiger URL-Abruf mit `full-article-v5`, ohne stille Zeichenkürzung. Private Adressen, Redirects, robots-Verbote und erkannte Login-/Sperrseiten bleiben blockiert. 422/403/502/503 und optionale `X-Article-Error`-Diagnosen bleiben erhalten. Fehlerhafte/veränderte Verlagslayouts können weiterhin scheitern; Textpaste bleibt möglich.

## MLflow öffnen

**[Öffentliche Originalansicht · ohne lokale Installation](https://aquarium-markers-messaging-specialists.trycloudflare.com/#/experiments)** · [Neuer Modelllauf](https://aquarium-markers-messaging-specialists.trycloudflare.com/#/experiments/3/runs/5230309ca351479980869ef61fc239f0) · [Umfang und Verfügbarkeit](docs/mlflow-presentation.md).

Die folgenden Links öffnen zusätzlich die lokale Originalinstanz:

- **[MLflow-Startseite](http://127.0.0.1:5000/)**.
- [32-Fit-Optimizer-Studie · Experiment 2](http://127.0.0.1:5000/#/experiments/2).
- **[Neuer Modelllauf · Optimizer-Kandidat](http://127.0.0.1:5000/#/experiments/3/runs/5230309ca351479980869ef61fc239f0)** · [alle Kandidatenläufe · Experiment 3](http://127.0.0.1:5000/#/experiments/3).

Diese Links öffnen die lokale MLflow-Instanz. `127.0.0.1` bezeichnet immer den
Rechner, auf dem der Browser läuft. GitHub hostet weder MLflow noch dessen lokale
Datenbank; auf einem anderen Gerät entsteht dadurch kein Zugriff auf den Tower.
Der oben verlinkte öffentliche Zugang leitet lesende Anfragen direkt an diese Originalinstanz weiter: gleiche Experimente, Laufkennungen, Zeiten, Parameter, Metriken und Artefakte. Es gibt keine separate Ergebnisdatenbank.

Ohne laufendes MLflow sind die [32-Fit-Nachweise](reports/optimizer_ablation/README.md)
und die [Modellkarte mit Trainingsnachweisen](reports/optimizer_candidate/README.md)
direkt auf GitHub lesbar. Sie enthalten Konfigurationen, Metriken, Hashes und
MLflow-Laufkennungen, keine öffentliche Live-Datenbank.

## Verifikation und Reproduktion

**212 Offline-Tests bestanden**; synthetische GPU-/HTTP-Prüfungen aller vier Modelle in DE/EN/JA, japanische Satzoffsets, Kontextgrenzen und Browserprüfung sind separat dokumentiert. Keine Testtexte wurden dafür erneut klassifiziert. Siehe [Prüfnachweis für Quellenkatalog und Reviewdarstellung](reports/data-review/verification-v1.json) und den [ursprünglichen Studien-Prüfnachweis](reports/next_stage/verification-final-v1.json).

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider
python -m src.next_stage_reproduce --name review-only
```

Der zweite Befehl prüft standardmäßig nur. Ein ausdrücklich gestarteter Reproduktionslauf verwendet einen eigenen Namensraum und neue MLflow-Kennungen. [Anleitung](docs/reproduce-full-article.md) beschreibt Gewichte, exakte Datenwiederherstellung, Fehler bei abweichendem Rendering und die Testsperre. Die Quellenattribution und alten Lizenzbeschränkungen bleiben erhalten.

## Team

Teofil Wetzel und Nick Fronius · AI Operations, Hochschule Heilbronn.
