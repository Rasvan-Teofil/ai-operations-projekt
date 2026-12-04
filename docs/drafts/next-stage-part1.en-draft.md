<!-- English draft of docs/next-stage.md, PART 1 of 2: lines 1–148 (status note, rubric, pilot and rights, full article and application), origin/main d87f370. Part 2 (from "Begrenzte Versuche und Einfrieren") follows. Translate in place on main after Teo/Nick OK. -->

> Final status 11 November 2026: 27 development evaluations and four full train fits completed. Fresh test: 691 articles (DE 273 / EN 118 / JA 300). The Qwen LoRA variant chosen before the test is now the local default. [Results report](../reports/next_stage/comparison-v1.md), [model cards](../reports/next_stage/model-cards-v1.md), [reproduction](reproduce-full-article.md). The planning/checkpoint sections below are kept as phase history; open wording there describes the state at that time.

# Next Stage: Full Articles and Robust Comparison Groups

Status: 11 November 2026. Joint group project; `second-path` and
`article-sentiment-second-path` remain technical identifiers. Both source pilots
were checked twice. 240 suitable full texts form the frozen train set.
The 24 defined development evaluations are running; the fresh final test
is collected only after the candidates are fixed.

## Labelling rule · outcome-rubric-v1

A text gets one label for the **main reported development for the
central reference subject**. This is not an overall rating of all actors
and not a customer-specific PR rating of an arbitrarily chosen company.
The reference subject is written down before labelling.

| Label | Rule |
|---|---|
| negative | Documented harm, loss, deterioration, failure, or a concretely documented serious threat or worsened outlook. A merely mentioned abstract possibility is not enough. |
| neutral | No documented directional development: dates, descriptions and routine announcements; also genuinely balanced opposing developments without a dominant reference subject. |
| positive | Documented gain, success, recovery, rescue or improvement for the central reference subject. A hoped-for improvement that has not happened yet is not enough on its own. |

Negations, attributions and expectations are part of the content: "no loss" is
not automatically a gain; a quoted expectation of success is not a documented
success. An achieved reopening can be the main development even though the
article explains earlier damage. An election win is positive for the central
winner; a text about the consequences for the loser can be negative.
Sober style and urgency do not determine sentiment.

Mixed or hard-to-understand cases stay visible. Neutral is not an
uncertainty label. If ambiguity remains: justify the dominant reference,
mark the ambiguity and report sensitivity separately. Where no reliable
three-class reference label is possible, do not invent a seemingly certain value;
document the case, the reason and the excluded coverage. No later
removal because of poor model predictions.

The assistant reads the exact full text and annotates it itself. The second
self-review is done without candidate predictions; changes to label or reference
need a resolution note. Provenance stays **AI-labelled · Codex-reviewed**.
Both passes come from one AI annotator and are not independent
verification. An unknown exact model revision is recorded as `unavailable`.
Sentence labels are a separate task; sentence colours do not explain words
causally and are not evidence of article-level quality.

## Pilot and rights

First 30, then about 100 native full texts in total per language DE/EN/JA.
These cases are development data. Unresolvable annotations are kept as `unresolved` and block regular intake; they are neither removed nor reinterpreted as neutral. Japanese remains the preferred extension;
missing rights, volume or class coverage do not block DE/EN. Pilot time,
rights losses, topics, classes, publication periods, character and token lengths
are measured before a larger volume is fixed.

`python -m src.next_stage schema` provides the JSONL schemas. `ArticleRecord`
contains the text and its exact SHA-256, stable document ID, revision, source and
history URL, attribution, timestamps, text licence and evidence of review, third-party passage check,
transformation, and reviewed event and related document IDs.
`AnnotationRecord` contains no raw texts, but the same text hash, rubric and
annotation version, reference subject, justification and ambiguity per pass.
New annotation metadata stays CC0 as far as project rights allow; this does not change
the licence of the original text.

Store local working files under `data/next_stage/pilot/` (ignored). No
real pilot dataset is checked in as an example with invented results.
The synthetic structures in `tests/test_article_pilot.py` show the format.

```bash
source .venv/bin/activate
python -m src.next_stage schema
# Only after actual collection and annotation:
python -m src.next_stage audit \
  --articles data/next_stage/pilot/articles.jsonl \
  --annotations data/next_stage/pilot/annotations.jsonl
# Only existing local tokenizers; CPU, no downloads and no model weights:
python -m src.next_stage profile \
  --articles data/next_stage/pilot/articles.jsonl \
  --tokenizer models/expanded_news_v4/final/minilm_bf16_news_v4/tokenizer
python -m src.next_stage profile \
  --articles data/next_stage/pilot/articles.jsonl \
  --tokenizer models/local_llm/weights
```

`audit` prints JSON to stdout and returns exit code 2 if items are open.
Without annotations, the sources are checked and `annotations_pending` is reported.
No files are changed. Missing known historical val/test
files block intake instead of faking a complete overlap check.
The checked files and their hashes are listed in the result.

The check links stable page IDs, exact texts/titles, shared
original sources and explicit event links transitively, including across historical
test rows. Its limits matter: semantic near-duplicates and undetected
translations/events are **not fully detected** this way.
This check must be extended before a real split; `ready_for_development_intake`
is not a release for a final test. The tool writes no splits. Changed protected files are detected against their frozen manifest hashes.

Rights review of 10 November 2026:

- German Wikinews states CC BY 2.5; English distinguishes publication periods.
  [DE rules](https://de.wikinews.org/wiki/Wikinews:Lizenzbestimmungen),
  [EN rules](https://en.wikinews.org/wiki/Wikinews:Copyright).
- For JA, older CC BY 2.5-or-later statements sit next to current
  CC BY 4.0 notices. Check the exact revision and its parts before use;
  do not carry over the EN date rule.
  [JA project description](https://ja.wikinews.org/wiki/ウィキニュース:ウィキニュースについて),
  [JA licence notice](https://ja.wikinews.org/wiki/MediaWiki:Copyrightwarning).
- Wikinews is a historical archive, not a guaranteed new news feed.
  The earlier local API observation `readonly=false` is kept and is
  not reinterpreted as a current availability guarantee.
  [Wikimedia closure ticket](https://phabricator.wikimedia.org/T421796).
- Kenpache/PhraseBank stay outside the publication-oriented pool.
  SENTiVENT's annotation permission explicitly does not cover publisher articles across the board.
  GerNTSA is still only a candidate with unclear original text scope.
  The historical evidence in `licenses/` stays unchanged.

The review is a documented project selection, not a blanket rights guarantee.
Full texts require a new content/rights review and annotation even for pages
already known; old lead labels are not carried over automatically.

## Full articles and application

`full-article-v5` extracts the visible paragraphs of an article body in order,
including subheadings. Supported structures are `articleBody`,
`article`, `.mw-parser-output`, `main` and simple body layouts. Hidden content,
navigation and forms are removed. Known access/login pages are
rejected; this is no guarantee against every possible error page.
Paragraphs are not shortened to a lead. Inline quotes stay content and
need a separate rights review during data collection.

All models get the same extraction version for URL inputs. Historical
lead/extraction functions are kept for reproductions. The API also returns
`input_policy`; model versions stay unchanged. New live URL
outputs are not a repetition of old benchmarks because of the changed preprocessing.
A new comparison must freeze the extraction hash as well.

The limit stays at 20,000 characters: longer articles are rejected, not truncated.
The existing Qwen article policy drops the middle part above 3,072 tokens;
MiniLM averages chunks. Both stay visible as model limits and are not yet
an adequate full-article method. The CPU profiler measures token lengths, chunk count
and the computed share of retained tokens. Prompt/few-shot overhead and a
GPU capacity check follow separately before the concrete recipes are frozen.

HTTP contracts stay 422 (invalid/not extractable), 403 (robots disallow),
502 (upstream/transport error) and 503 (model/overload). An upstream 403
stays API 502 but gets `X-Article-Error: upstream_forbidden`. DNS, timeout,
redirect and extraction have distinct identifiers. The UI offers text paste
and keeps URL, text and model selection. DNS pinning, private address blocking,
robots check and redirect ban stay in place.
