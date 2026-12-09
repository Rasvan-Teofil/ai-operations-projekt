<!-- English draft for docs/languages/japanese.md (main @ d87f370). Replace the German original in place after review with Nick. Links are relative to docs/languages/. -->

# Japanese / 日本語

Japanese is part of the current project state on **main**. Application, data provenance,
measurements and tests are all on the same main branch.

## Task and data

Native Japanese full news articles are classified with the same rubric as
`negative`, `neutral` or `positive`. The label describes the reported
development for the main subject, not an emotional writing style.
The Japanese test texts are not translations of German or English articles.

- **Train: 91** Japanese articles; total train 240 (DE78/EN71/JA91).
- **Test: 300** Japanese articles; shared total test 691 (DE273/EN118/JA300).
- Japanese test: 167 negative, 65 neutral, 68 positive references.
- Source: Japanese Wikinews, fixed page revisions, text hashes and
  per-article rights/attribution records.
- References: **reviewed by the project team**, confirmed on 14 November 2026.
  [Review status and original AI-assisted annotation](../data/project-review.md).

## Measured results

| Method | Japanese macro-F1 |
|---|---:|
| Frozen MiniLM + trained head | 0.6257 |
| Own MiniLM fine-tuning | 0.5655 |
| Qwen with news rubric (zero-shot) | 0.8143 |
| Own Qwen LoRA, default chosen before test | 0.8132 |

Qwen LoRA was selected on the train-internal DE/EN primary metric. On
Japanese, zero-shot is slightly higher; we do not claim a LoRA gain
for every language. JA is a separately reported extension, not part of
the pre-registered DE/EN primary metric. No repeated test inference and no
post-hoc selection based on this table.

## Application and limits

Paste Japanese full text into the text field of the local application, or enter exactly
one publicly reachable article URL. No extra language selection
and no upstream translation. Output and API classes stay
`negative`, `neutral`, `positive`; the interface is in English.

For the demo there is a button **Negative · JA / 日本語**. It inserts a
self-written synthetic control sentence, not a test article:

> 強い地震で多数の住宅が倒壊し、住民が負傷した。

Meaning: in a strong earthquake many houses collapsed and residents
were injured. This sentence is part of neither train nor the measured test.

Maximum 20000 characters; for Qwen at most 4096 article tokens. Longer inputs
are rejected. Japanese sentence boundaries and original-text offsets were checked with
synthetic inputs. The measured article quality is not evidence
for the accuracy of every single sentence highlight.

The test archive is limited; rights exclusions, length limits, possible
pre-training overlap and possible reference errors limit generalisability.
Public hosting without the tower machine is not set up yet.

## Open the data directly

[91 Japanese train articles](../data/train-ja.md) ·
[300 Japanese test articles](../data/test-ja.md) ·
[All sources and versions](../data/README.md)

## Evidence on main

- [Full results report](../../reports/next_stage/comparison-v1.md)
- [Model cards](../../reports/next_stage/model-cards-v1.md)
- [Test manifest with language/class counts](../../reports/next_stage/final-test-v1/test-manifest.json)
- [Source provenance](../../reports/next_stage/final-test-v1/provenance.jsonl)
- [Licence inventory](../../licenses/inventory.json)
- [GPU/HTTP checks including JA and Unicode offsets](../../reports/next_stage/live-verification-v1.json)
- [Technical checks](../../reports/next_stage/verification-final-v1.json)
- [Reproduction](../reproduce-full-article.md)
