<!-- English draft of docs/next-stage.md, PART 2 of 2: lines 149–277 (from "Begrenzte Versuche und Einfrieren" to the end), origin/main d87f370. Append after part 1 when translating in place on main after Teo/Nick OK. -->

## Limited Runs and Freezing

Machine-readable state: `reports/next_stage/protocol.json`. Fixed are the
rubric, the primary DE/EN mean, the threshold 0.005 and the limited procedure. Not
yet frozen are the data, concrete training/context recipes and final candidates.
This package runs no training function and does not claim one as finished.

1. Four core conditions on three shared train group folds: 12 evaluations.
2. One model family, two additional nested sizes: another 6.
3. At most one additional research question, two conditions: at most 6.
4. If needed, two finalists with one more seed: at most 6.
5. Full train fits, then one fresh shared test for four, at most
   five frozen candidates. No optimisation on this test.

That is 24–30 development evaluations; fits and technical checks are counted
separately. Smaller sizes are not skipped because of a good test score.
3,000 train articles is an upper limit; 6,000 stays deferred.
The planned 300 test texts per language guarantee neither rare classes nor
a resolution of 0.005. Natural distribution, class counts, group bootstrap
and annotation limitations are reported as well. Weak results are
valid results; 95 % and an LLM win are not required assumptions.

`src.next_stage_protocol` provides pure helper functions for the primary metric, selection and
full run identity. Comparison groups depend on phase, protocol,
inputs, annotations and split, not on the individual candidate artefact.
New MLflow runs stay in the existing experiment; the package writes no
runs. Historical results are not regenerated or overwritten. The report generators refuse the original report folders and write no metrics, tags or artefacts into existing MLflow runs; reproductions need their own output paths.

Transfer, cascade/distillation and stronger encoders first need a finding.
For transfer, start with one model family with controlled total size and
class distribution; do not use target-language labels for examples, selection or stopping.
Pilot cases already read stay marked as known development evidence.
Source, topic and time are possible language confounders.

Run `nvidia-smi` again before GPU work; no GPU, no training. Occupied GPU resources
are coordinated before an isolated capacity/measurement run. Use Python 3.12 and the
existing CUDA environment, never `requirements-transformer.txt`.

## Testing and Delivery

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider
```

The tests use synthetic texts and mocked models/transports. Live URL
smoke tests and GPU work are separate steps; a green offline test claims
neither current publisher accessibility nor article F1. A new default artefact
is chosen only after a frozen comparison and technical check. Website,
README, API metadata and licence inventory are updated together at that point.

Historical plans with mandatory human annotation or person-based
comparison are superseded. Their reports and source attribution are kept in the
[project archive](archive/project-history-through-v5.md). The current
phase follows the user decisions and this protocol; no presentation.

## First Source Checkpoint and Next Step

The metadata under `reports/next_stage/pilot/` documents 90 native texts
(30 DE, 30 EN, 30 JA), their exact v3 text hashes, two self-checks,
reference subjects, reasons, ambiguities and rights decisions.
Full texts and HTML responses stay in the ignored local data folder.
88/90 labels agree between the two passes. This is **self-consistency**,
not independent label accuracy. Two initially unresolved cases were resolved with an
explicit perspective; Hurricane Nate stays ambiguous.

Only 35 texts were judged compatible with respect to third-party passages:
17 DE, 5 EN, 13 JA. The five English ones contain no positive case.
A blanket release based on the Wikinews page licence would not be permissible; the
remaining 55 stay visible with their reasons. The stored time span between
checks includes other work and is not a measurement of active working time.

The pilot also revealed disruptive Japanese topic boxes, English
related-news items, hidden original-quote tooltips and German
comment links. `full-article-v4` fixes these observed cases. V3 texts and
annotations stay unchanged. Labels are not transferred automatically
to newly extracted texts.

For the separate second pilot, the following applies before annotation and model predictions:
100 more texts per language from the same frozen category pool,
excluding the 90 pages already checked and direct quotes of 80 characters or more
in DE/EN or 40 in JA. This is a conservative,
class-blind source rule for feasibility, not an automatic rights clearance.
The individual check is still required. The restricted source population
can shift topics and classes; later results must therefore not be
presented as accuracy on arbitrary news articles.


## Second Pilot and Frozen Development Set

The separate v4 pilot covers 300 articles (100 per language), each read twice
by Codex. 298 class labels stayed the same in the second pass. That
is self-consistency of the same AI annotator, not measured label accuracy.
25 articles have unresolved third-party text rights; one more English label
stays unresolved. The full check metadata is in
`reports/next_stage/pilot/checkpoint-300-v4.json`.

`full-article-v5` adds previously missing interview answers, table captions
and declared image alt texts in tables; "Weblinks" footers are
cut off. Nine texts change their hash. Five generally usable texts were
read twice again on their new hash. The four other changed texts
stay blocked because of open rights. Unchanged hashes explicitly inherit
the two earlier checks. V4 files are kept.

The original metadata field `published_at` wrongly contained the
page creation time. The new development set uses the
visible date of the pinned article revision; the old value is documented separately as
`page_created_at`. This confirms neither the event date nor the correctness
of the source dating. There is no temporal split on these values.

After additional language-version and event checks, 240
train articles remain: 78 DE, 71 EN and 91 JA. All classes are present in every language.
The conservative guard additionally covers all old Wikinews collections,
including earlier train pages. 385 lexically similar pairs were checked against their
identified events; 59 links connect identical or
closely related event series. The procedure does not prove complete
semantic non-overlap. Exclusions are logged traceably.

The planned upper limit of 3,000 is not a proven optimum. The first limited
full-text experiment uses the entire set that is now suitable; nested
learning curves test the size question. Small classes and a single, pre-restricted
source population limit how far the results generalise.

Before candidate predictions, `development-protocol-v1.json` fixes four core conditions
over three folds (12 evaluations), two smaller MiniLM train sizes on the same
dev folds (6) and MiniLM windows of 256 and 512 instead of 128 tokens (6). All
MiniLM conditions use the same mean of the chunk features and an
article header; the loss is applied at article level. Qwen processes the
whole text with an over-length error instead of silent truncation in the middle. A fresh
final test has not yet been collected or predicted.
