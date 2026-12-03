<!--
English draft of main's reports/optimizer_candidate/model-card-v1.md (main @ d87f370, 26 Nov 2026).
Prepared on daily-refinement on 2026-12-03. Not yet applied to main.
To apply: copy over reports/optimizer_candidate/model-card-v1.md on main and delete this comment.
Relative links assume the file sits in reports/optimizer_candidate/.
Numbers copied unchanged; decimal commas changed to points.
-->
# Model card: article-qwen-lora-optimizer-v1

| Property | Value |
|---|---|
| Role | Separate exploratory candidate; existing API model stays default |
| Base | Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554 |
| Task | Full German, English and Japanese news articles: negative / neutral / positive |
| Data | Existing 240 train articles: DE 78, EN 71, JA 91 |
| Class references | Reviewed by the project on 14 Nov 2026; original annotation provenance kept |
| LoRA | Rank 8, alpha 16, dropout 0.05; q_proj and v_proj; fresh initialization |
| Optimization | AdamW, learning rate 0.00005, weight decay 0, clipping 1.0, no warmup |
| Training | Three epochs, accumulation 16 articles, 45 steps, seed 20261110 |
| Loss | Article-level A/B/C cross-entropy; inverse class weights from all 240 train articles only |
| Precision | BF16 base, FP32 adapter and AdamW states |
| Context | At most 4096 article tokens and 4608 tokens with prompt; no silent truncation |
| Checkpoint selection | Fixed last step; no quality check or selection during the fit |
| Adapter size | 2,949,120 parameters; about 11.3 MiB including adapter metadata |
| Independent quality score | Not yet measured |
| Final test | Not reused; earlier scores apply only to the old model |
| API alias | article_qwen_lora_optimizer_v1 |
| Local inference profile | models/optimizer_candidate/v1/profile |
| Local adapter | models/optimizer_candidate/v1/adapter |

The four parameters come from the [completed ablation](../optimizer_ablation/interpretation-v1.md).
Selection by the mean of both seeds; on a tie, the lower weight decay.
The new seed was fixed to 20261110 before the fit; the better single seed was not
picked on purpose. This additional selection rule is a later exploratory
decision and is not presented as part of the original confirmation study.

The 81 articles previously used for development now belong to training. The
earlier development scores must therefore neither be taken as independent quality
of this artifact nor be confirmed by re-evaluating the same cases.
Technical tests with a few synthetic texts check functionality, not classification
quality or calibration. No demonstrated quality gain over the existing API default.
Further quality checks need additional train-internal studies or a fresh
evaluation planned independently later.

Input rules, rubric, label order and the shared inference loader match the
frozen full-article application. The three scores come from a softmax over the
A/B/C logits; they are not calibrated probabilities. Sentence colours in the
application are additional predictions, not a causal explanation of the article class.

Weights stay local and share the same base weights; no extra copy of the base
model. Published reports contain methods, hashes, telemetry, synthetic examples
and run identifiers, no raw article texts. Source and data rights remain
traceable in the [source catalogue](../../docs/data/README.md).

## Extended recipe validation · 26 November 2026

The [paired 27-evaluation validation](../optimizer_validation/README.md) is
complete: three grouped train folds, three fixed seeds, three recipes;
21 new fits and six fits reused exactly. For each seed, all 240 articles are
predicted outside the fit. The results and 2000 paired group bootstrap draws
were recomputed independently.

| Recipe comparison | DE/EN OOF difference | Conditional 95% interval |
|---|---:|---:|
| New candidate minus existing recipe | −1.73 F1 percentage points | [−5.59; +1.03] |
| New recipe with minus without clipping | −0.61 F1 percentage points | [−3.43; +1.75] |

The existing recipe reaches 0.7483 as seed mean, the new one 0.7310, on the
DE/EN OOF value. Both differences are negative in all three seeds; the
intervals include zero. A positive advantage is therefore not shown; a general
degradation is not proven either.
The practical comparison criteria set in advance are not met.
The existing API default stays selected; this adapter stays an
exploratory candidate. Its weights and inference profile are unchanged.

These values rate the recipe on reused train data and are not an
independent quality score of this artifact trained on all 240 articles.
The earlier final test was not run again. The technical HTTP re-check in
DE/EN/JA still works; the default prediction is unchanged after switching adapters.
