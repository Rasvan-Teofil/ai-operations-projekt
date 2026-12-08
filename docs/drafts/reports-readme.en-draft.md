<!-- English draft of reports/README.md, origin/main d87f370. Translate in place on main after Teo/Nick OK. -->

# Results Navigation

| Comparison group | Entry point | Data |
|---|---|---|
| Clipping controls completed | [clipping_control/README.md](clipping_control/README.md) | 30 complete pairs / 60 distinct fits; no robust clipping advantage, no test |
| Extended optimizer validation | [optimizer_validation/README.md](optimizer_validation/README.md) | 27 evaluations, three folds / three seeds, no test |
| New optimizer candidate | [optimizer_candidate/README.md](optimizer_candidate/README.md) | Fresh fit on 240 train articles; no independent quality evaluation |
| Optimizer ablation (exploratory) | [optimizer_ablation/README.md](optimizer_ablation/README.md) | 32 fits, existing train fold 0; no test |
| Current: full articles DE/EN/JA | [next_stage/comparison-v1.md](next_stage/comparison-v1.md) | 240 train, 691 fresh test |
| v5: matching LLM task/LoRA | [llm_adaptation_v5/comparison.md](llm_adaptation_v5/comparison.md) | 692 train, 227 titles/leads |
| v4: data volume | [expanded_news_v4/comparison.md](expanded_news_v4/comparison.md) | Own 227-item test |
| v3: first news pilot | [common_data_v3/comparison.md](common_data_v3/comparison.md) | Own 49-item test |
| SEntFiN: same external comparison | [local_llm/comparison.md](local_llm/comparison.md) | EN titles and DE translations |
| Earlier development | [development/development.md](development/development.md) | Own training folds |
| Original baseline | [model_comparison.md](model_comparison.md) | Historical financial sentence test |

Numbers from different groups are not a progress curve. Existing root files
belong to the original baseline and are kept as cited evidence.
New results go into a study folder with protocol, provenance, fixed
selection rules, run IDs, measurements and limitations. No raw texts or process logs.

The current state is complete on `main`. Japanese belongs to the full-article study
under `next_stage/`; [language details](../docs/languages/japanese.md). The first iteration
and the early MiniLM iteration are kept in the [main archive](../docs/archive/main-before-full-article/README.md)
with their original reports. Compare different test sets separately.
