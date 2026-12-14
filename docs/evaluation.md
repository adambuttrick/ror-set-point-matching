# Evaluation

This document tells how to evaluate a matcher on the labeled splits of the dataset, and gives the results of the released models. The code is in `src/ror_set_point/evaluation/`.

| Module | Content |
|---|---|
| `score.py` | Exact match, precision and recall of answer files, with paired tests and intervals |
| `recall.py` | The recall of candidate lists |
| `errors.py` | Recall by class of gold link, and wrong links by class |
| `stats.py` | The exact McNemar test, the minimum detectable effect and bootstrap intervals |
| `groups.py` | Record groups of the held-out institutions, for `score.py --record-group` and `recall.py --record-group` |

## Fast matcher

The [test table](#test-splits) includes the published `ror-set-point-fast` v1 model for each split and source. That published bundle uses one strict-mode set of weights for all tests, whereas Phase 5 training also supports `MODE=full` for non-unseen deployments. The full matcher uses different weights for the unseen test.

Use the [strict comparison](institution-suite.md) to compare both matchers with the same retriever and training exclusions. Download the [CSV](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) for results by source, script and label type.

The [validation job](jobs.md#check-the-fast-matcher) checks counts and measures speed. It uses no test strings. The [final evaluation](institution-suite.md#reproduction) requires an explicit option. It writes aggregate scores only.

## Measures

| Measure | Definition |
|---|---|
| Exact match | The share of strings whose answer is exactly the set of gold records |
| Precision | Correct named links / all named links, over all strings (micro average) |
| Recall | Correct named links / all gold links, over all strings (micro average) |
| Known and new | A record is known when a string of the train split names it, and new when no string does. Recall splits by the gold record, and precision by the named record |
| Latin and non-Latin | A string is non-Latin when fewer than half of its letters are Latin |
| NIL answered | The share of strings that name no record but get an answer |

All measures require exact ROR IDs. The scripts replace each withdrawn gold record with its successor. They drop labels that have no successor.

Exact match counts a string as correct only when the matcher finds the complete set. Use precision to measure incorrect assignments. Use recall to measure missed links.

## Evaluation splits

| Split | Strings | What it measures |
|---|---:|---|
| `affiliations` validation | 1,947 | Strings from Crossref and OpenAlex, about one third non-Latin |
| `affiliations` test | 1,947 | The same, for the final result |
| `affiliations_crossref`, `affiliations_openalex`, `affiliations_openalex_non_latin` | 447, 751, 749 (test) | The rows of `affiliations` for one source each, with the same splits and ids |
| `affiliations_unseen_institutions` validation | 1,914 | Institutions that the train split does not name. It holds all 272 links to CNRS |
| `affiliations_unseen_institutions` test | 1,957 | The same, for the final result. It has no CNRS strings |
| `datacite` test | 3,000 | Strings from DataCite metadata |
| `openalex_sample` test | 40,000 | Two random samples of OpenAlex strings (v1 and v2), the test samples of openalex-affiliation-matcher |

## Rules

- Exclude each protocol's validation and test strings from training. The build steps exclude validation strings via `--eval` and test strings via `--exclude-texts`. See [which splits each model can score](#use-of-the-test-splits).
- Use validation to select models and thresholds. Reserve the tests for the final evaluation. Report any repeated evaluations. Treat the unseen test scores here as repeat measurements.
- When scoring against older models or runs that did not strip a test split at build time, pass `--exclude-equal-to` with all training files. `score.py` applies that exclusion to `--record-group`, `--paired` and `--bootstrap`.
- The per-source configs hold the same strings as `affiliations`. Do not combine them with `affiliations`.
- `affiliations_unseen_institutions` uses the same strings as `affiliations` train and `openalex_sample` train. A model that trained on those two splits saw the held-out institutions. For such a model, do not use `affiliations_unseen_institutions`.
- On `affiliations_unseen_institutions`, every nonempty label set contains a held-out record. A `known` link can occur only in a string with several records. A `new` link can also occur alone. Compare micro and macro recall with `--record-group held_out.txt`. For validation, use `errors.py` to group strings by the number of records.

## Score answer files

Answer files have one `{id, ror_ids}` row per string. The `id` identifies the dataset row. The script also accepts OpenAlex IDs (`{id, ids}`). A string with no row has an empty answer.

```
U=dataset/data/affiliations_unseen_institutions
uv run python -m ror_set_point.evaluation.score --gold $U/test.jsonl --records dataset/data/ror_records \
    --train $U/train.jsonl --system baseline baseline/evaluation/predictions/unseen_test.jsonl \
    --system "set model" set_model/predictions/unseen_test.jsonl --paired --bootstrap 2000
```

| Option | Effect |
|---|---|
| `--system NAME FILE` | One system. Give the option once for each system. Missing or extra ids are reported as warnings |
| `--train FILE ...` | Adds columns for known and new records. The script resolves withdrawn IDs. It accepts `ror_ids`, `judgments` with `p >= 0.5`, retriever `pos_all` or `pos`, and set model `c, y` with `y >= 0.5`. For the strict split, use `$U/train.jsonl` or the filtered training files. These are `retriever_data/train.jsonl.gz` or both `set_data/stage1.jsonl.gz` and `set_data/stage2.jsonl.gz` |
| `--exclude-equal-to FILE ...` | Adds a block without the strings equal to a string of these files (fields `text`, `s` or `q`), and applies the exclusion to `--record-group`, `--paired` and `--bootstrap` |
| `--drop-unresolved-gold` | Drops gold rows that have a label with no active or inactive successor, instead of dropping only the label |
| `--group-field FIELD` | Adds a block for each value of the field, for example `source` in `affiliations` |
| `--paired` | Compares each pair of systems with the exact McNemar test. It gives the strings that only A or only B gets right, the discordance psi, the minimum detectable effect (MDE with alpha 0.05 and power 0.8) and the p-value |
| `--bootstrap N` | Estimates 95% intervals for exact match, precision and recall. It resamples individual strings and groups of strings that share gold records. Add `--paired` to estimate the interval for B minus A by group |
| `--watch ROR_ID` | Gives the recall of one record apart |
| `--record-group NAME FILE` | Adds a table with micro recall, macro recall across records, and exact match for the records in the group |

The output is Markdown.

## Measure candidate recall

```
uv run python -m ror_set_point.evaluation.recall --gold $U/test.jsonl --records dataset/data/ror_records \
    --train $U/train.jsonl \
    --candidates retriever retriever/topk.jsonl.gz --set unseen_test --lexical
```

`--candidates` reads ranked lists (`{id, ids}`) or the candidate rows of `match candidates` (`{id, candidates}`), resolving withdrawn ROR IDs. A file with several sets, for example the `topk.jsonl.gz` of a training run, needs `--set`. For ranked lists, the script gives the recall at each cut in `--ks`. With `--lexical`, it also gives the lexical top 10, and each ranked list's top 32 with the lexical top 10 added, cut at `--cap` (default 42). `--exclude-equal-to` drops gold strings equal to a training string, and `--train` accepts multiple files (including teacher and synthetic files).

## Classify the errors

```
uv run python -m ror_set_point.evaluation.errors --gold $U/validation.jsonl --records dataset/data/ror_records \
    --train $U/train.jsonl --system baseline baseline/evaluation/predictions/unseen_validation.jsonl \
    --system "set model" set_model/predictions/unseen_validation.jsonl set_data/eval.jsonl.gz --set unseen_validation
```

The script groups gold links by the number of records, script, training status and ROR type. It also checks whether the string contains a name, only an acronym or neither.

A third file after the answers of a system gives its candidates. The misses of that system then split into "not a candidate" and "a candidate below the threshold".

For an incorrect link, the script first checks whether the string has any gold records. If it does, the script checks for a parent, child or other relationship. It counts unrelated links separately.

Use the error classes on validation splits only.

## Results

The tables give exact match, precision and recall in percent. Both matchers ran on one NVIDIA H200. The standard full matcher trained on more institutions than the fast matcher. The unseen test uses the [strict split](#use-of-the-test-splits) for both matchers.

| System | What it is |
|---|---|
| v3.0.0, local | The public parts of openalex-affiliation-matcher v3.0.0 include lexical and dense retrieval, the pair scorer and the chooser. It trained on some strings and institutions of `affiliations_unseen_institutions` |
| Baseline, unseen split | The design of v3.0.0, retrained on the train split of `affiliations_unseen_institutions` ([ror-set-point-pair-scorer-baseline](https://huggingface.co/adambuttrick/ror-set-point-pair-scorer-baseline)). Its pair scorer starts from the pair scorer of v3.0.0 and also trains on teacher pairs |
| Baseline, all | The same design, retrained on `affiliations` train and `openalex_sample` train (all institutions) |
| ror-set-point | The full matcher with standard weights. It trained on [StartLux judgments](training-1-data.md#step-4-ask-the-teacher) and the filtered Affiliations and OpenAlex training splits. The set model uses the [mention mask](training-4-set-model.md#the-mention-mask) |
| ror-set-point, unseen split | The full matcher with strict weights. Training excluded positive labels for 1,255 institutions and all evaluation strings |
| ror-set-point-fast | The [fast matcher](training-5-fast.md) with the same strict exclusions. It ranks the candidates and reviews a short list |

The repository of the baseline holds the answers of v3.0.0 and of "Baseline, all" (`comparison/`).

### Test splits

| Split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` (baseline, all) | 1,947 | v3.0.0, local | 78.4 | 94.3 | 79.0 |
|  |  | Baseline | 86.1 | 96.1 | 88.1 |
|  |  | ror-set-point | 92.8 | 96.3 | 95.0 |
|  |  | ror-set-point-fast | 91.5 | 96.3 | 93.8 |
| `affiliations_crossref` | 447 | v3.0.0, local | 85.9 | 96.7 | 88.6 |
|  |  | Baseline | 91.7 | 97.9 | 93.9 |
|  |  | ror-set-point | 95.1 | 97.8 | 97.4 |
|  |  | ror-set-point-fast | 93.5 | 97.5 | 96.1 |
| `affiliations_openalex` | 751 | v3.0.0, local | 79.6 | 94.9 | 81.7 |
|  |  | Baseline | 87.5 | 96.4 | 90.3 |
|  |  | ror-set-point | 93.1 | 97.0 | 95.3 |
|  |  | ror-set-point-fast | 91.5 | 96.3 | 94.5 |
| `affiliations_openalex_non_latin` | 749 | v3.0.0, local | 72.6 | 91.0 | 68.3 |
|  |  | Baseline | 81.4 | 94.0 | 80.8 |
|  |  | ror-set-point | 91.2 | 94.4 | 92.9 |
|  |  | ror-set-point-fast | 90.4 | 95.2 | 91.1 |
| `affiliations_unseen_institutions` (baseline, unseen split) | 1,957 | v3.0.0, local | 77.0 | 95.9 | 80.0 |
|  |  | Baseline | 79.2 | 93.6 | 85.1 |
|  |  | ror-set-point, unseen split | 85.2 | 95.4 | 88.1 |
|  |  | ror-set-point-fast | 84.3 | 94.6 | 87.4 |
| `datacite` (baseline, all) | 3,000 | v3.0.0, local | 92.4 | 97.7 | 93.2 |
|  |  | Baseline | 91.9 | 95.1 | 95.6 |
|  |  | ror-set-point | 94.1 | 97.8 | 95.4 |
|  |  | ror-set-point-fast | 94.0 | 97.5 | 95.5 |
| `openalex_sample`, sample v1 (baseline, all) | 20,000 | v3.0.0, local | 81.6 | 95.3 | 83.2 |
|  |  | Baseline | 86.9 | 95.6 | 90.0 |
|  |  | ror-set-point | 91.2 | 96.1 | 93.8 |
|  |  | ror-set-point-fast | 90.9 | 96.1 | 93.2 |
| `openalex_sample`, sample v2 (baseline, all) | 20,000 | v3.0.0, local | 82.6 | 94.9 | 84.2 |
|  |  | Baseline | 88.0 | 95.2 | 91.5 |
|  |  | ror-set-point | 91.6 | 95.6 | 95.0 |
|  |  | ror-set-point-fast | 91.3 | 95.5 | 94.6 |
| `openalex_sample`, high-confidence labels (both samples) | 35,642 | v3.0.0, local | 86.8 | 96.3 | 88.4 |
|  |  | Baseline | 92.0 | 96.3 | 95.0 |
|  |  | ror-set-point | 95.4 | 97.0 | 97.9 |
|  |  | ror-set-point-fast | 95.1 | 97.0 | 97.5 |

### Paired comparisons

The next table compares the full matcher and the baseline on the same strings. The middle columns count strings where only one system gave the exact answer. The last column gives the 95% bootstrap interval for the difference in percentage points. Each resample keeps strings that share gold institutions together. See [precision differences](institution-suite.md#precision-differences) for the comparison between the full and fast matchers.

| Split | Only baseline is right | Only ror-set-point is right | Exact McNemar p | Cluster diff (95% CI) |
|---|---:|---:|---:|---|
| `affiliations` | 44 | 174 | 1.8 × 10⁻¹⁹ | +5.2 to +8.2 |
| `affiliations_unseen_institutions` (unseen split) | 74 | 193 | 2 × 10⁻¹³ | +3.6 to +8.3 |
| `datacite` | 50 | 116 | 3.2 × 10⁻⁷ | +1.3 to +3.0 |
| `openalex_sample` (both samples, 40,000 strings) | 953 | 2,548 | 8.4 × 10⁻¹⁶⁶ | +3.4 to +4.3 |

The McNemar p-values assume independent strings. The institution-cluster intervals resample connected components of shared gold records (1,500 clusters on `affiliations`, 801 on `affiliations_unseen_institutions`, 2,454 on `datacite` and 14,386 on `openalex_sample`). `affiliations_unseen_institutions` (`G_eff = 47.9`, largest cluster 12.9%) and `openalex_sample` (`G_eff = 8.1`, largest cluster 35.2%) have skewed cluster sizes. Neither interval shows the variation from another order of the candidates or from another training seed (see [Notes](#notes)).

We estimated 95% intervals on the `affiliations` test. We used 2,000 resamples for the full matcher and baseline and 5,000 for the fast matcher.

| System | Resample unit | Exact match | Precision | Recall |
|---|---|---|---|---|
| ror-set-point | Strings | 91.6 to 93.9 | 95.4 to 97.1 | 94.0 to 96.0 |
| ror-set-point | Institution clusters (1,500) | 91.7 to 94.0 | 95.4 to 97.2 | 94.1 to 96.0 |
| ror-set-point-fast | Institution clusters (1,500) | 90.2 to 92.9 | 95.4 to 97.1 | 92.5 to 95.0 |
| Baseline, all | Strings | 84.6 to 87.6 | 95.2 to 96.9 | 86.7 to 89.6 |
| Baseline, all | Institution clusters (1,500) | 84.5 to 87.8 | 95.1 to 96.9 | 86.6 to 89.6 |

### New institutions

The validation and test splits name 1,255 institutions absent from the training labels. `ror_set_point.evaluation.groups` writes the list. Use `score.py --record-group` to measure recall across links and across institutions. Exact match here counts only strings that name a held-out institution.

| Split | Links | Strings | System | Micro recall | Macro recall | Exact match |
|---|---:|---:|---|---:|---:|---:|
| test | 1,755 | 1,694 | Baseline, unseen split | 86.3 | 84.8 | 77.2 |
|  |  |  | ror-set-point, unseen split | 90.2 | 89.9 | 84.1 |
|  |  |  | ror-set-point-fast | 89.6 | 88.8 | 83.3 |
| validation | 1,844 | 1,654 | Baseline, unseen split | 84.9 |  | 72.8 |
|  |  |  | ror-set-point, unseen split | 87.6 | 89.2 | 79.7 |
|  |  |  | ror-set-point-fast | 86.8 | 89.2 | 80.1 |
| validation without the CNRS strings | 1,440 | 1,382 | Baseline, unseen split | 83.5 |  | 75.1 |
|  |  |  | ror-set-point, unseen split | 88.1 |  | 82.6 |

On unseen validation, the 87.6% held-out micro recall for `ror-set-point, unseen split` came from padded evaluation batches during training. With matched packed batches, the same model scores 87.15% held-out micro recall (see [unseen validation](institution-replay.md#unseen-validation)).

The validation split holds the 272 strings that name CNRS. Recall of their links to CNRS is 84.6 (230 of 272) for `ror-set-point, unseen split` and 93.8 for the baseline. The candidates hold 243 of these 272 links.

### Use of the test splits

The repository uses two distinct protocols in [the training job](../jobs/train.sh). The unseen-institutions split moves rows out of the ordinary training pool. A checkpoint trained on that pool cannot give an unseen-institutions result.

| Mode | Human training sources | Validation exclusions | Test exclusions |
|---|---|---|---|
| `full` | Affiliations and OpenAlex training | Affiliations | Affiliations, DataCite, OpenAlex |
| `unseen` | Unseen-institutions training | Affiliations and unseen institutions | All four, including unseen institutions |

The full-mode human training file contains 1,947 of the 1,957 unseen test strings with their labels. The other ten match strings in the three ordinary tests after normalization, so the full training build excluded them. The published [fast matcher](training-5-fast.md) v1 release uses the strict protocol, while custom Phase 5 builds with `MODE=full` are evaluated only on `affiliations/validation` and the three ordinary test splits. The strict audit found no matching evaluation strings and no held-out positives. All 1,255 held-out records remain available as candidates.

### Notes

- Within each protocol, no eligible test string is equal to a training string after normalization. The full-mode build removed 126 teacher strings, 217 labeled strings and 8 synthetic strings that matched evaluation strings.
- Of the 3,000 `datacite` strings, 2,139 (71%) are equal, after normalization, to a name, acronym, alias or label of their only gold record. On these strings, exact match is 95.7 for ror-set-point and 94.2 for the baseline. On the other 861 strings, exact match is 90.1 for ror-set-point and 85.9 for the baseline.
- v3.0.0 and the baseline used the whole OpenAlex non-Latin file, with its test rows, for some design choices. Their scores on the non-Latin rows of `affiliations` test can be high for that reason.
- The order of candidates, numerical precision and training seed can affect scores. The intervals describe the fixed models and candidate lists used for each comparison.

### Validation splits

The full matcher used padded batches in this validation table. The fast matcher used packed batches. This can change scores near a cutoff. See [unseen validation](institution-replay.md#unseen-validation) for both matchers with packed batches.

| Split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` | 1,947 | Baseline, unseen split | 85.7 | 94.7 | 87.4 |
|  |  | ror-set-point, unseen split | 91.8 | 96.3 | 93.3 |
|  |  | ror-set-point | 92.8 | 96.0 | 95.0 |
| `affiliations_crossref` | 449 | Baseline, unseen split | 92.0 | 97.7 | 92.7 |
|  |  | ror-set-point | 95.5 | 98.1 | 96.0 |
| `affiliations_openalex` | 748 | Baseline, unseen split | 88.5 | 94.3 | 92.1 |
|  |  | ror-set-point | 92.2 | 95.3 | 95.7 |
| `affiliations_openalex_non_latin` | 750 | Baseline, unseen split | 79.1 | 92.4 | 77.3 |
|  |  | ror-set-point | 91.7 | 95.0 | 93.5 |
| `affiliations_unseen_institutions` | 1,914 | Baseline, unseen split | 75.0 | 94.8 | 84.8 |
|  |  | ror-set-point, unseen split | 81.1 | 96.8 | 87.3 |
|  |  | ror-set-point-fast | 81.7 | 96.7 | 87.4 |

The `affiliations_unseen_institutions` validation split holds 272 links to CNRS. Most of these strings name CNRS only with its acronym, inside the name of a laboratory.

### Where ror-set-point errs

This table covers the strict full model on unseen validation. After we excluded CNRS strings, 1,642 strings and 2,306 links remained.

| Gold links | Links | Recall | Misses |
|---|---:|---:|---:|
| Named by a name of the record | 1,499 | 93.7 | 94 |
| Named by an acronym only | 147 | 80.3 | 29 |
| Named in another form (translated or short) | 660 | 73.6 | 174 |
| In strings that name one record | 784 | 94.1 | 46 |
| In strings that name several records | 1,522 | 83.5 | 251 |
| In non-Latin strings | 362 | 82.0 | 65 |

Of the 297 links that the held-out run misses, 38 are not among the candidates. The set model scores the other 259 below the threshold. The set model accounts for most of these errors.

## Reproduce the results

Follow the [strict evaluation procedure](institution-suite.md#reproduction) for the fast matcher and the strict full matcher.

The standard full model repository contains four answer files in `evaluation/predictions/<set>.jsonl`.

| Name | Split |
|---|---|
| `affiliations_validation` | `affiliations` validation |
| `affiliations_test` | `affiliations` test |
| `datacite_test` | `datacite` test |
| `openalex_sample_test` | `openalex_sample` test |

The repository of the baseline holds the answers of "Baseline, all" on `affiliations_test`, `datacite_test` and `openalex_sample_test` (`comparison/all_institutions/<set>.jsonl`), and of "Baseline, unseen split" in `evaluation/predictions/`. Its rows have OpenAlex institution IDs (`{id, ids}`). `score.py` changes them to ROR IDs with the records folder.

Run the standard full model on the Affiliations test split with this command.

```
uv run python -m ror_set_point.inference.match run --input dataset/data/affiliations/test.jsonl \
    --records dataset/data/ror_records --retriever adambuttrick/ror-set-point-retriever-e5-base \
    --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --device cuda --workers 16 \
    --out affiliations_test.jsonl
```

The repository of the released set model also holds these candidates (`evaluation/candidates/<set>.jsonl.gz`). Give them to `match answer` to answer the same lists again. On other hardware, a small number of answers can change.

To compare the published answers, download both files and score them together.

```
hf download adambuttrick/ror-set-point-set-model-mmbert-base-mask --include "evaluation/predictions/*" \
    --local-dir set_model_released
hf download adambuttrick/ror-set-point-pair-scorer-baseline --include "comparison/all_institutions/*" \
    --local-dir baseline
uv run python -m ror_set_point.evaluation.score --gold dataset/data/affiliations/test.jsonl \
    --records dataset/data/ror_records --group-field source \
    --system baseline baseline/comparison/all_institutions/affiliations_test.jsonl \
    --system "set model" set_model_released/evaluation/predictions/affiliations_test.jsonl --paired --bootstrap 2000
```

The result is the `affiliations` row above. The baseline has 86.1 / 96.1 / 88.1, and the set model has 92.8 / 96.3 / 95.0. The paired test gives 44 against 174 (MDE 2.2 points, 95% interval from the institution bootstrap +5.2 to +8.2 points).
