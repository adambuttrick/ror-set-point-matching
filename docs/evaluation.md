# Evaluation

This document tells how to evaluate a matcher on the labeled splits of the dataset, and gives the results of the released models. The code is in `src/ror_set_point/evaluation/`.

| Module | Content |
|---|---|
| `score.py` | Exact match, precision and recall of answer files, with paired tests and intervals |
| `recall.py` | The recall of candidate lists |
| `errors.py` | Recall by class of gold link, and wrong links by class |
| `stats.py` | The exact McNemar test, the minimum detectable effect and bootstrap intervals |
| `groups.py` | Record groups of the held-out institutions, for `score.py --record-group` and `recall.py --record-group` |

## Measures

| Measure | Definition |
|---|---|
| Exact match | The share of strings whose answer is exactly the set of gold records |
| Precision | Correct named links / all named links, over all strings (micro average) |
| Recall | Correct named links / all gold links, over all strings (micro average) |
| Known and new | A record is known when a string of the train split names it, and new when no string does. Recall splits by the gold record, and precision by the named record |
| Latin and non-Latin | A string is non-Latin when fewer than half of its letters are Latin |
| NIL answered | The share of strings that name no record but get an answer |

All measures are strict over ROR IDs. The scripts resolve gold labels in the records folder: a withdrawn record goes to its successor, and a label with no successor is dropped.

Exact match is the main measure. The works of an institution come from the answers for all its strings. Thus a wrong or missing record in an answer is an error.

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

- Do not train on a validation or test split. Exclude all validation and test splits from training via `--exclude-texts` in the build steps.
- Make all choices (retriever, set model, mention mask, teacher, calibration) on the validation splits only. Score the test splits one time, at the end.
- When scoring against older models or runs that did not strip a test split at build time, pass `--exclude-equal-to` with all training files. `score.py` applies that exclusion to `--record-group`, `--paired` and `--bootstrap`.
- The per-source configs hold the same strings as `affiliations`. Do not combine them with `affiliations`.
- `affiliations_unseen_institutions` uses the same strings as `affiliations` train and `openalex_sample` train. A model that trained on those two splits saw the held-out institutions. For such a model, do not use `affiliations_unseen_institutions`.
- On `affiliations_unseen_institutions`, every `known` link comes from a multi-organization string (because non-NIL strings only enter the split by naming a held-out record), whereas `new` and held-out links include single-organization strings. Do not treat `R known` vs `R new` on this split as an equal comparison; use `--record-group held_out.txt` (both micro and macro recall) or stratify by string cardinality in `errors.py`.

## Score answer files

Answer files have one row for each string: `{id, ror_ids}`. The `id` is the `id` of the dataset row. Rows with OpenAlex IDs (`{id, ids}`) are also accepted. A string with no row has an empty answer.

```
U=dataset/data/affiliations_unseen_institutions
uv run python -m ror_set_point.evaluation.score --gold $U/test.jsonl --records dataset/data/ror_records \
    --train $U/train.jsonl --system baseline baseline/evaluation/predictions/unseen_test.jsonl \
    --system "set model" set_model/predictions/unseen_test.jsonl --paired --bootstrap 2000
```

| Option | Effect |
|---|---|
| `--system NAME FILE` | One system. Give the option once for each system. Missing or extra ids are reported as warnings |
| `--train FILE ...` | Adds the columns for known and new records (resolves withdrawn ids; reads `{ror_ids}`, `{judgments}` with `p >= 0.5`, retriever `{pos_all}`/`{pos}` and set-model `{c, y}` with `y >= 0.5`). For held-out models, pass `$U/train.jsonl` or the post-exclusion build files (`retriever_data/train.jsonl.gz` or `set_data/stage1.jsonl.gz` `set_data/stage2.jsonl.gz`), not the raw unfiltered teacher/synthetic files |
| `--exclude-equal-to FILE ...` | Adds a block without the strings equal to a string of these files (fields `text`, `s` or `q`), and applies the exclusion to `--record-group`, `--paired` and `--bootstrap` |
| `--drop-unresolved-gold` | Drops gold rows that have a label with no active or inactive successor, instead of dropping only the label |
| `--group-field FIELD` | Adds a block for each value of the field, for example `source` in `affiliations` |
| `--paired` | Compares each pair of systems with the exact McNemar test. It gives the strings that only A or only B gets right, the discordance psi, the minimum detectable effect (MDE; alpha 0.05, power 0.8) and the p-value |
| `--bootstrap N` | 95% percentile intervals for exact match, precision and recall: both string-level and institution-cluster (connected components of shared gold records), plus paired cluster intervals for B - A when `--paired` is set |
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

Each gold link gets these classes:

- the string names one record, or several;
- the string is Latin or non-Latin;
- the record is known or new;
- the ROR type of the record;
- how the string names the record: a name, an acronym only, or neither.

A third file after the answers of a system gives its candidates. The misses of that system then split into "not a candidate" and "a candidate below the threshold".

Each wrong named link goes into one of these classes: on a string that names no record, on a parent or child of a gold record, on another related record, or on an unrelated record.

Use the error classes on validation splits only.

## Results

The tables give exact match, precision and recall in percent. The answers of ror-set-point on the test splits come from `match run`, on one NVIDIA H200. The model repositories hold these answers (see [Reproduce the results](#reproduce-the-results)).

The systems are:

| System | What it is |
|---|---|
| v3.0.0, local | openalex-affiliation-matcher v3.0.0 with the parts anyone can run: lexical and dense candidates, the pair scorer and the chooser. It trained on some strings and institutions of `affiliations_unseen_institutions` |
| Baseline, unseen split | The design of v3.0.0, retrained on the train split of `affiliations_unseen_institutions` ([ror-set-point-pair-scorer-baseline](https://huggingface.co/adambuttrick/ror-set-point-pair-scorer-baseline)). Its pair scorer starts from the pair scorer of v3.0.0 and also trains on teacher pairs |
| Baseline, all | The same design, retrained on `affiliations` train and `openalex_sample` train (all institutions) |
| ror-set-point | The released retriever and set model. They learn from the StartLux judgments ([phase 1](training-1-data.md#step-4-ask-the-teacher)) and train on all labeled institutions (`affiliations` train and `openalex_sample` train), with all validation and test strings excluded. Stage 1 uses the mention mask ([phase 4](training-4-set-model.md#the-mention-mask)) |
| ror-set-point, unseen split | A held-out run trained by the same procedure without the 1,255 held-out institutions of `affiliations_unseen_institutions` (`--held-out` and `--strict`). No training row has a held-out institution as a positive |

The repository of the baseline holds the answers of v3.0.0 and of "Baseline, all" (`comparison/`).

### Test splits

| Split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` (baseline, all) | 1,947 | v3.0.0, local | 78.4 | 94.3 | 79.0 |
|  |  | Baseline | 86.1 | 96.1 | 88.1 |
|  |  | ror-set-point | 92.8 | 96.3 | 95.0 |
| `affiliations_crossref` | 447 | v3.0.0, local | 85.9 | 96.7 | 88.6 |
|  |  | Baseline | 91.7 | 97.9 | 93.9 |
|  |  | ror-set-point | 95.1 | 97.8 | 97.4 |
| `affiliations_openalex` | 751 | v3.0.0, local | 79.6 | 94.9 | 81.7 |
|  |  | Baseline | 87.5 | 96.4 | 90.3 |
|  |  | ror-set-point | 93.1 | 97.0 | 95.3 |
| `affiliations_openalex_non_latin` | 749 | v3.0.0, local | 72.6 | 91.0 | 68.3 |
|  |  | Baseline | 81.4 | 94.0 | 80.8 |
|  |  | ror-set-point | 91.2 | 94.4 | 92.9 |
| `affiliations_unseen_institutions` (baseline, unseen split) | 1,957 | v3.0.0, local | 77.0 | 95.9 | 80.0 |
|  |  | Baseline | 79.2 | 93.6 | 85.1 |
|  |  | ror-set-point, unseen split | 85.2 | 95.4 | 88.1 |
| `datacite` (baseline, all) | 3,000 | v3.0.0, local | 92.4 | 97.7 | 93.2 |
|  |  | Baseline | 91.9 | 95.1 | 95.6 |
|  |  | ror-set-point | 94.1 | 97.8 | 95.4 |
| `openalex_sample`, sample v1 (baseline, all) | 20,000 | v3.0.0, local | 81.6 | 95.3 | 83.2 |
|  |  | Baseline | 86.9 | 95.6 | 90.0 |
|  |  | ror-set-point | 91.2 | 96.1 | 93.8 |
| `openalex_sample`, sample v2 (baseline, all) | 20,000 | v3.0.0, local | 82.6 | 94.9 | 84.2 |
|  |  | Baseline | 88.0 | 95.2 | 91.5 |
|  |  | ror-set-point | 91.6 | 95.6 | 95.0 |
| `openalex_sample`, high-confidence labels (both samples) | 35,642 | v3.0.0, local | 86.8 | 96.3 | 88.4 |
|  |  | Baseline | 92.0 | 96.3 | 95.0 |
|  |  | ror-set-point | 95.4 | 97.0 | 97.9 |

Paired exact match against the baseline: the strings where only the baseline is right, the strings where only ror-set-point is right, the exact McNemar p-value, and the 95% institution-cluster bootstrap interval for the exact match difference (in percentage points):

| Split | Only baseline is right | Only ror-set-point is right | Exact McNemar p | Cluster diff (95% CI) |
|---|---:|---:|---:|---|
| `affiliations` | 44 | 174 | 1.8 × 10⁻¹⁹ | +5.2 to +8.2 |
| `affiliations_unseen_institutions` (unseen split) | 74 | 193 | 2 × 10⁻¹³ | +3.6 to +8.3 |
| `datacite` | 50 | 116 | 3.2 × 10⁻⁷ | +1.3 to +3.0 |
| `openalex_sample` (both samples, 40,000 strings) | 953 | 2,548 | 8.4 × 10⁻¹⁶⁶ | +3.4 to +4.3 |

The McNemar p-values assume independent strings. The institution-cluster intervals resample connected components of shared gold records (1,500 clusters on `affiliations`, 801 on `affiliations_unseen_institutions`, 2,454 on `datacite` and 14,386 on `openalex_sample`). `affiliations_unseen_institutions` (`G_eff = 47.9`, largest cluster 12.9%) and `openalex_sample` (`G_eff = 8.1`, largest cluster 35.2%) have skewed cluster sizes. Neither interval shows the variation from another order of the candidates or from another training seed (see [Notes](#notes)).

On `affiliations` test, the 95% bootstrap intervals (2,000 resamples) are:

| System | Resample unit | Exact match | Precision | Recall |
|---|---|---|---|---|
| ror-set-point | Strings | 91.6 to 93.9 | 95.4 to 97.1 | 94.0 to 96.0 |
| ror-set-point | Institution clusters (1,500) | 91.7 to 94.0 | 95.4 to 97.2 | 94.1 to 96.0 |
| Baseline, all | Strings | 84.6 to 87.6 | 95.2 to 96.9 | 86.7 to 89.6 |
| Baseline, all | Institution clusters (1,500) | 84.5 to 87.8 | 95.1 to 96.9 | 86.6 to 89.6 |

### New institutions

The validation and test splits of `affiliations_unseen_institutions` name 1,255 held-out institutions that no string of its train split names. `ror_set_point.evaluation.groups` writes the list, and `score.py --record-group` scores it. The table gives the micro recall, macro recall across records, and exact match of the strings that name one of these institutions:

| Split | Links | Strings | System | Micro recall | Macro recall | Exact match |
|---|---:|---:|---|---:|---:|---:|
| test | 1,755 | 1,694 | Baseline, unseen split | 86.3 | 84.8 | 77.2 |
|  |  |  | ror-set-point, unseen split | 90.2 | 89.9 | 84.1 |
| validation | 1,844 | 1,654 | Baseline, unseen split | 84.9 |  | 72.8 |
|  |  |  | ror-set-point, unseen split | 87.6 | 89.2 | 79.7 |
| validation without the CNRS strings | 1,440 | 1,382 | Baseline, unseen split | 83.5 |  | 75.1 |
|  |  |  | ror-set-point, unseen split | 88.1 |  | 82.6 |

The validation split holds the 272 strings that name CNRS. Recall of their links to CNRS is 84.6 (230 of 272) for `ror-set-point, unseen split` and 93.8 for the baseline. The candidates hold 243 of these 272 links.

### Use of the test splits

For the released models and the held-out run above, all validation and test splits were passed to `--exclude-texts` in the build steps and kept out of `--eval`. Every modeling and calibration choice came from the validation splits, and each test split was scored one time after training finished.

### Notes

- No test string is equal, after normalization, to a training string of the released models or of the held-out run. The build steps remove all such strings (126 teacher strings, 217 labeled strings and 8 synthetic strings for the released models).
- Of the 3,000 `datacite` strings, 2,139 (71%) are equal, after normalization, to a name, acronym, alias or label of their only gold record. On these strings, exact match is 95.7 for ror-set-point and 94.2 for the baseline. On the other 861 strings, exact match is 90.1 for ror-set-point and 85.9 for the baseline.
- v3.0.0 and the baseline used the whole OpenAlex non-Latin file, with its test rows, for some design choices. Their scores on the non-Latin rows of `affiliations` test can be high for that reason.
- The answers depend a little on the candidate lists. A search in another numeric precision, or another random order of the candidates, changes some answers. On the two validation splits, another order of the same candidates changed the answers of 2 to 6% of the strings. Over 8 orders, exact match changed by up to 0.8 points. Differences of this size between two systems are not meaningful.
- The seed of the training run also changes the answers. Over 4 seeds of the earlier held-out setup, exact match on `affiliations_unseen_institutions` validation was 79.9 to 81.8, and on `affiliations` validation it was 91.1 to 91.7.

### Validation splits

The answers on the validation splits come from the training run of each model.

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

The `affiliations_unseen_institutions` validation split holds 272 links to CNRS. Most of these strings name CNRS only with its acronym, inside the name of a laboratory.

### Where ror-set-point errs

On the `affiliations_unseen_institutions` validation split without the CNRS strings (1,642 strings, 2,306 links), for `ror-set-point, unseen split`:

| Gold links | Links | Recall | Misses |
|---|---:|---:|---:|
| Named by a name of the record | 1,499 | 93.7 | 94 |
| Named by an acronym only | 147 | 80.3 | 29 |
| Named in another form (translated or short) | 660 | 73.6 | 174 |
| In strings that name one record | 784 | 94.1 | 46 |
| In strings that name several records | 1,522 | 83.5 | 251 |
| In non-Latin strings | 362 | 82.0 | 65 |

Of the 297 links that the held-out run misses, 38 are not among the candidates. The set model scores the other 259 below the threshold. Thus most errors come from the set model, not from the retriever.

## Reproduce the results

The model repositories contain their answers in `evaluation/predictions/<set>.jsonl`. The released set model holds four sets:

| Name | Split |
|---|---|
| `affiliations_validation` | `affiliations` validation |
| `affiliations_test` | `affiliations` test |
| `datacite_test` | `datacite` test |
| `openalex_sample_test` | `openalex_sample` test |

The repository of the baseline holds the answers of "Baseline, all" on `affiliations_test`, `datacite_test` and `openalex_sample_test` (`comparison/all_institutions/<set>.jsonl`), and of "Baseline, unseen split" in `evaluation/predictions/`. Its rows have OpenAlex institution IDs (`{id, ids}`). `score.py` changes them to ROR IDs with the records folder.

The answers of the released set model on the test splits come from this command:

```
uv run python -m ror_set_point.inference.match run --input dataset/data/affiliations/test.jsonl \
    --records dataset/data/ror_records --retriever adambuttrick/ror-set-point-retriever-e5-base \
    --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --device cuda --workers 16 \
    --out affiliations_test.jsonl
```

The repository of the released set model also holds these candidates (`evaluation/candidates/<set>.jsonl.gz`). Give them to `match answer` to answer the same lists again. On other hardware, a small number of answers can change.

Download the answers, then score them:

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

The result is the `affiliations` row above. The baseline has 86.1 / 96.1 / 88.1, and the set model has 92.8 / 96.3 / 95.0. The paired test gives 44 against 174 (MDE 2.2 points; 95% institution-cluster bootstrap difference +5.2 to +8.2 points).
