# Training phase 1: data

The [dataset](https://huggingface.co/datasets/adambuttrick/ror-set-point-matching-train-validation-test) contains the outputs of this phase. To use the published data, start at [phase 3](training-3-retriever.md). To build the data again or use a different ROR release, follow the steps below.

| Output | Where to find it in the dataset |
|---|---|
| ROR records and ID maps | `data/ror_records` contains `train.jsonl`, `withdrawn.json` and `openalex_to_ror.json` |
| Labeled strings split by institution | `affiliations_unseen_institutions` |
| Probability that a string names a ROR record | `teacher_judgments` |

[StartLux-Decision v1.1 27B Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) is the teacher. It scores the pairs of strings and institutions from the training data of openalex-affiliation-matcher v3.0.0.

## Inputs

| Input | Source | sha256 or revision |
|---|---|---|
| `v2.14-2026-10-06-ror-data.json` | The ROR data dump v2.14 (6 October 2026), from the [ROR data releases](https://zenodo.org/communities/ror-data) | `3b620ada133f533b7eddd01ded9d1a9dd647c7676d7c48b1c619b4bc52b7cf3e` |
| `institutions.jsonl.gz` | `models/` in [openalex-affiliation-matcher](https://github.com/ourresearch/openalex-affiliation-matcher), tag v3.0.0 | `7d2c5dc0da4ba13607f47d35c025d48cbe510d1c33c635e4ba69343a8ad9a57e` |
| `train_v1_jev_labels.jsonl.gz` | The [v3.0.0 release](https://github.com/ourresearch/openalex-affiliation-matcher/releases/tag/v3.0.0) of openalex-affiliation-matcher | `50e32c7c567a2362c5fc0e8b8255db05280d04d0a80f775c3c9d21f6faf75f73` |
| `affiliations` train and validation, `openalex_sample` train | The dataset | |
| The teacher model | [startlux-models/StartLux-Decision-v1.1-27B-Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) (CC BY-NC 4.0) | `32e7d35d74db615c4a059181efbf21c5421f3561` |
| The teacher server | `startlux-decide` from [StartLux-Decision](https://github.com/StartLuxLabs/StartLux-Decision), with vLLM 0.31.0 | `a99977d9332decc9fb27a2488b4a83b533b6cd5f` |
| The question | `src/ror_set_point/training/data/questions/v1.2.txt` | |
| The calibration pairs | `training_data/stage2.jsonl.gz` of [ror-set-point-set-model-mmbert-base-openalex-jev-distill](https://huggingface.co/adambuttrick/ror-set-point-set-model-mmbert-base-openalex-jev-distill) | `6700054b39ffc183f8a6d2bb1b5a9f056d1aae9a732205e400af5f78419b27ce` |

Download the ROR release in the table. Extract the JSON file. Download the files from openalex-affiliation-matcher and the dataset.

```
curl -LO https://raw.githubusercontent.com/ourresearch/openalex-affiliation-matcher/v3.0.0/models/institutions.jsonl.gz
curl -LO https://github.com/ourresearch/openalex-affiliation-matcher/releases/download/v3.0.0/train_v1_jev_labels.jsonl.gz
hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset --local-dir dataset
```

Check the SHA-256 values against the table.

## Step 1: make the records folder

```
uv run python -m ror_set_point.training.data.records --ror v2.14-2026-10-06-ror-data.json \
    --openalex-institutions institutions.jsonl.gz --out records
```

| File | Content |
|---|---|
| `records.jsonl.gz` | One row for each active or inactive ROR record. The rows are the same as the `ror_records` config |
| `withdrawn.json` | For each withdrawn record, its successor record, or `null` |
| `openalex_to_ror.json` | For each OpenAlex institution, its ROR ID |
| `manifest.json` | The sha256 of the inputs and outputs, and the counts |

The models read the `text` field of each record.

```
name | acronyms | other names | places | types | status | parent: ...; child: ...; related: ...
```

Each relation list shows a maximum of 8 names, then "(+N more)".

The map follows a single successor link from each withdrawn record. It follows the chain to an active or inactive record. If the chain has no unique successor, the map gives `null`.

| Count | Value |
|---|---:|
| Records in the dump | 144,717 |
| Active records | 141,387 |
| Inactive records | 1,897 |
| Withdrawn records that go to an active record | 1,248 |
| Withdrawn records that go to an inactive record | 36 |
| Withdrawn records with no successor | 149 |

## Step 2: make the teacher pairs

```
uv run python -m ror_set_point.training.data.teacher --judgments train_v1_jev_labels.jsonl.gz --records records \
    --out teacher_pairs
```

Each input row gives the original teacher's probability (p) for a string and an OpenAlex institution. Each output row gives one string and a list of `{ror_id, p}` pairs. Step 4 replaces p for each pair.

- Map each OpenAlex institution ID to a ROR ID.
- Follow the successor link for a withdrawn ROR record.
- Drop judgments with no ROR ID (68) and those with no successor (105).
- If two judgments for one string have the same ROR ID, keep the larger p. This occurred 7 times.

The output contains 196,018 training strings and 3,982 validation strings. Together they give 3,763,451 pairs.

## Step 3: divide the labeled strings by institution

```
uv run python -m ror_set_point.training.data.split --records records \
    --affiliations-train dataset/data/affiliations/train.jsonl \
    --openalex-sample-train dataset/data/openalex_sample/train.jsonl \
    --affiliations-validation dataset/data/affiliations/validation.jsonl \
    --teacher teacher_pairs/train.jsonl teacher_pairs/validation.jsonl \
    --seed 20261022 --out unseen
```

This split measures how often the matcher finds institutions that have no positive training labels. The split uses only the text of the teacher files. You can also use the two splits of `teacher_judgments`. Step 4 preserves the text.

1. Collect the 20,387 training strings from `affiliations` and `openalex_sample`. Replace withdrawn IDs with their successors.
2. Group the labeled records by type, main script and number of strings (1, 2–3, 4–9 or 10+). Each group is a stratum.
3. Hold out 15% of the records in each stratum. Sort by the SHA-256 hash of the seed and ROR ID. Round the count up or down at random so that small strata can contribute.
4. Move each string that names a held-out record out of training. Also move 15% of the strings that name no record, by source and script.
5. Compare strings after NFKC normalization, case folding and replacement of non-word characters with spaces. Remove duplicates among the moved strings. Discard moved strings that match a teacher string or an `affiliations` validation string. Drop training strings that match a remaining moved string.
6. Keep strings that share a held-out record in one group. For each source and script, process the groups in hash order. Give each group to the smaller of the validation and test splits.

The step writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, `held_out_records.jsonl`, `excluded.jsonl` (the strings in no split, with the reason), `excluded_labels.jsonl` and `manifest.json`.

| Count | Value |
|---|---:|
| ROR records in the labels | 8,340 |
| Held-out records | 1,255 |
| Train strings | 16,452 |
| Records that train strings name | 6,519 |
| Validation strings | 1,914 |
| Test strings | 1,957 |
| Strings in no split | 64 |

The largest group (399 strings) holds every string that names CNRS (`https://ror.org/02feahw73`). It is in the validation split, so the test split has no CNRS strings.

## Step 4: ask the teacher

For each pair, `ror_set_point.training.data.relabel` asks if the string names the organization on the card. The teacher returns a probability. The module uses only the Python standard library. The teacher server needs a GPU.

Each card uses the fields from openalex-affiliation-matcher v3.0.0. It lists the ROR display name, up to 6 other names (labels, then aliases) and up to 4 acronyms. It also lists the first type and the city and country of the first place. The question (`questions/v1.2.txt`) follows the annotation guidelines v1.2 of the dataset. For example, a parent organization counts only when the string names it.

1. Score the calibration pairs. These are the candidates of the labeled train strings, with their labels and folds (615,010 pairs). They come from the stage 2 rows of the variant set model `-openalex-jev-distill` ([phase 4](training-4-set-model.md#variants)).
2. Score the 3,763,451 pairs of step 2.
3. Fit the calibration on the calibration pairs.
4. Write the pairs from step 2 with the calibrated p.

On Hugging Face Jobs, `jobs/relabel.sh` does parts 1 and 2, with one H200 for each shard ([jobs.md](jobs.md#the-teacher)). Run parts 3 and 4 on a CPU.

```
uv run python -m ror_set_point.training.data.relabel calibrate --scores stage2/*/scores.jsonl --out calibration.json
uv run python -m ror_set_point.training.data.relabel assemble --scores teacher/*/scores.jsonl --teacher teacher_pairs \
    --calibration calibration.json --out teacher_judgments
```

To score the pairs without Jobs, start the server. Then make the requests and send them.

```
startlux-decide serve --model StartLux-Decision-v1.1-27B-Instant --launch-vllm --gpus 0 --port 8090 \
    --no-images --max-model-len 16384
uv run python -m ror_set_point.training.data.relabel requests --teacher teacher_pairs --records records \
    --question src/ror_set_point/training/data/questions/v1.2.txt --out requests.jsonl.gz
uv run python -m ror_set_point.training.data.relabel score --requests requests.jsonl.gz --out teacher/all/scores.jsonl
```

For the calibration pairs, give `--stage2 stage2.jsonl.gz` to `requests` in place of `--teacher`. The vLLM log of the server must show "prefix-bidirectional prompt attention ON". `score` sends 256 requests at a time. A run that stops continues from the pairs that have no p.

On 1 × NVIDIA H200, the teacher answers 24 pairs each second. Each request has about 514 tokens. The 3,763,451 pairs took 24 jobs of about 1.9 hours each.

Platt scaling gives the calibrated probability p' = 1 / (1 + exp(-(a × logit(p) + b))). The fit on all 615,010 calibration pairs gives a = 2.3029 and b = -3.2924. As a check, `calibrate` also fits on folds 0 to 2 and measures the log loss on folds 3 and 4. The log loss is 0.103 for the raw p and 0.0144 for the calibrated p.

On the calibration pairs without the parents of labels, the raw p has an AUC of 0.9986. At 0.5, its precision is 71.3% and its recall is 98.3%. For 23% of the parents that the string does not name, the raw p is 0.5 or more.

| File | Content |
|---|---|
| `train.jsonl`, `validation.jsonl` | The rows of step 2, in the same order, with the calibrated p (4 decimals). These are the `teacher_judgments` config |
| `raw.jsonl.gz` | One row for each pair with `split`, `id`, `ror_id`, `p_raw` (the p of the teacher) and `p_jev` (the p of step 2) |
| `manifest.json` | The calibration, the counts and the sha256 of the inputs and outputs |

| Count | Value |
|---|---:|
| Train pairs | 3,688,556 |
| Validation pairs | 74,895 |
| Train pairs with p ≥ 0.5 | 188,547 |
| Validation pairs with p ≥ 0.5 | 3,855 |

## Strings that training does not use

Phases 3 and 4 use the [exclusion rules](../src/ror_set_point/common/exclusions.py) for the selected [training mode](evaluation.md#use-of-the-test-splits).

- In `full` mode, exclude strings from Affiliations validation and the Affiliations, DataCite and OpenAlex sample tests. The unseen split comes from the ordinary training pool. Do not use this mode to measure performance on unseen institutions.
- In `unseen` mode, use the training split from step 3. Exclude strings from both validation splits and all four test splits. Use this mode for the fast matcher.

The [strict training manifests](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/tree/main/training_data) give the counts for `unseen` mode. The builders compare normalized text. They count each excluded row once.

| Source | Excluded for a held-out positive | Excluded for a text match | Strings left |
|---|---:|---:|---:|
| Teacher | 19,455 | 106 | 176,457 |
| Synthetic | 2,871 | 8 | 130,878 |
| Labeled training split from step 3 | Already removed in step 3 | 184 | 16,268 |

For the teacher, a positive means p ≥ 0.5. For labeled and synthetic strings, it means an ID in the label set. None of the 1,255 held-out records has a positive training label. The full registry stays available for search.

A teacher string can give a held-out record p below 0.5. In stage 1 of the set model, 1,600 strings give such a record a target from 0.1 to 0.49. The [mention mask](training-4-set-model.md#the-mention-mask) removes the candidate from the loss when the string mentions that record.

## Training data for the fast matcher

[Phase 5](training-5-fast.md) uses the same strict training split. The dataset includes six training configurations for that phase. Their rows overlap. Use each for its stated purpose.

| Configuration | Rows | Contents |
|---|---:|---|
| `institution_all` | 16,260 | Predictions from five models. Each model trained without the target strings or their positive institutions |
| `institution_hard` | 2,296 | Strings for which the predicted set differs from the human labels |
| `institution_retrieval` | 159 | Strings with a correct record missing from the candidate list |
| `institution_ranking` | 283 | Examples for training the scorer to keep a correct candidate on the shortlist |
| `institution_reviewer` | 1,879 | Examples that contain a reviewer error the model can learn from |
| `institution_replay` | 9,395 | The exact training mix for the final reviewer, including the 1,879 difficult examples |

The folder `data/fast_distillation` holds scores from the strict set model for 155,294 training strings. The first scorer learns from these scores. The [test results](institution-suite.md) compare the fast matcher with the strict set model.

## Check the result

- The rows of `records/records.jsonl.gz` are the rows of `ror_records`, and the two maps are equal to the maps in `data/ror_records`.
- `teacher_pairs/train.jsonl` and `teacher_pairs/validation.jsonl` are equal, byte for byte, to the `teacher_judgments` config of the variant dataset [ror-set-point-matching-train-validation-test-openalex-jev-distill](https://huggingface.co/datasets/adambuttrick/ror-set-point-matching-train-validation-test-openalex-jev-distill).
- `unseen/train.jsonl`, `validation.jsonl`, `test.jsonl` and `held_out_records.jsonl` are equal, byte for byte, to the `affiliations_unseen_institutions` config.

The teacher can give slightly different probabilities in a second run. Different batches can change the order of additions on the GPU. In a repeat run, 1,870 of 1,884 pairs had the same p. The largest difference was 0.0057. No pair crossed 0.5.

With the same score files, `calibrate` reproduces a and b to 12 decimal places. The dataset folder `teacher/` contains `raw.jsonl.gz` and `manifest.json`. Use a and b from this manifest to reproduce `teacher_judgments` byte for byte. The calibrated value of `p_raw`, rounded to 4 decimal places, gives the published p.
