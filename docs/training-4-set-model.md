# Training phase 4: the set model

The set model reads an affiliation string and its candidates together. It gives each candidate the probability (p) that the string names it. The answer contains each candidate with p ≥ 0.5.

The [full-mode set model](https://huggingface.co/adambuttrick/ror-set-point-set-model-mmbert-base-mask) learns from the StartLux judgments and the candidates of the full-mode retriever. The [strict set model](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/tree/main/set_model) uses the retriever trained with the institution holdout. Both versions use the [mention mask](#the-mention-mask).

[Phase 5](training-5-fast.md) starts from the strict set model. It trains a reviewer that reads shorter lists (default inference maps its 0.4377 raw cutoff to `p >= 0.5`). See the [comparison on four tests](institution-suite.md).

## The model

1. Start with the retriever's top 32 records. Add any new records from the lexical top 10. Shuffle the list of about 38 candidates.
2. The input is `[CLS] string [SEP] record 1 [SEP] record 2 [SEP] ...`. Each record is its `text` field.
3. A linear layer gives a score to each candidate, from the mean of the token states of that candidate.
4. Platt scaling gives the probability p = 1 / (1 + exp(-(a × score + b))).

| Property | Value |
|---|---|
| Base model | [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base), revision `c5955035435e2bf121cde7f3c8863ef52ff35d82` (MIT), 307M parameters |
| Input | Up to 96 tokens per string and 64 per record. The model shortens the records to keep the total at or below 3,072 tokens |
| Format | The encoder in the transformers format (bf16), `head.safetensors`, the tokenizer and `set_model_config.json` |

The model can compare candidates. For example, it can select a hospital and omit a university that occurs only in the hospital's name.

## Training data

Use the same [training mode](evaluation.md#use-of-the-test-splits) as in [phase 3](training-3-retriever.md#procedure). The table gives the number of strings after [exclusions](training-1-data.md#strings-that-training-does-not-use).

| Stage | Source | Full mode | Strict mode | Candidates | Targets |
|---|---|---:|---:|---|---|
| 1 | `teacher_judgments` train | 195,892 | 176,457 | Retriever top 32, then additional records the teacher judged, positives first. Limit 42 | Teacher p, or 0 for records without a judgment |
| 1 | `synthetic_non_latin` train | 133,749 | 130,878 | Retriever top 32 | 1 for labels, 0 for other records |
| 2 | Human labels | 20,170 | 16,268 | Retriever top 32 and lexical top 10 | 1 for labels, 0 for other records |

Full mode uses `affiliations` train and `openalex_sample` train. Strict mode uses `affiliations_unseen_institutions` train. The latter split excludes all positive labels for the 1,255 held-out institutions.

The retriever trained on these strings. It finds more of their labels than it finds for new strings. If a label is missing, the builder adds it. If the list is full, the label replaces a random candidate without a label. The full-mode builder inserted 437 labels. The strict builder inserted 315.

For each such stage 2 row, the builder also saves the original candidates and targets (`c_raw`, `y_raw`) and the number of missed labels (`missed`). Calibration uses the original list. The validation rows in `eval.jsonl.gz` contain the strings and their candidates without labels.

## The mention mask

A teacher can give a held-out record a score below 0.5 even when the string names it. The model can then learn to reject a correct record. The mention mask reduces this risk.

With `--mask-mentions`, the builder excludes a candidate from the stage 1 loss when all three conditions apply.

1. Its target is below 0.5.
2. No training row has a target of 0.5 or more for this record.
3. The string mentions the record.

Only a name or acronym unique to one record counts as a mention. The builder checks names, labels and aliases after normalization.

- In scripts that use spaces, the full phrase must have at least 6 characters.
- In Han, kana, Hangul, Thai, Lao, Khmer or Burmese text, a substring of at least 3 characters can match.
- An acronym must have at least 3 characters. The builder checks the whole word and its case.

A name inside a longer labeled name does not count. For example, “Universidade Federal do Rio Grande” occurs inside “Universidade Federal do Rio Grande do Norte”. A separate occurrence elsewhere in the string still counts.

In a masked row, the field `m` gives 1 for each candidate in the loss and 0 for each excluded candidate. The builder applies the same rule to all records without positive training labels, including held-out records. Stage 2 uses human labels and has no mention mask.

| Training stage | Rows with masked candidates | Masked candidates |
|---|---:|---:|
| Stage 1 (full mode) | 10,120 | 10,442 |
| Stage 1 (strict mode) | 10,415 | 10,900 |
| Stage 2 (both modes) | 0 | 0 |

The mask affects 1,946 distinct records in full mode and 2,115 in strict mode.

## Procedure

These commands use the strict retriever from [phase 3](training-3-retriever.md#procedure). Set the path to the split by institution.

```sh
U=dataset/data/affiliations_unseen_institutions
```

1. Make the rows.

   ```
   uv run python -m ror_set_point.training.set_model.build --records dataset/data/ror_records \
       --retrieved retriever/topk.jsonl.gz --teacher dataset/data/teacher_judgments/train.jsonl \
       --labelled $U/train.jsonl --synthetic dataset/data/synthetic_non_latin/train.jsonl \
       --held-out $U/held_out_records.jsonl \
       --eval unseen_validation $U/validation.jsonl \
       --eval affiliations_validation dataset/data/affiliations/validation.jsonl \
       --exclude-texts $U/test.jsonl dataset/data/affiliations/test.jsonl \
           dataset/data/datacite/test.jsonl dataset/data/openalex_sample/test.jsonl \
       --strict --mask-mentions --out set_data -v
   ```

   Use the same `--labelled`, `--held-out`, `--strict`, `--eval` and `--exclude-texts` options as in phase 3. The file given to `--retrieved` must cover those training and validation queries. Keep test splits in `--exclude-texts` only.

   For full mode, use the [full-mode options](training-3-retriever.md#procedure) and the corresponding search file. Keep `--mask-mentions` in both modes. Do not use the full-mode weights to measure unseen institutions.

2. Run a short check.

   ```
   uv run python -m ror_set_point.training.set_model.train --data set_data --out set_model_smoke \
       --base jhu-clsp/mmBERT-base --base-revision c5955035435e2bf121cde7f3c8863ef52ff35d82 \
       --limit 3000 --steps1 40 --log-every 10
   ```

3. Train the model.

   ```
   uv run python -m ror_set_point.training.set_model.train --data set_data --out set_model \
       --base jhu-clsp/mmBERT-base --base-revision c5955035435e2bf121cde7f3c8863ef52ff35d82
   ```

   On CUDA with a ModernBERT encoder and `flash-attn`, `train.py` uses packed FlashAttention-2 batches automatically (`--batch-tokens 16384` for training and 65,536 tokens for out-of-fold and validation scoring). Pass `--no-packed` to fall back to padded SDPA batches (`--batch-size 16`).

   Use `--stage1 FILE` to save the stage 1 weights. If the file exists, the script checks the stage 1 rows and settings, including packed mode and `--batch-tokens`. It reuses the weights if both match. Otherwise, it stops. For example, changing only `--lexical-k` leaves stage 1 unchanged.

### Training sequence

1. Train for one epoch on the stage 1 rows.
2. Divide the labeled rows into five folds by the hash of each normalized string. Duplicate strings stay together. Start from the stage 1 weights and train on four folds. Score the remaining fold. Repeat until each fold has scores.
3. Fit a and b on these out-of-fold scores.
4. Start from the stage 1 weights again. Train on all labeled rows to get the final model.
5. Score the validation rows and save the model.

| Output | Content |
|---|---|
| `model/` | The model, as `ror_set_point.inference.set_model` reads it |
| `calibration.json` | a, b, and the out-of-fold log loss, precision, recall and exact match |
| `oof.jsonl.gz` | The out-of-fold scores (`k`, `c` candidates, `y` targets, `z` scores) |
| `probabilities.jsonl.gz` | The score and probability of each candidate of each evaluation row |
| `predictions/<set>.jsonl` | The answers (`id`, `ror_ids`) for each evaluation split |
| `train_log.txt`, `summary.json` | The log, the settings, the steps and the times |

## Settings

| Setting | Value |
|---|---|
| Loss | Binary cross-entropy against the targets, over the real candidates that the mention mask keeps |
| Stage 1 | 1 epoch at learning rate 2e-5. Padded released runs took 20,603 steps in full mode and 19,209 in strict mode |
| Stage 2 | 2 epochs at learning rate 1e-5. Padded released runs took 2,522 steps in full mode and 2,034 in strict mode |
| Folds | 5, by the sha256 of the fold seed (20261022) and the normalized string |
| Batch | Packed FlashAttention-2 batches of `--batch-tokens 16384` tokens automatically on CUDA with ModernBERT and `flash-attn`; `--no-packed` (or CPU / other encoders) uses padded SDPA batches of `--batch-size 16` strings |
| Optimizer | AdamW, weight decay 0.01 |
| Schedule | Linear warm-up for 5% of the steps, then linear decay |
| Precision | bf16 autocast. The saved encoder is bf16 |
| Gradient clipping | 1.0 |
| Seed | 1363 |
| Threshold | 0.5 |

### Calibration

| Mode | a | b | Out-of-fold candidates | Missed links | Precision | Recall | Exact match |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.8189 | −0.1010 | 762,445 | 83 | 95.5% | 94.1% | 90.7% |
| Strict | 0.8097 | −0.0847 | 614,672 | 28 | 95.3% | 94.6% | 91.2% |

The full-mode values come from `evaluation/oof.jsonl.gz` and `evaluation/probabilities.jsonl.gz` in the model repository. In the range from 0.35 to 0.5, the mean p is 0.420. Of those candidates, 44.8% are correct.

On `affiliations` validation, a separate fit gives a = 0.830 and b = −0.233. Exact match is 92.8% at a cutoff of 0.5. It is 92.7% at 0.4, 91.8% at 0.3 and 92.4% at 0.6.

## Hardware and time

The released full-mode model trained with the earlier padded SDPA path (`--no-packed`) on one NVIDIA H200 in 3.3 hours (11,963 s), answering 141 strings per second during training-time validation. `train.py` now defaults to packed FlashAttention-2 batches (`--batch-tokens 16384` for training and 65,536 tokens for evaluation) automatically on CUDA with ModernBERT and `flash-attn`. That path removes padding overhead and matches packed inference. With [packed batches and flash-attention](inference.md#the-set-model-on-a-cuda-gpu), the released model answers 674 strings per second on `openalex_sample` test.

## Evaluation

The table gives exact match, precision and recall in percent. Test answers come from `match run` on one NVIDIA H200. Validation answers come from the training script with padded batches. The [fast matcher comparison](institution-suite.md) uses packed batches and the strict set model for all four tests.

| Split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` test | 1,947 | Baseline, all | 86.1 | 96.1 | 88.1 |
|  |  | Full mode | 92.8 | 96.3 | 95.0 |
| `affiliations` validation | 1,947 | Baseline, unseen split | 85.7 | 94.7 | 87.4 |
|  |  | Full mode | 92.8 | 96.0 | 95.0 |
| `affiliations_unseen_institutions` test | 1,957 | Baseline, unseen split | 79.2 | 93.6 | 85.1 |
|  |  | Strict mode | 85.2 | 95.4 | 88.1 |
| `affiliations_unseen_institutions` validation | 1,914 | Baseline, unseen split | 75.0 | 94.8 | 84.8 |
|  |  | Strict mode | 81.1 | 96.8 | 87.3 |

For the 1,755 test links to held-out institutions, strict mode gives 90.2% micro recall and 89.9% macro recall. The baseline gives 86.3% and 84.8%. For the 1,844 validation links, padded training-time recall is 87.6% micro and 89.2% macro (the matched packed-batch score is 87.15% micro recall; see [unseen validation](institution-replay.md#unseen-validation)). The baseline gives 84.9% micro recall.

[Evaluation](evaluation.md) also gives results for `datacite` and `openalex_sample`.

### Model files

The full-mode repository contains the complete training folder (`training_data/`). The command `train` reads this folder directly. Its `evaluation/` folder contains the calibration, out-of-fold scores, probabilities and validation predictions. The test answers are in `evaluation/predictions/<set>.jsonl`. Their candidate lists are in `evaluation/candidates/<set>.jsonl.gz`.

The [fast matcher repository](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) contains the strict weights in `set_model/`. The folder `training_data/set_data/` contains the two training files and their manifest. The file `training_data/set_model/oof.jsonl.gz` contains out-of-fold scores. These files support [phase 5](training-5-fast.md). To train the strict set model again, build the complete data folder in step 1.

## Variants

| Variant | Options | Parameters | Training time | Strings each second (padded, in training) |
|---|---|---:|---|---:|
| Full mode (mmBERT-base, with the mask) | All labeled institutions, stage 1 `--mask-mentions` | 307M | 3.3 hours | 141 |
| Strict mode (mmBERT-base, with the mask) | `--held-out`, `--strict`, stage 1 `--mask-mentions` | 307M | 2.9 hours | 123 |
| Jev teacher ([ror-set-point-set-model-mmbert-base-openalex-jev-distill](https://huggingface.co/adambuttrick/ror-set-point-set-model-mmbert-base-openalex-jev-distill)) | Earlier held-out run from Jev's judgments and the search results of the Jev retriever (see below) | 307M | 2.8 hours | 128 |

All times are on 1 × NVIDIA H200.

The Jev variant learns from the judgments of Jev, the teacher of openalex-affiliation-matcher v3.0.0, in phases 3 and 4. Its candidates come from the Jev retriever of [phase 3](training-3-retriever.md#variants). The lexical candidates of its stage 2 rows come from an index that reads the institutions file of openalex-affiliation-matcher v3.0.0 and adds a bonus for the works count. The other settings match the original strict run.

Over 4 seeds, with answers from `match run`, the mean exact match of the Jev variant is 75.6 on the `affiliations_unseen_institutions` validation split and 91.1 on the `affiliations` validation split. With the same seeds, the StartLux procedure in strict mode gives 81.0 and 91.6. The repository of the variant holds its answers on the test splits.

## Limitations

- The model reads only the first 96 tokens of a string. Long strings that name many organizations lose recall.
- Organizations that a string names only with an acronym (for example "CNRS" or "INSERM") have lower recall.
- Strings that name several organizations have lower recall than strings that name one.
- When a string names a parent organization and its child, the model sometimes names only the child.
