# Training phase 3: the retriever

The retriever finds candidate ROR records for an affiliation string. One shared encoder converts strings and record texts into vectors of length 1. The retriever selects the 32 records with the highest dot products from 143,284 records.

Two versions use the StartLux judgments from [phase 1](training-1-data.md).

- The [full-mode retriever](https://huggingface.co/adambuttrick/ror-set-point-retriever-e5-base) learns from the ordinary Affiliations and OpenAlex training splits.
- The [strict retriever](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/tree/main/retriever) learns from the split by institution. The fast matcher and its strict reference use this retriever. See the [test comparison](institution-suite.md).

## The model

| Property | Value |
|---|---|
| Base model | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base), revision `d128750597153bb5987e10b1c3493a34e5a4502a` (MIT) |
| Pooling | Mean of the token states, then length 1 |
| Prompts | `query: ` for strings, `passage: ` for record texts |
| Input | 128 tokens per record. Up to 96 tokens per string in training and 512 in search |
| Format | A sentence-transformers model in fp16, with the prompts `query` and `passage` |

Long strings often name several organizations. The longer limit in search lets the model read all of them.

## Training data

The [training mode](evaluation.md#use-of-the-test-splits) controls which strings the builder excludes. The counts below include only the remaining rows.

| Source | How the builder makes rows | Full mode | Strict mode |
|---|---|---:|---:|
| Teacher | One row per record with p ≥ 0.5 in `teacher_judgments`. Hard negatives have p < 0.1 for that string | 188,415 | 158,087 |
| Human labels | Three rows per correct link. Hard negatives come from the lexical top 10 after the builder removes the labels | 67,194 | 49,374 |
| Synthetic | One row per label in `synthetic_non_latin`. The first retriever finds the hard negatives | 140,177 | 136,180 |
| Total | | 395,786 | 343,641 |

In full mode, the inputs contain 195,892 teacher strings, 20,170 human-labeled strings and 133,749 synthetic strings. In strict mode, the counts are 176,457, 16,268 and 130,878. In each mode, 42,948 teacher strings have no positive and give no training row.

A hard negative is a plausible candidate that lacks a positive label. Each training row has one positive record. Training draws 3 hard negatives at random for each row. Random records fill any empty places. Other records in the batch also serve as negatives, except for the string's other labels. Use `--labelled-negatives` to supply candidates for the human-labeled rows from a file.

## Procedure

The first retriever trains without synthetic strings. It finds the hard negatives for the synthetic strings. The second retriever trains on all three sources.

The commands below use **strict mode**. Download the dataset into `dataset`. Set the path to the split by institution.

```sh
U=dataset/data/affiliations_unseen_institutions
```

Use `--eval` only for validation splits. The builder excludes these strings from training and writes them to `queries.jsonl.gz`. Use `--exclude-texts` for the test splits. The builder excludes their strings and writes no queries for them. Keep the same settings for both retrievers and [phase 4](training-4-set-model.md).

For **full mode**, use [the training job](../jobs/train.sh) with `MODE=full`. For a manual build, change these options in steps 1 and 5 and in phase 4.

- Use `--labelled dataset/data/affiliations/train.jsonl dataset/data/openalex_sample/train.jsonl`.
- Remove `--held-out` and its path. Remove `--strict`.
- Keep only the `affiliations_validation` entry for `--eval`.
- Remove `$U/test.jsonl` from `--exclude-texts`. Keep the other three test paths.

The ordinary training pool includes unseen validation and test strings. Do not use a full-mode retriever for the unseen evaluation.

1. Make the data for the first retriever.

   ```
   uv run python -m ror_set_point.training.retriever.build --records dataset/data/ror_records \
       --teacher dataset/data/teacher_judgments/train.jsonl --labelled $U/train.jsonl \
       --held-out $U/held_out_records.jsonl --strict \
       --eval unseen_validation $U/validation.jsonl \
       --eval affiliations_validation dataset/data/affiliations/validation.jsonl \
       --exclude-texts $U/test.jsonl dataset/data/affiliations/test.jsonl \
           dataset/data/datacite/test.jsonl dataset/data/openalex_sample/test.jsonl \
       --out retriever_data_first
   ```

2. Train the first retriever.

   ```
   uv run python -m ror_set_point.training.retriever.train --data retriever_data_first --out retriever_first \
       --base-revision d128750597153bb5987e10b1c3493a34e5a4502a --k 0 --no-gradient-checkpointing
   ```

3. Search the synthetic strings with the first retriever. Keep the top 64 records and the score of each label.

   ```
   uv run python -m ror_set_point.inference.retriever --model retriever_first/model --records dataset/data/ror_records \
       --queries dataset/data/synthetic_non_latin/train.jsonl --key-field line --positives-field ror_ids \
       --k 64 --out synthetic_top64.jsonl.gz
   ```

4. Mine the hard negatives.

   ```
   uv run python -m ror_set_point.training.retriever.mine --synthetic dataset/data/synthetic_non_latin/train.jsonl \
       --records dataset/data/ror_records --search synthetic_top64.jsonl.gz --out mined.jsonl.gz -v
   ```

   The script reads the 64 records for each synthetic string in rank order. It removes the following records.

   - The labels of the string.
   - Records related to a label (parent, child, related, predecessor or successor).
   - Records with the same name as the source record.
   - Records with at least 95% of the source record's score. The string can name one of these records without a label.

   The first 10 records that remain are the negatives.

5. Make the data for the second retriever.

   ```
   uv run python -m ror_set_point.training.retriever.build --records dataset/data/ror_records \
       --teacher dataset/data/teacher_judgments/train.jsonl --labelled $U/train.jsonl \
       --held-out $U/held_out_records.jsonl \
       --eval unseen_validation $U/validation.jsonl \
       --eval affiliations_validation dataset/data/affiliations/validation.jsonl \
       --exclude-texts $U/test.jsonl dataset/data/affiliations/test.jsonl \
           dataset/data/datacite/test.jsonl dataset/data/openalex_sample/test.jsonl \
       --synthetic dataset/data/synthetic_non_latin/train.jsonl --synthetic-negatives mined.jsonl.gz --strict \
       --out retriever_data
   ```

   With `--strict`, the builder excludes synthetic strings with a held-out label. Held-out records can still serve as negatives. The builder resolves withdrawn ROR IDs in the labeled splits.

6. Train the second retriever. The script searches every query in the data folder. It writes the top 64 records for each query to `retriever/topk.jsonl.gz`. Phase 4 reads this file.

   ```
   uv run python -m ror_set_point.training.retriever.train --data retriever_data --out retriever \
       --base-revision d128750597153bb5987e10b1c3493a34e5a4502a --no-gradient-checkpointing
   ```

For a short check, use `--limit 3000 --steps 20 --log-every 5` with `train`. Use a separate output folder for this check.

The training script saves the model, loads it again, and compares its vectors with the vectors of the training encoder. `summary.json` gives the smallest cosine (`reload_check`). It must be near 1.

## Settings

| Setting | Value |
|---|---|
| Loss | InfoNCE at temperature 0.02 over all records of the batch |
| Batch | 128 strings, each with 1 positive and 3 hard negatives |
| Epochs | 1 (3,092 steps in full mode or 2,684 in strict mode) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Schedule | Linear warm-up for 5% of the steps, then linear decay |
| Precision | bf16 autocast |
| Gradient clipping | 1.0 |
| Seed | 1363 |

Gradient checkpointing (on by default) saves memory. The H200 does not need it, so the commands above turn it off.

## Hardware and time

| Model | Rows | Steps | Hardware | Training time |
|---|---:|---:|---|---|
| First retriever, full mode | 255,609 | 1,996 | 1 × NVIDIA H200 | 10 minutes |
| Second retriever, full mode | 395,786 | 3,092 | 1 × NVIDIA H200 | 15 minutes |
| Second retriever, strict mode | 343,641 | 2,684 | 1 × NVIDIA H200 | 767 seconds |

In full mode, the search covers 143,284 records and about 352,000 strings in less than 2 minutes. All six steps take about 30 minutes on one H200.

## Evaluation

Check [candidate recall](evaluation.md) on the strict validation split. Use the search results from step 6.

```sh
uv run python -m ror_set_point.evaluation.recall --gold "$U/validation.jsonl" \
    --records dataset/data/ror_records --candidates retriever retriever/topk.jsonl.gz \
    --set unseen_validation --lexical
```

The next table gives recall in percent for the full-mode retriever. The file `search/topk_test_splits.jsonl.gz` in its model repository contains these candidate lists.

| Split | Strings | Lexical top 10 | Retriever top 32 | Retriever top 32 + lexical top 10 |
|---|---:|---:|---:|---:|
| `affiliations` test | 1,947 | 81.1 | 99.0 | 99.2 |
| `datacite` test | 3,000 | 96.6 | 99.9 | 99.9 |
| `openalex_sample` test | 40,000 | 86.4 | 99.0 | 99.2 |

The strict run uses `affiliations_unseen_institutions` test (1,957 strings and 2,620 links). The table gives recall in percent.

| Candidates | Records for each string | All links | Known | New | Non-Latin strings | Held out |
|---|---:|---:|---:|---:|---:|---:|
| Lexical top 10 | 8.9 | 82.5 | 74.3 | 86.0 | 76.3 | 86.6 |
| Strict retriever top 1 | 1.0 | 59.6 | 36.0 | 69.7 | 76.7 | 71.2 |
| Strict retriever top 10 | 10.0 | 94.2 | 89.6 | 96.2 | 96.6 | 96.8 |
| Strict retriever top 32 | 32.0 | 96.7 | 94.0 | 97.8 | 98.3 | 98.3 |
| Strict retriever top 64 | 64.0 | 97.7 | 95.3 | 98.8 | 99.2 | 99.2 |
| Strict retriever top 32 + lexical top 10 | 37.8 | 97.7 | 96.1 | 98.4 | 98.3 | 98.9 |
| The candidates of the baseline (lexical, dense, acronym and alias generators) | 18.0 | 94.6 | 95.6 | 94.3 | 85.2 | 95.7 |

On `affiliations_unseen_institutions` validation, the strict retriever finds 95.4% of the correct links at 32 records. Adding the lexical top 10 increases recall to 97.1%. The combined candidates contain 243 of 272 links to CNRS.

## Variants

Each variant has its own model repository. The table gives the recall of the top 32 records, in percent.

| Variant | Change to the procedure | All links on `affiliations_unseen_institutions` test | Known | New | Non-Latin strings | `affiliations` test | `openalex_sample` test |
|---|---|---:|---:|---:|---:|---:|---:|
| Full mode (`ror-set-point-retriever-e5-base`) | All labeled institutions |  |  |  |  | 99.0 | 99.0 |
| Strict mode (StartLux teacher) | `--held-out` and `--strict` | 96.7 | 94.0 | 97.8 | 98.3 |  |  |
| Jev teacher (`-openalex-jev-distill`) | Jev's judgments, held-out split (see below) | 96.3 | 93.7 | 97.2 | 97.9 | 98.7 | 98.6 |

The Jev variant uses the `teacher_judgments` configuration of the variant dataset `-openalex-jev-distill` ([phase 1](training-1-data.md#check-the-result)). Jev is the teacher of openalex-affiliation-matcher v3.0.0. Three differences affect the training rows.

- The hard negatives of the labeled strings are the candidates of the baseline matcher (its lexical, dense, acronym and alias generators). Give such candidates to `build` with `--labelled-negatives` (rows `{id, ror_ids}`).
- The rows contain 8 strings (4 labeled and 4 synthetic) that are equal to `affiliations` validation strings. This code removes them.
- The negatives of the synthetic strings come from the labels before the label rules of phase 2 (step 5).

With the same candidates and negatives, `build` makes the rows of the Jev variant in the same order, without those 8 strings.

## Files of the released models

The full-mode retriever repository contains the complete training folder (`training_data/`). The command `train` reads this folder directly. The file `search/topk.jsonl.gz` contains the top 64 records for each query. Phase 4 reads this file with `--retrieved`.

The query sets are `teacher`, `labelled`, `synthetic` and `affiliations_validation`. The file `search/topk_test_splits.jsonl.gz` covers `affiliations_test`, `datacite_test` and `openalex_sample_test`.

The [fast matcher repository](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) contains the strict retriever in `retriever/`. The folder `training_data/retriever_data/` contains its training rows and manifest. [Phase 5](training-5-fast.md) uses these files to check the training inputs. To build a complete strict training folder, follow steps 1 to 6. GPU runs can give slightly different hard negatives and weights.
