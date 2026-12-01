# Training phase 3: the retriever

The retriever finds candidate ROR records for an affiliation string. It is a dual encoder: one shared encoder changes strings and record texts into vectors of length 1. A high dot product means a good candidate. The matcher keeps the top 32 records of all 143,284.

The released model is [ror-set-point-retriever-e5-base](https://huggingface.co/adambuttrick/ror-set-point-retriever-e5-base). It learns from the StartLux judgments of phase 1.

## The model

| Property | Value |
|---|---|
| Base model | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base), revision `d128750597153bb5987e10b1c3493a34e5a4502a` (MIT) |
| Pooling | Mean of the token states, then length 1 |
| Prompts | `query: ` for strings, `passage: ` for record texts |
| Input | Record texts: 128 tokens. Strings: 96 tokens in training, 512 tokens in search |
| Format | A sentence-transformers model in fp16, with the prompts `query` and `passage` |

Long strings often name several organizations. The longer limit in search lets the model read all of them.

## Training data

The table gives the rows of the released retriever (all labeled institutions, with all validation and test strings excluded).

| Part | Source | Hard negatives | Rows |
|---|---|---|---:|
| Teacher | `teacher_judgments` train, without strings equal to an evaluation or test string (195,892 strings). One row for each record with p ≥ 0.5 | The records of the same string with p < 0.1. 42,948 strings have no positive and give no row | 188,415 |
| Labeled | `affiliations` train and `openalex_sample` train (20,170 strings). Each link is used 3 times | The lexical top 10 that are not labels. `--labelled-negatives` gives other candidates from a file | 67,194 |
| Synthetic | `synthetic_non_latin` (133,749 strings) | Mined with a first retriever (see the procedure) | 140,177 |

The held-out evaluation run (`--held-out` and `--strict`, using `affiliations_unseen_institutions` train) has 343,641 rows: 158,087 teacher, 49,374 labeled and 136,180 synthetic.

In each step, each string has its positive record and 3 hard negatives. Training draws the 3 at random from the hard negatives of the row. When the row has fewer than 3, random records fill the list. All other records of the batch are also negatives, except the other labels of the string.

## Procedure

The procedure trains two retrievers. The first one has no synthetic strings. Its search gives the hard negatives for the synthetic strings. The second one is the released model.

The commands use the dataset (in the folder `dataset`). They also use this shell variable:

```
U=dataset/data/affiliations_unseen_institutions
```

The `--eval` options name the validation splits to search. `--exclude-texts` names additional splits (such as test splits) whose strings are excluded from training without writing them into `queries.jsonl.gz`. Omit `--held-out` (and `--strict`) to train a full-institution production model on all labeled institutions.

1. Make the data for the first retriever:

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

2. Train the first retriever:

   ```
   uv run python -m ror_set_point.training.retriever.train --data retriever_data_first --out retriever_first \
       --base-revision d128750597153bb5987e10b1c3493a34e5a4502a --k 0 --no-gradient-checkpointing
   ```

3. Search the synthetic strings with the first retriever. Keep the top 64 records and the score of each label:

   ```
   uv run python -m ror_set_point.inference.retriever --model retriever_first/model --records dataset/data/ror_records \
       --queries dataset/data/synthetic_non_latin/train.jsonl --key-field line --positives-field ror_ids \
       --k 64 --out synthetic_top64.jsonl.gz
   ```

4. Mine the hard negatives:

   ```
   uv run python -m ror_set_point.training.retriever.mine --synthetic dataset/data/synthetic_non_latin/train.jsonl \
       --records dataset/data/ror_records --search synthetic_top64.jsonl.gz --out mined.jsonl.gz -v
   ```

   The step reads the 64 records of each synthetic string in rank order. It drops these records:

   - the labels of the string;
   - each record that is related to a label (parent, child, related, predecessor or successor);
   - each record with the same name as the source record;
   - each record with a score of 0.95 × the score of the source record, or more. These records are probably named by the string, but have no label.

   The first 10 records that remain are the negatives.

5. Make the data for the second retriever:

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

   With `--strict`, held-out records are excluded from synthetic positives only (never from negatives, so held-out records are not shielded relative to other zero-positive records). `--labelled` accepts one or more labeled splits and resolves withdrawn ROR IDs automatically.

6. Train the second retriever. The script then searches every query of the data folder and writes the top 64 records of each to `retriever/topk.jsonl.gz`. Phase 4 reads this file.

   ```
   uv run python -m ror_set_point.training.retriever.train --data retriever_data --out retriever \
       --base-revision d128750597153bb5987e10b1c3493a34e5a4502a --no-gradient-checkpointing
   ```

Before a full run, do a smoke test with `--limit 3000 --steps 20 --log-every 5`.

The training script saves the model, loads it again, and compares its vectors with the vectors of the training encoder. `summary.json` gives the smallest cosine (`reload_check`). It must be near 1.

## Settings

| Setting | Value |
|---|---|
| Loss | InfoNCE at temperature 0.02 over all records of the batch |
| Batch | 128 strings, each with 1 positive and 3 hard negatives |
| Epochs | 1 (3,092 steps for the released model) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Schedule | Linear warm-up for 5% of the steps, then linear decay |
| Precision | bf16 autocast |
| Gradient clipping | 1.0 |
| Seed | 1363 |

Gradient checkpointing (on by default) saves memory. The H200 does not need it, so the commands above turn it off.

## Hardware and time

| Model | Rows | Steps | Hardware | Training time |
|---|---:|---:|---|---|
| First retriever | 255,609 | 1,996 | 1 × NVIDIA H200 | 10 minutes |
| Released retriever | 395,786 | 3,092 | 1 × NVIDIA H200 | 15 minutes |

The search of all 143,284 records and about 352,000 strings takes less than 2 minutes on the same GPU. All six steps take about 30 minutes on 1 × NVIDIA H200.

## Evaluation

Measure the recall of the candidates with `ror_set_point.evaluation.recall` (see [evaluation.md](evaluation.md)):

```
uv run python -m ror_set_point.evaluation.recall --gold dataset/data/affiliations/test.jsonl \
    --records dataset/data/ror_records --candidates retriever search/topk_test_splits.jsonl.gz \
    --set affiliations_test --lexical
```

Recall of gold links in percent for the released retriever (`search/topk_test_splits.jsonl.gz`):

| Split | Strings | Lexical top 10 | Retriever top 32 | Retriever top 32 + lexical top 10 |
|---|---:|---:|---:|---:|
| `affiliations` test | 1,947 | 81.1 | 99.0 | 99.2 |
| `datacite` test | 3,000 | 96.6 | 99.9 | 99.9 |
| `openalex_sample` test | 40,000 | 86.4 | 99.0 | 99.2 |

For the held-out evaluation run (`--held-out` and `--strict`), recall on `affiliations_unseen_institutions` test (1,957 strings, 2,620 links) is:

| Candidates | Records for each string | All links | Known | New | Non-Latin strings | Held out |
|---|---:|---:|---:|---:|---:|---:|
| Lexical top 10 | 8.9 | 82.5 | 74.3 | 86.0 | 76.3 | 86.6 |
| Held-out retriever top 1 | 1.0 | 59.6 | 36.0 | 69.7 | 76.7 | 71.2 |
| Held-out retriever top 10 | 10.0 | 94.2 | 89.6 | 96.2 | 96.6 | 96.8 |
| Held-out retriever top 32 | 32.0 | 96.7 | 94.0 | 97.8 | 98.3 | 98.3 |
| Held-out retriever top 64 | 64.0 | 97.7 | 95.3 | 98.8 | 99.2 | 99.2 |
| Held-out retriever top 32 + lexical top 10 | 37.8 | 97.7 | 96.1 | 98.4 | 98.3 | 98.9 |
| The candidates of the baseline (lexical, dense, acronym and alias generators) | 18.0 | 94.6 | 95.6 | 94.3 | 85.2 | 95.7 |

On `affiliations_unseen_institutions` validation (which contains all 272 links to CNRS), recall of the held-out retriever is 95.4 at top 32 and 97.1 for top 32 + lexical top 10. The candidates hold 243 of the 272 links to CNRS.

## Variants

Each variant has its own model repository. The table gives the recall of the top 32 records, in percent.

| Variant | Change to the procedure | `affiliations_unseen_institutions` test: all links | Known | New | Non-Latin strings | `affiliations` test | `openalex_sample` test |
|---|---|---:|---:|---:|---:|---:|---:|
| Released (`ror-set-point-retriever-e5-base`) | All labeled institutions |  |  |  |  | 99.0 | 99.0 |
| Held-out run (StartLux teacher) | `--held-out` and `--strict` | 96.7 | 94.0 | 97.8 | 98.3 |  |  |
| Jev teacher (`-openalex-jev-distill`) | Jev's judgments, held-out split (see below) | 96.3 | 93.7 | 97.2 | 97.9 | 98.7 | 98.6 |

The Jev variant learns from the judgments of Jev, the teacher of openalex-affiliation-matcher v3.0.0: the `teacher_judgments` config of the variant dataset `-openalex-jev-distill` ([phase 1](training-1-data.md#check-the-result)). Its rows differ from the rows that this code makes from that config in these ways:

- The hard negatives of the labeled strings are the candidates of the baseline matcher (its lexical, dense, acronym and alias generators). Give such candidates to `build` with `--labelled-negatives` (rows `{id, ror_ids}`).
- The rows contain 8 strings (4 labeled and 4 synthetic) that are equal to `affiliations` validation strings. This code removes them.
- The negatives of the synthetic strings come from the labels before the label rules of phase 2 (step 5).

With the same candidates and negatives, `build` makes the rows of the Jev variant in the same order, without those 8 strings.

## Files of the released models

The repository of the released retriever holds the training folder (`training_data/`), as `build` writes it. `train` reads this folder as it is. The repository also holds a search output (`search/topk.jsonl.gz`) in the format that `train` writes. It covers every query, with 64 records for each. Phase 4 reads it with `--retrieved`.

The query sets of the released retriever are `teacher`, `labelled`, `synthetic` and `affiliations_validation`. `search/topk_test_splits.jsonl.gz` holds the test splits `affiliations_test`, `datacite_test` and `openalex_sample_test`, with 64 records for each string.

The training folders of the released retriever come from steps 1 to 6, with the outputs of phases 1 and 2 in the dataset. Steps 2, 3 and 6 run on a GPU. Thus another run can give slightly different negatives in step 4, and a slightly different model.
