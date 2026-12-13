# Find difficult training examples

We used the human labels in the strict training split. We trained five matchers. Each scored strings that the other four used for training. We also kept all the correct institutions of those strings out of its positive training labels.

We call a string difficult if the predicted set of records differs from the human labels. The [final training pass](training-5-fast.md) combines ordinary examples with difficult ones from `institution_reviewer` so the reviewer can learn from those errors. With `REPLAY_SCORER=1`, the replay step also uses `institution_ranking` to fine-tune the candidate scorer on shortlist omissions.

## Counts

At a cutoff of 0.4377, the matchers gave an incorrect set on **2,296 of 16,260 rows** (14.12%). These rows contain 2,273 distinct normalized strings and 1,733 correct institutions. For 363 rows, the correct answer was empty.

| Where an error occurred | Rows | Incorrect links | Training data |
|---|---:|---:|---:|
| Correct record never retrieved | 159 | 173 missing | 159 for retrieval |
| Correct record retrieved but dropped from shortlist | 316 | 331 missing | 283 for ranking |
| Reviewer rejected a correct record or accepted an incorrect one | 1,991 | 1,192 missed, 1,108 added | 1,879 for review |

A row can have more than one error. On 106 rows, only retrieval failed. We excluded 33 ranking examples reserved for the model that predicts disagreement. We also excluded 106 reviewer rows with only masked errors and six with conflicting labels.

The ranking and reviewer files share 99 examples. Together they contain 2,063 distinct strings and 2,050 normalized strings. In 920 reviewer examples, a correct candidate scored at most 0.1 or an incorrect candidate scored at least 0.9.

## How to keep institutions separate

Start with the [strict training files](training-5-fast.md#check-the-training-split). Reserve the 20,000 timing strings. This removes eight of the 16,268 human examples.

1. Group rows that share a correct institution or a normalized string. Keep rows together even when another row connects them. This gives 7,449 groups across 6,507 institutions.
2. Assign the largest remaining group to the smallest fold. Each of the five folds gets 3,252 rows. Each matcher trains on the other 13,008 rows.
3. Start each retriever from the same multilingual E5 base model. Exclude the reserved strings, the target strings and all rows with a withheld positive. Use records from the same country and of the same type as negative examples. Fill gaps with random records.
4. Train a new scorer and a new mmBERT reviewer with that retriever. Use the candidates it finds. Leave missing correct records out of the list. The reviewer uses 100,000 examples before the human examples.
5. Score the target strings with the [same rule as the fast matcher](inference.md#fast-matcher). Compare the answers with the complete human labels. Save the candidates, scores, selected records and errors for each training row.

## Use the training files

Download the [dataset](https://huggingface.co/datasets/adambuttrick/ror-set-point-matching-train-validation-test). The folder `data/institution_mining` contains these files and their SHA-256 hashes in `manifest.json`.

| File | Dataset configuration | Rows | Contents |
|---|---|---:|---|
| `all.jsonl.gz` | `institution_all` | 16,260 | All eligible training rows with candidates, scores and errors |
| `hard.jsonl.gz` | `institution_hard` | 2,296 | All rows with an incorrect answer |
| `retrieval.jsonl.gz` | `institution_retrieval` | 159 | Rows with a correct record missing from the initial candidates |
| `ranking.jsonl.gz` | `institution_ranking` | 283 | Shortlist-omission rows for fine-tuning the candidate scorer (`REPLAY_SCORER=1`) |
| `reviewer.jsonl.gz` | `institution_reviewer` | 1,879 | Difficult rows for the reviewer |

The key `k` matches `id` in `affiliations_unseen_institutions` train. The field `fold` identifies the matcher that scored the row. The last two files also give the string `s`, candidates `c`, targets `y`, mask `m`, complete labels `gold` and requested `width`. Ignore candidates where `m` is zero.

The separate file `data/institution_replay/train.jsonl.gz` contains the 9,395 rows for the final pass. To check the file against the training labels, run these commands from the project folder.

```sh
uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
    --include "data/institution_*/*" "data/affiliations_unseen_institutions/train.jsonl" \
    "data/affiliations_unseen_institutions/held_out_records.jsonl" --local-dir dataset
uv run python jobs/export_institution_replay.py --mined dataset/data/institution_mining \
    --source dataset/data/affiliations_unseen_institutions --out dataset/data/institution_replay --check
```

To write a new copy, omit `--check` and give `--out` a new folder.

## Repeat the five folds

Set up [Hugging Face Jobs](jobs.md#what-you-need). Use one H200 for each fold. Start the five retrievers first.

```sh
SHARDS=5 jobs/submit.sh institution_crossfit --flavor h200 --timeout 40m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e STEP=e5 -e RUN=/bucket/runs/e5
```

Wait for all five jobs to finish. Then train the five scorers and reviewers.

```sh
SHARDS=5 jobs/submit.sh institution_crossfit --flavor h200 --timeout 40m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e STEP=mine -e E5_RUN=/bucket/runs/e5 -e RUN=/bucket/runs/mined
```

After all five jobs finish, check the files and combine them.

```sh
jobs/submit.sh strict_accelerated --flavor cpu-upgrade --timeout 30m \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e STEP=merge -e E5_RUN=/bucket/runs/e5 -e MINE_RUN=/bucket/runs/mined \
    -e RUN=/bucket/runs/merged
```

The job checks that each eligible training key occurs once. It checks the exclusions, retriever, candidates, scores and labels for each fold. It prints the SHA-256 hash of the new manifest. Add `-e MINED=/bucket/runs/merged -e MINED_SHA=<hash>` to the [final training job](training-5-fast.md#repeat-the-final-training-pass).

Use the new manifest hash even if all five data files match the published files. The manifest can contain different metadata. In the replay job, set `PRIMARY_ONLY=1` (`--primary-only` on `jobs/institution_replay.py`) to train only the primary seed-1363 hard reviewer instead of all three paired seeds, set `REPLAY_SCORER=1` (`--replay-scorer`) to also fine-tune the candidate scorer on `ranking.jsonl.gz` (`institution_ranking`), and set `CALIBRATE_REVIEWER=1` (`--calibrate-reviewer`) to fit post-replay out-of-fold Platt calibration. When bootstrapping a fresh fast build from phase 3 and phase 4 outputs (`STEP=fit` with `STRICT_VERIFY_RELEASE=0`, `FAST_ROOT`, and `AUDIT`, supporting `MODE=unseen` or `MODE=full`), you can also raise the scorer's v3 token and alignment limits with `QUERY_TOKENS=96 RECORD_TOKENS=64 ALIGN_K=16` (see [phase 5](training-5-fast.md#bootstrap-and-v3-scorer-options)).
