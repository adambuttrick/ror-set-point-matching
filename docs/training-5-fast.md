# Training phase 5: fast matcher

The fast matcher, `ror-set-point-fast`, ranks the candidates before a reviewer selects the answer. The scorer uses the E5 vectors from retrieval. The reviewer reads a short list with all 22 layers of mmBERT. Every string gets a review.

Use the [fast model repository](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) to start from the published weights. The [dataset](https://huggingface.co/datasets/adambuttrick/ror-set-point-matching-train-validation-test) contains the training examples. You can repeat the final training pass with the published scorer and [difficult examples](institution-mining.md).

## Repeat the final training pass

Set up [Hugging Face Jobs](jobs.md#what-you-need). Use a new output folder for each job. The examples below use the model at `/fast` and the dataset at `/dataset`.

```sh
jobs/submit.sh strict_accelerated --flavor h200 --timeout 25m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e STEP=replay -e RUN=/bucket/runs/replay
```

The job checks the input files, weights and labels. It saves the complete matcher for seed 1363 in `model/`. Use this folder for inference.

| Output in `RUN` | Use |
|---|---|
| `model/` | Pass this folder to `--fast` or set `FAST` to this path in a match job |
| `training.json` | Check sample hashes, row counts, steps and learning rate |
| `checkpoints.json` | Check the SHA-256 hash of `model/reviewer.safetensors` |
| `audit.json` | Check the strict split and training inputs |

For example, run this job after training. Supply a file with one affiliation per line.

```sh
jobs/submit.sh match --flavor h200 --timeout 1h --detach \
    -e FAST=/bucket/runs/replay/model -e WORKERS=21 \
    -e INPUT=/bucket/inputs/strings.txt -e OUT=/bucket/runs/replay/answers.jsonl
```

GPU training can produce slightly different weights with the same examples, seed and optimizer steps. Use the published weights to reproduce the [test results](institution-suite.md).

## Check the training split

Use the strict models from [phase 3](training-3-retriever.md) and [phase 4](training-4-set-model.md). The training job calls this mode `unseen`. The separately published full-mode models learned from some of the unseen test strings. See [training modes](evaluation.md#use-of-the-test-splits).

The [audit](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/blob/main/training_data/fit/audit.json) covers both validation splits and all four tests. The audit compared normalized strings. It also checked each positive label against the list of 1,255 held-out institutions.

| Training file | Rows | Matches to evaluation strings | Held-out positives |
|---|---:|---:|---:|
| Retriever | 343,641 | 0 | 0 |
| Set model, teacher and synthetic strings | 307,335 | 0 | 0 |
| Set model, human labels | 16,268 | 0 | 0 |

A teacher score of at least 0.5 counts as a positive. The full registry stays available for search. Held-out records can occur as negative candidates. The final training pass ignores all of them in the loss.

The phase 5 jobs check file hashes against this audit before training. They use the exact phase 3 and 4 inputs in the fast model repository. They do not open test files. A new run of phases 3 and 4 needs its own audit. Use `jobs/strict_audit.py` to check a new build. Its output does not replace the hashes for this release.

## Train the scorer and reviewer

Skip this step if you only need the final training pass. Otherwise, train the scorer and reviewer with the saved teacher scores.

```sh
jobs/submit.sh strict_accelerated --flavor h200 --timeout 1h --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e STEP=fit -e LABELS=/dataset/data/fast_distillation -e RUN=/bucket/runs/fit
```

To make the training targets again, omit `-e LABELS`. The job then uses the strict set model to score the candidates. To use the new scorer and reviewer, add `-e FIT=/bucket/runs/fit` to the final training job.

The job prepares the training data and trains the two models in five steps.

1. Reserve 20,000 distinct teacher strings for timing. Remove matches to those strings from the fast training data. This leaves 16,260 human examples.
2. Score the candidates for 156,436 teacher strings. Drop 1,142 strings where the set model gives a held-out record at least 0.5.
3. Train the scorer on 155,294 teacher examples and 130,445 synthetic examples. Then use the human examples. For this step, give the human label 75% of the weight. Give the remaining 25% to the set model's score from a separate fold. Replace any held-out positive in these scores with its human label.
4. Reserve about a tenth of each set to learn when the scorer and the set model disagree. Use this estimate to select examples for the reviewer.
5. Start the reviewer from the strict set model. Train for one epoch on 88,834 teacher lists and 47,253 synthetic lists. Then train for two epochs on the 16,260 human examples. Keep the embeddings fixed. Leave missing records out of the list.

## Train on difficult examples

The [five training folds](institution-mining.md) supply the candidate lists. Use the human labels to mark each candidate as correct or incorrect. Set the loss mask to zero for each held-out record.

The final pass uses the 9,395 examples in `institution_replay`. The file includes 7,516 ordinary examples and all 1,879 difficult examples from `institution_reviewer`. Do not add the difficult examples a second time.

Keep the embeddings fixed. Train for one epoch with AdamW. Use a peak learning rate of 0.0000008 and a batch limit of 8,192 tokens. The first 5% of updates increase the rate. The remaining updates reduce it to zero. The published reviewer took 279 updates.

The scorer and the review rule stay fixed. Use the top four candidates if the second-highest score is below 0.1. Otherwise, use the top eight. Add any other candidate with a score of at least 0.5. Shuffle this list before the reviewer reads it. The reviewer returns each record with a final score of at least 0.4377.

See [the training and validation checks](institution-replay.md) for the expected counts. To check the published matcher without training, run the [validation and speed job](jobs.md#check-the-fast-matcher).
