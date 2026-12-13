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

The job checks the input files, weights and labels. By default, replay trains paired random-control and hard-example arms across three seeds (`1363`, `1364` and `1365`) and saves the complete matcher for seed 1363 in `model/`. Set `PRIMARY_ONLY=1` (`--primary-only` on `jobs/institution_replay.py`) to train only the primary seed-1363 hard reviewer when you do not need the paired control or extra seed checkpoints. Set `REPLAY_SCORER=1` (`--replay-scorer` on `jobs/institution_replay.py`) to also fine-tune the candidate scorer on the shortlist-omission rows in `institution_ranking`. Set `CALIBRATE_REVIEWER=1` (`--calibrate-reviewer`) in both `STEP=fit` and `STEP=replay` to keep `reserve_for_gate` strings held out across Phase 5 reviewer stages when fitting post-replay Platt parameters `(a, b)` in `model/router.safetensors` under `review-benefit-v2` (note that the upstream Phase 4 `SetModel` base checkpoint still trained on all `stage2` rows). Both `REPLAY_SCORER` and `CALIBRATE_REVIEWER` default to `0` because default packaging preserves full `stage2` reviewer recall and avoids promoting extra borderline distractors into the shortlist. Use `model/` for inference.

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

Reproducing the published v1 release checks file hashes against this audit and reads the frozen phase 3 and 4 inputs from `/fast`. You can also bootstrap a fresh fast model directly from phase 3 and phase 4 outputs without mounting a finished `/fast` bundle by setting `FAST_ROOT`, `AUDIT`, and `STRICT_VERIFY_RELEASE=0`. That path supports both `MODE=unseen` (the strict 1,255-institution holdout) and `MODE=full` (all training institutions, excluding `affiliations/validation` and the three full-mode test splits `affiliations/test`, `datacite/test`, and `openalex_sample/test`). Run `strict_accelerated.sh` with `STEP=audit` (or `jobs/strict_audit.py` directly with `--mode unseen` or `--mode full`) on a CPU job to write `audit.json` for a fresh build; its output does not replace the hashes for the released v1 bundle. `STEP=fit` writes `scorer.safetensors`, `reviewer.safetensors`, optional `router.safetensors` and `fit.json`, which `STEP=replay -e FIT=<fit_dir>` then packages into a complete `model/` folder.

### Build a full-mode fast bundle from phase 3 and 4 outputs

When `train.sh` finishes with `MODE=full` (for example in `/bucket/runs/train-full`), run the same audited five-fold mining and replay pipeline with `-e MODE=full -e STRICT_VERIFY_RELEASE=0 -e FAST_ROOT=/bucket/runs/train-full`:

1. Run `strict_accelerated` on `cpu-upgrade` with `-e STEP=audit -e RUN=/bucket/runs/fast-full-audit` to verify zero normalized overlap against `affiliations/validation` and the three full-mode test splits, producing `/bucket/runs/fast-full-audit/audit.json`.
2. Run `strict_accelerated` on `h200` with `-e STEP=fit -e AUDIT=/bucket/runs/fast-full-audit/audit.json -e RUN=/bucket/runs/fast-full-fit`, and in parallel run five `institution_crossfit` jobs (`SHARDS=5`, `SHARD=0..4`) on `h200` with `-e STEP=e5 -e AUDIT=/bucket/runs/fast-full-audit/audit.json -e RUN=/bucket/runs/fast-full-e5`.
3. Run five `institution_crossfit` jobs (`SHARDS=5`, `SHARD=0..4`) on `h200` with `-e STEP=mine -e E5_RUN=/bucket/runs/fast-full-e5 -e AUDIT=/bucket/runs/fast-full-audit/audit.json -e RUN=/bucket/runs/fast-full-mine`.
4. Run `strict_accelerated` on `cpu-upgrade` with `-e STEP=merge -e E5_RUN=/bucket/runs/fast-full-e5 -e MINE_RUN=/bucket/runs/fast-full-mine -e AUDIT=/bucket/runs/fast-full-audit/audit.json -e RUN=/bucket/runs/fast-full-merged`, and record the printed `MINED_SHA`.
5. Run `strict_accelerated` on `h200` with `-e STEP=replay -e PRIMARY_ONLY=1 -e FIT=/bucket/runs/fast-full-fit -e MINED=/bucket/runs/fast-full-merged -e MINED_SHA=<sha> -e AUDIT=/bucket/runs/fast-full-audit/audit.json -e RUN=/bucket/runs/fast-full-replay`. The packaged full-mode fast bundle is written to `/bucket/runs/fast-full-replay/model`. Because full-mode training includes the institutions held out in `affiliations_unseen_institutions`, evaluate full-mode bundles only on `affiliations/validation` or the three non-unseen test splits.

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

### Bootstrap and v3 scorer options

When training a fresh fast bundle directly from phase 3 and phase 4 models instead of repeating the released v1 checkpoint, `STEP=fit` accepts two sets of options.

| Setting | Default (v1 release) | Effect |
|---|---|---|
| `STRICT_VERIFY_RELEASE` | `1` | Set `STRICT_VERIFY_RELEASE=0` when training from a fresh `FAST_ROOT` and `AUDIT` rather than the frozen v1 release hashes |
| `MODE` | `unseen` | Use `MODE=unseen` for the strict 1,255-institution holdout, or `MODE=full` to train from full-institution phase 3 and 4 models |
| `QUERY_TOKENS` | `48` | Maximum E5 query content tokens used by the scorer (for example `QUERY_TOKENS=96` to match mmBERT's 96-token string limit) |
| `RECORD_TOKENS` | `48` | Maximum E5 record content tokens used by the scorer (for example `RECORD_TOKENS=64` to match mmBERT's 64-token record limit) |
| `ALIGN_K` | `8` | Candidates scored with layer-8 cross-token alignment (for example `ALIGN_K=16` to cover more dense and lexical candidates, including secondary acronym hits) |
| `CALIBRATE_REVIEWER` | `0` | Set `CALIBRATE_REVIEWER=1` in both `STEP=fit` and `STEP=replay` so `reserve_for_gate` strings stay held out across Phase 5 reviewer stages when fitting Platt parameters `(a, b)` in `router.safetensors` under `review-benefit-v2` at `threshold = 0.5` |

Setting `QUERY_TOKENS=96 RECORD_TOKENS=64 ALIGN_K=16` saves `scorer.safetensors` under the `e5-layer8-alignment-v3` schema. `FastMatcher` reads those limits from the checkpoint metadata automatically at inference time.

## Train on difficult examples

The [five training folds](institution-mining.md) supply the candidate lists. Use the human labels to mark each candidate as correct or incorrect. Set the loss mask to zero for each held-out record.

The final pass uses the 9,395 examples in `institution_replay`. The file includes 7,516 ordinary examples and all 1,879 difficult examples from `institution_reviewer`. Do not add the difficult examples a second time. Set `PRIMARY_ONLY=1` (`--primary-only` on `jobs/institution_replay.py`) to run only the primary seed-1363 hard reviewer instead of all three paired seeds.

Keep the embeddings fixed. Train for one epoch with AdamW. Use a peak learning rate of 0.0000008 and a batch limit of 8,192 tokens. The first 5% of updates increase the rate. The remaining updates reduce it to zero. The published reviewer took 279 updates.

By default, the scorer stays fixed during replay. Set `REPLAY_SCORER=1` to also fine-tune the scorer on the 283 shortlist-omission rows in `institution_ranking` paired with background rows (`replay_scorer` in `src/ror_set_point/training/interaction.py`). That pass adds a pairwise margin loss between omitted gold positives and active shortlist negatives and respects `m = 0` holdout masks.

The review rule selects the top four candidates if the second-highest score is below 0.1. Otherwise, it selects the top eight. It adds any other candidate with a score of at least 0.5 and shuffles the shortlist before the reviewer reads it. The v1 reviewer policy sets a raw sigmoid cutoff of 0.4377. By default at inference time, `FastMatcher` applies an exact decision-preserving monotone Platt shift (`a = 1.0`, `b = 0.25055`) that maps 0.4377 to `p >= 0.5` without changing any binary match decision. Pass `--raw-fast-scores` to emit unshifted reviewer sigmoids at the 0.4377 cutoff. Routers saved under schema `review-benefit-v2` can also store full out-of-fold Platt parameters `(a, b)` fitted on out-of-fold reviewer logits.

See [the training and validation checks](institution-replay.md) for the expected counts. To check the published matcher without training, run the [validation and speed job](jobs.md#check-the-fast-matcher).
