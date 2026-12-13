# Train the reviewer on difficult examples

The [training job](https://huggingface.co/jobs/cometadata/6b1e0653cc12545d65661eff) compared three versions of the fast matcher. One kept the original reviewer. One added a random sample to the training data. The third added [difficult training examples](institution-mining.md). The strict full model gives the reference scores.

**We selected the reviewer trained on difficult examples with seed 1363.** Of the fast models, we preferred the one that made fewer incorrect assignments. On [unseen test](#unseen-test), it made 11 fewer incorrect links and missed ten more correct links than the original reviewer. Both processed about five times as many strings per second as the strict full model.

The full model still had the highest precision. Neither fast model met the original goal of ten times the speed with no loss of quality. See [the four tests](institution-suite.md) for results by source and script.

On validation, all three runs with difficult examples had higher precision and lower recall than their random controls. They also had lower exact match. The primary run removed four incorrect links and 11 correct links compared with the original reviewer. Seven of the lost links were to held-out institutions. It added no links.

## Unseen validation

Each model scored the same 1,914 validation rows. These rows had 3,292 correct links, including 1,844 to 618 held-out institutions. Both references reproduced their previous aggregate scores exactly. The original goal required equal or higher scores on all five measures.

| Reviewer | Seed | Exact answers | Correct links | False positives | Precision | Recall | Held-out links found | Held-out micro recall | Held-out macro recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict full model | — | 1,555 | 2,875 | 95 | 96.80% | 87.33% | 1,607 | 87.15% | 89.12% |
| Unchanged accelerated | — | 1,570 | 2,887 | 101 | 96.62% | 87.70% | 1,608 | 87.20% | 89.81% |
| Random | 1363 | 1,566 | 2,882 | 101 | 96.61% | 87.55% | 1,605 | 87.04% | 89.60% |
| Hard | 1363 | 1,564 | 2,876 | 97 | 96.74% | 87.36% | 1,601 | 86.82% | 89.25% |
| Random | 1364 | 1,569 | 2,887 | 102 | 96.59% | 87.70% | 1,607 | 87.15% | 89.78% |
| Hard | 1364 | 1,564 | 2,878 | 98 | 96.71% | 87.42% | 1,603 | 86.93% | 89.57% |
| Random | 1365 | 1,567 | 2,884 | 102 | 96.58% | 87.61% | 1,606 | 87.09% | 89.77% |
| Hard | 1365 | 1,564 | 2,878 | 98 | 96.71% | 87.42% | 1,602 | 86.88% | 89.41% |

The accelerated shortlists contained the same 3,118 correct links, including 1,752 held-out links, for every run. Against the unchanged reviewer, the primary hard run changed 15 answers. Two became exact and eight stopped being exact. Three of the 11 lost correct links had also been found by the full model. The other eight were gains the original reviewer had made over the full model.

### Paired effects

The table gives differences in percentage points for seed 1363, with 95% percentile intervals from 5,000 paired bootstrap samples. Each draw resamples 721 connected groups of rows linked by shared gold institutions or normalized texts. The intervals describe variation across validation groups conditional on these fitted models. Repeated training seeds reuse the same validation rows.

| Hard replay compared with | Exact match | Precision | Recall | Held-out micro recall | Held-out macro recall |
|---|---:|---:|---:|---:|---:|
| Random | −0.10 [−0.45, +0.20] | +0.12 [−0.08, +0.25] | −0.18 [−0.42, 0.00] | −0.22 [−0.52, 0.00] | −0.35 [−0.96, +0.31] |
| Unchanged | −0.31 [−0.70, −0.05] | +0.12 [−0.02, +0.23] | −0.33 [−0.71, −0.18] | −0.38 [−0.77, −0.16] | −0.56 [−1.08, −0.10] |

Against random sampling, hard replay changed 14 answers. It added one correct link and removed seven, while adding one false positive and removing five. All five paired intervals include zero. Against the unchanged reviewer, the validation interval for precision includes zero, while the intervals for exact match and all three recall measures fall below zero. Both updated reviewers used lists from separate training folds and more human labels. The comparison cannot separate these two effects.

## Throughput

Each trial timed the same 20,000 distinct training strings on one H200 with 21 lexical workers. Measurements cover retrieval through JSON serialization after warmup, excluding startup and disk I/O. The second trial reversed the order. Speedups use unrounded median rates from the same job. The two fine-tuned versions use the primary seed.

| Model | Trial 1 (strings/s) | Trial 2 | Trial 3 | Median | Speedup |
|---|---:|---:|---:|---:|---:|
| Strict full model | 617 | 625 | 615 | 617 | 1.00× |
| Unchanged accelerated | 3,337 | 3,134 | 3,335 | 3,335 | 5.40× |
| Random | 3,127 | 3,329 | 3,213 | 3,213 | 5.21× |
| Hard | 3,347 | 3,226 | 3,330 | 3,330 | 5.40× |

All three accelerated paths cleared 5×. They use the same inference code and the small timing differences sit within the observed trial variation. At their respective validation counts of correct links, the primary hard-example reviewer would need to reduce false positives from 97 to 95 and the original reviewer from 101 to 95 to reach the strict model's precision.

## Matched training runs

The job verifies the original strict audit, foundation weights, training files, validation file, registry, held-out IDs and mined dataset. It reconstructs every institution fold, shortlist and error from the saved training scores. It excludes timing strings, conflicting labels, repeated exact strings and fully masked lists. This leaves 16,249 usable human examples. The natural shortlist from the fold model is the training input. Its targets are the binary human decisions for the candidates present. All 1,255 outer held-out records are masked in the loss.

Each pair starts from independent copies of the same 22-layer reviewer. Both copies train on the same 7,516 ordinary examples. The hard version also sees all 1,879 verified reviewer errors. The random version instead includes 1,879 draws without replacement from the full eligible pool, matched by institution fold and shortlist width. The random sample can include errors. We draw the shared 7,516 rows from outside the union of the two samples. No text occurs twice in one training run.

Each run uses one epoch, frozen embeddings, AdamW, peak learning rate 0.0000008, 5% warmup and linear decay. To match the number of optimizer updates, each pair shuffles the aligned examples identically and reserves the longer sequence at each position when planning batches of up to 8,192 tokens. Each model processes its actual tokens. Both see the same number of candidate positions, with small differences in how many are masked.

Seed 1363 is the primary comparison. Seeds 1364 and 1365 repeat training with new random draws, ordinary examples and shuffles. All six checkpoints are saved and reloaded before scoring. The original scorer, retriever and review rule stay fixed. The job verifies identical candidate IDs, order and review widths on every validation string. Every string receives review, with four candidates if the runner-up scores below 0.1 and eight otherwise, plus any additional first-pass positives. The acceptance cutoff stays at 0.4377.

| Seed | Examples per run | Hard cases in random draw | Four-candidate rows | Candidate positions | Optimizer steps |
|---|---:|---:|---:|---:|---:|
| 1363 | 9,395 | 292 | 7,579 | 44,844 | 279 |
| 1364 | 9,395 | 300 | 7,568 | 44,888 | 279 |
| 1365 | 9,395 | 298 | 7,601 | 44,756 | 278 |

## Unseen test

The [separate H200 evaluation](https://huggingface.co/jobs/cometadata/6b1e0a1883f78225c4a1fc75) compares the primary hard-example reviewer (seed 1363), the original accelerated reviewer and the strict full model. The frozen training report pins the scorer, both reviewer checkpoints and both routers by SHA-256. The job checks the original exclusions and split hashes and requires the aggregate validation scores to reproduce before running test. It skips random controls and additional seeds. It scores each model once on unseen test and saves only aggregate statistics.

We had already used this split for the original reviewer and earlier experiments. Treat the scores as a repeat benchmark. The paired intervals describe uncertainty on this split and do not account for the earlier rounds of model development.

The job reproduced all three validation results and both reference models' previous test scores. There were 1,957 test strings and 2,620 gold links, including 1,755 links to 637 held-out institutions.

| Model | Exact answers | Exact match | Correct links | False positives | Precision | Recall | Held-out links found | Held-out micro recall | Held-out macro recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict full model | 1,668 | 85.23% | 2,308 | 112 | 95.37% | 88.09% | 1,583 | 90.20% | 89.91% |
| Original accelerated | 1,649 | 84.26% | 2,299 | 141 | 94.22% | 87.75% | 1,582 | 90.14% | 89.29% |
| Hard examples | 1,650 | 84.31% | 2,289 | 130 | 94.63% | 87.37% | 1,572 | 89.57% | 88.84% |

Relative to the original reviewer, hard-example training changed 23 answers. Six became exact and five lost exact match. It removed 11 false positives and added none. It also removed 11 correct links and added one. All ten net lost links were to held-out institutions. Use the original reviewer if recall matters more than precision among the two fast models.

The following differences are in percentage points, computed from unrounded rates for hard replay minus each reference. The intervals use 5,000 paired bootstrap draws of 801 connected groups of test strings.

| Metric | Compared with original | Paired 95% interval | Compared with full model | Paired 95% interval |
|---|---:|---:|---:|---:|
| Exact match | +0.05 | −0.23 to +0.33 | −0.92 | −2.45 to +0.87 |
| Precision | +0.40 | +0.20 to +0.67 | −0.75 | −1.79 to +0.52 |
| Recall | −0.38 | −0.66 to 0.00 | −0.73 | −1.83 to +0.76 |
| Held-out micro recall | −0.57 | −1.05 to −0.07 | −0.63 | −1.95 to +1.12 |
| Held-out macro recall | −0.46 | −0.98 to −0.03 | −1.08 | −2.55 to +0.35 |

The full model scored higher on all five measures. The intervals against the full model include zero and also allow meaningful losses. Neither comparison establishes equal quality.

### Timing in the test job

The same job timed three warm trials on 20,000 distinct training strings with 21 lexical workers and one H200. Both accelerated paths reached a median 5.03× speedup. The small difference between the reviewers is within the observed timing variation.

| Model | Trial 1 (strings/s) | Trial 2 | Trial 3 | Median | Speedup |
|---|---:|---:|---:|---:|---:|
| Strict full model | 623 | 628 | 621 | 623 | 1.00× |
| Original accelerated | 3,096 | 3,134 | 3,163 | 3,134 | 5.03× |
| Hard examples | 3,139 | 3,118 | 3,374 | 3,139 | 5.03× |

## Reproduction

Use [phase 5](training-5-fast.md) to repeat training. The [training report](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/blob/main/training_data/report.json) gives the sample hashes, checkpoint hashes and aggregate scores. The paths in that report refer to the original jobs.

Use the [release check](jobs.md#check-the-fast-matcher) to repeat validation and timing. Use the [four-test job](institution-suite.md#reproduction) to repeat the final evaluation with the published weights.
