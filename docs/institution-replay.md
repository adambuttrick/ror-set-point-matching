# Check the fast matcher

Use the [validation job](jobs.md#check-the-fast-matcher) to check the published model and [measure speed](inference.md#speed-on-one-h200). The job needs one H200. It reads the validation split and separate training strings for timing. It does not run the tests.

## Check the training data

The final training pass uses the [five training folds](institution-mining.md). For each string, the fold model supplies the list of records to review. Keep the records it found, even if the list lacks a correct record. Use the human labels to mark each candidate. Ignore the 1,255 held-out institutions when calculating the loss.

The training job excludes timing strings, conflicting labels, duplicate strings and lists with no usable candidates. This leaves 16,249 distinct strings. The published matcher uses 1,879 difficult examples and 7,516 other examples from this set. Each string occurs once in the final pass.

Check the [training file](institution-mining.md#use-the-training-files) before you repeat [phase 5](training-5-fast.md#repeat-the-final-training-pass). The training job reconstructs the folds and candidate lists. With the published inputs, it also checks the labels, masks and row order against `institution_replay`.

| Training measure | Published matcher |
|---|---:|
| Seed | 1363 |
| Training strings | 9,395 |
| Strings with a requested list of four records | 7,579 |
| Candidate positions | 44,844 |
| Optimizer steps | 279 |

The requested list length can differ from the actual length. The reviewer also receives any other candidate with a first score of at least 0.5.

## Unseen validation

Both matchers use the [strict institution split](training-5-fast.md#check-the-training-split) and the same retriever. The full matcher here uses the [strict weights](inference.md#strict-full-matcher). Both use packed batches.

The validation split contains 1,914 strings and 3,292 correct links. Exact match requires the complete set of correct records for a string. Precision and recall count individual links.

| Matcher | Exact answers | Exact match | Correct links | Incorrect links | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| ror-set-point | 1,555 | 81.24% | 2,875 | 95 | 96.80% | 87.33% |
| ror-set-point-fast (`control`, pre-replay) | 1,570 | 82.03% | 2,887 | 101 | 96.62% | 87.70% |
| ror-set-point-fast | 1,564 | 81.71% | 2,876 | 97 | 96.74% | 87.36% |

Of these strings, 1,654 name a held-out institution. They contain 1,844 links to 618 held-out institutions. Micro recall counts these links together. Macro recall gives each institution equal weight.

| Matcher | Links found | Micro recall | Macro recall | Exact match on these strings |
|---|---:|---:|---:|---:|
| ror-set-point | 1,607 | 87.15% | 89.12% | 79.75% |
| ror-set-point-fast (`control`, pre-replay) | 1,608 | 87.20% |  |  |
| ror-set-point-fast | 1,601 | 86.82% | 89.25% | 80.11% |

The fast matcher can only select records on its short list. The lists contained 3,118 correct links, including 1,752 links to held-out institutions.

Compared with the pre-replay `control` reviewer, hard-example replay trades recall for precision. On unseen validation, replay removes 4 false positives (101 to 97), lifting precision from 96.62% to 96.74%. At the same time, it loses 11 true positives (2,887 to 2,876), 7 held-out true positives (1,608 to 1,601) and 6 exact answers (1,570 to 1,564). On unseen test ([docs/institution-suite.md](institution-suite.md#pre-replay-control-comparison)), replay raises precision from 94.22% to 94.63% and moves exact answers from 1,649 to 1,650, while lowering recall from 87.75% to 87.37% and held-out true positives from 1,582 to 1,572. Run `python jobs/suite_csv.py --report <report.json> --out <results.csv> --include-control` to include the pre-replay `control` rows in the exported CSV.

## Check the output

After the validation job finishes, compare `validation.json` with the counts above. If the counts differ from the saved report, the job stops. Check the model files, data version and GPU type. To compare speed, use the median of the three runs in `report.json`.

Use validation for model choices. The [test results](institution-suite.md) cover four test splits and give separate scores by source and script.
