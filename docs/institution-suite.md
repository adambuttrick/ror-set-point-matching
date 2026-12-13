# Full and fast matcher results with the same institution holdout

Both matchers use the same retriever and [strict training split](training-5-fast.md#check-the-training-split). Training excluded all evaluation strings and positive labels for 1,255 institutions. The full matcher (`ror-set-point`) reads every candidate. The fast matcher (`ror-set-point-fast`) ranks the candidates and reviews a short list.

**The full matcher had higher precision on all four tests.** The fast matcher had higher recall on DataCite and the OpenAlex sample. It had lower recall on Affiliations and unseen institutions. See the [speed comparison](inference.md#speed-on-one-h200) for throughput on distinct training strings.

Download the [aggregate results](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) from the [evaluation job](https://huggingface.co/jobs/cometadata/6b1e0d4883f78225c4a1fe74). The [main results table](evaluation.md#test-splits) also includes the full matcher with standard weights. Some unseen test strings occurred in its training data.

## Test results

Exact match requires the entire gold set. Precision, recall and F1 pool links within each group. TP, FP and FN count correct, spurious and missed links. The source and script tables partition the same inputs in different ways. Some normalized texts occur across tests, so there is no pooled score.

| Test | Model | Rows | Precision | Recall | F1 | Exact match | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Affiliations | ror-set-point | 1,947 | 96.65% | 93.95% | 95.28% | 91.78% | 1,816 | 63 | 117 |
| | ror-set-point-fast | 1,947 | 96.28% | 93.79% | 95.02% | 91.53% | 1,813 | 70 | 120 |
| DataCite | ror-set-point | 3,000 | 97.81% | 94.77% | 96.27% | 93.50% | 2,863 | 64 | 158 |
| | ror-set-point-fast | 3,000 | 97.50% | 95.47% | 96.47% | 94.00% | 2,884 | 74 | 137 |
| OpenAlex sample | ror-set-point | 40,000 | 96.12% | 93.71% | 94.90% | 91.17% | 39,220 | 1,583 | 2,634 |
| | ror-set-point-fast | 40,000 | 95.80% | 93.88% | 94.83% | 91.13% | 39,291 | 1,722 | 2,563 |
| Unseen institutions | ror-set-point | 1,957 | 95.37% | 88.09% | 91.59% | 85.23% | 2,308 | 112 | 312 |
| | ror-set-point-fast | 1,957 | 94.63% | 87.37% | 90.85% | 84.31% | 2,289 | 130 | 331 |

### Precision differences

We subtracted the full matcher's precision from the fast matcher's precision before rounding. The table gives differences and paired 95% intervals in percentage points.

| Test | Fast minus full | 95% interval |
|---|---:|---:|
| Affiliations | −0.36 | −1.00 to +0.26 |
| DataCite | −0.32 | −0.70 to +0.06 |
| OpenAlex sample | −0.32 | −0.51 to −0.21 |
| Unseen institutions | −0.75 | −1.74 to +0.54 |

We grouped rows that share a correct institution. We also grouped identical normalized strings with empty labels. We drew 5,000 samples of these groups to estimate the intervals. The OpenAlex sample has 14,386 groups. Because their sizes differ greatly, the effective count is only about eight.

We repeated the unseen test. The intervals describe uncertainty for these fixed models. They do not account for repeated evaluations, multiple subgroup comparisons or training variation.

### Held-out institutions

Of the 1,957 unseen test strings, 1,694 name a held-out institution. These strings have 1,755 links to 637 held-out institutions. Micro recall counts these links. Macro recall averages recall across the 637 institutions. Exact match requires the complete set of links for each of the 1,694 strings.

| Model | Held-out links found | Micro recall | Macro recall | Exact match |
|---|---:|---:|---:|---:|
| ror-set-point | 1,583 | 90.20% | 89.91% | 84.12% |
| ror-set-point-fast (`control`, pre-replay) | 1,582 | 90.14% |  |  |
| ror-set-point-fast | 1,572 | 89.57% | 88.84% | 83.29% |

### Pre-replay control comparison

The evaluation job also scores `control`, the initial fast reviewer before the final hard-example replay pass. Comparing `control` with `ror-set-point-fast` shows a precision-for-recall trade-off on unseen institutions.

| Split | Model | Exact answers | Precision | Recall | Held-out TP |
|---|---|---:|---:|---:|---:|
| Unseen validation (1,914 rows) | ror-set-point-fast (`control`, pre-replay) | 1,570 | 96.62% | 87.70% | 1,608 |
| | ror-set-point-fast (post-replay) | 1,564 | 96.74% | 87.36% | 1,601 |
| Unseen test (1,957 rows) | ror-set-point-fast (`control`, pre-replay) | 1,649 | 94.22% | 87.75% | 1,582 |
| | ror-set-point-fast (post-replay) | 1,650 | 94.63% | 87.37% | 1,572 |

On unseen validation, pre-replay `control` reaches 2,887 TP and 101 FP, compared with 2,876 TP and 97 FP after replay. That removes 4 false positives while losing 11 true positives, 7 held-out true positives and 6 exact answers. On unseen test, replay lifts precision by 0.41 percentage points (141 to 130 FP) and gains 1 exact answer (1,649 to 1,650). That gain costs 10 true positives, all on held-out institutions (2,299 to 2,289 overall TP; 1,582 to 1,572 held-out TP), keeping F1 nearly unchanged at 90.85% vs 90.87%.

## Fast matcher results by source and label

The three Affiliations sources sum to 1,947. The separate 40,000-row OpenAlex test has two random samples. Each row also carries a confidence level assigned to the reference label.

| Test | Group | Rows | Precision | Recall | F1 | Exact match | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Affiliations | Crossref | 447 | 97.53% | 96.15% | 96.83% | 93.51% | 12 | 19 |
| | OpenAlex | 751 | 96.32% | 94.52% | 95.41% | 91.48% | 29 | 44 |
| | OpenAlex non-Latin | 749 | 95.24% | 91.05% | 93.10% | 90.39% | 29 | 57 |
| DataCite | Direct name | 2,140 | 98.71% | 96.78% | 97.73% | 96.12% | 27 | 69 |
| | Other | 860 | 94.53% | 92.28% | 93.39% | 88.72% | 47 | 68 |
| OpenAlex sample | v1 | 20,000 | 96.11% | 93.22% | 94.64% | 90.95% | 798 | 1,436 |
| | v2 | 20,000 | 95.49% | 94.55% | 95.02% | 91.31% | 924 | 1,127 |
| | High confidence | 35,642 | 97.01% | 97.48% | 97.24% | 95.12% | 1,092 | 915 |
| | Medium confidence | 4,023 | 86.22% | 71.04% | 77.90% | 59.09% | 582 | 1,485 |
| | Low confidence | 335 | 82.80% | 58.63% | 68.65% | 50.75% | 48 | 163 |

DataCite direct names match a display name, acronym, alias or label of the sole resolved gold record after `common.text.normalize`. This rule counts one more row than the historical [evaluation note](evaluation.md#notes). The full DataCite score uses all 3,000 rows.

### Script

The repository classifies a string as non-Latin when fewer than half of its letters are Latin. In Affiliations, 695 of the 749 strings from the OpenAlex non-Latin source meet this rule. Another 13 come from the other two sources. The DataCite non-Latin group has only 48 rows, so its precision estimate is particularly uncertain.

| Test | Script | Rows | Precision | Recall | F1 | Exact match | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Affiliations | Latin | 1,239 | 96.88% | 94.78% | 95.82% | 92.01% | 41 | 70 |
| | Non-Latin | 708 | 94.91% | 91.54% | 93.20% | 90.68% | 29 | 50 |
| DataCite | Latin | 2,952 | 97.86% | 95.49% | 96.66% | 94.28% | 62 | 134 |
| | Non-Latin | 48 | 78.95% | 93.75% | 85.71% | 77.08% | 12 | 3 |
| OpenAlex sample | Latin | 39,436 | 95.86% | 93.91% | 94.88% | 91.18% | 1,679 | 2,522 |
| | Non-Latin | 564 | 90.42% | 90.83% | 90.63% | 87.59% | 43 | 41 |
| Unseen institutions | Latin | 1,681 | 94.91% | 87.54% | 91.08% | 84.47% | 112 | 297 |
| | Non-Latin | 276 | 91.82% | 85.59% | 88.60% | 83.33% | 18 | 34 |

### Unseen institutions by source

This table covers all 1,957 unseen test strings, including 263 with no correct links. The split procedure moved the OpenAlex v1 and v2 rows out of the training pool. The separate OpenAlex test uses the 40,000 rows of `openalex_sample` test.

| Source | Rows | Precision | Recall | F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| Crossref | 228 | 98.78% | 91.70% | 95.11% | 93.42% |
| OpenAlex | 315 | 96.29% | 89.63% | 92.84% | 87.62% |
| OpenAlex non-Latin | 250 | 95.15% | 87.11% | 90.95% | 86.00% |
| OpenAlex training pool v1 | 575 | 94.07% | 88.71% | 91.31% | 80.17% |
| OpenAlex training pool v2 | 589 | 92.95% | 83.72% | 88.09% | 82.34% |

## Reproduction

Use the [validation job](jobs.md#check-the-fast-matcher) to check the models without running the tests. For a final evaluation, run all four tests with the command below. The job checks the training report, model files, registry and split hashes. It stops if the validation counts change.

```sh
jobs/submit.sh institution_eval --flavor h200 --timeout 25m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e RUN=/bucket/runs/fast-suite -e FINAL_EVAL=1
```

Each model runs once per split. The job writes `report.json`, `results.csv` and one summary per split. It keeps individual answers in memory only. The report omits intersections with fewer than ten rows. An empty rate means its denominator was zero.

The CSV has one row per matcher for each of 69 groups. The `model` column gives `full` or `fast`. The `model_name` column gives the name in the results table. Rates use percentages. The `fast_vs_full_*` columns on the fast row give paired differences in percentage points. A positive difference means the fast matcher scored higher. To also export the pre-replay `control` rows (`fast_control` / `ror-set-point-fast-control`) and `fast_vs_control_*` paired columns from `report.json`, run `python jobs/suite_csv.py --report <report.json> --out <results.csv> --include-control`.

A known record has a positive label in either audited training stage of the set model. The known and new groups differ from the list of 1,255 held-out institutions.
