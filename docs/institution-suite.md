# Fast matcher results on four tests

The [evaluation job](https://huggingface.co/jobs/cometadata/6b1e0d4883f78225c4a1fe74) used three models with the same [strict training split](training-5-fast.md#check-the-training-split). The full model reads all candidates. The original fast reviewer and the [final reviewer](institution-replay.md) read the same short lists. The final reviewer trained on difficult examples with seed 1363.

**The final training pass improved precision and reduced recall on all four tests.** The strict full model had the highest precision on each test. On the OpenAlex sample, the final pass prevented 77 incorrect links at a cost of 88 correct links.

Download the [CSV with all 207 rows](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) or the [aggregate JSON report](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/report.json). The [speed comparison](inference.md#speed-on-one-h200) uses separate training strings. We repeated the unseen test during development. The intervals do not account for those comparisons.

## Test results

Exact match requires the entire gold set. Precision, recall and F1 pool links within each group. TP, FP and FN count correct, spurious and missed links. The source and script tables partition the same inputs in different ways. Some normalized texts occur across tests, so there is no pooled score.

| Test | Model | Rows | Precision | Recall | F1 | Exact match | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Affiliations | Hard 5× | 1,947 | 96.28% | 93.79% | 95.02% | 91.53% | 1,813 | 70 | 120 |
| | Original 5× | 1,947 | 95.93% | 93.95% | 94.93% | 91.37% | 1,816 | 77 | 117 |
| | Full | 1,947 | 96.65% | 93.95% | 95.28% | 91.78% | 1,816 | 63 | 117 |
| DataCite | Hard 5× | 3,000 | 97.50% | 95.47% | 96.47% | 94.00% | 2,884 | 74 | 137 |
| | Original 5× | 3,000 | 97.47% | 95.66% | 96.56% | 94.17% | 2,890 | 75 | 131 |
| | Full | 3,000 | 97.81% | 94.77% | 96.27% | 93.50% | 2,863 | 64 | 158 |
| OpenAlex sample | Hard 5× | 40,000 | 95.80% | 93.88% | 94.83% | 91.13% | 39,291 | 1,722 | 2,563 |
| | Original 5× | 40,000 | 95.63% | 94.09% | 94.85% | 91.17% | 39,379 | 1,799 | 2,475 |
| | Full | 40,000 | 96.12% | 93.71% | 94.90% | 91.17% | 39,220 | 1,583 | 2,634 |
| Unseen institutions | Hard 5× | 1,957 | 94.63% | 87.37% | 90.85% | 84.31% | 2,289 | 130 | 331 |
| | Original 5× | 1,957 | 94.22% | 87.75% | 90.87% | 84.26% | 2,299 | 141 | 321 |
| | Full | 1,957 | 95.37% | 88.09% | 91.59% | 85.23% | 2,308 | 112 | 312 |

### Precision differences

Differences use unrounded scores for the hard-example reviewer minus each reference, in percentage points. We grouped rows that share a correct institution. We also grouped identical normalized strings with empty labels. We drew 5,000 samples of these groups to get paired 95% intervals. The OpenAlex sample has 14,386 groups. Because their sizes differ greatly, the effective count is only about eight. The intervals describe uncertainty for these fixed models. They do not account for repeated evaluations, multiple subgroup comparisons or training variation.

| Test | vs original 5× | 95% interval | vs full model | 95% interval |
|---|---:|---:|---:|---:|
| Affiliations | +0.35 | +0.10 to +0.63 | −0.36 | −1.00 to +0.26 |
| DataCite | +0.03 | −0.01 to +0.10 | −0.32 | −0.70 to +0.06 |
| OpenAlex sample | +0.17 | +0.13 to +0.28 | −0.32 | −0.51 to −0.21 |
| Unseen institutions | +0.40 | +0.20 to +0.67 | −0.75 | −1.74 to +0.54 |

## Source and label breakdowns for the hard-example reviewer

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

The repository classifies a string as non-Latin when fewer than half of its letters are Latin. In Affiliations, 695 of the 749 rows in the OpenAlex non-Latin source pass this rule, and 13 more rows come from the other sources. The DataCite non-Latin group has only 48 rows, so its precision estimate is particularly uncertain.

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

We removed the unseen split from the original training sets before strict training. Its OpenAlex development rows are separate from the 40,000-row test. On the 1,755 links to 637 held-out institutions, the hard-example reviewer found 1,572, giving 89.57% micro recall and 88.84% macro recall. All three models reproduced the [earlier unseen test results](institution-replay.md#unseen-test).

| Source | Rows | Precision | Recall | F1 | Exact match |
|---|---:|---:|---:|---:|---:|
| Crossref | 228 | 98.78% | 91.70% | 95.11% | 93.42% |
| OpenAlex | 315 | 96.29% | 89.63% | 92.84% | 87.62% |
| OpenAlex non-Latin | 250 | 95.15% | 87.11% | 90.95% | 86.00% |
| OpenAlex development v1 | 575 | 94.07% | 88.71% | 91.31% | 80.17% |
| OpenAlex development v2 | 589 | 92.95% | 83.72% | 88.09% | 82.34% |


## Reproduction

Use the [validation job](jobs.md#check-the-fast-matcher) for development. The following command runs all four tests on the published models. It checks the training report, model files, registry and split hashes. It stops if the validation counts change.

```sh
jobs/submit.sh institution_eval --flavor h200 --timeout 25m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e RUN=/bucket/runs/fast-suite -e FINAL_EVAL=1
```

Each model runs once per split. The job writes `report.json`, `results.csv` and one summary per split. It keeps individual answers in memory only. The report omits intersections with fewer than ten rows. An empty rate means its denominator was zero.

The CSV gives percentages for rates and percentage points for differences. A known record has a positive label in either audited training stage of the set model. The known and new groups differ from the list of 1,255 held-out institutions.
