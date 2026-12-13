"""Aggregate metrics for institutions held out of training."""
import json
from collections import Counter


UNSEEN = "affiliations_unseen_institutions"
SIZES = {"validation": 1914, "test": 1957}


def held_out_metrics(rows, predictions, records, held):
    """Match score.py --record-group. Exact match still requires the full set on mixed rows."""
    hits, counts = Counter(), Counter()
    exact = strings = 0
    for row, pred in zip(rows, predictions, strict=True):
        gold = {y for x in row["ror_ids"] if (y := records.resolve(x))}
        targets = gold & held
        if targets:
            answer = {records.resolve(x) or x for x, _ in pred}
            counts.update(targets)
            hits.update(targets & answer)
            strings += 1
            exact += answer == gold
    if not strings:
        raise ValueError("split has no links to held-out institutions")
    macro = sum(hits[rid] / n for rid, n in counts.items()) / len(counts)
    return dict(rows=strings, records=len(counts), exact_hits=exact, exact_match=exact / strings,
                tp=hits.total(), gold=counts.total(), micro_recall=hits.total() / counts.total(), macro_recall=macro)


def save(out, name, result):
    with (out / f"{name}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
