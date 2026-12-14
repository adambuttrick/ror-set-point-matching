"""Export aggregate test-suite metrics. Rates are percentages and paired differences are points."""
import argparse
import csv
import json
from pathlib import Path


# Map the frozen report keys to the two released matchers.
MODELS = {"hard": ("fast", "ror-set-point-fast"), "baseline": ("full", "ror-set-point")}
CONTROL_MODEL = {"control": ("fast_control", "ror-set-point-fast-control")}
RATES = ("exact", "precision", "recall", "f1")
LINKS = ("gold", "named", "tp", "fp", "fn")


def _pct(value):
    return None if value is None else round(100 * value, 8)


def _comparisons(row, entry, model, *, include_control=False):
    """Keep paired estimates on the fast row. A group can have deltas without intervals."""
    fast = model == "fast"
    ci = entry.get("intervals", {}) if fast else {}
    for field in ("clusters", "effective_clusters", "resamples", "seed"):
        row[field] = ci.get(field)
    row["max_cluster_share_pct"] = _pct(ci.get("max_cluster_share"))
    metrics = entry["metrics"]
    comparisons = (("hard", "fast", "pct", None), ("hard_vs_baseline", "fast_vs_full", "pp", "baseline"))
    if include_control:
        comparisons = comparisons + (("hard_vs_control", "fast_vs_control", "pp", "control"),)
    for key, label, unit, other in comparisons:
        for metric in RATES:
            prefix = f"{label}_{metric}"
            if unit == "pp":
                a, b = metrics["hard"][metric], metrics[other][metric]
                row[prefix + "_delta_pp"] = _pct(a - b) if fast and a is not None and b is not None else None
            low, high = ci.get(key, {}).get(metric, (None, None))
            row[f"{prefix}_ci95_low_{unit}"] = _pct(low)
            row[f"{prefix}_ci95_high_{unit}"] = _pct(high)
            row[prefix + "_dropped_draws"] = ci.get("dropped", {}).get(key, {}).get(metric, 0) if ci else None


def _rows(report, *, include_control=False):
    models = {**MODELS, **CONTROL_MODEL} if include_control else MODELS
    for split, result in report["splits"].items():
        for tag, entry in result["groups"].items():
            for key, (model, title) in models.items():
                m = entry["metrics"][key]
                row = dict(split=split, tag=tag, model=model, model_name=title, rows=entry["rows"],
                           exact_hits=m["exact_hits"])
                row.update({k + "_pct": _pct(m[k]) for k in RATES})
                row.update({k: m[k] for k in LINKS})
                row.update(nil=m["nil"], nil_answered=m["nil_answered"], nil_rate_pct=_pct(m["nil_rate"]),
                           known_records=result.get("known_records"))
                for kind in ("known", "new"):
                    links = m["by_record"][kind]
                    row.update({f"{kind}_{k}": links[k] for k in LINKS})
                    row.update({f"{kind}_{k}_pct": _pct(links[k]) for k in ("precision", "recall", "f1")})
                held = {}
                if split == "affiliations_unseen_institutions" and tag == "all":
                    held = result["held_out"][key]
                for k in ("rows", "records", "exact_hits", "tp", "gold"):
                    row["held_out_" + k] = held.get(k)
                for k in ("exact_match", "micro_recall", "macro_recall"):
                    row[f"held_out_{k}_pct"] = _pct(held.get(k))
                _comparisons(row, entry, model, include_control=include_control)
                yield row


def export(report, path, *, include_control=False):
    """Write one row per split, group and released model. Return the number of data rows."""
    rows = list(_rows(report, include_control=include_control))
    if not rows:
        raise ValueError("expected test suite groups")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", required=True, help="JSON report produced by institution_eval.py")
    ap.add_argument("--out", required=True, help="destination CSV path")
    ap.add_argument("--include-control", action="store_true",
                    help="also export fast_control rows and fast_vs_control paired columns")
    a = ap.parse_args(argv)
    with Path(a.report).open(encoding="utf-8") as stream:
        report = json.load(stream)
    n = export(report, a.out, include_control=a.include_control)
    print(f"{a.out}: {n} rows")


if __name__ == "__main__":
    main()
