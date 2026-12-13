"""Export aggregate test-suite metrics. Rates are percentages and paired differences are points."""
import csv
from pathlib import Path


MODELS = {"hard": "Hard-example reviewer (5×)", "control": "Original reviewer (5×)",
          "baseline": "Strict full model"}
RATES = ("exact", "precision", "recall", "f1")
LINKS = ("gold", "named", "tp", "fp", "fn")


def _pct(value):
    return None if value is None else round(100 * value, 8)


def _comparisons(row, entry, model):
    """Keep paired estimates on the hard row. A group can have deltas without intervals."""
    hard = model == "hard"
    ci = entry.get("intervals", {}) if hard else {}
    for field in ("clusters", "effective_clusters", "resamples", "seed"):
        row[field] = ci.get(field)
    row["max_cluster_share_pct"] = _pct(ci.get("max_cluster_share"))
    metrics = entry["metrics"]
    for reference in MODELS:
        paired = reference != "hard"
        key = "hard_vs_" + reference if paired else "hard"
        unit = "pp" if paired else "pct"
        for metric in RATES:
            prefix = f"{key}_{metric}"
            if paired:
                a, b = metrics["hard"][metric], metrics[reference][metric]
                row[prefix + "_delta_pp"] = _pct(a - b) if hard and a is not None and b is not None else None
            low, high = ci.get(key, {}).get(metric, (None, None))
            row[f"{prefix}_ci95_low_{unit}"] = _pct(low)
            row[f"{prefix}_ci95_high_{unit}"] = _pct(high)
            row[prefix + "_dropped_draws"] = ci["dropped"][key].get(metric, 0) if ci else None


def _rows(report):
    for split, result in report["splits"].items():
        for tag, entry in result["groups"].items():
            for model, title in MODELS.items():
                m = entry["metrics"][model]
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
                    held = result["held_out"][model]
                for k in ("rows", "records", "exact_hits", "tp", "gold"):
                    row["held_out_" + k] = held.get(k)
                for k in ("exact_match", "micro_recall", "macro_recall"):
                    row[f"held_out_{k}_pct"] = _pct(held.get(k))
                _comparisons(row, entry, model)
                yield row


def export(report, path):
    """Write one row per split, group and model. Return the number of data rows."""
    rows = list(_rows(report))
    if not rows:
        raise ValueError("expected test suite groups")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
