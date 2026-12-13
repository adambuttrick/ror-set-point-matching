"""Aggregate metrics for institutions held out of training."""
import json

from ror_set_point.evaluation.stats import held_out_metrics

__all__ = ["SIZES", "UNSEEN", "held_out_metrics", "save"]

UNSEEN = "affiliations_unseen_institutions"
SIZES = {"validation": 1914, "test": 1957}


def save(out, name, result):
    with (out / f"{name}.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
