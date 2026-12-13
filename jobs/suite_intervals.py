"""Cluster bootstrap intervals for the hard reviewer and its paired differences."""
import numpy as np

from ror_set_point.evaluation.stats import cluster_diagnostics, clusters


SEED = 20261023
MODELS = ("hard", "control", "baseline")
CHUNK = 64


def _counts(group, gold, answers):
    row = [len(group), sum(len(gold[i]) for i in group)]
    for name in MODELS:
        pred = answers[name]
        row.extend((sum(gold[i] == pred[i] for i in group),
                    sum(len(gold[i] & pred[i]) for i in group),
                    sum(len(pred[i]) for i in group)))
    return row


def _bootstrap(table, resamples):
    """Draw whole clusters with replacement, sharing their multiplicities across models."""
    rng = np.random.default_rng(SEED)
    k = len(table)
    totals = np.zeros((resamples, 2 + 3 * len(MODELS)), dtype=np.int64)
    if k:
        for start in range(0, resamples, CHUNK):
            block = totals[start:start + CHUNK]
            # Offset each draw's IDs so one bincount yields a histogram per replicate.
            ids = rng.integers(k, size=(len(block), k))
            ids += np.arange(len(block))[:, None] * k
            weights = np.bincount(ids.ravel(), minlength=ids.size).reshape(ids.shape)
            block[:] = weights @ table
    return totals


def intervals(texts, gold, answers, *, resamples=5000):
    """Return 95% cluster percentile intervals in proportions, dropping undefined draws per metric."""
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if len(texts) != len(gold) or any(len(answers[name]) != len(gold) for name in MODELS):
        raise ValueError("unaligned texts, gold or predictions")
    groups = clusters(dict(enumerate(gold)), dict(enumerate(texts)))
    k, effective, share = cluster_diagnostics(groups)
    result = dict(clusters=k, effective_clusters=effective, max_cluster_share=share,
                  resamples=resamples, seed=SEED, dropped={})
    table = np.asarray([_counts(group, gold, answers) for group in groups], dtype=np.int64)
    totals = _bootstrap(table, resamples)
    rows, links = totals[:, :2].T
    rates = {}
    for j, name in enumerate(MODELS):
        exact, tp, named = totals[:, 2 + 3 * j:5 + 3 * j].T
        with np.errstate(invalid="ignore"):
            rates[name] = dict(exact=exact / rows, precision=tp / named,
                               recall=tp / links, f1=2 * tp / (named + links))

    for name in MODELS:
        key = "hard" if name == "hard" else f"hard_vs_{name}"
        result[key], result["dropped"][key] = {}, {}
        for metric, hard in rates["hard"].items():
            values = hard if name == "hard" else hard - rates[name][metric]
            valid = values[np.isfinite(values)]
            if len(valid) < resamples:
                result["dropped"][key][metric] = resamples - len(valid)
            result[key][metric] = np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None]
    return result
