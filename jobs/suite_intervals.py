"""Cluster bootstrap intervals for the hard reviewer and its paired differences."""
from ror_set_point.evaluation.stats import multi_model_intervals


SEED = 20261023
MODELS = ("hard", "control", "baseline")


def intervals(texts, gold, answers, *, resamples=5000, include_string_ci=False):
    """Return 95% cluster percentile intervals in proportions, dropping undefined draws per metric."""
    return multi_model_intervals(
        texts, gold, answers,
        models=MODELS, primary="hard", resamples=resamples, seed=SEED,
        include_string_ci=include_string_ci,
    )
