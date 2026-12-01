import math

from ror_set_point.evaluation.stats import (bootstrap, cluster_bootstrap, cluster_diagnostics, clusters, mcnemar_exact,
                                            mde_exact, paired_bootstrap)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 10) - 2 * 0.5 ** 10) < 1e-12
    assert mcnemar_exact(3, 7) == mcnemar_exact(7, 3)
    assert mcnemar_exact(5, 5) == 1.0


def test_mde_falls_as_strings_increase():
    small, large = mde_exact(500, 0.1), mde_exact(5000, 0.1)
    assert 0 < large < small < 0.1


def test_mde_is_nan_when_power_is_unreachable():
    assert math.isnan(mde_exact(10, 0.1))


def test_bootstrap_interval_holds_the_estimate():
    per = [(1, 1, 1, 1)] * 80 + [(0, 0, 1, 1)] * 20
    iv = bootstrap(per, 300, 1)
    lo, hi = iv["exact"]
    assert lo <= 0.8 <= hi
    assert iv["precision"] == iv["recall"]


def test_clusters_groups_shared_gold_records_and_identical_nils():
    gold = {"a": {"r1"}, "b": {"r1", "r2"}, "c": {"r2"}, "d": {"r3"}, "n1": set(), "n2": set(), "n3": set()}
    texts = {"a": "A", "b": "B", "c": "C", "d": "D", "n1": "Independent.", "n2": "independent", "n3": "Other"}
    gs = [set(g) for g in clusters(gold)]
    assert len(gs) == 5
    assert {"a", "b", "c"} in gs and {"n1"} in gs and {"n2"} in gs
    gs_nil = [set(g) for g in clusters(gold, texts)]
    assert len(gs_nil) == 4
    assert {"n1", "n2"} in gs_nil and {"n3"} in gs_nil
    n_cl, g_eff, max_share = cluster_diagnostics(gs_nil)
    assert n_cl == 4
    assert abs(max_share - 3 / 7) < 1e-9
    assert abs(g_eff - 49 / (9 + 1 + 4 + 1)) < 1e-9


def test_cluster_bootstrap_is_wider_when_errors_cluster_by_institution():
    # 5 clusters of 20 strings: 4 clusters all right, 1 cluster all wrong (80% overall).
    per_string = [(1, 1, 1, 1)] * 80 + [(0, 0, 1, 1)] * 20
    per_cluster = [(20, 20, 20, 20, 20)] * 4 + [(20, 0, 0, 20, 20)]
    s_lo, s_hi = bootstrap(per_string, 1000, 7)["exact"]
    c_lo, c_hi = cluster_bootstrap(per_cluster, 1000, 7)["exact"]
    assert (c_hi - c_lo) > (s_hi - s_lo)


def test_paired_bootstrap_detects_positive_cluster_difference():
    pairs = [((10, 7, 7, 10, 10), (10, 9, 9, 10, 10)) for _ in range(20)]
    iv = paired_bootstrap(pairs, 500, 7)
    assert iv["exact"][0] > 0 and iv["recall"][0] > 0
