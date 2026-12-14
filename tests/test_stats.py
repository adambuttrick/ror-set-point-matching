import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ror_set_point.common.sampling import reserve_for_gate, timing_texts
from ror_set_point.common.text import text_key
from ror_set_point.evaluation.stats import (bootstrap, cluster_bootstrap, cluster_diagnostics, clusters,
                                            held_out_intervals, held_out_metrics, mcnemar_exact, mde_exact,
                                            multi_model_intervals, paired_bootstrap)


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


def test_sampling_pure_stdlib_no_heavy_imports():
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=src_dir)
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; import ror_set_point.common.sampling; "
         "bad = {'torch', 'numpy', 'transformers'} & set(sys.modules); "
         "assert not bad, f'unexpected imports: {bad}'"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sampling_timing_texts_and_reserve_for_gate():
    rows = [
        {"src": "synthetic", "s": "ignored"},
        {"src": "teacher", "s": "MIT"},
        {"src": "teacher", "s": "mit."},
        {"src": "teacher", "s": "MIT"},
        {"src": "teacher", "s": "Stanford"},
    ]
    assert timing_texts(rows, size=0) == []
    assert timing_texts(rows, size=2) == ["MIT", "mit."]
    assert timing_texts(rows, size=2, normalize_dedup=True) == ["MIT", "Stanford"]
    with pytest.raises(ValueError, match="found 2"):
        timing_texts(rows, size=3, normalize_dedup=True)
    with pytest.raises(ValueError, match="non-negative"):
        timing_texts(rows, size=-1)

    assert reserve_for_gate("Ｘ-University") == reserve_for_gate("X university")
    sample = "University of Example"
    expected = int.from_bytes(hashlib.sha256(text_key(sample).encode("utf-8")).digest()[:8], "big") % 10 == 0
    assert reserve_for_gate(sample) is expected


def test_multi_model_intervals_string_ci_and_held_out_intervals():
    # One giant failing cluster (20 rows) + four passing clusters (20 rows each).
    texts = [f"t{i}" for i in range(100)]
    gold = [{f"r{i // 20}"} for i in range(100)]
    hard = [set() if i < 20 else gold[i] for i in range(100)]
    control = [gold[i] for i in range(100)]
    baseline = [set() for _ in range(100)]
    answers = dict(hard=hard, control=control, baseline=baseline)

    plain = multi_model_intervals(texts, gold, answers, resamples=400, seed=7)
    assert "string_intervals" not in plain
    with_str = multi_model_intervals(texts, gold, answers, resamples=400, seed=7, include_string_ci=True)
    json.dumps(with_str, allow_nan=False)
    assert "string_intervals" in with_str
    s_ci = with_str["string_intervals"]
    assert s_ci["rows"] == 100 and s_ci["resamples"] == 400 and s_ci["seed"] == 7
    c_width = with_str["hard"]["exact"][1] - with_str["hard"]["exact"][0]
    s_width = s_ci["hard"]["exact"][1] - s_ci["hard"]["exact"][0]
    assert c_width > s_width

    records = SimpleNamespace(resolve=lambda x: x)
    rows = [{"ror_ids": list(g)} for g in [{"h1", "k1"}, {"h2"}, {"k1"}]]
    preds = [[("h1", 0.9)], [("h2", 0.9)], [("k1", 0.9)]]
    hm = held_out_metrics(rows, preds, records, {"h1", "h2"})
    assert hm == dict(rows=2, records=2, exact_hits=1, exact_match=0.5, tp=2, gold=2,
                      micro_recall=1.0, macro_recall=1.0)

    hi = held_out_intervals(
        ["a", "b", "c"],
        [{"h1", "k1"}, {"h2"}, {"k1"}],
        dict(hard=[{"h1"}, {"h2"}, {"k1"}],
             control=[{"h1", "k1"}, {"h2"}, {"k1"}],
             baseline=[set(), set(), {"k1"}]),
        {"h1", "h2"},
        resamples=200,
        seed=11,
    )
    json.dumps(hi, allow_nan=False)
    assert hi["rows"] == 2 and hi["clusters"] == 2
    assert hi["hard"]["micro_recall"] == [1.0, 1.0]
    assert hi["hard_vs_baseline"]["micro_recall"] == [1.0, 1.0]
    assert hi["hard"]["exact_match"][0] <= 0.5 <= hi["hard"]["exact_match"][1]

    empty_hi = held_out_intervals(["a"], [{"k1"}], dict(hard=[{"k1"}], control=[{"k1"}], baseline=[{"k1"}]),
                                  {"h1"}, resamples=10)
    json.dumps(empty_hi, allow_nan=False)
    assert empty_hi["rows"] == 0 and empty_hi["hard"]["exact_match"] == [None, None]
