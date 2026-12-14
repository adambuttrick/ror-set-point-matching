import json
from pathlib import Path

import pytest


@pytest.fixture
def intervals(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    from suite_intervals import intervals
    return intervals


def test_cluster_intervals_and_paired_changes(intervals):
    # One connected gold component and a separate pair of normalized NIL duplicates.
    texts = ["One", "Two", "Three", "Nil", " NIL "]
    gold = [{"a"}, {"a", "b"}, {"b"}, set(), set()]
    answers = dict(hard=[{"a"}, {"a"}, {"b"}, set(), set()],
                   control=[{"a"}, {"b"}, {"b"}, {"y"}, {"z"}],
                   baseline=[{"x"}, {"x", "y"}, {"z"}, set(), set()])
    result = intervals(texts, gold, answers, resamples=513)
    assert result == intervals(texts, gold, answers, resamples=513)
    json.dumps(result, allow_nan=False)
    assert result["resamples"] == 513
    assert result["clusters"] == 2
    assert result["effective_clusters"] == pytest.approx(25 / 13)
    assert result["max_cluster_share"] == .6
    assert result["hard"]["exact"] == pytest.approx([2 / 3, 1])
    assert result["hard"]["precision"] == [1., 1.]
    assert result["hard"]["recall"] == [.75, .75]
    assert result["hard"]["f1"] == pytest.approx([6 / 7, 6 / 7])
    assert result["hard_vs_control"]["exact"] == [0., 1.]
    assert result["hard_vs_control"]["precision"] == pytest.approx([0., .4])
    assert result["hard_vs_control"]["recall"] == [0., 0.]
    assert result["hard_vs_control"]["f1"] == pytest.approx([0., 6 / 7 - 6 / 9])
    assert result["hard_vs_baseline"]["exact"] == pytest.approx([0., 2 / 3])
    assert result["hard_vs_baseline"]["f1"] == pytest.approx([6 / 7, 6 / 7])
    # Drawing only NILs makes the hard reviewer's denominators zero.
    dropped = result["dropped"]["hard"]
    assert 0 < dropped["precision"] < 513
    assert dropped == result["dropped"]["hard_vs_control"]
    assert dropped == result["dropped"]["hard_vs_baseline"]
    assert "string_intervals" not in result


def test_include_string_ci_sanity_check(intervals):
    texts = [f"s{i}" for i in range(40)]
    gold = [{"giant"} for _ in range(30)] + [{f"u{i}"} for i in range(10)]
    hard = [gold[i] if i % 2 == 0 else set() for i in range(40)]
    answers = dict(hard=hard, control=gold, baseline=[set()] * 40)
    result = intervals(texts, gold, answers, resamples=300, include_string_ci=True)
    json.dumps(result, allow_nan=False)
    assert "string_intervals" in result
    si = result["string_intervals"]
    assert si["rows"] == 40
    assert si["seed"] == result["seed"]
    assert si["resamples"] == 300
    assert si["hard"]["exact"][0] <= 0.5 <= si["hard"]["exact"][1]
    assert si["hard_vs_control"]["exact"][1] <= 0.0
    assert si["hard_vs_baseline"]["exact"][0] >= 0.0


def test_undefined_and_empty_samples(intervals):
    answers = dict(hard=[set()], control=[{"z"}], baseline=[set()])
    result = intervals(["One"], [set()], answers, resamples=1)
    json.dumps(result, allow_nan=False)
    assert result["hard_vs_control"]["exact"] == [1., 1.]
    for metric in ("precision", "recall", "f1"):
        assert result["hard"][metric] == [None, None]
        assert result["hard_vs_control"][metric] == [None, None]
    empty = intervals([], [], dict.fromkeys(answers, []), resamples=1)
    assert empty["clusters"] == 0
    assert empty["hard"]["exact"] == [None, None]
    with pytest.raises(ValueError, match="unaligned"):
        intervals(["One"], [set()], dict(answers, hard=[]))
    with pytest.raises(ValueError, match="positive"):
        intervals(["One"], [set()], answers, resamples=0)


def test_chunked_large_suite_identical_models(intervals):
    texts = [str(i) for i in range(40_000)]
    gold = [{str(i % 14_000)} for i in range(len(texts))]
    answers = dict.fromkeys(("hard", "control", "baseline"), gold)
    result = intervals(texts, gold, answers, resamples=129)
    assert result["clusters"] == 14_000
    assert all(ci == [1., 1.] for ci in result["hard"].values())
    assert all(ci == [0., 0.] for ci in result["hard_vs_control"].values())
