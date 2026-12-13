from pathlib import Path
from types import SimpleNamespace

import pytest

from ror_set_point.common.text import is_non_latin


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import benchmark_match
    return benchmark_match


def test_timing_uses_first_distinct_teacher_strings(bench):
    rows = [{"src": "synthetic", "s": "s"}] + [{"src": "teacher", "s": t} for t in ("b", "b", "a", "x")]
    assert bench.timing_texts(rows, size=2) == ["b", "a"]
    with pytest.raises(ValueError):
        bench.timing_texts(rows, size=4)


def test_baseline_uses_serial_retrieval_and_all_probabilities(bench):
    expected_pool = object()

    def top_many(texts, k, pool):
        assert texts == ["text"] and k == 2 and pool is expected_pool
        return [["b", "c"]]

    def probabilities(items):
        assert items == [("text", bench.order(["a", "b", "c"], "text", 9))]
        return [[("b", 0.5), ("a", 0.4999)]]

    m = SimpleNamespace(k=2, lexical_k=2, seed=9, cap=3, lexical=SimpleNamespace(top_many=top_many),
                        retriever=SimpleNamespace(search=lambda texts, k: [(["a", "b"], [], None)]),
                        set_model=SimpleNamespace(probabilities=probabilities, cfg={"threshold": 0.5}))
    assert bench.baseline(m, ["text", "text"], expected_pool) == [[("b", 0.5)]] * 2


def test_current_full_delegates_to_matcher_match(bench):
    expected_pool = object()
    seen = []

    def match(texts, pool=None):
        seen.append((texts, pool))
        return [[("r1", 0.9)]] * len(texts)

    m = SimpleNamespace(match=match)
    assert bench.current_full(m, ["a", "b"], expected_pool) == [[("r1", 0.9)]] * 2
    assert seen == [(["a", "b"], expected_pool)]


def test_diverse_timing_texts_balances_scripts_and_deduplicates(bench):
    rows = [
        {"s": "University of One"},
        {"s": " university-of-one! "},
        {"s": "University of Two"},
        {"s": "University of Three"},
        {"text": "University of Four"},
        {"text": "東京大学"},
        {"text": " 東京大学！ "},
        {"s": "京都大学"},
        {"s": "ソウル大学"},
    ]
    out = bench.diverse_timing_texts(rows, size=4, non_latin_share=0.25)
    assert len(out) == 4
    assert sum(is_non_latin(s) for s in out) == 1
    assert sum(not is_non_latin(s) for s in out) == 3

    out_half = bench.diverse_timing_texts(rows, size=6, non_latin_share=0.5)
    assert len(out_half) == 6
    assert sum(is_non_latin(s) for s in out_half) == 3
    assert bench.diverse_timing_texts(rows, size=0) == []

    with pytest.raises(ValueError, match="non-Latin"):
        bench.diverse_timing_texts(rows, size=10, non_latin_share=0.5)
    with pytest.raises(ValueError, match="non_latin_share"):
        bench.diverse_timing_texts(rows, size=2, non_latin_share=1.5)
