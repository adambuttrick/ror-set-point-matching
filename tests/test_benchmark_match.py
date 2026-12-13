from pathlib import Path
from types import SimpleNamespace

import pytest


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
