from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ror_set_point.common.io import write_jsonl


@pytest.fixture
def teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import interaction_teacher
    return interaction_teacher


def test_examples_exclude_normalized_timing_texts_and_deduplicate(teacher, monkeypatch, tmp_path):
    monkeypatch.setattr(teacher, "timing_texts", partial(teacher.timing_texts, size=2))
    path = str(tmp_path / "stage1.jsonl.gz")
    strings = ["West University", "West University", "東京 大学", " west-university! ", "First",
               "東京、大学", "First", "ＷＥＳＴ UNIVERSITY", "Second", "Third"]
    rows = [{"s": s, "src": "teacher"} for s in strings]
    rows.insert(4, {"s": "Synthetic", "src": "synthetic"})
    write_jsonl(path, rows)
    assert list(teacher.examples(path, 2)) == ["First", "Second"]


def test_batch_aligns_shuffled_probabilities_and_lexical_ranks_to_retrieval_order(teacher):
    texts = ["first", "second"]
    pool = object()

    def submit(strings, k, workers):
        assert strings == texts and k == 3 and workers is pool
        return iter([["a", "d", "e"], ["a", "d"]])

    def search(strings, k):
        assert strings == texts and k == 3
        return iter([["c", "a", "b"], ["d", "a", "c"]])

    def merge(s, ids, extra):
        return list(dict.fromkeys(ids + extra))[:4][::-1]

    def probabilities(items):
        assert items == [("first", ["d", "b", "a", "c"]), ("second", ["c", "a", "d"])]
        return [[("d", .7), ("b", .4), ("a", .8), ("c", .08)], [("c", .1), ("a", .25), ("d", .99)]]

    m = SimpleNamespace(k=3, lexical_k=3, cap=4, _merge=merge, lexical=SimpleNamespace(submit=submit),
                        retriever=SimpleNamespace(search_ids=search, index={"a": 3, "b": 2, "c": 9, "d": 0, "e": 7}),
                        set_model=SimpleNamespace(probabilities=probabilities))
    batch = teacher.make_batch(m, texts, pool)
    np.testing.assert_array_equal(batch["index"], [[9, 3, 2, 0], [0, 3, 9, -1]])
    np.testing.assert_array_equal(batch["lex"], [[3, 0, 3, 1], [1, 0, 3, 3]])
    np.testing.assert_allclose(batch["prob"], [[.08, .8, .4, .7], [.99, .25, .1, 0.]])
