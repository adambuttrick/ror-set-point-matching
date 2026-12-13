from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file

from ror_set_point.common.io import sha256, write_jsonl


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
    rows = [{"s": s, "src": "teacher", "c": ["r1", "r2"], "m": [1, 0]} for s in strings]
    rows.insert(4, {"s": "Synthetic", "src": "synthetic"})
    write_jsonl(path, rows)
    assert list(teacher.examples(path, 2)) == ["First", "Second"]
    assert list(teacher.examples(path, 2, with_masks=True)) == [("First", {"r2"}), ("Second", {"r2"})]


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


def test_filter_distillation_preserves_mention_masks_after_held_out_check(teacher):
    # Row 0: masked non-held candidate -> kept with prob=-1.0.
    # Row 1: masked held-out candidate with p>=0.5 -> still dropped before masking!
    # Row 2: negative padding -1 while held[-1] is True -> safely kept!
    idx = np.array([[0, 1, -1], [0, 1, -1], [0, -1, -1]], dtype=np.int32)
    lex = np.zeros_like(idx, dtype=np.int16)
    prob = np.array([[0.8, 0.2, 0.0], [0.1, 0.7, 0.0], [0.9, 0.9, 0.0]], dtype=np.float32)
    masked = np.array([[False, True, False], [False, True, False], [False, False, False]], dtype=np.bool_)
    held = np.array([False, True], dtype=bool)
    out = teacher.filter_distillation(dict(index=idx, lex=lex, prob=prob, masked=masked), held)
    assert out["keep"].tolist() == [True, False, True]
    assert out["prob"][0, 1] == -1.0
    assert out["prob"][0, 0] == pytest.approx(0.8)
    assert out["prob"][1, 0] == pytest.approx(0.9)
    assert out["masked"].tolist() == [[False, True, False], [False, False, False]]


def test_main_writes_checksums_json_and_masked_shards(teacher, monkeypatch, tmp_path):
    import strict_prepare

    records = tmp_path / "records"
    records.mkdir()
    write_jsonl(str(records / "train.jsonl"), [
        dict(ror_id="r0", text="Org 0"),
        dict(ror_id="r1", text="Org 1"),
    ])
    held_path = tmp_path / "held.jsonl"
    write_jsonl(str(held_path), [dict(ror="r1")])
    stage1 = tmp_path / "stage1.jsonl.gz"
    write_jsonl(str(stage1), [
        dict(src="teacher", s="timing0", c=["r0"], y=[1.0]),
        dict(src="teacher", s="keep me", c=["r0", "r1"], y=[1.0, 0.0], m=[1, 0]),
    ])
    monkeypatch.setattr(teacher, "timing_texts", partial(teacher.timing_texts, size=1))

    @contextmanager
    def pool(_):
        yield object()

    dummy_model = torch.nn.Linear(2, 2)
    m = SimpleNamespace(
        k=2, lexical_k=1, cap=2,
        _merge=lambda s, ids, extra: list(dict.fromkeys(ids + extra))[:2],
        lexical=SimpleNamespace(pool=pool, submit=lambda texts, k, p: iter([["r1"] for _ in texts])),
        retriever=SimpleNamespace(
            ids=["r0", "r1"], index={"r0": 0, "r1": 1}, model=dummy_model,
            search_ids=lambda texts, k: iter([["r0", "r1"] for _ in texts]),
        ),
        set_model=SimpleNamespace(
            packed=True, cfg={"threshold": 0.5},
            probabilities=lambda items: [[("r0", 0.9), ("r1", 0.1)] for _ in items],
        ),
    )
    monkeypatch.setattr(teacher, "Matcher", lambda *args, **kw: m)
    out = tmp_path / "labels"
    teacher.main([
        "--records", str(records), "--out", str(out), "--limit", "1",
        "--held-out", str(held_path), "--stage1", str(stage1),
        "--retriever", "ret", "--set-model", "sm", "--workers", "1",
    ])
    checksums = json.loads((out / "checksums.json").read_text())
    assert checksums == {"0000.safetensors": sha256(out / "0000.safetensors")}
    shard = load_file(str(out / "0000.safetensors"))
    assert shard["prob"][0, 1] == -1.0
    assert shard["masked"][0, 1]
    strict_prepare.check_labels(out, expected_manifest_sha=None, expected_checksums_sha=None)
