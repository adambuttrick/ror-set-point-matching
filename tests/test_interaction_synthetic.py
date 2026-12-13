from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from ror_set_point.common.io import write_jsonl
from ror_set_point.training.interaction import reserve_for_gate


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import interaction_synthetic
    return interaction_synthetic


class Batch(NamedTuple):
    index: torch.Tensor
    row: torch.Tensor

    def select(self, ix):
        return Batch(self.index[ix], self.row[ix])

    @classmethod
    def join(cls, parts):
        return cls(*(torch.cat(values) for values in zip(*parts, strict=True)))


def test_synthetic_rows_keep_all_scripts_and_exclude_normalized_timing_and_duplicates(job, tmp_path):
    path = tmp_path / "stage1.jsonl.gz"
    rows = [
        dict(src="teacher", s="Other"),
        dict(src="synthetic", s="ＷＥＳＴ-university", c=["a"], y=[1]),
        dict(src="synthetic", s="東京大学", c=["a", "b", "c"], y=[1, 0, 1], m=[1, 0, 1]),
        dict(src="synthetic", s=" 東京大学！", c=["a"], y=[1]),
        dict(src="synthetic", s="Tokyo University", c=["z", "c"], y=[0, 1]),
    ]
    write_jsonl(str(path), rows)
    assert list(job.synthetic_rows(path, ["West University"])) == [
        ("東京大学", {"a", "c"}, {"b"}), ("Tokyo University", {"c"}, set())]


def test_synthetic_stage_maps_by_id_and_keeps_partial_matches(job, monkeypatch, tmp_path):
    path = tmp_path / "stage1.jsonl"
    write_jsonl(str(path), [
        dict(src="synthetic", s="mixed", c=["b", "a", "c"], y=[1, 0, 1], m=[1, 0, 1]),
        dict(src="synthetic", s="missing", c=["c"], y=[1]),
        dict(src="synthetic", s="partial 9", c=["c", "a", "d"], y=[1, 1, 0], m=[1, 1, 0]),
    ])
    pool = object()
    calls = []
    indices = [[2, 0, -1, 1, 3], [0, 3, 1, -1, -1], [3, 0, 1, -1, -1]]

    def prepare(texts, workers):
        assert workers is pool
        start = len(calls)
        calls.extend(texts)
        return Batch(torch.tensor(indices[start:len(calls)]), torch.arange(start, len(calls)))

    def chunks(rows, size):
        assert size == 10000
        part = list(rows)
        return [part[:2], part[2:]]

    monkeypatch.setattr(job, "chunks", chunks)
    table = SimpleNamespace(m=SimpleNamespace(retriever=SimpleNamespace(ids=list("abcd"))),
                            prepare=prepare, device=torch.device("cpu"))
    batch, target, teacher, held = job.synthetic_stage(table, pool, path, [])
    assert calls == ["mixed", "missing", "partial 9"]
    assert isinstance(batch, Batch) and batch.row.tolist() == [0, 2]
    assert batch.index.tolist() == [indices[0], indices[2]]
    assert target is teacher and target.dtype == torch.float32
    assert target.tolist() == [[1., -1., 0., 1., 0.], [-1., 1., 0., 0., 0.]]
    assert held.dtype == torch.bool and held.tolist() == [reserve_for_gate(s) for s in ("mixed", "partial 9")]
    assert held.sum() == 1
    assert all(t.device == table.device for t in (*batch, target, held))


def test_no_retrieved_positive_is_not_a_synthetic_nil_example(job, tmp_path):
    path = tmp_path / "stage1.jsonl"
    write_jsonl(str(path), [dict(src="synthetic", s="missing", c=["a"], y=[1])])
    table = SimpleNamespace(m=SimpleNamespace(retriever=SimpleNamespace(ids=["b", "a"])),
                            prepare=lambda texts, pool: Batch(torch.tensor([[0, -1]]), torch.tensor([0])))
    with pytest.raises(ValueError, match="retrieved positive"):
        job.synthetic_stage(table, None, path, [])
