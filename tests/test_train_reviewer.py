import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ror_set_point.inference.interaction import InteractionMatcher
from ror_set_point.inference.match import order


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import train_reviewer
    return train_reviewer


def engine(scores, risk):
    matcher = SimpleNamespace(seed=1363, retriever=SimpleNamespace(ids=list("abcdefgh")))
    table = SimpleNamespace(m=matcher, slots=object())
    scorer = SimpleNamespace(score=lambda slots, batch: (torch.tensor(scores), torch.tensor(risk)))
    return InteractionMatcher(table, scorer)


def test_training_lists_align_labels_after_shuffle_and_keep_only_predicted_extras(job):
    texts = ["hard", "skip", "sample", "masked"]
    batch = SimpleNamespace(index=torch.tensor([[2, 0, 4, 1, 3, -1], [0, 1, 2, 3, 4, 5],
                                                [5, 4, 3, 2, 1, 0], [1, 3, -1, -1, -1, -1]]))
    scores = [[.52, .7, .95, .5, .01, 1.], [.9] * 6, [.1, .1, .2, .2, .3, .4], [.9, .1, 0., 0., 0., 0.]]
    m = engine(scores, [.05, .049, .01, .7])
    target = torch.tensor([[.125, .875, -1., .5, 1., 0.], [1.] * 6,
                           [0., 0., .25, .125, 0., 1.], [-1., -1., 0., 0., 0., 0.]])
    rng = Mock()
    rng.random.side_effect = [.5, .49]
    rng.choices.return_value = [3, 4, 8]
    rows, counts = job.training_lists(m, (texts, batch, target), rng, keep=.5)
    assert rng.random.call_count == 2
    assert [r["s"] for r in rows] == ["hard", "sample"]
    # Width three retains b, an extra predicted positive. Gold d is outside the shortlist.
    assert rows[0]["c"] == order(["e", "a", "c", "b"], "hard", 1363)
    assert dict(zip(rows[0]["c"], zip(rows[0]["y"], rows[0]["m"]))) == {
        "a": (.875, 1), "b": (.5, 1), "c": (.125, 1), "e": (0., 0)}
    assert rows[1]["c"] == order(["a", "b", "d", "c"], "sample", 1363)
    assert dict(zip(rows[1]["c"], rows[1]["y"])) == {"a": 1., "b": 0., "d": .25, "c": .125}
    assert counts == dict(rows=2, available=4, risky=1, keep=.5, candidates=8, multi=1, masked=1, missed=1, empty=1)


def test_training_lists_mixed_widths_and_empty_sample(job):
    texts = ["one", "two", "three", "four"]
    batch = SimpleNamespace(index=torch.arange(8).repeat(4, 1))
    source = texts, batch, torch.zeros(4, 8)
    m = engine([[.1] * 8] * 4, [0.] * 4)
    rng = Mock()
    rng.random.return_value = .2
    rng.choices.return_value = [3, 4, 6, 8]
    rows, counts = job.training_lists(m, source, rng, keep=1.)
    assert [len(r["c"]) for r in rows] == [3, 4, 6, 8]
    # Tied scores retain the first records in retrieval order before shuffling.
    assert set(rows[0]["c"]) == {"a", "b", "c"}
    assert counts["candidates"] == 21 and counts["risky"] == 0
    rows, counts = job.training_lists(m, source, random.Random(1), keep=0.)
    assert rows == [] and counts["available"] == 4
