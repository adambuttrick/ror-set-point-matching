import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ror_set_point.inference.benefit import BenefitRouter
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


def test_train_reuses_prepared_stages_and_fits_oof_calibration(job, tmp_path, monkeypatch):
    # Prepare 20 human rows so reserve_for_gate splits into both train and OOF calibration subsets.
    human_texts = [f"affiliation {i}" for i in range(20)]
    ix = torch.tensor([[0, 1, 2, 3]] * 20)
    targets = torch.tensor([[1., 0., 0., 0.]] * 20)
    t_src = (["t0", "t1"], SimpleNamespace(index=ix[:2]), targets[:2])
    s_src = (["s0", "s1"], SimpleNamespace(index=ix[:2]), targets[:2])
    h_src = (human_texts, SimpleNamespace(index=ix), targets)

    def fail(*args, **kwargs):
        raise AssertionError("should not re-encode when prepared stages are supplied")

    monkeypatch.setattr(job, "teacher_rows", fail)
    monkeypatch.setattr(job, "synthetic_stage", fail)
    monkeypatch.setattr(job, "labelled_rows", fail)

    class StubReviewer:
        def __init__(self):
            self.model = torch.nn.Linear(2, 1)
            self.packer = object()

        def scores(self, items):
            return [[2.0 if c == "a" else -2.0 for c in cands] for _, cands in items]

    def fake_train_packed(model, packer, rows, **kw):
        return {"steps": len(rows)}

    scorer_file = tmp_path / "scorer.safetensors"
    scorer_file.write_text("scorer")

    def fake_save_reviewer(model, path, base_dir, scorer):
        assert base_dir == tmp_path / "set_model"
        Path(path).write_text("reviewer")

    monkeypatch.setattr(job, "new_reviewer", lambda base: StubReviewer())
    monkeypatch.setattr(job, "train_packed", fake_train_packed)
    monkeypatch.setattr(job, "save_reviewer", fake_save_reviewer)

    matcher = SimpleNamespace(seed=1363, retriever=SimpleNamespace(ids=list("abcd")), set_model=object())
    table = SimpleNamespace(m=matcher, slots=object())
    scorer_mod = SimpleNamespace(
        score=lambda slots, batch: (
            torch.tensor([[0.9, 0.2, 0.1, 0.05]] * len(batch.index)),
            torch.full((len(batch.index),), 0.5),
        )
    )
    eng = InteractionMatcher(table, scorer_mod)

    prepared = [t_src, s_src, h_src]
    history, reviewer_path = job.train(
        eng, None, [], tmp_path, scorer_file, tmp_path, set(),
        prepared=prepared, set_model_dir=tmp_path / "set_model", calibrate=True,
    )
    assert reviewer_path == tmp_path / "reviewer.safetensors"
    assert "calibration" in history and history["calibration"]["a"] > 0
    router = BenefitRouter.load(tmp_path / "router.safetensors", scorer_file, reviewer_path)
    assert router.schema == "review-benefit-v2"
    assert router.policy.threshold == 0.5
    assert router.calibration == history["calibration"]
