from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_replay
    return institution_replay


def examples():
    return [dict(k=i, s=str(i), c=list(range(4 if i % 2 else 8)), m=[1] * (4 if i % 2 else 8),
                 width=4 if i % 2 else 8, fold=i % 5, gold=[]) for i in range(100)]


def test_shared_training_background_and_matched_random_draw(job):
    source = examples()
    selected = set(range(10))
    arms, report = job.sample(source, selected, 1363)
    assert (arms, report) == job.sample(source, selected, 1363)
    assert arms["random"] != job.sample(source, selected, 1364)[0]["random"]
    assert report["shared"] == 40 and report["sample"] == 10
    hard, random = arms["hard"], arms["random"]
    assert hard[:40] == random[:40]
    assert {r["k"] for r in hard[40:]} == selected
    for rows in arms.values():
        assert len(rows) == len({r["k"] for r in rows}) == 50
    assert [(r["width"], r["fold"]) for r in hard] == [(r["width"], r["fold"]) for r in random]
    assert len({r["k"] for r in random[40:]} & selected) == report["random_hard_overlap"]
    for bad in (set(), {1000}, set(range(50))):
        with pytest.raises(ValueError):
            job.sample(source, bad, 1363)


def test_independent_students_share_token_schedule(job, monkeypatch, tmp_path):
    data, _ = job.sample(examples(), set(range(10)), 1363)
    calls = []
    original = torch.nn.Linear(2, 1)
    before = original.weight.clone()

    def plan(items):
        return SimpleNamespace(length=torch.tensor([10 + int(s) for s, c in items]))

    def step(student, packer, rows, **options):
        assert torch.equal(student.weight, before)
        assert all(a >= 10 + int(r["s"]) for a, r in zip(options["batch_lengths"], rows, strict=True))
        calls.append(options)
        student.weight.data.add_(1)
        return dict(steps=4)

    import copy
    reviewer = SimpleNamespace(model=original, packer=SimpleNamespace(plan=plan))
    monkeypatch.setattr(job, "new_reviewer", copy.deepcopy)
    monkeypatch.setattr(job, "train_packed", step)
    monkeypatch.setattr(job, "save_reviewer", lambda *args: None)
    job.fit_pair(reviewer, data, "scorer", tmp_path, 1363)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert torch.equal(original.weight, before)


@pytest.mark.parametrize("key", ["FINAL_EVAL", "EVAL_TESTS"])
def test_refuse_test_requests_before_accessing_inputs(job, monkeypatch, key):
    monkeypatch.setenv(key, "1")
    with pytest.raises(ValueError, match="training data only"):
        job.main()


def test_package_primary_reviewer_and_matching_policy(job, tmp_path, monkeypatch):
    from ror_set_point.common.io import sha256
    from ror_set_point.inference.fast import verify_bundle

    model, out = tmp_path / "input", tmp_path / "out"
    for name in job.MODEL_FILES:
        if name.startswith(("retriever/", "set_model/")):
            (model / name).parent.mkdir(parents=True, exist_ok=True)
            (model / name).write_text(name)
    (model / "set_model/unrelated").write_text("other")
    scorer = tmp_path / "scorer"
    scorer.write_text("trained scorer")
    folder = out / "model"
    folder.mkdir(parents=True)
    reviewer = job.checkpoint(out, "hard", 1363)
    reviewer.write_text("primary reviewer")
    assert reviewer == folder / "reviewer.safetensors"
    assert job.checkpoint(out, "random", 1363).parent == out
    assert job.checkpoint(out, "hard", 1365).parent == out
    (tmp_path / "train.jsonl").write_text("records")
    monkeypatch.setattr(job, "RECORDS_SHA", sha256(tmp_path / "train.jsonl"))
    job.package(model, out, scorer)
    verify_bundle(folder, tmp_path)
    assert not (folder / "set_model/unrelated").exists()
    assert (folder / "scorer.safetensors").read_text() == "trained scorer"
    job.BenefitRouter.load(folder / "router.safetensors", folder / "scorer.safetensors", reviewer)
