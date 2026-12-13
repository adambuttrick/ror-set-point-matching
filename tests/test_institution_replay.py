import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import sha256, write_jsonl
from ror_set_point.common.sampling import sample_replay_arms


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_replay
    return institution_replay


def examples():
    return [dict(k=i, s=str(i), c=list(range(4 if i % 2 else 8)), m=[1] * (4 if i % 2 else 8),
                 width=4 if i % 2 else 8, fold=i % 5, gold=[]) for i in range(100)]


def test_cpu_data_jobs_import_zero_torch():
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=f"{repo / 'src'}:{repo / 'jobs'}")
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys, institution_dataset, export_institution_replay; "
            "assert 'torch' not in sys.modules, 'torch imported'; "
            "assert 'numpy' not in sys.modules, 'numpy imported'",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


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


def test_sample_replay_arms_normalized_exclusion_and_smaller_shared_cap():
    source = examples()
    # Make rows 50..59 punctuation/case variants of hard rows 0..9.
    for i in range(10):
        source[50 + i]["s"] = f"  {source[i]['s']}!  "
    arms, report = sample_replay_arms(source, set(range(10)), 1363, exclude_normalized_hard=True)
    shared_keys = {r["k"] for r in arms["hard"][:report["shared"]]}
    assert not (shared_keys & set(range(50, 60)))

    # When len(rest) < 4 * len(hard), allow_smaller_shared caps shared cleanly instead of raising ValueError.
    arms_cap, report_cap = sample_replay_arms(source, set(range(50)), 1363, allow_smaller_shared=True)
    assert report_cap["sample"] == 50
    assert 0 <= report_cap["shared"] <= 50
    assert len(arms_cap["hard"]) == report_cap["shared"] + 50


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


def test_primary_only_and_replay_scorer_flow(job, monkeypatch, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    model_dir = tmp_path / "fast"
    for name in job.MODEL_FILES:
        if name.startswith(("retriever/", "set_model/")):
            (model_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (model_dir / name).write_text(name)
    train_dir = model_dir / "training_data/set_data"
    train_dir.mkdir(parents=True)
    write_jsonl(str(train_dir / "stage1.jsonl.gz"), [dict(src="teacher", s=f"t{i}") for i in range(3)])
    write_jsonl(str(train_dir / "stage2.jsonl.gz"), [])
    records = tmp_path / "records"
    records.mkdir()
    write_jsonl(str(records / "train.jsonl"), [dict(ror_id="r0", text="Org 0")])
    held = tmp_path / "held.jsonl"
    write_jsonl(str(held), [dict(ror="held")])
    audit = out / "audit.json"
    audit.write_text("{}")
    dataset = tmp_path / "mined"
    dataset.mkdir()
    (dataset / "manifest.json").write_text("{}")
    ranking_rows = [dict(k=99, s="omitted query", c=["r0"], y=[1.0], m=[1], gold=["r0"])]
    write_jsonl(str(dataset / "ranking.jsonl.gz"), ranking_rows)
    orig_scorer = tmp_path / "orig_scorer.safetensors"
    orig_scorer.write_text("orig-scorer")
    orig_reviewer = tmp_path / "orig_reviewer.safetensors"
    orig_reviewer.write_text("orig-reviewer")

    events = []

    def fake_replay_scorer(recs, mdir, sc, r_rows, sh_rows, out_path, seed=1363):
        events.append(("replay_scorer", len(r_rows), len(sh_rows), seed))
        Path(out_path).write_text("replayed-scorer")
        return Path(out_path)

    def fake_fit_single(teacher, rows, sc, out_dir, seed, name="hard", *, model_dir=None):
        events.append(("fit_single", name, seed, Path(sc).read_text(), len(rows)))
        p = job.checkpoint(out_dir, name, seed)
        p.write_text("trained-hard-reviewer")
        return dict(steps=1, rows=len(rows))

    monkeypatch.setenv("STRICT_VERIFY_RELEASE", "0")
    monkeypatch.setenv("FAST_ROOT", str(model_dir))
    monkeypatch.setenv("RUN", str(out))
    monkeypatch.setenv("RECORDS", str(records))
    monkeypatch.setenv("HELD", str(held))
    monkeypatch.setenv("MINED", str(dataset))
    monkeypatch.setenv("MINED_SHA", sha256(dataset / "manifest.json"))
    monkeypatch.setattr(job, "timing_texts", lambda rows: ["t0"])
    monkeypatch.setattr(job, "check_fit", lambda *args: (orig_scorer, orig_reviewer))
    monkeypatch.setattr(job, "load", lambda *args, **kw: (examples(), set(range(10))))
    monkeypatch.setattr(job, "run_replay_scorer", fake_replay_scorer)
    monkeypatch.setattr(job, "fit_single", fake_fit_single)
    monkeypatch.setattr(job, "fit_pair", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fit_pair called")))
    monkeypatch.setattr(job.SetMatcher, "from_pretrained", lambda *a, **kw: SimpleNamespace(packed=True))
    monkeypatch.setattr(job.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(job, "load_reviewer", lambda base, orig, sm, sc: (events.append(("load_reviewer", Path(sc).read_text())) or object()))

    job.main(["--primary-only", "--replay-scorer"])
    assert events == [
        ("replay_scorer", 1, 40, 1363),
        ("load_reviewer", "orig-scorer"),
        ("fit_single", "hard", 1363, "replayed-scorer", 50),
    ]
    training = json.loads((out / "training.json").read_text())
    assert training["primary_only"] is True and training["replay_scorer"] is True
    assert len(training["trials"]) == 1
    assert (out / "model/scorer.safetensors").read_text() == "replayed-scorer"
    assert (out / "model/reviewer.safetensors").read_text() == "trained-hard-reviewer"
    assert sorted(json.loads((out / "checkpoints.json").read_text())) == ["model/reviewer.safetensors"]


@pytest.mark.parametrize("key", ["FINAL_EVAL", "EVAL_TESTS"])
def test_refuse_test_requests_before_accessing_inputs(job, monkeypatch, key):
    monkeypatch.setenv(key, "1")
    with pytest.raises(ValueError, match="training data only"):
        job.main()


def test_package_primary_reviewer_and_matching_policy(job, tmp_path, monkeypatch):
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
