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

    def fake_replay_scorer(recs, mdir, sc, r_rows, sh_rows, out_path, seed=1363, *, held_out=()):
        assert held_out == {"held"}
        events.append(("replay_scorer", len(r_rows), len(sh_rows), seed))
        Path(out_path).write_text("replayed-scorer")
        return Path(out_path)

    def fake_fit_single(teacher, rows, sc, out_dir, seed, name="hard", *, model_dir=None, cal_rows=None):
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


def test_calibrate_reviewer_records_fit_oof_provenance_and_warns_when_unreserved(job, monkeypatch, tmp_path, capsys):
    out = tmp_path / "run_cal"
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
    fit_dir = model_dir / "training_data/fit"
    fit_dir.mkdir(parents=True)
    (fit_dir / "fit.json").write_text(json.dumps({"reviewer": {"depth": 22}}))
    records = tmp_path / "records"
    records.mkdir()
    write_jsonl(str(records / "train.jsonl"), [dict(ror_id="r0", text="Org 0")])
    (out / "audit.json").write_text("{}")
    dataset = tmp_path / "mined"
    dataset.mkdir()
    (dataset / "manifest.json").write_text("{}")
    orig_scorer = tmp_path / "orig_scorer.safetensors"
    orig_scorer.write_text("orig-scorer")
    orig_reviewer = tmp_path / "orig_reviewer.safetensors"
    orig_reviewer.write_text("orig-reviewer")

    def fake_fit_single(teacher, rows, sc, out_dir, seed, name="hard", *, model_dir=None, cal_rows=None):
        assert cal_rows and len(cal_rows) > 0
        p = job.checkpoint(out_dir, name, seed)
        p.write_text("trained-hard-reviewer")
        return dict(steps=1, rows=len(rows), calibration={"a": 1.1, "b": 0.1})

    monkeypatch.setenv("STRICT_VERIFY_RELEASE", "0")
    monkeypatch.setenv("FAST_ROOT", str(model_dir))
    monkeypatch.setenv("RUN", str(out))
    monkeypatch.setenv("RECORDS", str(records))
    monkeypatch.setenv("MINED", str(dataset))
    monkeypatch.setenv("MINED_SHA", sha256(dataset / "manifest.json"))
    monkeypatch.setattr(job, "timing_texts", lambda rows: ["t0"])
    monkeypatch.setattr(job, "check_fit", lambda *args: (orig_scorer, orig_reviewer))
    monkeypatch.setattr(job, "load", lambda *args, **kw: (examples(), set(range(20))))
    monkeypatch.setattr(job, "fit_single", fake_fit_single)
    monkeypatch.setattr(job.SetMatcher, "from_pretrained", lambda *a, **kw: SimpleNamespace(packed=True))
    monkeypatch.setattr(job.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(job, "load_reviewer", lambda base, orig, sm, sc: object())

    job.main(["--primary-only", "--calibrate-reviewer"])
    err = capsys.readouterr().err
    assert "CALIBRATE_REVIEWER=1 requested, but upstream STEP=fit did not hold out" in err
    training = json.loads((out / "training.json").read_text())
    assert training["calibration"] == {"a": 1.1, "b": 0.1}
    assert training["calibration_oof_from_fit"] is False

    # Empty or None calibration dict in fit.json also counts as unreserved, while a non-empty dict marks True with no warning.
    (fit_dir / "fit.json").write_text(json.dumps({"reviewer": {"depth": 22, "calibration": {}}}))
    out_empty = tmp_path / "run_cal_empty"
    out_empty.mkdir()
    (out_empty / "audit.json").write_text("{}")
    monkeypatch.setenv("RUN", str(out_empty))
    job.main(["--primary-only", "--calibrate-reviewer"])
    assert "CALIBRATE_REVIEWER=1 requested" in capsys.readouterr().err
    assert json.loads((out_empty / "training.json").read_text())["calibration_oof_from_fit"] is False

    (fit_dir / "fit.json").write_text(json.dumps({"reviewer": {"depth": 22, "calibration": {"a": 1.05, "b": 0.02}}}))
    out_true = tmp_path / "run_cal_true"
    out_true.mkdir()
    (out_true / "audit.json").write_text("{}")
    monkeypatch.setenv("RUN", str(out_true))
    job.main(["--primary-only", "--calibrate-reviewer"])
    assert "CALIBRATE_REVIEWER=1 requested" not in capsys.readouterr().err
    assert json.loads((out_true / "training.json").read_text())["calibration_oof_from_fit"] is True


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


def test_replay_scorer_unfreezes_loaded_checkpoint_and_masks_outer_held_out(tmp_path):
    from safetensors.torch import save_file
    from ror_set_point.inference.interaction import InteractionMatcher, InteractionScorer
    from ror_set_point.inference.interaction_alignment import AlignedInputs
    from ror_set_point.training.interaction import _prepare_replay_batch, replay_scorer

    torch.manual_seed(0)
    ids = ["r_pos", "r_neg", "r_held"]
    slots = torch.randn(3, 4, 768)
    tokens = torch.randn(3, 8, 768)
    rec_ids = torch.tensor([[1, 2, -1, -1, -1, -1, -1, -1],
                            [2, 3, -1, -1, -1, -1, -1, -1],
                            [3, 4, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    idf = torch.ones(16)

    def fake_prepare(texts, pool=None):
        n = len(texts)
        return AlignedInputs(
            index=torch.tensor([[0, 1, 2]] * n, dtype=torch.int32),
            query=torch.randn(n, 4, 768),
            features=torch.randn(n, 3, 60),
            ids=torch.tensor([[1, 2, 3, -1]] * n, dtype=torch.int32),
            tokens=torch.randn(n, 4, 768),
        )

    key = {
        "schema": "e5-layer8-alignment-v3",
        "records": "rec_sha",
        "weights": "wt_sha",
        "query_tokens": "16",
        "record_tokens": "8",
        "align_k": "3",
        "align_dense_k": "2",
    }
    table = SimpleNamespace(
        device=torch.device("cpu"), key=key, slots=slots, tokens=tokens, ids=rec_ids, idf=idf,
        align_k=3, align_dense_k=2, m=SimpleNamespace(retriever=SimpleNamespace(ids=ids)),
        prepare=fake_prepare,
    )
    init_scorer = InteractionScorer(table, align_k=3, align_dense_k=2)
    ckpt = tmp_path / "scorer.safetensors"
    save_file(init_scorer.state_dict(), str(ckpt), metadata=key)

    loaded = InteractionMatcher.load(table, ckpt).scorer
    assert not any(p.requires_grad for p in loaded.parameters())

    ranking = [dict(s="q1", c=["r_pos", "r_neg"], y=[1.0, 0.0], m=[1, 1],
                    shortlist=["r_neg"], omitted=["r_pos"], gold=["r_pos"])]
    background = [dict(s="q2", c=["r_neg"], y=[0.0], m=[1], gold=[])]
    _, targets, om, sn = _prepare_replay_batch(table, ranking + background, [True, False], held_out={"r_held"})
    assert targets[:, 2].tolist() == [-1.0, -1.0]
    assert not om[:, 2].any() and not sn[:, 2].any()

    before = loaded.model.head.weight.clone()
    replay_scorer(loaded, table, ranking, background, epochs=1, batch_size=2, held_out={"r_held"})
    assert not torch.equal(loaded.model.head.weight, before)
    assert not any(p.requires_grad for p in loaded.parameters())
    assert loaded.projected_slots is not None and loaded.projected_tokens is not None
