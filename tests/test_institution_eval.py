from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import sha256, write_jsonl
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.interaction import InteractionMatcher


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_eval
    return institution_eval


def test_selection_pins_the_primary_reviewer_and_both_policies(job, tmp_path, monkeypatch):
    train = tmp_path / "training_data"
    fit = train / "fit"
    fit.mkdir(parents=True)
    (tmp_path / "retriever").mkdir()

    def file(path, content):
        path.write_text(content)
        return sha256(path)

    foundation = {"retriever/model/model.safetensors": file(tmp_path / "retriever/model.safetensors", "e5")}
    audit = file(fit / "audit.json", json.dumps(dict(validation={"unseen_validation": "abc"}, foundation=foundation)))
    monkeypatch.setattr(job, "AUDIT_SHA", audit)
    ref = dict(training=dict(primary_seed=1363), audit_sha256=audit, validation_sha256="abc",
               scorer_sha256=file(tmp_path / "scorer.safetensors", "scorer"), checkpoints={})
    for name, path in (("control", fit), ("hard", tmp_path)):
        ref["checkpoints"][name] = {k + "_sha256": file(path / (k + ".safetensors"), name + k)
                                    for k in ("reviewer", "router")}
    monkeypatch.setattr(job, "REPORT_SHA", file(train / "report.json", json.dumps(ref)))
    assert job.selection(tmp_path)[0] == ref
    for path in (p for p in tmp_path.rglob("*") if p.is_file()):
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="artifact"):
            job.selection(tmp_path)
        path.write_bytes(original)
    ref["training"]["primary_seed"] = 1364
    monkeypatch.setattr(job, "REPORT_SHA", file(train / "report.json", json.dumps(ref)))
    with pytest.raises(ValueError, match="primary"):
        job.selection(tmp_path)

    # Missing "foundation" key in audit.json is handled cleanly without KeyError.
    audit_no_found = file(fit / "audit.json", json.dumps(dict(validation={"unseen_validation": "abc"})))
    monkeypatch.setattr(job, "AUDIT_SHA", audit_no_found)
    ref["training"]["primary_seed"] = 1363
    ref["audit_sha256"] = audit_no_found
    monkeypatch.setattr(job, "REPORT_SHA", file(train / "report.json", json.dumps(ref)))
    assert job.selection(tmp_path)[0] == ref


def test_scoring_is_aggregate_only_and_runs_once_per_model(job, tmp_path, monkeypatch):
    path = tmp_path / "synthetic.jsonl"
    write_jsonl(str(path), [dict(id=1, text="private string", ror_ids=["private ID"])])
    monkeypatch.setitem(job.SIZES, "validation", 1)
    calls = []

    def predict(texts, model):
        calls.append(model)
        return [[("private ID", .99)]] if model != "hard" else [[]]

    methods = {name: job.partial(predict, model=name) for name in ("baseline", "control", "hard")}
    args = methods, SimpleNamespace(resolve=lambda k: k), {"private ID"}
    with pytest.raises(ValueError, match="artifact"):
        job.validation(path, "wrong hash", *args)
    assert not calls
    result = job.validation(path, sha256(path), *args)
    assert calls == list(methods)
    assert "private" not in json.dumps(result, allow_nan=False)
    assert result["control"]["tp"] == 1 and result["hard"]["tp"] == 0


def test_shared_first_pass_runs_scored_blocks_once_and_matches_independent_runs(job):
    scored_calls = []
    ids = ["r0", "r1", "r2", "r3", "r4"]

    def scored_blocks(strings, pool, scorer):
        scored_calls.append(list(strings))
        ix = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
        p = torch.tensor([[0.9, 0.05, 0.01, 0.01, 0.01], [0.8, 0.3, 0.2, 0.1, 0.05]])
        yield strings, SimpleNamespace(index=ix), p, None

    table = SimpleNamespace(m=SimpleNamespace(retriever=SimpleNamespace(ids=ids), seed=1363),
                            scored_blocks=scored_blocks)

    def make_reviewer(boost):
        return SimpleNamespace(
            cfg={"threshold": 0.4377},
            probabilities=lambda items: [[(cid, min(1.0, (0.5 if cid == "r0" else 0.4) + boost)) for cid in cands]
                                         for _, cands in items],
        )

    control_router = BenefitRouter()
    hard_router = BenefitRouter()
    control = InteractionMatcher(table, scorer=None, reviewer=make_reviewer(0.0))
    hard = InteractionMatcher(table, scorer=None, reviewer=make_reviewer(0.1))

    texts = ["alpha", "beta", "alpha"]
    expected_control = control.match(texts, benefit=control_router)
    expected_hard = hard.match(texts, benefit=hard_router)
    assert len(scored_calls) == 2

    scored_calls.clear()
    shared = job.SharedFirstPass(control, control_router, hard, hard_router, pool=None)
    got_control = shared.predict("control", texts)
    got_hard = shared.predict("hard", texts)
    assert len(scored_calls) == 1
    assert got_control == expected_control
    assert got_hard == expected_hard


def test_measure_decouples_base_from_fast_and_times_uncached_models(job, tmp_path, monkeypatch):
    folder = tmp_path / "fast"
    data = tmp_path / "data"
    out = tmp_path / "out"
    out.mkdir()
    split = data / job.UNSEEN
    records_dir = data / "ror_records"
    train_dir = folder / "training_data/set_data"
    split.mkdir(parents=True)
    records_dir.mkdir(parents=True)
    train_dir.mkdir(parents=True)

    rec_path = records_dir / "train.jsonl"
    write_jsonl(str(rec_path), [dict(ror_id="r0", status="active", text="Org 0")])
    (records_dir / "withdrawn.json").write_text("{}")
    (records_dir / "openalex_to_ror.json").write_text("{}")
    held_path = split / "held_out_records.jsonl"
    write_jsonl(str(held_path), [dict(ror=f"h{i}") for i in range(1255)])
    val_path = split / "validation.jsonl"
    write_jsonl(str(val_path), [dict(id=1, text="Org 0", ror_ids=["r0"])])
    stage1_path = train_dir / "stage1.jsonl.gz"
    write_jsonl(str(stage1_path), [dict(src="teacher", s="t0")])

    val_counts = dict(exact_hits=1, tp=1, fp=0, held_out=dict(tp=0, fp=0, fn=0, named=0, gold=0))
    ref = dict(
        validation_sha256=sha256(val_path),
        validation={k: val_counts for k in ("baseline", "control", "hard")},
    )
    audit = dict(
        inputs=dict(held_out=sha256(held_path)),
        sha256={"stage1.jsonl.gz": sha256(stage1_path)},
    )

    events = []
    mutated_fast_set_model = SimpleNamespace(name="hard_mutated", packed=True)
    pristine_base_set_model = SimpleNamespace(name="phase4_pristine", packed=True)
    shared_vecs = torch.ones(1, 4)

    @contextmanager
    def pool(_):
        yield "pool"

    fake_lexical = SimpleNamespace(pool=pool)

    class FakeFast:
        def __init__(self, rdir, fdir, device=None, *, lexical=None, records_rows=None, retriever_vectors=None):
            assert lexical is fake_lexical and retriever_vectors is shared_vecs
            self.lexical = fake_lexical
            self.router = BenefitRouter()
            m = SimpleNamespace(set_model=mutated_fast_set_model, retriever=SimpleNamespace(vectors=retriever_vectors, ids=["r0"]))
            self.engine = SimpleNamespace(table=SimpleNamespace(m=m), scorer="scorer")

        def match(self, texts, pool=None):
            events.append("fast.match")
            return [[("r0", 0.9)]] * len(texts)

    class FakeMatcher:
        def __init__(self, rdir, ret, sm, device=None, *, lexical=None, records_rows=None, skip_retriever_encode=False):
            assert skip_retriever_encode is False and lexical is fake_lexical
            self.set_model = pristine_base_set_model
            self.retriever = SimpleNamespace(vectors=shared_vecs, ids=["r0"])

    def fake_load_reviewer(base_sm, *args, **kw):
        # Must receive pristine Phase 4 set_model, NEVER FastMatcher's in-place mutated reviewer!
        assert base_sm is pristine_base_set_model
        return SimpleNamespace(name="control_reviewer")

    def fake_validation(path, digest, methods, records, held):
        events.append(("val_methods", list(methods)))
        return {k: val_counts for k in methods}

    def fake_throughput(methods, texts, repeat):
        # Verify throughput calls uncached control.match and fast.match, NOT SharedFirstPass.predict.
        assert getattr(methods["hard"].func, "__name__", "") == "match"
        assert getattr(methods["control"].func, "__name__", "") == "match"
        assert methods["baseline"].args[0].set_model is pristine_base_set_model
        events.append("throughput")
        return {k: {"seconds": [1.0], "strings_per_second": 100.0} for k in methods}

    monkeypatch.setattr(job, "selection", lambda f: (ref, audit))
    monkeypatch.setattr(job, "RECORDS_SHA", sha256(rec_path))
    monkeypatch.setattr(job, "LexicalIndex", lambda rows: fake_lexical)
    monkeypatch.setattr(job, "FastMatcher", FakeFast)
    monkeypatch.setattr(job, "Matcher", FakeMatcher)
    monkeypatch.setattr(job, "load_reviewer", fake_load_reviewer)
    monkeypatch.setattr(job.BenefitRouter, "load", lambda *a, **kw: BenefitRouter())
    monkeypatch.setattr(job, "validation", fake_validation)
    monkeypatch.setattr(job, "throughput", fake_throughput)
    monkeypatch.setattr(job, "timing_texts", lambda rows: ["t0"])
    monkeypatch.setattr(job.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(job.torch.cuda, "get_device_name", lambda: "FakeGPU")

    job.measure(folder, data, out, final_eval=False)
    assert ("val_methods", ["baseline", "control", "hard"]) in events
    assert "throughput" in events
