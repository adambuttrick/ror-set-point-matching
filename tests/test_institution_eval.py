import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ror_set_point.common.io import sha256, write_jsonl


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
