import json
from pathlib import Path

import pytest

from ror_set_point.common.io import sha256, write_jsonl, write_manifest


@pytest.fixture
def foundation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import strict_audit

    data, retriever, model = (tmp_path / k for k in ("data", "retriever", "model"))

    def save(name, *rows):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(path), rows)
        return sha256(path)

    u = strict_audit.UNSEEN
    inputs = dict(held_out=save(f"{u}/held_out_records.jsonl", dict(ror="held")),
                  labelled=save(f"{u}/train.jsonl", dict(id=1, text="Human example", ror_ids=["known"]),
                                dict(id=2, text="No name", ror_ids=[]),
                                dict(id=3, text="DataCite test", ror_ids=["known"])),
                  teacher=save("teacher_judgments/train.jsonl", dict(text="Teacher example")),
                  synthetic=save("synthetic_non_latin/train.jsonl", dict(text="Synthetic example")))
    validation = dict(unseen_validation=save(f"{u}/validation.jsonl", dict(text="Unseen val")),
                      affiliations_validation=save("affiliations/validation.jsonl", dict(text="Regular val")))
    tests = [dict(path="test.jsonl", sha256=save(f"{k}/test.jsonl", dict(text=k + " test")))
             for k in (u, "affiliations", "datacite", "openalex_sample")]
    meta = dict(inputs=inputs, eval_inputs=validation, eval_sets=list(validation), exclude_texts=tests)
    settings = dict(strict=True, held_out_min_p=.5)
    retriever.mkdir()
    model.mkdir()
    write_jsonl(str(retriever / "train.jsonl.gz"), [dict(q="Human example", pos="known",
                                                         pos_all=["known"], negs=["held"])])
    write_jsonl(str(model / "stage1.jsonl.gz"), [dict(s="Teacher example", c=["held", "known"], y=[.49, 1.])])
    write_jsonl(str(model / "stage2.jsonl.gz"), [dict(k=1, s="Human example", c=["known"], y=[1.],
                                                      c_raw=["held"], y_raw=[0.]),
                                                 dict(k=2, s="No name", c=["held"], y=[0.])])
    write_manifest(retriever, **meta, **settings)
    write_manifest(model, **meta, settings=settings)
    return strict_audit.audit, (data, retriever, model)


def test_strict_manifest_and_negative_candidates(foundation):
    audit, paths = foundation
    report = audit(*paths)
    assert report["held_out"] == 1
    assert report["foundation"] == {}
    assert report["stage2"] == dict(rows=2, positives=1, normalized_overlap=0, held_out_positives=0)
    assert report["stage1"]["positives"] == report["retriever"]["positives"] == 1
    assert "Human example" not in json.dumps(report)
    assert len(report["test"]) == 4 and len(report["validation"]) == 2
    assert report["sha256"]["stage2.jsonl.gz"] == sha256(paths[2] / "stage2.jsonl.gz")


@pytest.mark.parametrize("index,key", [(1, "strict"), (2, "settings"), (2, "inputs"), (1, "eval_inputs"),
                                       (2, "exclude_texts")])
def test_reject_inconsistent_manifests(foundation, index, key):
    audit, paths = foundation
    path = paths[index] / "manifest.json"
    info = json.loads(path.read_text())
    if key == "inputs":
        info[key]["labelled"] = ["affiliations", "openalex"]
    elif key == "exclude_texts":
        info[key].pop()
    else:
        info[key] = {} if key != "strict" else False
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        audit(*paths)


@pytest.mark.parametrize("index,stage,row,reason", [
    (1, "train", dict(q="Ｕｎｓｅｅｎ    VAL!", pos="known", pos_all=["known"]), "normalized overlap"),
    (2, "stage1", dict(s="datacite—test", c=["known"], y=[1.]), "normalized overlap"),
    (2, "stage2", dict(s="Regular VAL", k=1, c=["known"], y=[1.]), "normalized overlap"),
    (1, "train", dict(q="clean", pos="known", pos_all=["known", "held"]), "held-out positive"),
    (2, "stage1", dict(s="clean", c=["held"], y=[.5], m=[0]), "held-out positive"),
    (2, "stage2", dict(s="Human example", k=1, c=["held"], y=[1.]), "held-out positive"),
    (2, "stage2", dict(s="Human example", k=1, c=["wrong"], y=[1.]), "differs"),
    (2, "stage2", dict(s="Human example", k=1, c=["known"], y=[1.]), "incomplete"),
    (2, "stage2", dict(s="Human example", k=1, c=["known"], y=[1.], c_raw=["held"], y_raw=[1.]), "out-of-fold"),
])
def test_reject_contamination_even_after_rehash(foundation, index, stage, row, reason):
    audit, paths = foundation
    path = paths[index] / f"{stage}.jsonl.gz"
    write_jsonl(str(path), [row])
    with pytest.raises(SystemExit, match="sha256"):
        audit(*paths)
    manifest = paths[index] / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["sha256"][path.name] = sha256(path)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=reason):
        audit(*paths)


def test_audit_foundation_roundtrips_with_strict_prepare_fit_and_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import strict_audit
    import strict_prepare
    from ror_set_point.inference.fast import MODEL_FILES

    data = tmp_path / "data"
    fast = tmp_path / "fast"
    training = fast / "training_data"
    ret_data, set_data = training / "retriever_data", training / "set_data"
    ret_out, set_out = training / "retriever", training / "set_model"
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    write_jsonl(str(records_dir / "records.jsonl.gz"), [
        dict(ror_id="known", status="active", text="Known Org"),
        dict(ror_id="held", status="active", text="Held Org"),
    ])
    (records_dir / "withdrawn.json").write_text(json.dumps({"old_known": "known"}))
    (records_dir / "openalex_to_ror.json").write_text("{}")

    def save(name, *rows):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(path), rows)
        return sha256(path)

    u = strict_audit.UNSEEN
    inputs = dict(
        held_out=save(f"{u}/held_out_records.jsonl", dict(ror="held")),
        labelled=save(
            f"{u}/train.jsonl",
            dict(id=1, text="Human example", ror_ids=["old_known"]),
            dict(id=2, text="   ", ror_ids=[]),
        ),
        teacher=save("teacher_judgments/train.jsonl", dict(text="Teacher example")),
        synthetic=save("synthetic_non_latin/train.jsonl", dict(text="Synthetic example")),
    )
    validation = dict(
        unseen_validation=save(f"{u}/validation.jsonl", dict(text="Unseen val"), dict(text="   ")),
        affiliations_validation=save("affiliations/validation.jsonl", dict(text="Regular val")),
    )
    tests = [dict(path="test.jsonl", sha256=save(f"{k}/test.jsonl", dict(text=k + " test")))
             for k in (u, "affiliations", "datacite", "openalex_sample")]
    meta = dict(inputs=inputs, eval_inputs=validation, eval_sets=list(validation), exclude_texts=tests)
    settings = dict(strict=True, held_out_min_p=.5)

    ret_data.mkdir(parents=True)
    set_data.mkdir(parents=True)
    write_jsonl(str(ret_data / "train.jsonl.gz"), [dict(q="Human example", pos="known", pos_all=["known"], negs=["held"])])
    write_jsonl(str(set_data / "stage1.jsonl.gz"), [dict(s="Teacher example", c=["held", "known"], y=[.49, 1.])])
    write_jsonl(str(set_data / "stage2.jsonl.gz"), [
        dict(k=1, s="Human example", c=["known"], y=[1.]),
        dict(k=2, s="   ", c=["held"], y=[0.]),
    ])
    ret_manifest = write_manifest(ret_data, **meta, **settings)
    set_manifest = write_manifest(set_data, **meta, settings=settings)

    for rel in MODEL_FILES:
        if rel.startswith(("retriever/", "set_model/")):
            p = fast / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(rel)
            prefix, rest = rel.split("/", 1)
            q = training / prefix / "model" / rest
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(rel)
    (ret_out / "summary.json").write_text(json.dumps(dict(data_sha256=ret_manifest["sha256"])))
    (set_out / "summary.json").write_text(json.dumps(dict(data_sha256=set_manifest["sha256"])))
    write_jsonl(str(set_out / "oof.jsonl.gz"), [dict(k=1, c=["known"], z=[2.0])])

    report = strict_audit.audit(
        data, ret_data, set_data,
        retriever_model=ret_out, set_model=set_out, records=records_dir,
    )
    assert "retriever/model/model.safetensors" in report["foundation"]
    assert "retriever/summary.json" in report["foundation"]
    assert "set_model/model/head.safetensors" in report["foundation"]
    assert "set_model/summary.json" in report["foundation"]
    assert "set_model/oof.jsonl.gz" in report["foundation"]

    audit_path = training / "fit/audit.json"
    audit_path.parent.mkdir(parents=True)
    audit_path.write_text(json.dumps(report, indent=2))
    held_path = data / u / "held_out_records.jsonl"

    # Bootstrap Phase 5 STEP=fit works WITHOUT manifest.json, scorer.safetensors, reviewer.safetensors, or router.safetensors.
    run_fit = tmp_path / "run_fit"
    strict_prepare.prepare(
        fast, records_dir, held_path, run_fit,
        step="fit", expected_audit_sha=None, expected_records_sha=None,
    )
    assert (run_fit / "audit.json").is_file()

    # STEP=replay still requires manifest.json.
    with pytest.raises(ValueError, match="manifest.json"):
        strict_prepare.prepare(
            fast, records_dir, held_path, tmp_path / "run_replay_fail",
            step="replay", expected_audit_sha=None, expected_records_sha=None,
        )

    # Full bundle roundtrip with manifest.json and content_sha256 for compressed records.jsonl.gz.
    from ror_set_point.common.io import content_sha256
    for rel in ("scorer.safetensors", "reviewer.safetensors", "router.safetensors"):
        (fast / rel).write_text(rel)
    write_manifest(fast, schema="ror-fast-v1", records_sha256=content_sha256(records_dir / "records.jsonl.gz"))
    run_replay = tmp_path / "run_replay"
    strict_prepare.prepare(
        fast, records_dir, held_path, run_replay,
        step="replay", expected_audit_sha=sha256(audit_path),
        expected_records_sha=content_sha256(records_dir / "records.jsonl.gz"),
    )
    assert (run_replay / "audit.json").is_file()

    # Tampering with a foundation artifact fails verification.
    (set_out / "oof.jsonl.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="oof"):
        strict_prepare.prepare(
            fast, records_dir, held_path, tmp_path / "run_tampered",
            step="replay", expected_audit_sha=None, expected_records_sha=None,
        )


def test_audit_full_mode_checks_three_full_tests_and_namespaced_human(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import strict_audit

    data, ret_data, set_data = (tmp_path / k for k in ("data", "ret", "set"))

    def save(name, *rows):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(path), rows)
        return sha256(path)

    labelled = [
        save("affiliations/train.jsonl", dict(id="a1", text="Aff train", ror_ids=["r1"])),
        save("openalex_sample/train.jsonl", dict(id="o1", text="OA train", ror_ids=["r2"])),
    ]
    inputs = dict(
        labelled=labelled,
        teacher=save("teacher_judgments/train.jsonl", dict(text="Teacher full")),
        synthetic=save("synthetic_non_latin/train.jsonl", dict(text="Synth full")),
    )
    validation = dict(affiliations_validation=save("affiliations/validation.jsonl", dict(text="Val full")))
    tests = [dict(path="test.jsonl", sha256=save(f"{k}/test.jsonl", dict(text=k + " test")))
             for k in ("affiliations", "datacite", "openalex_sample")]
    meta = dict(inputs=inputs, eval_inputs=validation, eval_sets=list(validation), exclude_texts=tests)
    settings = dict(strict=False, held_out_min_p=.5)
    ret_data.mkdir()
    set_data.mkdir()
    write_jsonl(str(ret_data / "train.jsonl.gz"), [dict(q="Aff train", pos="r1", pos_all=["r1"], negs=[])])
    write_jsonl(str(set_data / "stage1.jsonl.gz"), [dict(s="Teacher full", c=["r1"], y=[1.])])
    write_jsonl(str(set_data / "stage2.jsonl.gz"), [
        dict(k="0:a1", s="Aff train", c=["r1"], y=[1.]),
        dict(k="1:o1", s="OA train", c=["r2"], y=[1.]),
    ])
    write_manifest(ret_data, **meta, **settings)
    write_manifest(set_data, **meta, settings=settings)

    report = strict_audit.audit(data, ret_data, set_data, mode="full")
    assert report["strict"] is False and report["mode"] == "full" and report["held_out"] == 0
    assert len(report["test"]) == 3 and len(report["validation"]) == 1
    assert report["stage2"]["rows"] == 2


def test_strict_accelerated_sh_step_audit_handles_flat_and_packaged_layouts(tmp_path):
    import os
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    write_jsonl(str(records_dir / "records.jsonl.gz"), [
        dict(ror_id="r1", status="active", text="Org 1"),
        dict(ror_id="r2", status="active", text="Org 2"),
    ])
    (records_dir / "withdrawn.json").write_text("{}")
    (records_dir / "openalex_to_ror.json").write_text("{}")

    def save(name, *rows):
        p = data / name
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(p), rows)
        return sha256(p)

    labelled = [
        save("affiliations/train.jsonl", dict(id="a1", text="Aff train", ror_ids=["r1"])),
        save("openalex_sample/train.jsonl", dict(id="o1", text="OA train", ror_ids=["r2"])),
    ]
    inputs = dict(
        labelled=labelled,
        teacher=save("teacher_judgments/train.jsonl", dict(text="Teacher full")),
        synthetic=save("synthetic_non_latin/train.jsonl", dict(text="Synth full")),
    )
    validation = dict(affiliations_validation=save("affiliations/validation.jsonl", dict(text="Val full")))
    tests = [dict(path="test.jsonl", sha256=save(f"{k}/test.jsonl", dict(text=k + " test")))
             for k in ("affiliations", "datacite", "openalex_sample")]
    meta = dict(inputs=inputs, eval_inputs=validation, eval_sets=list(validation), exclude_texts=tests)
    settings = dict(strict=False, held_out_min_p=.5)

    # 1. Flat train.sh layout (no training_data/ subfolder).
    flat = tmp_path / "flat_train_full"
    for sub in ("retriever_data", "set_data", "retriever/model", "set_model/model"):
        (flat / sub).mkdir(parents=True)
    write_jsonl(str(flat / "retriever_data/train.jsonl.gz"), [dict(q="Aff train", pos="r1", pos_all=["r1"], negs=[])])
    write_jsonl(str(flat / "set_data/stage1.jsonl.gz"), [dict(s="Teacher full", c=["r1"], y=[1.])])
    write_jsonl(str(flat / "set_data/stage2.jsonl.gz"), [
        dict(k="0:a1", s="Aff train", c=["r1"], y=[1.]),
        dict(k="1:o1", s="OA train", c=["r2"], y=[1.]),
    ])
    ret_m = write_manifest(flat / "retriever_data", **meta, **settings)
    set_m = write_manifest(flat / "set_data", **meta, settings=settings)
    (flat / "retriever/model/model.safetensors").write_text("ret_w")
    (flat / "retriever/summary.json").write_text(json.dumps(dict(data_sha256=ret_m["sha256"])))
    (flat / "set_model/model/model.safetensors").write_text("sm_w")
    (flat / "set_model/summary.json").write_text(json.dumps(dict(data_sha256=set_m["sha256"])))
    write_jsonl(str(flat / "set_model/oof.jsonl.gz"), [dict(k="0:a1", c=["r1"], z=[1.0])])

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    base_env = dict(os.environ, PATH=f"{bin_dir}:{os.environ.get('PATH', '')}",
                    CODE=str(repo), DATA=str(data), RECORDS=str(records_dir),
                    MODE="full", STEP="audit", WORK=str(tmp_path / "work"))

    out_flat = tmp_path / "audit_flat"
    proc1 = subprocess.run(["bash", str(repo / "jobs/strict_accelerated.sh")],
                           env=dict(base_env, FAST_ROOT=str(flat), RUN=str(out_flat)),
                           capture_output=True, text=True, check=False)
    assert proc1.returncode == 0, proc1.stderr or proc1.stdout
    rep_flat = json.loads((out_flat / "audit.json").read_text())
    assert "retriever/summary.json" in rep_flat["foundation"]
    assert "set_model/oof.jsonl.gz" in rep_flat["foundation"]

    # 2. Packaged /fast layout (weights at root, summaries/data under training_data/).
    pkg = tmp_path / "pkg_fast"
    for sub in ("retriever", "set_model", "training_data/retriever", "training_data/set_model"):
        (pkg / sub).mkdir(parents=True)
    import shutil
    shutil.copytree(flat / "retriever_data", pkg / "training_data/retriever_data")
    shutil.copytree(flat / "set_data", pkg / "training_data/set_data")
    (pkg / "retriever/model.safetensors").write_text("ret_w")
    (pkg / "set_model/model.safetensors").write_text("sm_w")
    shutil.copyfile(flat / "retriever/summary.json", pkg / "training_data/retriever/summary.json")
    shutil.copyfile(flat / "set_model/summary.json", pkg / "training_data/set_model/summary.json")
    shutil.copyfile(flat / "set_model/oof.jsonl.gz", pkg / "training_data/set_model/oof.jsonl.gz")

    out_pkg = tmp_path / "audit_pkg"
    proc2 = subprocess.run(["bash", str(repo / "jobs/strict_accelerated.sh")],
                           env=dict(base_env, FAST_ROOT=str(pkg), RUN=str(out_pkg)),
                           capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr or proc2.stdout
    rep_pkg = json.loads((out_pkg / "audit.json").read_text())
    assert rep_pkg["foundation"] == rep_flat["foundation"]
