import json
from pathlib import Path

import pytest

from ror_set_point.common.io import content_sha256, read_jsonl, sha256, write_jsonl
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import order


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_folds
    return institution_folds


def human():
    rows = [("first", ["a"]), ("second", ["a", "b"]), ("third", ["b"]),
            (" THIRD ", ["c"]), ("nil", []), (" NIL ", []), ("other", ["d"])]
    rows.extend((f"name {i}", [str(i)]) for i in range(12))
    return [dict(k=i, s=text, c=ids + ["distractor"], y=[1.] * len(ids) + [0.], fold=7)
            for i, (text, ids) in enumerate(rows)]


def test_institution_groups_cover_each_key_once_with_no_shared_positives_or_text(jobs):
    from institution_dataset import plan
    rows = human()
    parts, keys, ids = plan(rows, {"held"})
    assert parts == plan(rows, {"held"})[0]
    assert len({ids[x] for x in "abc"}) == 1
    assert sorted(row["k"] for rows, _ in parts for row in rows) == list(range(len(human())))
    for i, (rows, summary) in enumerate(parts):
        assert len(rows) == summary["held_rows"]
        assert all(keys[text_key(r["s"])] == i for r in rows)
        assert all(ids[k] == i for r in rows for k in r["c"])
        assert all(set(r) == {"k", "s", "c", "y"} for r in rows)
    with pytest.raises(ValueError, match="outer holdout"):
        jobs.partition(human(), {"a"}, 0)
    with pytest.raises(ValueError, match="duplicate"):
        jobs.partition(human() + human()[:1], set(), 0)


def test_partition_handles_empty_text_key_nil_strings_across_folds(jobs):
    rows = human()
    n = len(rows)
    # Add multiple whitespace-only NIL rows whose text_key == "" across independent groups.
    for i in range(6):
        rows.append(dict(k=n + i, s=" " * (i + 1), c=["distractor"], y=[0.], fold=7))
    seen = set()
    for fold in range(jobs.FOLDS):
        train, target, held, omit, info = jobs.partition(rows, set(), fold)
        assert "" not in omit
        seen.update(r["k"] for r in target)
    assert seen == {r["k"] for r in rows}


def test_filter_checks_all_positives_including_secondary_labels_and_masks_soft_held_targets(jobs):
    examples = [
        dict(q="ambiguous", pos="a", pos_all=["a", "b"], negs=[], src="teacher"),
        dict(q=" Duplicate ", pos="a", pos_all=["a"], negs=[], src="labelled"),
        dict(q="safe", pos="a", pos_all=["a"], negs=["mined"], src="synthetic")]
    kept, counts = jobs.filtered(examples, {"b"}, {"duplicate"}, retriever=True)
    assert len(kept) == 1 and kept[0]["negs"] == []
    assert counts == dict(rows=1, excluded_institution=1, excluded_text=1, synthetic=1)
    mentor = [
        dict(s="positive", c=["a", "b"], y=[.7, .5], src="teacher"),
        dict(s="other", c=["a", "b", "x"], y=[.7, .49, 0.], m=[0, 0, 1], src="teacher")]
    kept, counts = jobs.filtered(mentor, {"b"}, set(), retriever=False)
    # Soft held-out target (0 < 0.49 < 0.5) is masked with -1.0 rather than silently clamped to 0.0.
    assert kept == [dict(s="other", c=["a", "b"], y=[.7, -1.])]
    assert counts["excluded_institution"] == 1


def test_training_inputs_accepts_compressed_records_and_override(jobs, tmp_path):
    root = tmp_path / "training"
    records = tmp_path / "records"
    records.mkdir()
    rec_path = records / "records.jsonl.gz"
    write_jsonl(str(rec_path), [dict(ror_id="r1", text="Org 1")])
    held_path = tmp_path / "held.jsonl"
    write_jsonl(str(held_path), [dict(ror="held")])
    for subdir, name in (("set_data", "stage1.jsonl.gz"), ("set_data", "stage2.jsonl.gz"),
                         ("retriever_data", "train.jsonl.gz")):
        p = root / subdir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(str(p), [dict(ok=1)])
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(dict(
        strict=True, held_out=1,
        inputs=dict(held_out=sha256(held_path)),
        sha256={
            "stage1.jsonl.gz": sha256(root / "set_data/stage1.jsonl.gz"),
            "stage2.jsonl.gz": sha256(root / "set_data/stage2.jsonl.gz"),
            "train.jsonl.gz": sha256(root / "retriever_data/train.jsonl.gz"),
        },
        retriever=dict(normalized_overlap=0, held_out_positives=0),
        stage1=dict(normalized_overlap=0, held_out_positives=0),
        stage2=dict(normalized_overlap=0, held_out_positives=0),
    )))
    paths, outer = jobs.training_inputs(
        root, audit_path, held_path, records,
        audit_sha=sha256(audit_path), records_sha=content_sha256(rec_path),
    )
    assert outer == {"held"} and set(paths) == {"stage1.jsonl.gz", "stage2.jsonl.gz", "train.jsonl.gz"}


@pytest.mark.parametrize("retriever", [True, False])
def test_independent_recount_matches_actual_fold_filters(jobs, retriever):
    from institution_dataset import plan, recount
    rows = human()
    _, keys, ids = plan(rows, set())
    timing = {"timing"}
    source = [dict(q=q, s=q, pos=k, pos_all=[k], c=[k], y=[1.], src="teacher")
              for q, k in [("unknown", "b"), (" THIRD ", "d"), ("timing", "z"), ("unused", "z")]]
    audit = recount(source, timing, keys, ids, set(), retriever=retriever)
    for i in range(jobs.FOLDS):
        train, _, held, omit, _ = jobs.partition(rows, set(), i)
        if not retriever:
            omit.update(text_key(r["s"]) for r in train)
        assert jobs.filtered(source, held, omit | timing, retriever=retriever)[1] == audit[i]


def test_replay_and_integrity_checks(jobs, tmp_path, monkeypatch):
    from institution_dataset import export, load_fold
    from institution_examples import _record, summarize
    monkeypatch.setattr("institution_dataset.reserve_for_gate", lambda _: False)
    row = dict(k="k", s="query", c=["omitted", "missed", "retrieval"], y=[1.] * 3)
    ids = ["held", "wrong", "missed", "x", "omitted"]
    short = order(ids[:4], row["s"], 1363)
    ex = _record(row, 0, ids, [.6, .09, .08, .07, .06], 4, short, [float(k == "wrong") for k in short])
    e5, mined, out = [tmp_path / key for key in ("e5", "mined", "out")]
    e5.mkdir()
    mined.mkdir()
    info = dict(fold=0, train=2)
    counts = dict(rows=3)
    a = dict(step="e5", seed=1, partition=info, filtered=counts, files={"model.safetensors": "hash"},
             training=dict(model_sha256="hash", train_rows=3))
    (e5 / "manifest.json").write_text(json.dumps(a))
    path = mined / "examples.jsonl.gz"
    write_jsonl(str(path), [ex])
    b = dict(step="mine", seed=1, partition=info, filtered=counts, retriever_manifest=sha256(e5 / "manifest.json"),
             training=dict(index=dict(records=jobs.RECORDS_SHA), stage1=dict(scorer_rows=3),
                           stage2=dict(scorer_rows=2, reviewer_rows=2)),
             examples_sha256=sha256(path), examples=summarize([ex]))
    (mined / "manifest.json").write_text(json.dumps(b))
    data, report = load_fold(e5, mined, [row], info, counts, counts)
    with pytest.raises(ValueError, match="training counts"):
        load_fold(e5, mined, [row], info, counts, dict(rows=2))
    with pytest.raises(ValueError, match="exactly once"):
        export(out, [row], [ex, ex], set(), [])
    manifest = export(out, [row], data, {"held"}, [report])
    assert manifest["totals"]["hard"] == manifest["totals"]["trainable_hard"] == 1
    assert manifest["replay_rows"] == dict(ranking=1, reviewer=1, both=1, unique=1, normalized_texts=1,
                                           confident_reviewer_errors=1)
    for name, candidates in (("ranking", ids), ("reviewer", short)):
        replay, = read_jsonl(str(out / f"{name}.jsonl.gz"))
        assert replay["c"] == candidates
        assert replay["m"] == [int(k != "held") for k in candidates]
        assert replay["y"] == [float(k in row["c"]) for k in candidates]
        assert "retrieval" not in replay["c"] and "retrieval" in replay["gold"]
    path.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="artifact"):
        load_fold(e5, mined, [row], info, counts, counts)


def test_replay_excludes_reserved_ranking_and_masked_only_reviewer_errors(jobs, tmp_path, monkeypatch):
    from institution_dataset import export
    from institution_examples import _record
    monkeypatch.setattr("institution_dataset.reserve_for_gate", lambda _: True)
    row = dict(k=1, s="reserved", c=["omitted"], y=[1.])
    ids = ["masked", "b", "c", "d", "omitted"]
    short = order(ids[:4], row["s"], 1363)
    ex = _record(row, 0, ids, [.9, .09, .08, .07, .06], 4, short, [float(k == "masked") for k in short])
    report = export(tmp_path / "out", [row], [ex], {"masked"}, [])
    assert report["totals"]["ranking_hard"] == report["totals"]["reviewer_hard"] == 1
    assert report["replay_rows"]["unique"] == 0
    for component in ("ranking", "reviewer"):
        assert not list(read_jsonl(str(tmp_path / "out" / f"{component}.jsonl.gz")))


def test_replay_skips_conflicts_and_deduplicates_exact_text(jobs, tmp_path):
    from institution_dataset import export
    from institution_examples import _record
    human, examples = [], []
    for i, (s, k) in enumerate([("one", "a"), (" ONE ", "b"), ("two", "b"), ("two", "b")]):
        row = dict(k=i, s=s, c=[k], y=[1.])
        human.append(row)
        examples.append(_record(row, 0, [k], [.9], 4, [k], [.3]))
    report = export(tmp_path / "out", human, examples, set(), [])
    assert report["totals"]["hard"] == 4
    assert report["conflicting_rows"] == report["conflicting_hard"] == 2
    assert report["replay_rows"]["reviewer"] == 1
    assert report["replay_rows"]["confident_reviewer_errors"] == 0
    assert [r["k"] for r in read_jsonl(str(tmp_path / "out/reviewer.jsonl.gz"))] == [2]


def test_no_evaluation_mode(jobs, monkeypatch):
    import institution_crossfit
    monkeypatch.setenv("FINAL_EVAL", "1")
    with pytest.raises(ValueError, match="training data only"):
        institution_crossfit.main()
