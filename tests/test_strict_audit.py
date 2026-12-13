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
