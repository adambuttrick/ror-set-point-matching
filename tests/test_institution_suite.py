import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ror_set_point.common.io import sha256, write_jsonl


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_suite
    return institution_suite


def test_one_call_across_partitions_and_aggregate_only(suite):
    rows = [dict(text="private string", ror_ids=["private label"], source="crossref"),
            dict(text="例示", ror_ids=[], source="openalex"),
            dict(text="LATIN", ror_ids=["alias", "b"], source="openalex_non_latin")]
    calls = []

    def predict(texts):
        calls.append(len(texts))
        return [[("alias", .7)], [("b", .8)], [("private label", .9)]]

    methods = dict.fromkeys(("baseline", "control", "hard"), predict)
    records = SimpleNamespace(resolve=lambda x: "private label" if x == "alias" else x)
    result = suite.evaluate("affiliations", rows, methods, records, set(), {"private label"}, {})
    assert calls == [3, 3, 3]
    assert "private" not in json.dumps(result, allow_nan=False)
    groups = result["groups"]
    assert groups["source/openalex_non_latin"]["metrics"]["hard"]["gold"] == 2
    assert groups["script/non-Latin"]["metrics"]["hard"]["gold"] == 0
    assert groups["cardinality/nil"]["metrics"]["hard"]["recall"] is None
    assert groups["all"]["intervals"]["hard_vs_baseline"]["exact"] == [0., 0.]
    m = groups["all"]["metrics"]["hard"]
    assert m["nil_rate"] == 1 and m["tp"] == 2 and m["fp"] == m["fn"] == 1
    assert m["f1"] == 2/3 and m["by_record"]["new"]["fp"] == 1


def test_groups_use_dataset_metadata_and_normalized_names(suite):
    rows = [dict(sample="v1", confidence="low"), dict(sample="v2", confidence="high")]
    gold = {0: ("Uni.", {"a"}, "Latin"), 1: ("Name", {"b"}, "Latin")}
    groups = suite.partitions("openalex_sample", rows, gold, set(), {})
    assert groups["sample/v1"] == groups["confidence/low"] == [0]
    assert groups["sample_confidence/v2/high"] == [1]
    groups = suite.partitions("datacite", rows, gold, set(), {"a": {"uni"}})
    assert groups["name/direct"] == [0] and groups["name/other"] == [1]
    with pytest.raises(ValueError, match="unexpected OpenAlex"):
        suite.partitions("openalex_sample", [dict(sample="v3", confidence="low")], gold, set(), {})


def test_dataset_checks_bytes_and_uniqueness(suite, tmp_path, monkeypatch):
    folder = tmp_path / "datacite"
    folder.mkdir()
    file = folder / "test.jsonl"
    monkeypatch.setitem(suite.SPLITS, "datacite", 2)
    write_jsonl(str(file), [dict(id=1), dict(id=2)])
    digest = sha256(file)
    assert len(suite.dataset(tmp_path, "datacite", digest)) == 2
    write_jsonl(str(file), [dict(id=1), dict(id=1)])
    with pytest.raises(ValueError, match="artifact"):
        suite.dataset(tmp_path, "datacite", digest)
    with pytest.raises(ValueError, match="duplicate"):
        suite.dataset(tmp_path, "datacite", sha256(file))
