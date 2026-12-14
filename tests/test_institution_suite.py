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
    assert "held_out_intervals" not in result
    groups = result["groups"]
    assert groups["source/openalex_non_latin"]["metrics"]["hard"]["gold"] == 2
    assert groups["script/non-Latin"]["metrics"]["hard"]["gold"] == 0
    assert groups["cardinality/nil"]["metrics"]["hard"]["recall"] is None
    assert groups["all"]["intervals"]["hard_vs_baseline"]["exact"] == [0., 0.]
    # Diagnostic cardinality and familiarity subgroups now include CIs (and string CIs when effective_clusters < 20).
    for tag in ("cardinality/nil", "cardinality/single", "cardinality/multiple",
                "familiarity/all_known", "familiarity/any_new"):
        assert "intervals" in groups[tag]
        assert "string_intervals" in groups[tag]["intervals"]
    m = groups["all"]["metrics"]["hard"]
    assert m["nil_rate"] == 1 and m["tp"] == 2 and m["fp"] == m["fn"] == 1
    assert m["f1"] == 2/3 and m["by_record"]["new"]["fp"] == 1


def test_string_ci_only_attached_when_effective_clusters_below_threshold(suite):
    rows = [dict(text=f"Institution {i}", ror_ids=[f"r{i}"], source="crossref") for i in range(25)]
    predict = lambda texts: [[(f"r{i}", 0.9)] for i in range(len(texts))]
    methods = dict.fromkeys(("baseline", "control", "hard"), predict)
    records = SimpleNamespace(resolve=lambda x: x)
    result = suite.evaluate("affiliations", rows, methods, records, set(), {f"r{i}" for i in range(25)}, {})
    assert result["groups"]["all"]["intervals"]["effective_clusters"] == pytest.approx(25.0)
    assert "string_intervals" not in result["groups"]["all"]["intervals"]


def test_unseen_held_out_intervals_without_private_leaks(suite):
    rows = [
        dict(text="private held A", ror_ids=["private-held-1", "known-1"], source="dev_v1"),
        dict(text="private held B", ror_ids=["private-held-2"], source="dev_v2"),
        dict(text="private known C", ror_ids=["known-1"], source="crossref"),
    ]
    methods = dict(
        hard=lambda texts: [[("private-held-1", .9), ("known-1", .9)], [("private-held-2", .9)], [("known-1", .9)]],
        control=lambda texts: [[("private-held-1", .9)], [("private-held-2", .9)], [("known-1", .9)]],
        baseline=lambda texts: [[], [], [("known-1", .9)]],
    )
    records = SimpleNamespace(resolve=lambda x: x)
    held = {"private-held-1", "private-held-2"}
    result = suite.evaluate(suite.UNSEEN, rows, methods, records, held, {"known-1"}, {})
    assert "private" not in json.dumps(result, allow_nan=False)
    assert set(result["held_out"]["hard"]) == {
        "rows", "records", "exact_hits", "exact_match", "tp", "gold", "micro_recall", "macro_recall",
    }
    hi = result["held_out_intervals"]
    assert hi["rows"] == 2 and hi["clusters"] == 2
    assert hi["hard"]["exact_match"] == [1.0, 1.0]
    assert hi["hard"]["micro_recall"] == [1.0, 1.0]
    assert hi["hard_vs_baseline"]["micro_recall"] == [1.0, 1.0]
    assert hi["hard_vs_control"]["exact_match"][0] >= 0.0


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
