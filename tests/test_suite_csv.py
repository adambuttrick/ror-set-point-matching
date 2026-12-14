import codecs
import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    from institution_suite import metrics
    import suite_csv
    from suite_intervals import intervals

    texts = ["private A", "private B", "private C"]
    targets = [{"known-id"}, {"new-id"}, set()]
    answers = dict(hard=[{"known-id"}, set(), set()], control=targets,
                   baseline=[{"known-id"}, {"other-id"}, {"other-id"}])

    def group(indices):
        gold = {i: (texts[i], targets[i], "Latin") for i in indices}
        totals = {k: metrics(gold, dict(enumerate(pred)), {"known-id", "other-id"})
                  for k, pred in answers.items()}
        return dict(rows=len(indices), metrics=totals)

    overall = group(range(3))
    overall["intervals"] = intervals(texts, targets, answers, resamples=100)
    overall["metrics"]["hard"]["ignored"] = "private"
    held = {k: dict(rows=1, records=1, exact_hits=v, tp=v, gold=1, exact_match=v,
                    micro_recall=v, macro_recall=v) for k, v in dict(hard=0, control=0, baseline=1).items()}
    split = dict(known_records=2, groups={"all": overall, "cardinality/nil": group([2])}, held_out=held)
    report = dict(validation={"private": texts}, splits={"datacite": split,
                                                        "affiliations_unseen_institutions": split})
    return suite_csv.export, report, suite_csv


def test_export_aggregates_only_and_preserves_denominators(suite, tmp_path):
    export, report, _ = suite
    path = tmp_path / "suite.csv"
    assert export(report, path) == 8
    content = path.read_bytes()
    assert content.startswith(codecs.BOM_UTF8) and content.count(b"\r\n") == 9
    assert all(x not in content for x in (b"private", b"known-id", b"new-id", b"other-id"))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["split"], r["tag"], r["model"]): r for r in csv.DictReader(f)}
    assert len(rows) == 8
    fast = rows["datacite", "all", "fast"]
    assert {(r["model"], r["model_name"]) for r in rows.values()} == {
        ("fast", "ror-set-point-fast"), ("full", "ror-set-point")}
    assert all(x not in content for x in (b"control", b"hard", b"baseline"))
    assert [int(fast[k]) for k in ("rows", "exact_hits", "gold", "named", "tp", "fp", "fn")] == [3, 2, 2, 1, 1, 0, 1]
    assert float(fast["exact_pct"]) == pytest.approx(200 / 3)
    assert float(fast["f1_pct"]) == pytest.approx(200 / 3)
    assert float(fast["precision_pct"]) == 100 and float(fast["recall_pct"]) == 50
    assert fast["known_records"] == "2" and fast["known_gold"] == fast["new_gold"] == "1"
    assert float(fast["known_f1_pct"]) == 100 and float(fast["new_recall_pct"]) == 0
    assert fast["new_precision_pct"] == "" and fast["new_fn"] == "1"
    assert fast["held_out_gold"] == ""
    unseen = "affiliations_unseen_institutions"
    assert rows[unseen, "all", "fast"]["held_out_tp"] == "0"
    assert float(rows[unseen, "all", "full"]["held_out_macro_recall_pct"]) == 100
    nil = rows[unseen, "cardinality/nil", "fast"]
    assert nil["nil"] == "1" and nil["nil_answered"] == "0" and float(nil["nil_rate_pct"]) == 0
    assert nil["held_out_gold"] == nil["recall_pct"] == nil["f1_pct"] == ""


def test_paired_intervals_use_points_and_are_only_on_fast_rows(suite, tmp_path):
    export, report, _ = suite
    path = tmp_path / "suite.csv"
    export(report, path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["tag"], r["model"]): r for r in csv.DictReader(f) if r["split"] == "datacite"}
    fast = rows["all", "fast"]
    ci = report["splits"]["datacite"]["groups"]["all"]["intervals"]
    assert float(fast["fast_vs_full_precision_delta_pp"]) == pytest.approx(200 / 3)
    assert float(fast["fast_exact_ci95_low_pct"]) == pytest.approx(100 * ci["hard"]["exact"][0])
    assert float(fast["fast_vs_full_f1_ci95_high_pp"]) == pytest.approx(100 * ci["hard_vs_baseline"]["f1"][1])
    assert int(fast["fast_precision_dropped_draws"]) == ci["dropped"]["hard"]["precision"]
    assert rows["all", "full"]["fast_vs_full_recall_delta_pp"] == ""
    assert rows["all", "full"]["fast_exact_ci95_low_pct"] == ""
    nil = rows["cardinality/nil", "fast"]
    assert nil["fast_vs_full_recall_delta_pp"] == nil["fast_vs_full_exact_ci95_high_pp"] == ""
    assert float(nil["fast_vs_full_exact_delta_pp"]) == 100


def test_include_control_and_cli_export(suite, tmp_path):
    export, report, suite_csv = suite
    path = tmp_path / "with_control.csv"
    assert export(report, path, include_control=True) == 12
    content = path.read_bytes()
    assert all(x not in content for x in (b"private", b"known-id", b"new-id", b"other-id"))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["split"], r["tag"], r["model"]): r for r in csv.DictReader(f)}
    assert len(rows) == 12
    assert {(r["model"], r["model_name"]) for r in rows.values()} == {
        ("fast", "ror-set-point-fast"),
        ("full", "ror-set-point"),
        ("fast_control", "ror-set-point-fast-control"),
    }
    fast = rows["datacite", "all", "fast"]
    ctrl = rows["datacite", "all", "fast_control"]
    ci = report["splits"]["datacite"]["groups"]["all"]["intervals"]
    assert float(ctrl["exact_pct"]) == 100
    assert float(fast["fast_vs_control_exact_delta_pp"]) == pytest.approx(-100 / 3)
    assert float(fast["fast_vs_control_recall_delta_pp"]) == pytest.approx(-50)
    assert float(fast["fast_vs_control_f1_ci95_low_pp"]) == pytest.approx(100 * ci["hard_vs_control"]["f1"][0])
    assert float(fast["fast_vs_control_f1_ci95_high_pp"]) == pytest.approx(100 * ci["hard_vs_control"]["f1"][1])
    assert ctrl["fast_vs_control_exact_delta_pp"] == ""
    assert rows["datacite", "all", "full"]["fast_vs_control_exact_delta_pp"] == ""
    assert rows["affiliations_unseen_institutions", "all", "fast_control"]["held_out_tp"] == "0"

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    cli_default = tmp_path / "cli_default.csv"
    cli_control = tmp_path / "cli_control.csv"
    suite_csv.main(["--report", str(report_path), "--out", str(cli_default)])
    suite_csv.main(["--report", str(report_path), "--out", str(cli_control), "--include-control"])
    assert b"control" not in cli_default.read_bytes()
    assert cli_control.read_bytes() == content
