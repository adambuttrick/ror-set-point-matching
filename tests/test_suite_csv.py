import codecs
import csv
from pathlib import Path

import pytest


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    from institution_suite import metrics
    from suite_csv import export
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
                    micro_recall=v, macro_recall=v) for k, v in dict(hard=0, control=1, baseline=0).items()}
    split = dict(known_records=2, groups={"all": overall, "cardinality/nil": group([2])}, held_out=held)
    report = dict(validation={"private": texts}, splits={"datacite": split,
                                                        "affiliations_unseen_institutions": split})
    return export, report


def test_export_aggregates_only_and_preserves_denominators(suite, tmp_path):
    export, report = suite
    path = tmp_path / "suite.csv"
    assert export(report, path) == 12
    content = path.read_bytes()
    assert content.startswith(codecs.BOM_UTF8) and content.count(b"\r\n") == 13
    assert all(x not in content for x in (b"private", b"known-id", b"new-id", b"other-id"))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["split"], r["tag"], r["model"]): r for r in csv.DictReader(f)}
    assert len(rows) == 12
    hard = rows["datacite", "all", "hard"]
    assert hard["model_name"] == "Hard-example reviewer (5×)"
    assert [int(hard[k]) for k in ("rows", "exact_hits", "gold", "named", "tp", "fp", "fn")] == [3, 2, 2, 1, 1, 0, 1]
    assert float(hard["exact_pct"]) == pytest.approx(200 / 3)
    assert float(hard["f1_pct"]) == pytest.approx(200 / 3)
    assert float(hard["precision_pct"]) == 100 and float(hard["recall_pct"]) == 50
    assert hard["known_records"] == "2" and hard["known_gold"] == hard["new_gold"] == "1"
    assert float(hard["known_f1_pct"]) == 100 and float(hard["new_recall_pct"]) == 0
    assert hard["new_precision_pct"] == "" and hard["new_fn"] == "1"
    assert hard["held_out_gold"] == ""
    unseen = "affiliations_unseen_institutions"
    assert rows[unseen, "all", "hard"]["held_out_tp"] == "0"
    assert float(rows[unseen, "all", "control"]["held_out_macro_recall_pct"]) == 100
    nil = rows[unseen, "cardinality/nil", "hard"]
    assert nil["nil"] == "1" and nil["nil_answered"] == "0" and float(nil["nil_rate_pct"]) == 0
    assert nil["held_out_gold"] == nil["recall_pct"] == nil["f1_pct"] == ""


def test_paired_intervals_use_points_and_are_only_on_hard_rows(suite, tmp_path):
    export, report = suite
    path = tmp_path / "suite.csv"
    export(report, path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["tag"], r["model"]): r for r in csv.DictReader(f) if r["split"] == "datacite"}
    hard = rows["all", "hard"]
    ci = report["splits"]["datacite"]["groups"]["all"]["intervals"]
    assert float(hard["hard_vs_control_recall_delta_pp"]) == -50
    assert float(hard["hard_vs_baseline_precision_delta_pp"]) == pytest.approx(200 / 3)
    assert float(hard["hard_exact_ci95_low_pct"]) == pytest.approx(100 * ci["hard"]["exact"][0])
    for name in ("hard_vs_control", "hard_vs_baseline"):
        assert float(hard[name + "_f1_ci95_high_pp"]) == pytest.approx(100 * ci[name]["f1"][1])
    assert int(hard["hard_precision_dropped_draws"]) == ci["dropped"]["hard"]["precision"]
    assert rows["all", "control"]["hard_vs_control_recall_delta_pp"] == ""
    assert rows["all", "baseline"]["hard_exact_ci95_low_pct"] == ""
    nil = rows["cardinality/nil", "hard"]
    assert nil["hard_vs_control_recall_delta_pp"] == nil["hard_vs_baseline_exact_ci95_high_pp"] == ""
    assert float(nil["hard_vs_baseline_exact_delta_pp"]) == 100
