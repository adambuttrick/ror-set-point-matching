from pathlib import Path
from types import SimpleNamespace

import pytest

from ror_set_point.evaluation.stats import held_out_metrics as stats_held_out_metrics


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import strict_eval
    return strict_eval


def test_held_out_metrics_include_every_gold_id_for_exact_and_only_group_ids_for_recall(job):
    assert job.held_out_metrics is stats_held_out_metrics
    records = SimpleNamespace(resolve=lambda x: "a" if x == "old" else x)
    rows = [{"ror_ids": ids} for ids in (["a", "b", "known"], ["old"], ["known"], [])]
    answers = [[("old", .8)], [("a", .9)], [("known", .9)], []]
    rec = job.held_out_metrics(rows, answers, records, {"a", "b", "absent"})
    assert rec == dict(rows=2, records=2, exact_hits=1, exact_match=.5, tp=2, gold=3,
                       micro_recall=2 / 3, macro_recall=.5)
    with pytest.raises(ValueError, match="no links"):
        job.held_out_metrics(rows, answers, records, {"absent"})
