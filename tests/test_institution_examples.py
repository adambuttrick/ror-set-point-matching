from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import read_jsonl
from ror_set_point.inference.interaction import InteractionMatcher


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_examples
    return institution_examples


def _row(key, text, gold):
    return dict(k=key, s=text, c=gold + ["other"], y=[1.] * len(gold) + [0.], fold=99)


@pytest.fixture
def mining(tmp_path):
    ids = list("abcdefghi")
    rows = [_row("one", "short", ["a", "c", "e", "missing"]), _row("two", "long", []),
            _row("three", "short", ["a", "b"]), _row("four", "miss", ["missing"])]

    def scored(texts, pool, scorer):
        assert texts == ["short", "long", "miss"]
        # Ties around fourth place, noncontiguous padding and an inclusive .1 runner-up.
        ix = torch.tensor([[0, -1, 1, 2, 3, 4, 5, -1, -1], list(range(9))])
        p = torch.tensor([[.58, 0., .09, .09, .08, .08, .01, 0., 0.], [.8, .1] + [.01] * 7])
        yield texts[:2], SimpleNamespace(index=ix), p, None
        # Nine first-pass positives must all remain on the nominally eight-candidate list.
        yield texts[2:], SimpleNamespace(index=ix[1:]), torch.full((1, 9), .5), None

    def probabilities(items):
        result = []
        for text, candidates in items:
            threshold = {"a": .4377, "b": .9, "c": .4376} if text == "short" else {}
            result.append([(key, threshold.get(key, .2)) for key in candidates])
        return result

    table = SimpleNamespace(m=SimpleNamespace(retriever=SimpleNamespace(ids=ids), seed=1363), scored_blocks=scored)
    engine = InteractionMatcher(table, None, reviewer=SimpleNamespace(probabilities=probabilities))
    return engine, rows, tmp_path / "examples.jsonl.gz"


def test_fold_mining_and_replay(job, mining):
    engine, rows, path = mining
    summary = job.mine(engine, None, rows, 3, path)
    examples = list(read_jsonl(str(path)))
    assert summary == job.summarize(iter(examples))
    assert summary == dict(rows=4, short=2, long=2, gold=7, retrieved_gold=5, shortlisted_gold=4,
                           tp=3, fp=1, exact_hits=2, hard=2, retrieval_only=1, ranking_hard=1,
                           reviewer_hard=1, trainable_hard=1, retrieval_miss=2, shortlist_omission=1,
                           reviewer_fn=1, reviewer_fp=1)
    for ex, row in zip(examples, rows, strict=True):
        job.validate_example(ex, row, 3)
        assert ex["fold"] == 3 and "s" not in ex and ex["k"] == row["k"]
    short, long, duplicate, miss = examples
    assert all(type(n) is int for n in job.summarize([short]).values())
    assert short["candidates"] == list("abcdef")
    assert short["first"] == pytest.approx([.58, .09, .09, .08, .08, .01])
    assert short["width"] == 4 and set(short["shortlist"]) == set("abcd")
    assert short["errors"] == dict(retrieval_miss=["missing"], shortlist_omission=["e"],
                                   reviewer_fn=["c"], reviewer_fp=["b"])
    assert long["width"] == 8 and len(long["shortlist"]) == 8 and not long["hard"]
    assert short["shortlist"] == duplicate["shortlist"] and not duplicate["hard"]
    assert miss["width"] == 8 and len(miss["shortlist"]) == 9
    assert miss["hard"] and not miss["ranking_hard"] and not miss["reviewer_hard"]
    with pytest.raises(FileExistsError):
        job.mine(engine, None, rows, 3, path)


def test_audit_rejects_misaligned_or_tampered_examples(job, mining):
    engine, rows, path = mining
    job.mine(engine, None, rows, 3, path)
    ex = next(read_jsonl(str(path)))
    for changes in (dict(fold=2), dict(k="foreign"), dict(gold=[]), dict(width=8), dict(hard=False),
                    dict(errors={}), dict(second=[.01] * 4), dict(first=[float("nan")] * 6),
                    dict(candidates=["x"] * 6), dict(shortlist=list(reversed(ex["shortlist"]))),
                    dict(second=[]), dict(s="text")):
        with pytest.raises(ValueError):
            job.validate_example({**ex, **changes}, rows[0], 3)
    malformed = ex.copy()
    del malformed["second"]
    with pytest.raises(ValueError):
        job.validate_example(malformed, rows[0], 3)


def test_mining_refuses_duplicate_keys_wrong_order_or_fallback(job, mining):
    engine, rows, path = mining
    with pytest.raises(ValueError, match="unique"):
        job.mine(engine, None, rows + rows, 1, path)
    engine.table.scored_blocks = lambda *_: [(["miss"], None, None, None)]
    with pytest.raises(ValueError, match="order"):
        job.mine(engine, None, rows, 1, path)
    engine.reviewer = None
    with pytest.raises(ValueError, match="fold reviewer"):
        job.mine(engine, None, rows, 1, path)
    assert not path.exists()
