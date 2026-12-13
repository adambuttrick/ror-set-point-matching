"""Save reusable decisions on human training rows withheld from the fold model."""
from collections import Counter
from pathlib import Path

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference.match import order, unique


SHORT_BELOW = .1
THRESHOLD = .4377
SEED = 1363


def _record(row, fold, candidates, first, width, shortlist, second):
    """Check the natural candidate lists before using labels to attribute errors."""
    for ids, scores in ((candidates, first), (shortlist, second)):
        if (not isinstance(ids, list) or not isinstance(scores, list) or len(ids) != len(scores)
                or not all(isinstance(k, str) and k for k in ids) or len(set(ids)) != len(ids)):
            raise ValueError("misaligned or duplicate candidate IDs")
        if any(type(p) not in (float, int) or not 0 <= p <= 1 for p in scores):
            raise ValueError("invalid mining probability")
    if not 1 <= len(candidates) <= 42:
        raise ValueError("unexpected candidate union")
    # Replay stable first-pass ranking, including every positive, even beyond the nominal width.
    ranked = sorted(range(len(first)), key=first.__getitem__, reverse=True)
    short = len(ranked) < 2 or first[ranked[1]] < SHORT_BELOW
    if width != (4 if short else 8):
        raise ValueError("unexpected review width")
    keep = [candidates[i] for i in ranked[:width]]
    keep.extend(k for k, p in zip(candidates, first) if p >= .5 and k not in keep)
    if shortlist != order(keep, row["s"], SEED):
        raise ValueError("review candidates differ from the natural shortlist")

    # Stage 2 includes all human positives, even if its original retrieval missed some.
    gold = {k for k, y in zip(row["c"], row["y"], strict=True) if y >= .5}
    retrieved, reviewed = set(candidates), set(shortlist)
    accepted = {k for k, p in zip(shortlist, second) if p >= THRESHOLD}
    errors = dict(retrieval_miss=sorted(gold - retrieved),
                  shortlist_omission=sorted((gold & retrieved) - reviewed),
                  reviewer_fn=sorted((gold & reviewed) - accepted),
                  reviewer_fp=sorted(accepted - gold))
    return dict(k=row["k"], fold=fold, gold=sorted(gold), candidates=candidates, first=first,
                width=width, shortlist=shortlist, second=second, errors=errors,
                hard=accepted != gold, ranking_hard=bool(errors["shortlist_omission"]),
                reviewer_hard=bool(errors["reviewer_fn"] or errors["reviewer_fp"]))


def validate_example(example, row, fold):
    """Reconstruct the decision and require exact agreement with the original training row."""
    try:
        rebuilt = _record(row, fold, example["candidates"], example["first"], example["width"],
                          example["shortlist"], example["second"])
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid institution mining record") from exc
    if example != rebuilt:
        raise ValueError("mined example differs from training key, fold, gold or recomputed errors")


def summarize(examples):
    """Count link errors separately from hard rows. A single row can contain multiple errors."""
    totals = Counter()
    for ex in examples:
        err = {key: len(ids) for key, ids in ex["errors"].items()}
        gold = len(ex["gold"])
        retrieved = gold - err["retrieval_miss"]
        reviewed = retrieved - err["shortlist_omission"]
        trainable = ex["ranking_hard"] or ex["reviewer_hard"]
        totals.update(rows=1, short=ex["width"] == 4, long=ex["width"] == 8, gold=gold,
                      retrieved_gold=retrieved, shortlisted_gold=reviewed, tp=reviewed - err["reviewer_fn"],
                      fp=err["reviewer_fp"], exact_hits=not ex["hard"], hard=ex["hard"],
                      ranking_hard=ex["ranking_hard"], reviewer_hard=ex["reviewer_hard"],
                      trainable_hard=trainable, retrieval_only=ex["hard"] and not trainable, **err)
    return {name: int(n) for name, n in totals.items()}


def mine(engine, pool, rows, fold, path):
    """Predict once per distinct text and retain an aligned record for every held training key."""
    import torch

    if Path(path).exists():
        raise FileExistsError("choose a fresh output file for this fold")
    if not rows or len({r["k"] for r in rows}) != len(rows):
        raise ValueError("expected nonempty fold with unique training keys")
    if engine.reviewer is None or engine.table.m.seed != SEED:
        raise ValueError("expected the fold reviewer with the production shuffle seed")
    texts, at = unique([r["s"] for r in rows])
    ids = engine.table.m.retriever.ids
    outputs = []
    with torch.no_grad():
        for part, batch, p, _ in engine.table.scored_blocks(texts, pool, engine.scorer):
            if list(part) != texts[len(outputs):len(outputs) + len(part)]:
                raise ValueError("retrieval changed the order of the fold")
            answers = engine.answers(batch.index, p)
            widths = torch.where(p.topk(2, dim=1).values[:, 1] < SHORT_BELOW, 4, 8).tolist()
            scores = engine.review(part, batch, p, answers, list(range(len(part))), widths)
            for ix, probs, width, pairs in zip(batch.index.tolist(), p.tolist(), widths, scores, strict=True):
                candidates = [ids[j] for j in ix if j >= 0]
                first = [v for j, v in zip(ix, probs, strict=True) if j >= 0]
                outputs.append((candidates, first, width, [k for k, _ in pairs], [v for _, v in pairs]))
    if len(outputs) != len(texts):
        raise ValueError("incomplete fold predictions")
    examples = [_record(row, fold, *outputs[i]) for row, i in zip(rows, at, strict=True)]
    write_jsonl(str(path), examples)
    return summarize(examples)
