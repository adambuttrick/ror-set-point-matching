"""Prepare multilingual stage-1 labels for the interaction scorer's natural candidate sets."""
from collections import Counter

import torch

from ror_set_point.common.io import read_jsonl
from ror_set_point.common.sampling import reserve_for_gate
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import chunks


def synthetic_rows(path, timing):
    """One synthetic row per normalized string, including mixed and transliterated forms."""
    seen = {k for s in timing if (k := text_key(s))}
    for r in read_jsonl(str(path)):
        if r["src"] != "synthetic":
            continue
        key = text_key(r["s"])
        if not key or key in seen:
            continue
        positives = {x for x, y in zip(r["c"], r["y"], strict=True) if y >= .5}
        masked = {x for x, m in zip(r["c"], r["m"], strict=True) if not m} if "m" in r else set()
        seen.add(key)
        yield r["s"], positives, masked - positives


def synthetic_stage(table, pool, path, timing, *, with_texts=False, with_all=False):
    """Align labels by ROR ID. Only a masked negative gets -1. Padding stays zero."""
    ids = table.m.retriever.ids
    parts, targets, held, strings = [], [], [], []
    counts = Counter()
    for rows in chunks(synthetic_rows(path, timing), 10000):
        batch = table.prepare([s for s, _, _ in rows], pool)
        keep, labels = [], []
        for i, ((s, positives, masked), index) in enumerate(zip(rows, batch.index.tolist(), strict=True)):
            # The saved candidate list is shuffled and can include force-inserted labels.
            # Retain the positives that survived retrieval, including partial multi-record matches.
            by_id = dict.fromkeys(masked, -1) | dict.fromkeys(positives, 1)
            y = [by_id.get(ids[j], 0) if j >= 0 else 0 for j in index]
            found = y.count(1)
            if not found:
                counts["skipped_no_positive"] += 1
                continue
            counts.update(kept=1, multi=found > 1, partial=found < len(positives), masked=y.count(-1))
            keep.append(i)
            labels.append(y)
            if with_texts or with_all:
                strings.append(s)
            held.append(reserve_for_gate(s))
        if keep:
            parts.append(batch.select(torch.tensor(keep, device=table.device)))
            targets.append(torch.tensor(labels, dtype=torch.float32, device=table.device))
        print("Prepared synthetic rows", dict(counts), flush=True)
    if not parts:
        raise ValueError("no synthetic rows with a retrieved positive")
    target = torch.cat(targets)
    batch = type(parts[0]).join(parts)
    if with_all:
        return strings, batch, target, target, torch.tensor(held, dtype=torch.bool, device=table.device)
    if with_texts:
        return strings, batch, target
    return batch, target, target, torch.tensor(held, dtype=torch.bool, device=table.device)
