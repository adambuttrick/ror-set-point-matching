"""Score natural candidate sets from stage 1 without inserting labels or using any evaluation strings."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import content_sha256, read_jsonl, sha256
from ror_set_point.common.records import records_file
from ror_set_point.common.sampling import timing_texts
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import Matcher, chunks
from ror_set_point.inference.retriever import weights_sha256


def examples(path, limit, *, with_masks=False):
    skip = {k for s in timing_texts(read_jsonl(path)) if (k := text_key(s))}
    seen = set()
    for r in read_jsonl(path):
        s = r["s"]
        k = text_key(s)
        if r["src"] != "teacher" or s in seen or (k and k in skip):
            continue
        seen.add(s)
        if with_masks:
            masked = {c for c, m_val in zip(r["c"], r["m"], strict=True) if not m_val} if "m" in r else set()
            yield s, masked
        else:
            yield s
        if len(seen) == limit:
            return


def make_batch(m, texts, pool, *, masked=None):
    lexical = m.lexical.submit(texts, m.lexical_k, pool)
    dense = m.retriever.search_ids(texts, m.k)
    ix = m.retriever.index
    idx = np.full((len(texts), m.cap), -1, dtype=np.int32)
    lex = np.full(idx.shape, m.lexical_k, dtype=np.int16)
    prob = np.zeros(idx.shape, dtype=np.float32)
    mask_arr = np.zeros(idx.shape, dtype=np.bool_) if masked is not None else None
    items = []
    for i, (s, ids, extra) in enumerate(zip(texts, dense, lexical, strict=True)):
        c = list(dict.fromkeys(ids + extra))[:m.cap]
        idx[i, :len(c)] = [ix[x] for x in c]
        ranks = {x: j for j, x in enumerate(extra)}
        lex[i, :len(c)] = [ranks.get(x, m.lexical_k) for x in c]
        if mask_arr is not None and masked[i]:
            m_ids = masked[i]
            for j, rid in enumerate(c):
                if rid in m_ids:
                    mask_arr[i, j] = True
        items.append((s, m._merge(s, ids, extra)))
    for i, ((_, c), row) in enumerate(zip(items, m.set_model.probabilities(items), strict=True)):
        if len(c) != len(row):
            raise ValueError("missing candidate probabilities")
        by_id = {ix[x]: p for x, p in row}
        prob[i, :len(row)] = [by_id[j] for j in idx[i, :len(row)]]
    out = dict(index=idx, lex=lex, prob=prob)
    if mask_arr is not None:
        out["masked"] = mask_arr
    return out


def filter_distillation(tensors, held):
    """Drop the entire teacher row for a new prediction of any held-out positive."""
    idx, p = tensors["index"], tensors["prob"]
    safe = np.maximum(idx, 0)
    keep = ~((idx >= 0) & held[safe] & (p >= .5)).any(1)
    out = {**{k: v[keep] for k, v in tensors.items()}, "keep": keep}
    if "masked" in out:
        # Apply Phase 4 mention masks only after checking raw probabilities against held-out records.
        out["prob"] = np.where(out["masked"], np.float32(-1.0), out["prob"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--held-out", help="exclude teacher rows naming these records as positives")
    ap.add_argument("--stage1", default="/fast/training_data/set_data/stage1.jsonl.gz")
    ap.add_argument("--retriever", default="/fast/retriever")
    ap.add_argument("--set-model", default="/fast/set_model")
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args(argv)
    m = Matcher(a.records, a.retriever, a.set_model, device="cuda")
    if not m.set_model.packed or a.limit <= 0:
        raise ValueError("requires packed scoring and a positive number of training rows")
    total = dropped = 0
    if a.held_out:
        ids = held_out_records(a.held_out)
        held = np.array([rid in ids for rid in m.retriever.ids], dtype=bool)
        if not ids or held.sum() != len(ids):
            raise ValueError("missing held-out records in retriever")
    else:
        held = np.zeros(len(m.retriever.ids), dtype=bool)
    a.out.mkdir(parents=True, exist_ok=True)
    checksums = {}
    with m.lexical.pool(a.workers) as pool:
        for i, batch_rows in enumerate(chunks(examples(a.stage1, a.limit, with_masks=True), 10000)):
            texts = [s for s, _ in batch_rows]
            masked = [m_ids for _, m_ids in batch_rows]
            tensors = make_batch(m, texts, pool, masked=masked)
            tensors = filter_distillation(tensors, held)
            dropped += len(texts) - len(tensors["index"])
            shard_name = f"{i:04d}.safetensors"
            shard_path = a.out / shard_name
            save_file(tensors, str(shard_path))
            checksums[shard_name] = sha256(shard_path)
            total += len(texts)
            print(f"Scored {total} training strings")
    (a.out / "checksums.json").write_text(json.dumps(checksums, indent=2))
    meta = dict(rows=total, stage1=sha256(a.stage1), records=content_sha256(records_file(a.records)),
                weights=weights_sha256(m.retriever.model), threshold=m.set_model.cfg["threshold"],
                held_out=sha256(a.held_out) if a.held_out else None, dropped=dropped)
    print("Excluded new held-out positives", dropped)
    (a.out / "manifest.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
