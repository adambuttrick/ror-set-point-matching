"""Score natural candidate sets from stage 1 without inserting labels or using any evaluation strings."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from benchmark_match import timing_texts
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.common.records import records_file
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import Matcher, chunks
from ror_set_point.inference.retriever import weights_sha256


def examples(path, limit):
    skip = {text_key(s) for s in timing_texts(read_jsonl(path))}
    seen = set()
    for r in read_jsonl(path):
        s = r["s"]
        if r["src"] != "teacher" or s in seen or text_key(s) in skip:
            continue
        seen.add(s)
        yield s
        if len(seen) == limit:
            return


def make_batch(m, texts, pool):
    lexical = m.lexical.submit(texts, m.lexical_k, pool)
    dense = m.retriever.search_ids(texts, m.k)
    ix = m.retriever.index
    idx = np.full((len(texts), m.cap), -1, dtype=np.int32)
    lex = np.full(idx.shape, m.lexical_k, dtype=np.int16)
    prob = np.zeros(idx.shape, dtype=np.float32)
    items = []
    for i, (s, ids, extra) in enumerate(zip(texts, dense, lexical, strict=True)):
        c = list(dict.fromkeys(ids + extra))[:m.cap]
        idx[i, :len(c)] = [ix[x] for x in c]
        ranks = {x: j for j, x in enumerate(extra)}
        lex[i, :len(c)] = [ranks.get(x, m.lexical_k) for x in c]
        items.append((s, m._merge(s, ids, extra)))
    for i, ((_, c), row) in enumerate(zip(items, m.set_model.probabilities(items), strict=True)):
        if len(c) != len(row):
            raise ValueError("missing candidate probabilities")
        by_id = {ix[x]: p for x, p in row}
        prob[i, :len(row)] = [by_id[j] for j in idx[i, :len(row)]]
    return dict(index=idx, lex=lex, prob=prob)


def filter_distillation(tensors, held):
    """Drop the entire teacher row for a new prediction of any held-out positive."""
    idx, p = tensors["index"], tensors["prob"]
    keep = ~((idx >= 0) & held[idx] & (p >= .5)).any(1)
    return {**{k: v[keep] for k, v in tensors.items()}, "keep": keep}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--held-out", required=True, help="exclude teacher rows naming these records as positives")
    a = ap.parse_args()
    path = "/fast/training_data/set_data/stage1.jsonl.gz"
    m = Matcher(a.records, "/fast/retriever", "/fast/set_model", device="cuda")
    if not m.set_model.packed or a.limit <= 0:
        raise ValueError("requires packed scoring and a positive number of training rows")
    total = dropped = 0
    ids = held_out_records(a.held_out)
    held = np.array([rid in ids for rid in m.retriever.ids], dtype=bool)
    if not ids or held.sum() != len(ids):
        raise ValueError("missing held-out records in retriever")
    with m.lexical.pool(16) as pool:
        for i, texts in enumerate(chunks(examples(path, a.limit), 10000)):
            tensors = make_batch(m, texts, pool)
            tensors = filter_distillation(tensors, held)
            dropped += len(texts) - len(tensors["index"])
            save_file(tensors, str(a.out / f"{i:04d}.safetensors"))
            total += len(texts)
            print(f"Scored {total} training strings")
    meta = dict(rows=total, stage1=sha256(path), records=sha256(records_file(a.records)),
                weights=weights_sha256(m.retriever.model), threshold=m.set_model.cfg["threshold"])
    meta.update(held_out=sha256(a.held_out), dropped=dropped)
    print("Excluded new held-out positives", dropped)
    (a.out / "manifest.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
