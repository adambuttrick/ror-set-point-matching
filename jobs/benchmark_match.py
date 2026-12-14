"""Measure warm throughput on distinct training strings, including serialization."""
import json
import statistics
import time

import torch

from ror_set_point.common.sampling import timing_texts
from ror_set_point.common.text import is_non_latin, text_key
from ror_set_point.inference.match import answer_row, order, unique


def diverse_timing_texts(rows, size=20000, non_latin_share=0.25):
    """Build a deterministic multi-script timing workload with an exact non-Latin share."""
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")
    if not 0.0 <= non_latin_share <= 1.0:
        raise ValueError(f"non_latin_share must be in [0, 1], got {non_latin_share}")
    if size == 0:
        return []
    want_non_latin = round(size * non_latin_share)
    want_latin = size - want_non_latin
    seen = set()
    latin, non_latin = [], []
    for row in rows:
        s = row["s"] if "s" in row else row["text"]
        key = text_key(s) or s
        if key in seen:
            continue
        if is_non_latin(s):
            if len(non_latin) < want_non_latin:
                seen.add(key)
                non_latin.append(s)
        else:
            if len(latin) < want_latin:
                seen.add(key)
                latin.append(s)
        if len(latin) == want_latin and len(non_latin) == want_non_latin:
            break
    if len(latin) < want_latin or len(non_latin) < want_non_latin:
        raise ValueError(
            f"need {want_latin} Latin and {want_non_latin} non-Latin distinct strings, "
            f"found {len(latin)} and {len(non_latin)}"
        )
    out = []
    li = ni = 0
    for idx in range(size):
        # Distribute non-Latin strings evenly across blocks so every chunk reflects non_latin_share.
        take_non_latin = ni < want_non_latin and (
            li == want_latin or (ni + 1) * size <= (idx + 1) * want_non_latin
        )
        if take_non_latin:
            out.append(non_latin[ni])
            ni += 1
        else:
            out.append(latin[li])
            li += 1
    return out


def baseline(m, texts, pool):
    """The original match run, with serial candidate generation and calibration of every score."""
    u, at = unique(texts)
    lexical = m.lexical.top_many(u, m.lexical_k, pool=pool)
    candidates = [order(list(dict.fromkeys(ids + lex))[:m.cap], s, m.seed)
                  for s, lex, (ids, _, _) in zip(u, lexical, m.retriever.search(u, m.k), strict=True)]
    probs = m.set_model.probabilities(list(zip(u, candidates, strict=True)))
    threshold = m.set_model.cfg["threshold"]
    out = [[(x, p) for x, p in row if p >= threshold] for row in probs]
    return [out[i] for i in at]


def current_full(m, texts, pool):
    """Measure the current production Matcher.match path with index-based packing and lexical overlap."""
    return m.match(texts, pool=pool)


def throughput(methods, texts, repeat):
    times = {name: [] for name in methods}
    for fn in methods.values():
        fn(texts[:512])
    for i in range(repeat):
        for name in (reversed(methods) if i % 2 else methods):
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = methods[name](texts)
            data = "".join(json.dumps(answer_row(j, p), ensure_ascii=False) + "\n"
                           for j, p in enumerate(pred))
            torch.cuda.synchronize()
            times[name].append(time.perf_counter() - start)
            print(f"Trial {i+1} {name}: {times[name][-1]:.3f}s", flush=True)
            if len(pred) != len(texts):
                raise ValueError(f"{name} returned {len(pred)} answers for {len(texts)} strings")
            del pred, data
    return {name: {"seconds": ts, "strings_per_second": len(texts) / statistics.median(ts)}
            for name, ts in times.items()}
