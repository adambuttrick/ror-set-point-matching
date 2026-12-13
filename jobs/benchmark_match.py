"""Measure warm throughput on distinct training strings, including serialization."""
import json
import statistics
import time

import torch

from ror_set_point.inference.match import answer_row, order, unique


def timing_texts(rows, size=20000):
    """Take distinct teacher strings from stage 1, before accelerated training."""
    texts = {}
    for row in rows:
        if row["src"] == "teacher":
            texts[row["s"]] = None
            if len(texts) == size:
                return list(texts)
    raise ValueError(f"need {size} distinct teacher strings, found {len(texts)}")


def baseline(m, texts, pool):
    """The original match run, with serial candidate generation and calibration of every score."""
    u, at = unique(texts)
    queries, idx = unique(u)
    lexical = m.lexical.top_many(queries, m.lexical_k, pool=pool)
    candidates = [order(list(dict.fromkeys(ids + lex))[:m.cap], s, m.seed)
                  for s, lex, (ids, _, _) in zip(queries, lexical, m.retriever.search(queries, m.k), strict=True)]
    probs = m.set_model.probabilities([(s, candidates[i]) for s, i in zip(u, idx)])
    threshold = m.set_model.cfg["threshold"]
    out = [[(x, p) for x, p in row if p >= threshold] for row in probs]
    return [out[i] for i in at]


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
