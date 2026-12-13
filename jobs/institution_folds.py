"""Construct inner institution folds solely from the audited strict training artifacts."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.common.records import records_file
from ror_set_point.common.text import text_key
from ror_set_point.evaluation.stats import clusters


AUDIT_SHA = "74277a2612a2a711bd0617e50d61fe42d3a6262e12ee017bb0651834a32cf0dc"
RECORDS_SHA = "f2fdc85b72d00024da4d5949a76c5be8f3168a857f6b874132f93405f1c74396"
FOLDS = 5


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"unexpected training artifact: {Path(path).name}")
    return path


def training_inputs(root, audit_file, held_file, records):
    audit = json.loads(checked(audit_file, AUDIT_SHA).read_text())
    paths = {key: checked(root / subdir / key, audit["sha256"][key])
             for key, subdir in (("stage1.jsonl.gz", "set_data"), ("stage2.jsonl.gz", "set_data"),
                                 ("train.jsonl.gz", "retriever_data"))}
    outer = held_out_records(str(checked(held_file, audit["inputs"]["held_out"])))
    checked(records_file(records), RECORDS_SHA)
    if (not audit["strict"] or len(outer) != audit["held_out"] or
            any(audit[k]["normalized_overlap"] or audit[k]["held_out_positives"]
                for k in ("retriever", "stage1", "stage2"))):
        raise ValueError("invalid strict exclusion audit")
    return paths, outer


def positives(row):
    return {k for k, v in zip(row["c"], row["y"], strict=True) if v >= .5}


def digest_set(items):
    return hashlib.sha256(json.dumps(sorted(items), ensure_ascii=False).encode()).hexdigest()


def institution_folds(texts, gold, n=5):
    """Keep connected gold institutions and normalized duplicates in the same fold."""
    keys = {}
    for i, (text, truth) in enumerate(zip(texts, gold, strict=True)):
        key = text_key(text)
        keys[i] = {("ror", rid) for rid in truth}
        if key:
            keys[i].add(("text", key))
    groups = clusters(keys)
    if n < 2 or len(groups) < n:
        raise ValueError("need at least one independent group per fold")
    folds = [[] for _ in range(n)]
    for group in sorted(groups, key=len, reverse=True):
        min(folds, key=len).extend(group)
    return folds, len(groups)


def partition(human, outer, fold, n=FOLDS):
    """Every gold record, including co-occurring records, belongs to exactly one fold."""
    if not 0 <= fold < n or len({r["k"] for r in human}) != len(human):
        raise ValueError("invalid fold or duplicate human row ID")
    gold = [positives(r) for r in human]
    groups, components = institution_folds([r["s"] for r in human], gold, n)
    held_indices = set(groups[fold])
    held = set().union(*(gold[i] for i in held_indices))
    omit = {text_key(human[i]["s"]) for i in held_indices}
    train, target = [], []
    for i, (row, ids) in enumerate(zip(human, gold, strict=True)):
        if ids & outer:
            raise ValueError("outer holdout positive in human training")
        if i not in held_indices and (ids & held or text_key(row["s"]) in omit):
            raise ValueError("human training rows overlap inner fold")
        # Discard candidate lists from the original retriever. No teacher logits or masks.
        clean = dict(k=row["k"], s=row["s"], c=sorted(ids), y=[1.] * len(ids))
        (target if i in held_indices else train).append(clean)
    if not held or not train:
        raise ValueError("empty institution fold")
    info = dict(fold=fold, folds=n, components=components, eligible=len(human), train=len(train),
                held_rows=len(target), held_institutions=len(held), nil=sum(not r["c"] for r in target),
                rows_sha256=digest_set(str(r["k"]) for r in target), institutions_sha256=digest_set(held))
    return train, target, held, omit, info


def filtered(rows, held, excluded, *, retriever):
    """Remove whole rows with any withheld positive, including multi-institution targets."""
    counts = Counter()
    kept = []
    for row in rows:
        query = row["q" if retriever else "s"]
        if text_key(query) in excluded:
            counts["excluded_text"] += 1
            continue
        ids = set(row["pos_all"]) if retriever else positives(row)
        if ids & held:
            counts["excluded_institution"] += 1
            continue
        if retriever:
            if row["pos"] not in ids:
                raise ValueError("positive missing from retriever label set")
            if row["src"] == "synthetic":
                row["negs"] = []  # Replace globally mined negatives before training.
            kept.append(row)
        else:
            # Transfer only original target values. Retrieve natural lists with this fold's E5.
            keep = [(k, y) for k, y in zip(row["c"], row["y"], strict=True) if y > 0 and k not in held]
            kept.append(dict(s=query, c=[k for k, _ in keep], y=[y for _, y in keep]))
        counts[row["src"]] += 1
    if not kept:
        raise ValueError("empty filtered training set")
    return kept, dict(counts, rows=len(kept))


def build(paths, outer, fold, *, retriever):
    from benchmark_match import timing_texts
    stage1 = paths["stage1.jsonl.gz"]
    timing = set(map(text_key, timing_texts(read_jsonl(str(stage1)))))
    human = [r for r in read_jsonl(str(paths["stage2.jsonl.gz"])) if text_key(r["s"]) not in timing]
    if len(human) != 16260:
        raise ValueError("unexpected eligible human training population")
    train, target, held, omit, info = partition(human, outer, fold)
    path = paths["train.jsonl.gz"] if retriever else stage1
    excluded = timing | omit
    if not retriever:
        excluded.update(text_key(r["s"]) for r in train)
    selected, counts = filtered(read_jsonl(str(path)), held | outer, excluded, retriever=retriever)
    info.update(audit_sha256=AUDIT_SHA, records_sha256=RECORDS_SHA, outer_held=len(outer))
    return selected, train, target, info, counts
