"""Verify and merge five institution-mining jobs. Only audited training inputs are needed."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from institution_examples import SHORT_BELOW, THRESHOLD, summarize, validate_example
from institution_folds import AUDIT_SHA, FOLDS, RECORDS_SHA, checked, partition, positives, training_inputs
from ror_set_point.common.io import content_sha256, read_jsonl, sha256, write_jsonl, write_manifest
from ror_set_point.common.records import records_file
from ror_set_point.common.sampling import reserve_for_gate, timing_texts
from ror_set_point.common.text import text_key


def plan(human, outer, *, audit_sha=None, records_sha=None):
    """Reconstruct the complete assignment before accepting any predictions."""
    audit_digest = AUDIT_SHA if audit_sha is None else audit_sha
    records_digest = RECORDS_SHA if records_sha is None else records_sha
    partitions, key_fold, id_fold = [], {}, {}
    for i in range(FOLDS):
        train, target, held, omit, meta = partition(human, outer, i)
        if set(key_fold) & omit or set(id_fold) & held:
            raise ValueError("overlapping institution folds")
        key_fold.update(dict.fromkeys(omit, i))
        id_fold.update(dict.fromkeys(held, i))
        if any(positives(row) & held or ((k := text_key(row["s"])) and k in omit) for row in train):
            raise ValueError("training leakage")
        meta.update(audit_sha256=audit_digest, records_sha256=records_digest, outer_held=len(outer))
        partitions.append((target, meta))
    return partitions, key_fold, id_fold


def recount(rows, timing, key_fold, id_fold, outer, *, retriever):
    """Check all exclusion counts independently in one pass over the original training file."""
    counts = [Counter() for _ in range(FOLDS)]
    for r in rows:
        key = text_key(r["q" if retriever else "s"])
        ids = set(r["pos_all"]) if retriever else positives(r)
        if ids & outer or (retriever and r["pos"] not in ids):
            raise ValueError("invalid or excluded positive in strict training file")
        blocked = {id_fold[k] for k in ids if k in id_fold}
        for i, c in enumerate(counts):
            if key and (key in timing or (key in key_fold and (not retriever or key_fold[key] == i))):
                c["excluded_text"] += 1
            elif i in blocked:
                c["excluded_institution"] += 1
            else:
                c["rows"] += 1
                c[r["src"]] += 1
    return counts


def load_fold(e5, mined, target, info, e5_counts, initial_counts, *, records_sha=None):
    records_digest = RECORDS_SHA if records_sha is None else records_sha
    e5_file = e5 / "manifest.json"
    a = json.loads(e5_file.read_text())
    b = json.loads((mined / "manifest.json").read_text())
    if (a["step"] != "e5" or b["step"] != "mine" or a["partition"] != info or b["partition"] != info
            or b["retriever_manifest"] != sha256(e5_file) or a["seed"] != b["seed"]
            or a["files"]["model.safetensors"] != a["training"]["model_sha256"]
            or b["training"]["index"]["records"] != records_digest):
        raise ValueError("wrong training inputs or retriever for fold")
    if (a["filtered"] != e5_counts or b["filtered"] != initial_counts
            or a["training"]["train_rows"] != e5_counts["rows"]
            or b["training"]["stage1"]["scorer_rows"] != initial_counts["rows"]
            or b["training"]["stage2"]["scorer_rows"] != info["train"]
            or b["training"]["stage2"]["reviewer_rows"] != info["train"]):
        raise ValueError("fold training counts differ from independent audit")
    path = checked(mined / "examples.jsonl.gz", b["examples_sha256"])
    result = list(read_jsonl(str(path)))
    for ex, row in zip(result, target, strict=True):
        validate_example(ex, row, info["fold"])
    if summarize(result) != b["examples"]:
        raise ValueError("incorrect mining totals")
    return result, dict(partition=info, e5_rows=e5_counts["rows"], initial_rows=initial_counts["rows"],
                        examples=b["examples"], examples_sha256=b["examples_sha256"],
                        retriever_sha256=a["training"]["model_sha256"], miner_sha256=sha256(mined / "manifest.json"))


def conflicting_labels(human):
    """A difficult example with contradictory human supervision is unsafe to upweight."""
    first, conflicts = {}, set()
    for row in human:
        key = text_key(row["s"])
        if not key:
            continue
        gold = positives(row)
        if first.setdefault(key, gold) != gold:
            conflicts.add(key)
    return {r["k"] for r in human if (k := text_key(r["s"])) and k in conflicts}


def replay_rows(examples, texts, outer, component, conflicts):
    """Human supervision on natural candidate lists. Never insert missing positives."""
    seen = set()
    for ex in examples:
        text = texts[ex["k"]]
        if not ex[component + "_hard"] or ex["k"] in conflicts or text in seen:
            continue
        if component == "ranking" and reserve_for_gate(text):
            continue
        errors = ex["errors"]
        if component == "reviewer" and not (errors["reviewer_fn"] or set(errors["reviewer_fp"]) - outer):
            continue  # Every mistaken decision would be masked out of the loss.
        candidates = ex["candidates" if component == "ranking" else "shortlist"]
        gold = set(ex["gold"])
        if gold & outer:
            raise ValueError("held-out target in replay data")
        seen.add(text)
        yield dict(k=ex["k"], fold=ex["fold"], s=text, c=candidates,
                   y=[float(k in gold) for k in candidates], m=[int(k not in outer) for k in candidates],
                   gold=ex["gold"], width=ex["width"])


def export(out, human, examples, outer, reports, *, audit_sha=None):
    by_key = {ex["k"]: ex for ex in examples}
    texts = {r["k"]: r["s"] for r in human}
    if len(by_key) != len(examples) or by_key.keys() != texts.keys() or len(texts) != len(human):
        raise ValueError("examples must cover each eligible training key exactly once")
    examples = [by_key[r["k"]] for r in human]
    totals = summarize(examples)
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(str(out / "all.jsonl.gz"), examples)
    write_jsonl(str(out / "hard.jsonl.gz"), (ex for ex in examples if ex["hard"]))
    write_jsonl(str(out / "retrieval.jsonl.gz"), (ex for ex in examples if ex["errors"]["retrieval_miss"]))
    replay, conflicts = {}, conflicting_labels(human)
    for component in ("ranking", "reviewer"):
        rows = list(replay_rows(examples, texts, outer, component, conflicts))
        write_jsonl(str(out / (component + ".jsonl.gz")), rows)
        replay[component] = {r["k"] for r in rows}
    usable = replay["ranking"] | replay["reviewer"]
    confident = sum(any((rid in ex["gold"] and p <= .1) or (rid not in ex["gold"] and p >= .9)
                        for rid, p in zip(ex["shortlist"], ex["second"], strict=True) if rid not in outer)
                    for ex in examples if ex["k"] in replay["reviewer"])
    return write_manifest(out, schema="institution-mining-v1", audit_sha256=AUDIT_SHA if audit_sha is None else audit_sha,
                          threshold=THRESHOLD, short_below=SHORT_BELOW,
                          conflicting_rows=len(conflicts), conflicting_hard=sum(by_key[k]["hard"] for k in conflicts),
                          replay_rows=dict(ranking=len(replay["ranking"]), reviewer=len(replay["reviewer"]),
                                           confident_reviewer_errors=confident,
                                           both=len(replay["ranking"] & replay["reviewer"]), unique=len(usable),
                                           normalized_texts=len({text_key(texts[k]) for k in usable})),
                          hard_texts=len({text_key(texts[ex["k"]]) for ex in examples if ex["hard"]}),
                          folds=reports, totals=totals, institutions=len({k for ex in examples for k in ex["gold"]}),
                          hard_institutions=len({k for ex in examples if ex["hard"] for k in ex["gold"]}),
                          hard_nil=sum(ex["hard"] and not ex["gold"] for ex in examples),
                          retrieval_rows=sum(bool(ex["errors"]["retrieval_miss"]) for ex in examples))


def merge(root, records, held_file, retrievers, miners, out, *, audit_file=None, mode="unseen"):
    verify = os.environ.get("STRICT_VERIFY_RELEASE", "1") != "0"
    if audit_file is None:
        audit_file = Path(os.environ["AUDIT"]) if os.environ.get("AUDIT") else (root / "fit/audit.json")
    paths, outer = training_inputs(
        root, audit_file, held_file, records,
        audit_sha=AUDIT_SHA if verify else None,
        records_sha=RECORDS_SHA if verify else None,
        require_strict=(mode == "unseen"),
    )
    audit_sha = sha256(audit_file)
    records_sha = content_sha256(records_file(records))
    stage1 = str(paths["stage1.jsonl.gz"])
    timing = {k for s in timing_texts(read_jsonl(stage1)) if (k := text_key(s))}
    human = [r for r in read_jsonl(str(paths["stage2.jsonl.gz"])) if not ((k := text_key(r["s"])) and k in timing)]
    if verify and (len(human) != 16260 or len(outer) != 1255):
        raise ValueError("wrong training population")
    partitions, keys, ids = plan(human, outer, audit_sha=audit_sha, records_sha=records_sha)
    e5 = recount(read_jsonl(str(paths["train.jsonl.gz"])), timing, keys, ids, outer, retriever=True)
    init = recount(read_jsonl(stage1), timing, keys, ids, outer, retriever=False)
    examples, reports = [], []
    for i, (target, info) in enumerate(partitions):
        batch, report = load_fold(retrievers / f"fold-{i}", miners / f"fold-{i}",
                                  target, info, e5[i], init[i], records_sha=records_sha)
        reports.append(report)
        examples.extend(batch)
    if len({r["retriever_sha256"] for r in reports}) != FOLDS:
        raise ValueError("expected distinct fold retrievers")
    return export(out, human, examples, outer, reports, audit_sha=audit_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "records", "retrievers", "miners", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--held-file", default="")
    parser.add_argument("--audit-file", type=Path)
    parser.add_argument("--mode", choices=("unseen", "full"), default=os.environ.get("MODE", "unseen"))
    args = parser.parse_args()
    held = Path(args.held_file) if args.held_file else None
    print(merge(args.root, args.records, held, args.retrievers, args.miners, args.out,
                audit_file=args.audit_file, mode=args.mode)["totals"])
    print("MINED_SHA=" + sha256(args.out / "manifest.json"))
