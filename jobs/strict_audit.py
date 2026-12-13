"""Check strict institution holdout in both foundation training sets before acceleration."""
import argparse
import json
from collections import Counter
from pathlib import Path

from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import check_manifest, read_jsonl, sha256
from ror_set_point.common.text import text_key


UNSEEN = "affiliations_unseen_institutions"


def _manifest(folder, names, inputs, validation, test):
    m = check_manifest(folder, names)
    settings = m.get("settings", m)
    if settings.get("strict") is not True or settings.get("held_out_min_p") != .5:
        raise ValueError("expected strict institution holdout at 0.5")
    for name, digest in inputs.items():
        if m["inputs"].get(name) != digest:
            raise ValueError(f"wrong {name} training source")
    if m["eval_inputs"] != validation or set(m["eval_sets"]) != set(validation):
        raise ValueError("expected both validation splits only")
    if sorted(r["sha256"] for r in m["exclude_texts"]) != sorted(test.values()):
        raise ValueError("expected all four test exclusions")
    return {k: m["sha256"][k] for k in names}


def _positives(candidates, scores):
    positive = set()
    for rid, score in zip(candidates, scores, strict=True):
        if not 0 <= score <= 1:
            raise ValueError("invalid target")
        if score >= .5:
            positive.add(rid)
    return positive


def _scan(stage, path, held, excluded, human):
    stats = Counter(rows=0, positives=0, normalized_overlap=0, held_out_positives=0)
    for row in read_jsonl(str(path)):
        if stage == "retriever":
            text = row["q"]
            positive = set(row["pos_all"])
            if row["pos"] not in positive:
                raise ValueError("retriever target missing from pos_all")
            stats["positives"] += 1  # One retriever target per training row.
        else:
            text = row["s"]
            positive = _positives(row["c"], row["y"])
            if "c_raw" in row or "y_raw" in row:
                if not _positives(row["c_raw"], row["y_raw"]) <= positive:
                    raise ValueError("out-of-fold target absent from training labels")
            stats["positives"] += len(positive)
        if text_key(text) in excluded:
            raise ValueError(f"{stage} normalized overlap with evaluation text")
        if positive & held:
            raise ValueError(f"{stage} contains a held-out positive")
        if stage == "stage2" and human.pop(row["k"], None) != (text, positive):
            raise ValueError("stage2 differs from the unseen human training split")
        stats["rows"] += 1
    if not stats["rows"]:
        raise ValueError(f"empty {stage} training file")
    return dict(stats)


def audit(data, retriever_data, set_data):
    """Check file provenance and scan actual rows. Held-out negatives and soft targets below .5 are valid."""
    data, retriever_data, set_data = map(Path, (data, retriever_data, set_data))
    unseen = data / UNSEEN
    held_file = unseen / "held_out_records.jsonl"
    held = held_out_records(str(held_file))
    if not held or not all(held):
        raise ValueError("empty institution holdout")
    inputs = dict(held_out=sha256(held_file), labelled=sha256(unseen / "train.jsonl"),
                  teacher=sha256(data / "teacher_judgments/train.jsonl"),
                  synthetic=sha256(data / "synthetic_non_latin/train.jsonl"))
    excluded = set()

    def exclude(path):
        keys = {text_key(r["text"]) for r in read_jsonl(str(path))}
        if not keys:
            raise ValueError("empty evaluation split")
        excluded.update(keys)
        return sha256(path)

    validation = dict(unseen_validation=exclude(unseen / "validation.jsonl"),
                      affiliations_validation=exclude(data / "affiliations/validation.jsonl"))
    test = {k: exclude(data / k / "test.jsonl") for k in (UNSEEN, "affiliations", "datacite", "openalex_sample")}
    hashes = _manifest(retriever_data, ["train.jsonl.gz"], inputs, validation, test)
    hashes.update(_manifest(set_data, ["stage1.jsonl.gz", "stage2.jsonl.gz"], inputs, validation, test))
    # The unseen split builder has already resolved withdrawn IDs. Reconstruct the full
    # expected human training set, including rows with no matching institution.
    human = {}
    for row in read_jsonl(str(unseen / "train.jsonl")):
        if text_key(row["text"]) in excluded:
            continue
        if row["id"] in human:
            raise ValueError("duplicate human training ID")
        human[row["id"]] = row["text"], set(row["ror_ids"])
    report = dict(strict=True, held_out=len(held), inputs=inputs, validation=validation, test=test, sha256=hashes)
    for stage, path in (("retriever", retriever_data / "train.jsonl.gz"),
                        ("stage1", set_data / "stage1.jsonl.gz"), ("stage2", set_data / "stage2.jsonl.gz")):
        report[stage] = _scan(stage, path, held, excluded, human)
    if human:
        raise ValueError("incomplete stage2 human training split")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "retriever-data", "set-data", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.data, args.retriever_data, args.set_data)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Strict audit", json.dumps(report))


if __name__ == "__main__":
    main()
