"""Check strict institution holdout in both foundation training sets before acceleration."""
import argparse
import json
from collections import Counter
from pathlib import Path

from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import check_manifest, read_jsonl, sha256
from ror_set_point.common.records import Records
from ror_set_point.common.text import text_key


UNSEEN = "affiliations_unseen_institutions"


def _manifest(folder, names, inputs, validation, test, *, mode="unseen"):
    m = check_manifest(folder, names)
    settings = m.get("settings", m)
    if mode == "unseen":
        if settings.get("strict") is not True or settings.get("held_out_min_p") != .5:
            raise ValueError("expected strict institution holdout at 0.5")
    else:
        if settings.get("strict") is not False:
            raise ValueError("expected full mode without strict institution holdout")
        if m["inputs"].get("held_out"):
            raise ValueError("full mode must not specify held_out input")
    for name, digest in inputs.items():
        if m["inputs"].get(name) != digest:
            raise ValueError(f"wrong {name} training source")
    if m["eval_inputs"] != validation or set(m["eval_sets"]) != set(validation):
        raise ValueError("expected both validation splits only" if mode == "unseen" else "expected validation split only")
    if sorted(r["sha256"] for r in m["exclude_texts"]) != sorted(test.values()):
        raise ValueError("expected all four test exclusions" if mode == "unseen" else "expected three full-mode test exclusions")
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
        key = text_key(text)
        if key and key in excluded:
            raise ValueError(f"{stage} normalized overlap with evaluation text")
        if positive & held:
            raise ValueError(f"{stage} contains a held-out positive")
        if stage == "stage2" and human.pop(row["k"], None) != (text, positive):
            raise ValueError("stage2 differs from the unseen human training split")
        stats["rows"] += 1
    if not stats["rows"]:
        raise ValueError(f"empty {stage} training file")
    return dict(stats)


def _foundation_hashes(retriever_model=None, set_model=None):
    foundation = {}
    specs = (
        ("retriever", retriever_model, ("summary.json",)),
        ("set_model", set_model, ("summary.json", "oof.jsonl.gz")),
    )
    for prefix, folder, extras in specs:
        if folder is None:
            continue
        folder = Path(folder)
        model_dir = folder / "model" if (folder / "model").is_dir() else folder
        if not model_dir.is_dir():
            raise ValueError(f"missing {prefix} model directory: {model_dir}")
        skip = set(extras) if model_dir == folder else set()
        files = sorted(p for p in model_dir.rglob("*") if p.is_file())
        if not files:
            raise ValueError(f"empty {prefix} model directory: {model_dir}")
        for p in files:
            rel = p.relative_to(model_dir).as_posix()
            if rel in skip:
                continue
            foundation[f"{prefix}/model/{rel}"] = sha256(p)
        for extra in extras:
            for extra_path in (folder / extra, folder.parent / "training_data" / prefix / extra):
                if extra_path.is_file():
                    foundation[f"{prefix}/{extra}"] = sha256(extra_path)
                    break
    return foundation


def audit(data, retriever_data, set_data, *, retriever_model=None, set_model=None, records=None, mode="unseen"):
    """Check file provenance and scan actual rows. Held-out negatives and soft targets below .5 are valid."""
    if mode not in ("unseen", "full"):
        raise ValueError(f"unsupported audit mode: {mode}")
    data, retriever_data, set_data = map(Path, (data, retriever_data, set_data))
    unseen = data / UNSEEN
    excluded = set()

    def exclude(path):
        keys = {k for r in read_jsonl(str(path)) if (k := text_key(r["text"]))}
        if not keys:
            raise ValueError("empty evaluation split")
        excluded.update(keys)
        return sha256(path)

    if mode == "unseen":
        held_file = unseen / "held_out_records.jsonl"
        held = held_out_records(str(held_file))
        if not held or not all(held):
            raise ValueError("empty institution holdout")
        labelled_paths = [unseen / "train.jsonl"]
        inputs = dict(held_out=sha256(held_file), labelled=sha256(labelled_paths[0]),
                      teacher=sha256(data / "teacher_judgments/train.jsonl"),
                      synthetic=sha256(data / "synthetic_non_latin/train.jsonl"))
        validation = dict(unseen_validation=exclude(unseen / "validation.jsonl"),
                          affiliations_validation=exclude(data / "affiliations/validation.jsonl"))
    else:
        held = set()
        labelled_paths = [data / "affiliations/train.jsonl", data / "openalex_sample/train.jsonl"]
        inputs = dict(labelled=[sha256(p) for p in labelled_paths],
                      teacher=sha256(data / "teacher_judgments/train.jsonl"),
                      synthetic=sha256(data / "synthetic_non_latin/train.jsonl"))
        validation = dict(affiliations_validation=exclude(data / "affiliations/validation.jsonl"))

    test_names = (UNSEEN, "affiliations", "datacite", "openalex_sample") if mode == "unseen" else ("affiliations", "datacite", "openalex_sample")
    test = {k: exclude(data / k / "test.jsonl") for k in test_names}
    hashes = _manifest(retriever_data, ["train.jsonl.gz"], inputs, validation, test, mode=mode)
    hashes.update(_manifest(set_data, ["stage1.jsonl.gz", "stage2.jsonl.gz"], inputs, validation, test, mode=mode))

    resolver = Records(str(records)) if records is not None else None
    multi = len(labelled_paths) > 1
    human = {}
    for i, path in enumerate(labelled_paths):
        for row in read_jsonl(str(path)):
            key = text_key(row["text"])
            if key and key in excluded:
                continue
            row_id = f"{i}:{row['id']}" if multi else row["id"]
            if row_id in human:
                raise ValueError("duplicate human training ID")
            if resolver is not None:
                pos = {y for x in row["ror_ids"] if (y := resolver.resolve(x))}
            else:
                pos = set(row["ror_ids"])
            human[row_id] = row["text"], pos

    foundation = _foundation_hashes(retriever_model=retriever_model, set_model=set_model)
    report = dict(strict=(mode == "unseen"), mode=mode, held_out=len(held), inputs=inputs,
                  validation=validation, test=test, sha256=hashes, foundation=foundation)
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
    parser.add_argument("--retriever-model", type=Path)
    parser.add_argument("--set-model", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--mode", choices=("unseen", "full"), default="unseen")
    args = parser.parse_args()
    report = audit(args.data, args.retriever_data, args.set_data,
                   retriever_model=args.retriever_model, set_model=args.set_model,
                   records=args.records, mode=args.mode)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Strict audit", json.dumps(report))


if __name__ == "__main__":
    main()
