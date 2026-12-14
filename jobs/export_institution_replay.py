"""Rebuild the seed 1363 reviewer examples from the training dataset. No evaluation inputs."""
import argparse
import json
from pathlib import Path

from institution_dataset import conflicting_labels
from institution_examples import validate_example
from institution_folds import checked
from ror_set_point.common.sampling import sample_replay_arms as sample
from replay_inputs import MANIFEST_SHA
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256, write_jsonl, write_manifest

TRAIN_SHA = "796a74f6c68cc89f2dd40cb1e5f3d8b6deacddccbbfae5a054161fca97afaa83"
HELD_FILE_SHA = "32445f505c5f6ff6711a94868eaa179a030a8604bac3d473146a031c4b195d54"
SHARED_SHA = "01b7ff77a952dde1c32377ad46f224d2643d1472b019fbff75bf657c7a549864"
HARD_SHA = "0c72467ef6a2f9a16501be8da04f4c582f86cc72f306cdcb49caa4c01651610c"


def build(mined, source):
    manifest = json.loads(checked(mined / "manifest.json", MANIFEST_SHA).read_text())
    for name, digest in manifest["sha256"].items():
        checked(mined / name, digest)
    held = held_out_records(str(checked(source / "held_out_records.jsonl", HELD_FILE_SHA)))
    train = {r["id"]: r for r in read_jsonl(str(checked(source / "train.jsonl", TRAIN_SHA)))}
    examples = list(read_jsonl(str(mined / "all.jsonl.gz")))
    rows = []
    for ex in examples:
        source_row = train[ex["k"]]
        gold = sorted(set(source_row["ror_ids"]))
        if held.intersection(gold):
            raise ValueError("held-out positive")
        row = dict(k=ex["k"], s=source_row["text"], c=gold, y=[1.] * len(gold))
        validate_example(ex, row, ex["fold"])
        rows.append(row)
    conflicts = conflicting_labels(rows)
    seen, eligible = set(), []
    for row, ex in zip(rows, examples, strict=True):
        ids = ex["shortlist"]
        mask = [int(k not in held) for k in ids]
        if row["k"] in conflicts or row["s"] in seen or not any(mask):
            continue
        seen.add(row["s"])
        gold = row["c"]
        eligible.append(dict(k=row["k"], fold=ex["fold"], width=ex["width"], s=row["s"], c=ids,
                             y=[float(k in gold) for k in ids], m=mask, gold=gold))
    hard = list(read_jsonl(str(mined / "reviewer.jsonl.gz")))
    arms, draw = sample(eligible, {r["k"] for r in hard}, 1363)
    mix = arms["hard"]
    if (draw["keys_sha256"]["hard"] != HARD_SHA or draw["keys_sha256"]["shared"] != SHARED_SHA
            or mix[draw["shared"]:] != hard):
        raise ValueError("reviewer rows differ from the training run")
    metadata = dict(schema="institution-replay-v1", mining_manifest_sha256=MANIFEST_SHA,
                    train_sha256=TRAIN_SHA, held_out_sha256=HELD_FILE_SHA, seed=1363,
                    shared=draw["shared"], hard=draw["sample"], rows=len(mix),
                    keys_sha256=dict(shared=SHARED_SHA, hard=HARD_SHA))
    return mix, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mined", type=Path, required=True, help="data/institution_mining")
    parser.add_argument("--source", type=Path, required=True, help="data/affiliations_unseen_institutions")
    parser.add_argument("--out", type=Path, required=True, help="data/institution_replay")
    parser.add_argument("--check", action="store_true", help="compare the rows and manifest without writing")
    args = parser.parse_args()
    rows, meta = build(args.mined, args.source)
    path = args.out / "train.jsonl.gz"
    if args.check:
        expected = dict(meta, sha256={path.name: sha256(path)})
        if (json.loads((args.out / "manifest.json").read_text()) != expected
                or list(read_jsonl(str(path))) != rows):
            raise ValueError("unexpected reviewer data or manifest")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_jsonl(str(path), rows)
        write_manifest(args.out, **meta)
    print(f"{len(rows)} rows, sha256 {sha256(path)}")


if __name__ == "__main__":
    main()
