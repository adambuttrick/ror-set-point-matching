"""Compare replaying held-institution training errors with a matched random sample."""
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import torch

from benchmark_match import timing_texts
from institution_folds import AUDIT_SHA, RECORDS_SHA, checked, digest_set
from replay_inputs import check_mix, load
from strict_prepare import check_fit
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256, write_manifest
from ror_set_point.common.records import read_records, records_file
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.fast import MODEL_FILES
from ror_set_point.inference.reviewer import load_reviewer, new_reviewer, save_reviewer
from ror_set_point.inference.set_model import SetMatcher
from ror_set_point.training.set_model.packed import train_packed


SEEDS = (1363, 1364, 1365)
RATE = 8e-7
MODEL = Path("/fast")


def sample(eligible, hard_keys, seed):
    """Pair every hard row with a random draw from the same fold and shortlist width."""
    if (not hard_keys or len({r["k"] for r in eligible}) != len(eligible)
            or len({r["s"] for r in eligible}) != len(eligible)):
        raise ValueError("expected distinct eligible rows and nonempty hard set")
    rng = random.Random(seed)
    strata = defaultdict(list)
    hard = [r for r in eligible if r["k"] in hard_keys]
    if len(hard) != len(hard_keys):
        raise ValueError("missing hard examples")
    for r in eligible:
        strata[r["fold"], r["width"]].append(r)
    for group in strata.values():
        rng.shuffle(group)
    # Draw without replacement from all eligible rows, including those that were hard.
    control = [strata[r["fold"], r["width"]].pop() for r in hard]
    drawn = {r["k"] for r in control}
    rest = [r for r in eligible if r["k"] not in hard_keys and r["k"] not in drawn]
    shared = rng.sample(rest, 4 * len(hard))
    arms = dict(random=shared + control, hard=shared + hard)
    report = dict(seed=seed, shared=len(shared), sample=len(hard), random_hard_overlap=len(hard_keys & drawn),
                  eligible=len(eligible), keys_sha256={}, short=sum(r["width"] == 4 for r in arms["hard"]))
    for name, rows in (("shared", shared), ("random", control), ("hard", hard)):
        report["keys_sha256"][name] = digest_set(str(r["k"]) for r in rows)
    return arms, report


def fit_pair(original, arms, scorer, out, seed):
    """Use the same initial weights, row permutation, optimizer steps and rate schedule."""
    lengths = {name: original.packer.plan([(r["s"], r["c"]) for r in rows]).length.tolist()
               for name, rows in arms.items()}
    schedule = [max(a, b) for a, b in zip(lengths["random"], lengths["hard"], strict=True)]
    stats = {}
    for name, rows in arms.items():
        student = new_reviewer(original)
        log = train_packed(student.model, student.packer, rows, epochs=1, lr=RATE,
                           batch_tokens=8192, seed=seed, batch_lengths=schedule)
        if not all(torch.isfinite(p).all() for p in student.model.parameters() if p.requires_grad):
            raise ValueError("nonfinite reviewer weights")
        path = checkpoint(out, name, seed)
        save_reviewer(student, path, MODEL / "set_model", scorer)
        stats[name] = dict(**log, rows=len(rows), tokens=sum(lengths[name]),
                           candidates=sum(len(r["c"]) for r in rows), active=sum(sum(r["m"]) for r in rows))
        print("Reviewer fit", seed, name, stats[name], flush=True)
        del student
    if any(stats["hard"][k] != stats["random"][k] for k in ("rows", "candidates", "steps")):
        raise ValueError("unmatched training budgets")
    return stats


def checkpoint(out, name, seed):
    if name == "hard" and seed == SEEDS[0]:
        return out / "model/reviewer.safetensors"
    return out / f"{name}-{seed}-reviewer.safetensors"


def package(model, out, scorer):
    """Save a complete fast matcher with the primary hard-example reviewer."""
    folder = out / "model"
    for name in MODEL_FILES:
        if name.startswith(("retriever/", "set_model/")):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model / name, folder / name)
    shutil.copyfile(scorer, folder / "scorer.safetensors")
    reviewer = folder / "reviewer.safetensors"
    router = folder / "router.safetensors"
    BenefitRouter().save(router, scorer, reviewer)
    BenefitRouter.load(router, scorer, reviewer, "cpu")
    write_manifest(folder, schema="ror-fast-v1", records_sha256=RECORDS_SHA,
                   audit_sha256=AUDIT_SHA, primary_seed=SEEDS[0])


def main():
    if any(os.environ.get(key, "0") != "0" for key in ("FINAL_EVAL", "EVAL_TESTS")):
        raise ValueError("training data only")
    out, records = Path(os.environ["RUN"]), os.environ["RECORDS"]
    checked(records_file(records), RECORDS_SHA)
    checked(out / "audit.json", AUDIT_SHA)
    scorer, original = check_fit(MODEL, Path(os.environ["FIT"]) if os.environ.get("FIT") else None)
    dataset = Path("/dataset/data/institution_mining")
    digest = None
    if os.environ.get("MINED"):
        dataset = Path(os.environ["MINED"])
        digest = os.environ["MINED_SHA"]
    train = MODEL / "training_data/set_data"
    timing = timing_texts(read_jsonl(str(train / "stage1.jsonl.gz")))
    held = held_out_records(os.environ["HELD"])
    eligible, hard = load(dataset, train / "stage2.jsonl.gz", timing, held, AUDIT_SHA, manifest_sha=digest)

    texts = {row["ror_id"]: row["text"] for row in read_records(records)}
    base = SetMatcher.from_pretrained(MODEL / "set_model", texts, device="cuda")
    if torch.cuda.device_count() != 1 or not base.packed:
        raise ValueError("expected packed inference on one GPU")
    teacher = load_reviewer(base, original, MODEL / "set_model", scorer)
    training = dict(lr=RATE, epochs=1, batch_tokens=8192, primary_seed=SEEDS[0], trials=[],
                    audit_sha256=AUDIT_SHA, manifest_sha256=sha256(dataset / "manifest.json"),
                    scorer_sha256=sha256(scorer), original_sha256=sha256(original))
    (out / "model").mkdir()
    checkpoints = {}
    for seed in SEEDS:
        arms, trial = sample(eligible, hard, seed)
        if seed == SEEDS[0] and digest is None:
            check_mix(dataset.parent / "institution_replay", arms["hard"])
        print("Matched draws", seed, trial, flush=True)
        trial["fit"] = fit_pair(teacher, arms, scorer, out, seed)
        training["trials"].append(trial)
        for name in arms:
            path = checkpoint(out, name, seed)
            checkpoints[str(path.relative_to(out))] = sha256(path)
    (out / "training.json").write_text(json.dumps(training, indent=2, allow_nan=False))
    (out / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2))
    package(MODEL, out, scorer)


if __name__ == "__main__":
    main()
