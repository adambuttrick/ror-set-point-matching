"""Compare replaying held-institution training errors with a matched random sample."""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from institution_folds import AUDIT_SHA, RECORDS_SHA, checked
from replay_inputs import check_mix, load
from strict_prepare import check_fit, foundation_dir
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import content_sha256, read_jsonl, sha256, write_manifest
from ror_set_point.common.records import read_records, records_file
from ror_set_point.common.sampling import digest_set, sample_replay_arms, timing_texts
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.fast import MODEL_FILES
from ror_set_point.inference.interaction import InteractionIndex, InteractionMatcher
from ror_set_point.inference.match import Matcher
from ror_set_point.inference.reviewer import load_reviewer, new_reviewer, save_reviewer
from ror_set_point.inference.set_model import SetMatcher
from ror_set_point.training.interaction import replay_scorer
from ror_set_point.training.set_model.packed import train_packed


SEEDS = (1363, 1364, 1365)
RATE = 8e-7
MODEL = Path("/fast")

_DEFAULT = object()

sample = sample_replay_arms


def fit_single(original, rows, scorer, out, seed, name="hard", *, model_dir=None):
    """Train a single reviewer arm without the matched random ablation."""
    model_root = MODEL if model_dir is None else Path(model_dir)
    lengths = original.packer.plan([(r["s"], r["c"]) for r in rows]).length.tolist()
    student = new_reviewer(original)
    log = train_packed(student.model, student.packer, rows, epochs=1, lr=RATE,
                       batch_tokens=8192, seed=seed, batch_lengths=lengths)
    if not all(torch.isfinite(p).all() for p in student.model.parameters() if p.requires_grad):
        raise ValueError("nonfinite reviewer weights")
    path = checkpoint(out, name, seed)
    save_reviewer(student, path, foundation_dir(model_root, "set_model"), scorer)
    stats = dict(**log, rows=len(rows), tokens=sum(lengths),
                 candidates=sum(len(r["c"]) for r in rows), active=sum(sum(r["m"]) for r in rows))
    print("Reviewer fit", seed, name, stats, flush=True)
    del student
    return stats


def fit_pair(original, arms, scorer, out, seed, *, model_dir=None):
    """Use the same initial weights, row permutation, optimizer steps and rate schedule."""
    model_root = MODEL if model_dir is None else Path(model_dir)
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
        save_reviewer(student, path, foundation_dir(model_root, "set_model"), scorer)
        stats[name] = dict(**log, rows=len(rows), tokens=sum(lengths[name]),
                           candidates=sum(len(r["c"]) for r in rows), active=sum(sum(r["m"]) for r in rows))
        print("Reviewer fit", seed, name, stats[name], flush=True)
        del student
    if any(stats["hard"][k] != stats["random"][k] for k in ("rows", "candidates", "steps")):
        raise ValueError("unmatched training budgets")
    return stats


def run_replay_scorer(records, model_dir, scorer, ranking_rows, shared_rows, out_path, seed=SEEDS[0], *, workers=None):
    """Fine-tune the first-pass scorer on shortlist-omission rows paired with shared background rows."""
    model_root = Path(model_dir)
    n_workers = workers if workers is not None else int(os.environ.get("WORKERS") or min(16, max(1, (os.cpu_count() or 2) - 1)))
    m = Matcher(records, str(foundation_dir(model_root, "retriever")), None, device="cuda", skip_retriever_encode=True)
    table = InteractionIndex(m, records, aligned=True)
    engine = InteractionMatcher.load(table, scorer)
    with m.lexical.pool(n_workers) as pool:
        replay_scorer(engine.scorer, table, ranking_rows, shared_rows, seed=seed, pool=pool)
    save_file(engine.scorer.cpu().state_dict(), str(out_path), metadata=table.key)
    return Path(out_path)


def checkpoint(out, name, seed):
    if name == "hard" and seed == SEEDS[0]:
        return out / "model/reviewer.safetensors"
    return out / f"{name}-{seed}-reviewer.safetensors"


def package(model, out, scorer, *, records_sha=_DEFAULT, audit_sha=_DEFAULT, router=None):
    """Save a complete fast matcher with the primary hard-example reviewer."""
    folder = out / "model"
    roots = {prefix: foundation_dir(model, prefix) for prefix in ("retriever", "set_model")}
    for name in MODEL_FILES:
        if name.startswith(("retriever/", "set_model/")):
            prefix, rest = name.split("/", 1)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(roots[prefix] / rest, folder / name)
    shutil.copyfile(scorer, folder / "scorer.safetensors")
    reviewer = folder / "reviewer.safetensors"
    router_path = folder / "router.safetensors"
    active_router = BenefitRouter() if router is None else router
    active_router.save(router_path, scorer, reviewer)
    BenefitRouter.load(router_path, scorer, reviewer, "cpu")
    rec_digest = RECORDS_SHA if records_sha is _DEFAULT else records_sha
    aud_digest = AUDIT_SHA if audit_sha is _DEFAULT else audit_sha
    write_manifest(folder, schema="ror-fast-v1", records_sha256=rec_digest,
                   audit_sha256=aud_digest, primary_seed=SEEDS[0])


def main(argv=None):
    if any(os.environ.get(key, "0") != "0" for key in ("FINAL_EVAL", "EVAL_TESTS")):
        raise ValueError("training data only")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary-only", action="store_true",
                    default=os.environ.get("PRIMARY_ONLY", "0") == "1",
                    help="train only the primary (hard, seed 1363) reviewer instead of all 6 ablation checkpoints")
    ap.add_argument("--replay-scorer", action="store_true",
                    default=os.environ.get("REPLAY_SCORER", "0") == "1",
                    help="fine-tune the interaction scorer on mined ranking omissions before packaging")
    a = ap.parse_args(argv)

    verify = os.environ.get("STRICT_VERIFY_RELEASE", "1") != "0"
    model_dir = Path(os.environ.get("FAST_ROOT", str(MODEL)))
    out, records = Path(os.environ["RUN"]), os.environ["RECORDS"]
    rec_digest = content_sha256(records_file(records))
    if verify and rec_digest != RECORDS_SHA:
        raise ValueError(f"unexpected training artifact: {Path(records_file(records)).name}")
    audit_path = out / "audit.json"
    if verify:
        checked(audit_path, AUDIT_SHA)
    audit_digest = sha256(audit_path)
    fit_dir = Path(os.environ["FIT"]) if os.environ.get("FIT") else None
    scorer, original = check_fit(model_dir, fit_dir)
    fit_cal = None
    if fit_dir is not None and (fit_dir / "fit.json").is_file():
        fit_cal = json.loads((fit_dir / "fit.json").read_text()).get("reviewer", {}).get("calibration")
    dataset = Path("/dataset/data/institution_mining")
    digest = None
    if os.environ.get("MINED"):
        dataset = Path(os.environ["MINED"])
        digest = os.environ["MINED_SHA"]
    train = model_dir / "training_data/set_data"
    timing = timing_texts(read_jsonl(str(train / "stage1.jsonl.gz")))
    held = held_out_records(os.environ["HELD"]) if os.environ.get("HELD") else set()
    eligible, hard = load(dataset, train / "stage2.jsonl.gz", timing, held, audit_digest,
                          manifest_sha=digest, verify_release=verify)

    custom_run = digest is not None or not verify
    seeds = (SEEDS[0],) if a.primary_only else SEEDS
    draws = [
        (seed, *sample(eligible, hard, seed, exclude_normalized_hard=custom_run, allow_smaller_shared=custom_run))
        for seed in seeds
    ]
    _, primary_arms, primary_trial = draws[0]
    if digest is None and verify:
        check_mix(dataset.parent / "institution_replay", primary_arms["hard"])

    active_scorer = scorer
    scorer_replayed = False
    if a.replay_scorer:
        ranking_rows = list(read_jsonl(str(dataset / "ranking.jsonl.gz")))
        if ranking_rows:
            shared_rows = primary_arms["hard"][:primary_trial["shared"]]
            active_scorer = run_replay_scorer(
                records, model_dir, scorer, ranking_rows, shared_rows, out / "scorer.safetensors", seed=SEEDS[0],
            )
            scorer_replayed = True

    sm_dir = foundation_dir(model_dir, "set_model")
    texts = {row["ror_id"]: row["text"] for row in read_records(records)}
    base = SetMatcher.from_pretrained(sm_dir, texts, device="cuda")
    if torch.cuda.device_count() != 1 or not base.packed:
        raise ValueError("expected packed inference on one GPU")
    teacher = load_reviewer(base, original, sm_dir, scorer)
    training = dict(lr=RATE, epochs=1, batch_tokens=8192, primary_seed=SEEDS[0], primary_only=a.primary_only,
                    replay_scorer=scorer_replayed, trials=[], audit_sha256=audit_digest,
                    manifest_sha256=sha256(dataset / "manifest.json"),
                    scorer_sha256=sha256(active_scorer), original_sha256=sha256(original))
    (out / "model").mkdir(exist_ok=True)
    checkpoints = {}
    for seed, arms, trial in draws:
        print("Matched draws", seed, trial, flush=True)
        if a.primary_only:
            trial["fit"] = {"hard": fit_single(teacher, arms["hard"], active_scorer, out, seed,
                                               name="hard", model_dir=model_dir)}
            path = checkpoint(out, "hard", seed)
            checkpoints[str(path.relative_to(out))] = sha256(path)
        else:
            trial["fit"] = fit_pair(teacher, arms, active_scorer, out, seed, model_dir=model_dir)
            for name in arms:
                path = checkpoint(out, name, seed)
                checkpoints[str(path.relative_to(out))] = sha256(path)
        training["trials"].append(trial)
    (out / "training.json").write_text(json.dumps(training, indent=2, allow_nan=False))
    (out / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2))
    router = BenefitRouter(calibration=fit_cal) if fit_cal is not None else None
    package(model_dir, out, active_scorer, records_sha=rec_digest, audit_sha=audit_digest, router=router)


if __name__ == "__main__":
    main()
