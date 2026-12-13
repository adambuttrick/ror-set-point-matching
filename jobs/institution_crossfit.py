"""Train a miner on the complement of a connected group of training institutions."""
import json
import os
import shutil
from pathlib import Path

import torch

from institution_folds import build, training_inputs
from ror_set_point.common.io import sha256


def save(folder, name, stats):
    with (folder / f"{name}.json").open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)


def main():
    if any(os.environ.get(k, "0") != "0" for k in ("FINAL_EVAL", "EVAL_TESTS")):
        raise ValueError("training data only")
    fold, step = int(os.environ["SHARD"]), os.environ["STEP"]
    if step not in ("e5", "mine") or torch.cuda.device_count() != 1:
        raise ValueError("expected one training step on one GPU")
    out = Path(os.environ["FOLD_OUT"])
    records = os.environ["RECORDS"]
    paths, outer = training_inputs(Path(os.environ["FOUNDATION"]), Path(os.environ["AUDIT"]),
                                   Path(os.environ["HELD"]), records)
    initial, train, target, info, counts = build(paths, outer, fold, retriever=step == "e5")
    seed = 1363 + fold
    report = dict(partition=info, filtered=counts, seed=seed, step=step, gpu=torch.cuda.get_device_name())
    save(out, "inputs", report)
    print("Fold inputs", report, flush=True)
    local = Path("/tmp/fold-retriever")
    if step == "e5":
        from institution_e5 import fit_e5
        report["training"] = fit_e5(initial, records, local, seed)
        report["files"] = {str(p.relative_to(local)): sha256(p) for p in local.rglob("*") if p.is_file()}
        shutil.copytree(local, out / "model")
    else:
        from institution_examples import mine
        from institution_miner import fit_miner
        source = Path(os.environ["E5_RUN"]) / f"fold-{fold}"
        ref = json.loads((source / "manifest.json").read_text())
        if ref["partition"] != info or ref["step"] != "e5" or ref["seed"] != seed:
            raise ValueError("wrong retriever fold")
        shutil.copytree(source / "model", local)
        files = {str(p.relative_to(local)): sha256(p) for p in local.rglob("*") if p.is_file()}
        if files != ref["files"] or files["model.safetensors"] != ref["training"]["model_sha256"]:
            raise ValueError("retriever files do not match this fold")
        report["retriever_manifest"] = sha256(source / "manifest.json")
        engine, stats = fit_miner(records, str(local), initial, train, seed)
        report["training"] = stats
        examples = out / "examples.jsonl.gz"
        with engine.table.m.lexical.pool(16) as pool:
            report["examples"] = mine(engine, pool, target, fold, examples)
        report["examples_sha256"] = sha256(examples)
        print("Mined", report["examples"], flush=True)
    save(out, "manifest", report)


if __name__ == "__main__":
    main()
