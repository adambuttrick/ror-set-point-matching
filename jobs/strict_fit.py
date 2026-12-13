"""Fit an aligned scorer and a 22-layer reviewer using only strict training inputs."""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

from benchmark_match import timing_texts
from interaction import STAGE1, labelled_rows, mixed_stage
from strict_prepare import check_labels
from train_reviewer import train as train_reviewer
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.inference.interaction import InteractionIndex, InteractionMatcher
from ror_set_point.inference.match import Matcher
from ror_set_point.training.interaction import train_scorer


def check_stage(stage, held):
    """Check both losses and the teacher decisions used to fit the fallback classifier."""
    batch, labels, teacher, reserved = stage
    mask = held[batch.index] & (batch.index >= 0)
    for target in (labels, teacher):
        if not target.isfinite().all() or ((target >= .5) & mask).any():
            raise ValueError("invalid targets or held-out positive in accelerated training")
    return dict(rows=len(labels), reserved=int(reserved.sum()), held_out_positives=0)


def main():
    root, out = os.environ["RECORDS"], Path(os.environ["RUN"])
    labels = out / "labels"
    if os.environ.get("LABELS"):
        labels = Path(os.environ["LABELS"])
        check_labels(labels)
    held_file = os.environ["HELD"]
    audit = json.loads((out / "audit.json").read_text())
    meta = json.loads((labels / "manifest.json").read_text())
    if meta["held_out"] != sha256(held_file) or meta["held_out"] != audit["inputs"]["held_out"]:
        raise ValueError("teacher training did not use the audited institution holdout")
    held = held_out_records(held_file)
    timing = timing_texts(read_jsonl(STAGE1))
    m = Matcher(root, "/fast/retriever", "/fast/set_model", device="cuda")
    scorer = out / "scorer.safetensors"
    with m.lexical.pool(16) as pool:
        table = InteractionIndex(m, root, aligned=True)
        mask = torch.tensor([rid in held for rid in m.retriever.ids], device=table.device)
        stages = [mixed_stage(table, pool, timing, labels), labelled_rows(table, pool, timing, held_out=held)]
        counts = [check_stage(s, mask) for s in stages]
        print("Checked scorer stages", counts, flush=True)
        model = train_scorer(table.slots, stages, table=table)
        save_file(model.cpu().state_dict(), str(scorer), metadata=table.key)
        del model, stages
        engine = InteractionMatcher.load(table, scorer)
        history, reviewer = train_reviewer(engine, pool, timing, labels, scorer, out, held)
    print("Reviewer training", json.dumps(history), flush=True)
    result = dict(teacher=meta, stages=counts, reviewer=history, audit_sha256=sha256(out / "audit.json"),
                  scorer_sha256=sha256(scorer), reviewer_sha256=sha256(reviewer))
    (out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
