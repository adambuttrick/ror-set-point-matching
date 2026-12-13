"""Fit an aligned scorer and a 22-layer reviewer using only strict training inputs."""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from interaction import labelled_rows, mixed_stage
from strict_prepare import check_labels, foundation_dir
from train_reviewer import train as train_reviewer
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.common.sampling import timing_texts
from ror_set_point.inference.interaction import InteractionIndex, InteractionMatcher, InteractionScorer
from ror_set_point.inference.match import Matcher
from ror_set_point.training.interaction import gate_data, train_scorer, train_stage


def check_stage(stage, held):
    """Check both losses and the teacher decisions used to fit the fallback classifier."""
    batch, labels, teacher, reserved = stage
    safe = batch.index.clamp_min(0)
    mask = held[safe] & (batch.index >= 0)
    for target in (labels, teacher):
        if not target.isfinite().all() or ((target >= .5) & mask).any():
            raise ValueError("invalid targets or held-out positive in accelerated training")
    return dict(rows=len(labels), reserved=int(reserved.sum()), held_out_positives=0)


def _train_scorer(records, stages, table, align_k=8, seed=1363):
    if align_k == 8:
        return train_scorer(records, stages, seed=seed, table=table)
    torch.manual_seed(seed)
    model = InteractionScorer(table, align_k=align_k).to(records.device)
    sample, _, _, reserved = stages[0]
    values = sample.features[(~reserved[:, None]) & (sample.index >= 0)].float()
    model.mean.copy_(values.mean(0))
    model.scale.copy_(values.std(0, unbiased=False).clamp_min(.001))
    del values
    schedule = [(4, .0005, 384), (5, .0001, 256)]
    for (x, y, _, reserved), params in zip(stages, schedule, strict=True):
        train = torch.where(~reserved)[0]
        multi = (y[train] >= .5).sum(1) > 1
        print("Replaying", int(multi.sum()), "multi-institution strings per epoch")
        train = torch.cat((train, train[multi]))
        print("Fitting scorer on", len(train), "rows")
        train_stage(model, records, x, y, train, *params)
    examples = [gate_data(model, records, x, teacher, torch.where(reserved)[0])
                for x, _, teacher, reserved in stages]
    x, y = (torch.cat(values) for values in zip(*examples, strict=True))
    model.gate.train()
    opt = torch.optim.AdamW(model.gate.parameters(), lr=.002)
    for _ in range(14):
        for ix in torch.randperm(len(x), device=x.device).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model.gate(x[ix]).flatten(), y[ix])
            loss.backward()
            opt.step()
    print(f"Trained fallback classifier on {len(y)} examples, {int(y.sum())} disagreements")
    if not all(p.isfinite().all().item() for p in model.gate.parameters()):
        raise ValueError("non-finite gate parameters")
    return model.eval()


def main():
    fast_root = Path(os.environ.get("FAST_ROOT", "/fast"))
    mode = os.environ.get("MODE", "unseen")
    root, out = os.environ["RECORDS"], Path(os.environ["RUN"])
    stage1 = str(fast_root / "training_data/set_data/stage1.jsonl.gz")
    labels = out / "labels"
    if os.environ.get("LABELS"):
        labels = Path(os.environ["LABELS"])
        check_labels(labels)
    audit = json.loads((out / "audit.json").read_text())
    meta = json.loads((labels / "manifest.json").read_text())
    if mode == "unseen":
        held_file = os.environ["HELD"]
        if meta.get("held_out") != sha256(held_file) or meta.get("held_out") != audit["inputs"]["held_out"]:
            raise ValueError("teacher training did not use the audited institution holdout")
        held = held_out_records(held_file)
    else:
        held = set()
    query_tokens = int(os.environ.get("QUERY_TOKENS", 48))
    record_tokens = int(os.environ.get("RECORD_TOKENS", 48))
    align_k = int(os.environ.get("ALIGN_K", 8))
    calibrate_reviewer = os.environ.get("CALIBRATE_REVIEWER", "0") == "1"
    workers = int(os.environ.get("WORKERS") or min(16, max(1, (os.cpu_count() or 2) - 1)))

    timing = timing_texts(read_jsonl(stage1))
    ret_dir = foundation_dir(fast_root, "retriever")
    sm_dir = foundation_dir(fast_root, "set_model")
    m = Matcher(root, str(ret_dir), str(sm_dir), device="cuda", skip_retriever_encode=True)
    scorer = out / "scorer.safetensors"
    with m.lexical.pool(workers) as pool:
        table = InteractionIndex(
            m, root, aligned=True,
            query_tokens=query_tokens, record_tokens=record_tokens, align_k=align_k,
        )
        mask = torch.tensor([rid in held for rid in m.retriever.ids], device=table.device)
        mixed, t_texts, s_texts, n_teacher = mixed_stage(
            table, pool, timing, labels, stage1=stage1, require_held_out=(mode == "unseen"), with_parts=True,
        )
        h_texts, hx, hy, h_teacher, h_res = labelled_rows(
            table, pool, timing, held_out=held, with_all=True, root=fast_root,
        )
        stages = [mixed, (hx, hy, h_teacher, h_res)]
        counts = [check_stage(s, mask) for s in stages]
        print("Checked scorer stages", counts, flush=True)
        model = _train_scorer(table.slots, stages, table=table, align_k=align_k)
        save_file(model.cpu().state_dict(), str(scorer), metadata=table.key)
        mx, my, _, _ = mixed
        del model, mixed, stages, h_teacher, h_res
        prepared = [
            (t_texts, mx.select(slice(0, n_teacher)), my[:n_teacher]),
            (s_texts, mx.select(slice(n_teacher, None)), my[n_teacher:]),
            (h_texts, hx, hy),
        ]
        del mx, my, hx, hy
        engine = InteractionMatcher.load(table, scorer)
        history, reviewer = train_reviewer(
            engine, pool, timing, labels, scorer, out, held,
            prepared=prepared, set_model_dir=sm_dir,
            stage1=stage1, root=fast_root, calibrate=calibrate_reviewer,
            require_held_out=(mode == "unseen"),
        )
    print("Reviewer training", json.dumps(history), flush=True)
    result = dict(teacher=meta, stages=counts, reviewer=history, audit_sha256=sha256(out / "audit.json"),
                  scorer_sha256=sha256(scorer), reviewer_sha256=sha256(reviewer))
    (out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
