"""Fine-tune a reviewer on shortlists from the frozen interaction model."""
import os
import random
from collections import Counter
from pathlib import Path

import torch

from interaction import STAGE1, labelled_rows, teacher_rows
from interaction_synthetic import synthetic_stage
from ror_set_point.common.sampling import reserve_for_gate
from ror_set_point.inference.benefit import BenefitRouter, Policy
from ror_set_point.inference.reviewer import new_reviewer, save_reviewer
from ror_set_point.inference.set_model import cuda_amp_dtype
from ror_set_point.training.interaction import fit_reviewer_calibration
from ror_set_point.training.set_model.packed import train_packed


def training_lists(engine, source, rng, keep):
    """Keep risky cases and a random sample of the rest. Never add missing gold records."""
    texts, batch, target = source
    p, risk = engine.scorer.score(engine.table.slots, batch)
    answers = engine.answers(batch.index, p)
    hard = (risk >= .05).tolist()
    chosen = [i for i, flag in enumerate(hard) if flag or rng.random() < keep]
    widths = rng.choices([3, 4, 6, 8], weights=[1, 3, 3, 3], k=len(chosen))
    items = engine.review_items(texts, batch, p, answers, chosen, widths)
    all_ids = engine.table.m.retriever.ids
    rows, counts = [], Counter()
    for (s, candidates), flag, index, y in zip(
            items, (hard[i] for i in chosen), batch.index[chosen].tolist(), target[chosen].tolist(), strict=True):
        # Labels track ROR IDs, including after the stable sort and the per-text seeded shuffle.
        label = {all_ids[j]: v for j, v in zip(index, y, strict=True) if j >= 0}
        values = [label[rid] for rid in candidates]
        if not any(v >= 0 for v in values):
            counts["empty"] += 1
            continue
        positives = sum(v >= .5 for v in values)
        counts.update(rows=1, risky=flag, multi=positives > 1, masked=sum(v < 0 for v in values),
                      missed=sum(v >= .5 for v in label.values()) - positives, candidates=len(values))
        rows.append(dict(s=s, c=candidates, y=[max(0., v) for v in values], m=[int(v >= 0.) for v in values]))
    return rows, dict(counts, available=len(texts), keep=keep)


def _fit_oof_calibration(model, cal_rows):
    model.model.eval()
    dev = getattr(model, "device", None)
    is_cuda = getattr(dev, "type", "") == "cuda"
    amp_dtype = cuda_amp_dtype() if is_cuda else torch.bfloat16
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
        raw_scores = model.scores([(r["s"], r["c"]) for r in cal_rows])
    logits, targets, masks = [], [], []
    for row, scores in zip(cal_rows, raw_scores, strict=True):
        logits.extend(scores)
        targets.extend(row["y"])
        masks.extend(row.get("m", [1] * len(row["c"])))
    return fit_reviewer_calibration(logits, targets, masks)


def train(engine, pool, timing, labels, scorer, out, held_out, *, prepared=None,
          set_model_dir=None, stage1=None, root=None, calibrate=False, require_held_out=True):
    rng = random.Random(1363)
    table = engine.table
    stage1_path = STAGE1 if stage1 is None else str(stage1)
    if prepared is not None:
        sources = list(prepared)
        first, teacher = training_lists(engine, sources[0], rng, .4)
        sources[0] = None
        print("Teacher shortlists", teacher)
        synth, synthetic = training_lists(engine, sources[1], rng, .3)
        sources[1] = None
        print("Synthetic shortlists", synthetic)
        first.extend(synth)
        del synth
        second, human = training_lists(engine, sources[2], rng, 1.)
        sources[2] = None
        del sources
    else:
        first, teacher = training_lists(
            engine, teacher_rows(table, labels, with_texts=True, stage1=stage1_path,
                                 require_held_out=require_held_out), rng, .4)
        print("Teacher shortlists", teacher)
        synth, synthetic = training_lists(engine, synthetic_stage(table, pool, stage1_path, timing, with_texts=True),
                                          rng, .3)
        print("Synthetic shortlists", synthetic)
        first.extend(synth)
        del synth
        labelled = labelled_rows(table, pool, timing, with_texts=True, held_out=held_out, root=root)
        second, human = training_lists(engine, labelled, rng, 1.)
        del labelled
    print("Labeled shortlists", human)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base = table.m.set_model
    model = new_reviewer(base)
    rate = 7e-6
    first_stage = train_packed(model.model, model.packer, first, epochs=1, lr=rate, batch_tokens=16384)
    del first
    path = out / "reviewer.safetensors"
    cal_rows = []
    second_train = second
    if calibrate:
        cal_rows = [r for r in second if reserve_for_gate(r["s"])]
        second_train = [r for r in second if not reserve_for_gate(r["s"])]
        if not cal_rows or not second_train:
            raise ValueError("insufficient OOF rows for reviewer calibration")
    second_stage = train_packed(model.model, model.packer, second_train, epochs=2, lr=rate / 2, batch_tokens=8192)
    if any(not p.isfinite().all().item() for p in model.model.parameters() if p.requires_grad):
        raise ValueError("nonfinite reviewer weights")
    base_dir = Path(set_model_dir) if set_model_dir is not None else Path(os.environ.get("FAST_ROOT", "/fast")) / "set_model"
    save_reviewer(model, path, base_dir, scorer)
    history = dict(teacher=teacher, synthetic=synthetic, human=human, steps=[first_stage, second_stage],
                   depth=22, rate=rate)
    if calibrate:
        cal = _fit_oof_calibration(model, cal_rows)
        BenefitRouter(policy=Policy(threshold=0.5), calibration=cal).save(out / "router.safetensors", scorer, path)
        history["calibration"] = cal
    return history, path
