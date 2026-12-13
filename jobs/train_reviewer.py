"""Fine-tune a reviewer on shortlists from the frozen interaction model."""
import random
from collections import Counter

from interaction import STAGE1, labelled_rows, teacher_rows
from interaction_synthetic import synthetic_stage
from ror_set_point.inference.reviewer import new_reviewer, save_reviewer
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


def train(engine, pool, timing, labels, scorer, out, held_out):
    rng = random.Random(1363)
    table = engine.table
    first, teacher = training_lists(engine, teacher_rows(table, labels, with_texts=True), rng, .4)
    print("Teacher shortlists", teacher)
    synth, synthetic = training_lists(engine, synthetic_stage(table, pool, STAGE1, timing, with_texts=True), rng, .3)
    print("Synthetic shortlists", synthetic)
    first.extend(synth)
    del synth
    labelled = labelled_rows(table, pool, timing, with_texts=True, held_out=held_out)
    second, human = training_lists(engine, labelled, rng, 1.)
    del labelled
    print("Labeled shortlists", human)
    base = table.m.set_model
    model = new_reviewer(base)
    rate = 7e-6
    first_stage = train_packed(model.model, model.packer, first, epochs=1, lr=rate, batch_tokens=16384)
    del first
    path = out / "reviewer.safetensors"
    second_stage = train_packed(model.model, model.packer, second, epochs=2, lr=rate / 2, batch_tokens=8192)
    if any(not p.isfinite().all().item() for p in model.model.parameters() if p.requires_grad):
        raise ValueError("nonfinite reviewer weights")
    save_reviewer(model, path, "/fast/set_model", scorer)
    return dict(teacher=teacher, synthetic=synthetic, human=human, steps=[first_stage, second_stage],
                depth=22, rate=rate), path
