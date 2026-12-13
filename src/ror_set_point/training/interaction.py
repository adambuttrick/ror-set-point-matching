"""Train the candidate scorer and estimate disagreement for reviewer training."""
import hashlib
import math

import torch
import torch.nn.functional as F

from ror_set_point.common.text import text_key
from ror_set_point.inference.interaction import InteractionScorer


def reserve_for_gate(text):
    """Keep a deterministic tenth of normalized strings out of both scorer training stages."""
    digest = hashlib.sha256(text_key(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10 == 0


def set_loss(logits, target, valid):
    """Train all visible links, including secondary institutions, without imposing a single winner."""
    active = valid & (target >= 0)
    y = target.masked_fill(~active, 0.)
    z = logits.masked_fill(~active, -1e4)
    binary = F.binary_cross_entropy_with_logits(z, y, reduction="none").sum(1)
    # For each positive compare against the strongest negative only. Other positives are not rivals.
    positive = y >= .5
    negative = z.masked_fill(positive, -1e4).amax(1, keepdim=True)
    ranking = (F.softplus(negative - z + 1) * positive * y).sum(1)
    # Penalize a missing second institution, as well as spurious extra institutions and NIL answers.
    count = F.smooth_l1_loss(z.sigmoid().sum(1), y.sum(1), reduction="none")
    return (binary + .15 * ranking + .3 * count).mean()


def train_stage(model, records, batch, targets, train, epochs, rate, size):
    """Optimize independent binary decisions. Each row can have zero, one or several links."""
    opt = torch.optim.AdamW(model.model.parameters(), lr=rate, weight_decay=.02, fused=records.is_cuda)
    n = math.ceil(len(train) / size) * epochs
    if n < 1:
        raise ValueError("empty scorer training stage")
    warm = max(1, n // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t+1) / warm, (n-t) / max(1, n-warm)))
    model.train()
    for epoch in range(epochs):
        running = records.new_zeros((), dtype=torch.float32)
        for ix in train[torch.randperm(len(train), device=train.device)].split(size):
            x = batch.select(ix)
            valid = x.index >= 0
            opt.zero_grad(set_to_none=True)
            logits = model(records, x)
            if model.table is not None:
                loss = set_loss(logits, targets[ix], valid)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, targets[ix], reduction="none")
                loss = (loss * valid).sum() / len(ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
            opt.step()
            sched.step()
            running += loss.detach() * len(ix)
        if not running.isfinite().item():
            raise ValueError("non-finite scorer loss")
        print(f"epoch {epoch + 1}/{epochs} per-query loss {running.item()/len(train):.4f}", flush=True)


@torch.no_grad()
def gate_data(model, records, batch, teacher, hold):
    model.eval()
    x = batch.select(hold)
    z = torch.cat([model(records, batch.select(ix)) for ix in hold.split(512)])
    disagree = (((z >= 0) != (teacher[hold] >= .5)) & (x.index >= 0) & (teacher[hold] >= 0)).any(1)
    return model.gate_inputs(x, z), disagree.float()


def train_scorer(records, stages, seed=1363, table=None):
    """stages comprises (inputs, training targets, teacher probabilities, gate split mask) tuples."""
    torch.manual_seed(seed)
    model = InteractionScorer(table).to(records.device)
    sample, _, _, reserved = stages[0]
    values = sample.features[(~reserved[:, None]) & (sample.index >= 0)].float()
    model.mean.copy_(values.mean(0))
    model.scale.copy_(values.std(0, unbiased=False).clamp_min(.001))
    del values
    schedule = [(5, .0005, 512), (4, .0001, 256)] if table is None else [(4, .0005, 384), (5, .0001, 256)]
    for (x, y, _, reserved), params in zip(stages, schedule, strict=True):
        train = torch.where(~reserved)[0]
        if table is not None:
            multi = (y[train] >= .5).sum(1) > 1
            print("Replaying", int(multi.sum()), "multi-institution strings per epoch")
            train = torch.cat((train, train[multi]))
        print("Fitting scorer on", len(train), "rows")
        train_stage(model, records, x, y, train, *params)
    # No row used in this classifier contributed to fitting the scorer or its feature normalization.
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
