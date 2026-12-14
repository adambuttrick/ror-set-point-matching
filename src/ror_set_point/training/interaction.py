"""Train the candidate scorer and estimate disagreement for reviewer training."""
import math

import torch
import torch.nn.functional as F

from ror_set_point.common.sampling import reserve_for_gate
from ror_set_point.inference.interaction import InteractionScorer
from ror_set_point.inference.interaction_alignment import AlignedInputs
from ror_set_point.inference.match import chunks


def set_loss(logits, target, valid):
    """Train all visible links, including secondary institutions, without imposing a single winner."""
    active = valid & (target >= 0)
    y = target.masked_fill(~active, 0.)
    z = logits.masked_fill(~active, -1e4)
    binary = F.binary_cross_entropy_with_logits(z, y, reduction="none").sum(1)
    # Compare each positive against the strongest confident negative only; soft targets in [0.1, 0.5)
    # are calibrated by BCE without a hard +1.0 margin cliff.
    positive = active & (y >= .5)
    neg_mask = active & (y < .1)
    has_neg = neg_mask.any(1, keepdim=True)
    negative = z.masked_fill(~neg_mask, -1e4).amax(1, keepdim=True)
    ranking = (F.softplus(negative - z + 1) * positive * y * has_neg).sum(1)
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
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, (n - t) / max(1, n - warm)))
    model.train()
    for epoch in range(epochs):
        running = records.new_zeros((), dtype=torch.float32)
        for ix in train[torch.randperm(len(train), device=train.device)].split(size):
            x = batch.select(ix)
            valid = x.index >= 0
            opt.zero_grad(set_to_none=True)
            logits = model(records, x)
            loss = set_loss(logits, targets[ix], valid)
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


def train_scorer(records, stages, seed=1363, table=None, *, align_k=8, align_dense_k=6):
    """stages comprises (inputs, training targets, teacher probabilities, gate split mask) tuples."""
    if table is None:
        raise ValueError("train_scorer requires an aligned InteractionIndex table")
    torch.manual_seed(seed)
    model = InteractionScorer(table, align_k=align_k, align_dense_k=align_dense_k).to(records.device)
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


def _prepare_replay_batch(table, rows, is_ranking, pool=None, held_out=()):
    held_set = set(held_out)
    parts = [table.prepare([r["s"] for r in part], pool=pool) for part in chunks(rows, 10000)]
    batch = AlignedInputs.join(parts)
    ids = table.m.retriever.ids
    targets, omitted_rows, neg_rows = [], [], []
    for row, ix, ranking in zip(rows, batch.index.tolist(), is_ranking, strict=True):
        label_by_id = dict(zip(row["c"], row["y"], strict=True)) if "c" in row and "y" in row else {}
        mask_by_id = dict(zip(row["c"], row["m"], strict=True)) if "c" in row and "m" in row else {}
        for g in row.get("gold", ()):
            label_by_id.setdefault(g, 1.0)
        shortlist = set(row.get("shortlist", ()))
        if ranking:
            if "omitted" in row:
                omitted_set = set(row["omitted"])
            elif "errors" in row and "shortlist_omission" in row["errors"]:
                omitted_set = set(row["errors"]["shortlist_omission"])
            elif shortlist:
                omitted_set = {rid for rid, v in label_by_id.items() if v >= 0.5 and rid not in shortlist}
            else:
                omitted_set = {rid for rid, v in label_by_id.items() if v >= 0.5}
        else:
            omitted_set = set()

        t_row, o_row, n_row = [], [], []
        for j in ix:
            if j < 0:
                t_row.append(0.0)
                o_row.append(False)
                n_row.append(False)
                continue
            rid = ids[j]
            if rid in held_set or mask_by_id.get(rid, 1) == 0:
                t_row.append(-1.0)
                o_row.append(False)
                n_row.append(False)
                continue
            yv = float(label_by_id.get(rid, 0.0))
            t_row.append(yv)
            o_row.append(bool(ranking and yv >= 0.5 and rid in omitted_set))
            n_row.append(bool(ranking and 0.0 <= yv < 0.1 and (rid in shortlist if shortlist else True)))
        targets.append(t_row)
        omitted_rows.append(o_row)
        neg_rows.append(n_row)

    dev = table.device
    return (
        batch,
        torch.tensor(targets, device=dev, dtype=torch.float32),
        torch.tensor(omitted_rows, device=dev, dtype=torch.bool),
        torch.tensor(neg_rows, device=dev, dtype=torch.bool),
    )


def replay_scorer(model, table, ranking_rows, background_rows, *,
                  epochs=2, lr=5e-5, batch_size=128, margin=0.5, seed=1363, pool=None, held_out=()):
    """Fine-tune an InteractionScorer on shortlist-omission rows paired with background rows.

    Applies set_loss plus pairwise margin loss between omitted gold positives and active shortlist
    negatives while strictly respecting m = 0 holdout masks and any outer held_out IDs.
    """
    ranking_rows = list(ranking_rows)
    background_rows = list(background_rows)
    rows = ranking_rows + background_rows
    if not rows or epochs < 1 or batch_size < 1:
        raise ValueError("replay_scorer requires non-empty rows, epochs >= 1, and batch_size >= 1")
    if table.slots is None or table.tokens is None:
        raise ValueError("replay_scorer requires raw table slots and tokens")

    torch.manual_seed(seed)
    model.table = table
    model.projected_slots = model.projected_tokens = model.projected_tokens_scale = None
    is_ranking = [True] * len(ranking_rows) + [False] * len(background_rows)
    batch, targets, omitted_mask, neg_mask = _prepare_replay_batch(
        table, rows, is_ranking, pool=pool, held_out=held_out,
    )
    records = table.slots
    n_rows = len(rows)
    steps = math.ceil(n_rows / batch_size) * epochs
    warm = max(1, steps // 10)
    model.model.requires_grad_(True)
    opt = torch.optim.AdamW(model.model.parameters(), lr=lr, weight_decay=.02, fused=records.is_cuda)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min((t + 1) / warm, (steps - t) / max(1, steps - warm)))
    model.train()
    for _ in range(epochs):
        running = records.new_zeros((), dtype=torch.float32)
        for ix in torch.randperm(n_rows, device=table.device).split(batch_size):
            x = batch.select(ix)
            valid = x.index >= 0
            opt.zero_grad(set_to_none=True)
            logits = model(records, x)
            loss = set_loss(logits, targets[ix], valid)
            om = omitted_mask[ix]
            sn = neg_mask[ix]
            pair_mask = om.unsqueeze(2) & sn.unsqueeze(1)
            has_pair = pair_mask.any((1, 2))
            if has_pair.any():
                diff = logits.unsqueeze(1) - logits.unsqueeze(2) + margin
                pair_loss = (F.softplus(diff) * pair_mask).sum((1, 2)) / pair_mask.sum((1, 2)).clamp_min(1)
                loss = loss + pair_loss[has_pair].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.)
            opt.step()
            sched.step()
            running += loss.detach() * len(ix)
        if not running.isfinite().item():
            raise ValueError("non-finite replay scorer loss")
    if not all(p.isfinite().all().item() for p in model.model.parameters()):
        raise ValueError("non-finite replay scorer parameters")
    model.eval().requires_grad_(False)
    model.project_records()
    return model


def fit_reviewer_calibration(logits, targets, masks=None, threshold=0.5):
    """Fit monotone Platt scaling p = sigmoid(a * z + b) via LBFGS on active out-of-fold logits."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    z = torch.as_tensor(logits, dtype=torch.float64).reshape(-1)
    y = torch.as_tensor(targets, dtype=torch.float64).reshape(-1)
    if z.shape != y.shape:
        raise ValueError("logits and targets must have the same shape")
    keep = torch.isfinite(z) & torch.isfinite(y) & (y >= 0)
    if masks is not None:
        m = torch.as_tensor(masks).reshape(-1)
        if m.shape != z.shape:
            raise ValueError("masks must have the same shape as logits")
        keep &= m.bool()
    z, y = z[keep], y[keep]
    if z.numel() == 0:
        raise ValueError("no active logits for calibration")

    log_a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_a, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        a = log_a.exp()
        loss = F.binary_cross_entropy_with_logits(a * z + b, y)
        # Tiny L2 regularization prevents divergence on small separable batches.
        total = loss + 1e-6 * (log_a.square() + b.square())
        total.backward()
        return total

    opt.step(closure)
    a_val = float(log_a.detach().exp().item())
    b_val = float(b.detach().item())
    if threshold != 0.5:
        b_val -= math.log(threshold / (1.0 - threshold))
    if not (math.isfinite(a_val) and math.isfinite(b_val) and a_val > 0):
        raise ValueError("non-finite calibration parameters")
    return {"a": round(a_val, 6), "b": round(b_val, 6)}
