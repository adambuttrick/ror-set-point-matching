"""Fine-tune a ModernBERT set model on packed, unpadded batches with flash-attention 2."""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ror_set_point.inference.set_model import ranges, token_batches


def train_packed(model, packer, rows, *, epochs, lr, batch_tokens=8192, seed=1363, batch_lengths=None,
                 max_steps=None, log=None, tag=None, log_every=100):
    """Update model in place using the loss and learning-rate schedule of train.py.

    rows have s, c, y and optionally m (zero excludes a candidate from the loss).
    The encoder must support SetModel.forward_packed and already be on the target device.
    For paired experiments, batch_lengths can reserve the larger of two aligned sequence
    lengths per active row, keeping batch boundaries and learning-rate schedules identical.
    """
    start = time.perf_counter()
    if epochs < 1 or batch_tokens < 1:
        raise ValueError("epochs and batch_tokens must be positive")
    if max_steps is not None and max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    for r in rows:
        if len(r["c"]) != len(r["y"]) or ("m" in r and len(r["m"]) != len(r["c"])):
            raise ValueError("each candidate needs one target and, if present, one mask value")
    rows = [r for r in rows if r["c"] and ("m" not in r or any(r["m"]))]
    if not rows:
        raise ValueError("no unmasked candidates to train on")
    plan = packer.plan([(r["s"], r["c"]) for r in rows])
    targets = np.array([y for r in rows for y in r["y"]], dtype=np.float32)
    mask = np.array([m for r in rows for m in r.get("m", [1] * len(r["c"]))], dtype=bool)
    lengths = plan.length.tolist()
    if batch_lengths is not None:
        if len(batch_lengths) != len(rows) or any(type(n) is not int or n < size
                                                   for n, size in zip(batch_lengths, lengths)):
            raise ValueError("batch lengths must cover every active sequence")
        lengths = batch_lengths
    order = list(range(len(rows)))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    batches = []
    for _ in range(epochs):
        rng.shuffle(order)
        batches.extend(token_batches(lengths, order, batch_tokens))
    if max_steps is not None:
        batches = batches[:max_steps]

    model.float().train()
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=cuda)
    total = len(batches)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, (total - s) / max(1, total - warm)))

    def tensor(x):
        t = torch.from_numpy(x)
        return t.pin_memory().to(device, non_blocking=True) if cuda else t.to(device)

    use_slots = hasattr(packer, "_to_device")
    emit = log if log is not None else lambda msg: print(msg, flush=True)
    prefix = f"{tag} " if tag else ""
    running = torch.zeros((), device=device)
    last = 0
    for step, sel in enumerate(batches, 1):
        ids, cand, cnt, cu, longest = packer.pack(plan, sel)
        # Flatten labels in exactly the same order as pack(). Select on the CPU to avoid
        # a CUDA synchronization for boolean indexing and keep masked candidates in the context.
        ci = ranges(plan.first[sel], plan.n[sel])
        keep = np.flatnonzero(mask[ci])
        if use_slots:
            ids, cand, cnt, cu, y, idx = packer._to_device(
                (ids, cand, cnt, cu, targets[ci[keep]], keep), device, step
            )
        else:
            ids, cand, cnt, cu, y, idx = (tensor(x) for x in (ids, cand, cnt, cu, targets[ci[keep]], keep))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cuda):
            z = model.forward_packed(ids, cand, cnt, cu, longest)
        loss = F.binary_cross_entropy_with_logits(z.index_select(0, idx), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.detach()
        if step % log_every == 0 or step == total:
            mean = running.item() / (step - last)
            emit(f"{prefix}step {step}/{total} loss {mean:.4f} lr {sched.get_last_lr()[0]:.2e} "
                 f"{(time.perf_counter() - start) / step:.3f} s/step")
            running.zero_()
            last = step
    opt.zero_grad(set_to_none=True)
    return {"steps": total, "seconds": round(time.perf_counter() - start, 2)}
