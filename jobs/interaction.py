"""Prepare inputs for the interaction scorer and its reviewer."""
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from interaction_synthetic import synthetic_stage
from interaction_teacher import examples
from strict_prepare import foundation_dir, training_dir
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.common.sampling import reserve_for_gate
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import chunks
from ror_set_point.inference.set_model import calibrate


FAST_ROOT = os.environ.get("FAST_ROOT", "/fast")
STAGE1 = f"{FAST_ROOT}/training_data/set_data/stage1.jsonl.gz"


def _root_path(root=None):
    return Path(os.environ.get("FAST_ROOT", FAST_ROOT)) if root is None else Path(root)


def teacher_rows(table, folder, *, with_texts=False, with_all=False, stage1=None, require_held_out=True):
    stage1_path = STAGE1 if stage1 is None else str(stage1)
    meta = json.loads((folder / "manifest.json").read_text())
    if ((require_held_out and not meta.get("held_out")) or meta["stage1"] != sha256(stage1_path)
            or meta["threshold"] != .5 or any(meta[k] != table.key[k] for k in ("weights", "records"))):
        raise ValueError("teacher probabilities do not match training inputs")
    parts, targets, held, strings = [], [], [], []
    for i, texts in enumerate(chunks(examples(stage1_path, meta["rows"]), 10000)):
        data = load_file(str(folder / f"{i:04d}.safetensors"), device=str(table.device))
        texts = [s for s, keep in zip(texts, data["keep"].tolist(), strict=True) if keep]
        if not texts:
            continue
        if data["index"].shape != (len(texts), 42) or data["prob"].shape != data["index"].shape:
            raise ValueError("misaligned teacher data")
        saved = (data["index"].long(), data["lex"].long())
        parts.append(table.prepare(texts, saved=saved))
        prob = data["prob"]
        if "masked" in data:
            prob = torch.where(data["masked"].bool(), torch.full_like(prob, -1.0), prob)
        targets.append(prob)
        if with_texts or with_all:
            strings.extend(texts)
        held.extend(map(reserve_for_gate, texts))
        print("Prepared", len(held), "teacher rows")
    if len(held) != meta["rows"] - meta["dropped"]:
        raise ValueError("teacher count mismatch")
    y = torch.cat(targets)
    batch = type(parts[0]).join(parts)
    if with_all:
        return strings, batch, y, y, torch.tensor(held, device=y.device)
    if with_texts:
        return strings, batch, y
    return batch, y, y, torch.tensor(held, device=y.device)


def labelled_rows(table, pool, timing, *, held_out, with_texts=False, with_all=False, root=None):
    """Align human labels with scores from the set model that held out each training string."""
    base = _root_path(root)
    td = training_dir(base)
    skip = {k for s in timing if (k := text_key(s))}
    rows = [r for r in read_jsonl(str(td / "set_data/stage2.jsonl.gz"))
            if not ((k := text_key(r["s"])) and k in skip)]
    texts = [r["s"] for r in rows]
    x = table.prepare(texts, pool)
    cfg_path = foundation_dir(base, "set_model") / "set_model_config.json"
    with open(str(cfg_path)) as f:
        cal = json.load(f)["calibration"]
    oof_path = td / "set_model/oof.jsonl.gz"
    if not oof_path.is_file() and (base / "set_model/oof.jsonl.gz").is_file():
        oof_path = base / "set_model/oof.jsonl.gz"
    oof = {r["k"]: r for r in read_jsonl(str(oof_path))}
    y, teachers = [], []
    ids = table.m.retriever.ids
    for r, ix in zip(rows, x.index.tolist(), strict=True):
        gold = dict(zip(r["c"], r["y"], strict=True))
        teacher = oof[r["k"]]
        if teacher["c"] != r.get("c_raw", r["c"]):
            raise ValueError("OOF candidates do not match training data")
        soft = {a: calibrate(z, cal["a"], cal["b"]) for a, z in zip(teacher["c"], teacher["z"], strict=True)}
        # Mask held-out OOF positives (-1.0) so gate_data skips them instead of seeing false 0.0 disagreements.
        blocked = {a for a, v in soft.items() if a in held_out and v >= .5}
        soft = {a: v for a, v in soft.items() if a not in blocked}
        c = [ids[i] if i >= 0 else None for i in ix]
        y.append([gold.get(a, 0.) for a in c])
        teachers.append([-1. if a in blocked else soft.get(a, gold.get(a, 0.)) for a in c])
    gold_t = torch.tensor(y, device=table.device)
    teacher = torch.tensor(teachers, device=table.device)
    target = torch.where(teacher >= 0, .75 * gold_t + .25 * teacher, gold_t)
    if with_all:
        held = torch.tensor(list(map(reserve_for_gate, texts)), device=table.device)
        return texts, x, target, teacher, held
    if with_texts:
        return texts, x, target
    held = torch.tensor(list(map(reserve_for_gate, texts)), device=table.device)
    return x, target, teacher, held


def mixed_stage(table, pool, timing, labels, *, stage1=None, require_held_out=True, with_parts=False):
    """Shuffle synthetic examples together with the teacher data, preserving NIL and hard negatives."""
    stage1_path = STAGE1 if stage1 is None else str(stage1)
    if with_parts:
        t_texts, x, y, _, reserved = teacher_rows(
            table, labels, with_all=True, stage1=stage1_path, require_held_out=require_held_out,
        )
        s_texts, a, b, _, mask = synthetic_stage(table, pool, stage1_path, timing, with_all=True)
        n_teacher = len(y)
        print("Teacher and synthetic rows", n_teacher, len(b))
        joined = type(x).join([x, a])
        target = torch.cat([y, b])
        res = torch.cat([reserved, mask])
        del x, a, y, b, reserved, mask
        return (joined, target, target, res), t_texts, s_texts, n_teacher
    x, y, _, reserved = teacher_rows(table, labels, stage1=stage1_path, require_held_out=require_held_out)
    a, b, _, mask = synthetic_stage(table, pool, stage1_path, timing)
    print("Teacher and synthetic rows", len(y), len(b))
    target = torch.cat([y, b])
    return type(x).join([x, a]), target, target, torch.cat([reserved, mask])
