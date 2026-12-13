"""Prepare inputs for the interaction scorer and its reviewer."""
import json

import torch
from safetensors.torch import load_file

from interaction_synthetic import synthetic_stage
from interaction_teacher import examples
from ror_set_point.common.io import read_jsonl, sha256
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import chunks
from ror_set_point.inference.set_model import calibrate
from ror_set_point.training.interaction import reserve_for_gate


STAGE1 = "/fast/training_data/set_data/stage1.jsonl.gz"


def teacher_rows(table, folder, *, with_texts=False):
    meta = json.loads((folder / "manifest.json").read_text())
    if (not meta.get("held_out") or meta["stage1"] != sha256(STAGE1) or meta["threshold"] != .5
            or any(meta[k] != table.key[k] for k in ("weights", "records"))):
        raise ValueError("teacher probabilities do not match training inputs")
    parts, targets, held, strings = [], [], [], []
    for i, texts in enumerate(chunks(examples(STAGE1, meta["rows"]), 10000)):
        data = load_file(str(folder / f"{i:04d}.safetensors"), device=str(table.device))
        texts = [s for s, keep in zip(texts, data["keep"].tolist(), strict=True) if keep]
        if not texts:
            continue
        if data["index"].shape != (len(texts), 42) or data["prob"].shape != data["index"].shape:
            raise ValueError("misaligned teacher data")
        saved = (data["index"].long(), data["lex"].long())
        parts.append(table.prepare(texts, saved=saved))
        targets.append(data["prob"])
        if with_texts:
            strings.extend(texts)
        held.extend(map(reserve_for_gate, texts))
        print("Prepared", len(held), "teacher rows")
    if len(held) != meta["rows"] - meta["dropped"]:
        raise ValueError("teacher count mismatch")
    y = torch.cat(targets)
    batch = type(parts[0]).join(parts)
    if with_texts:
        return strings, batch, y
    return batch, y, y, torch.tensor(held, device=y.device)


def labelled_rows(table, pool, timing, *, held_out, with_texts=False):
    """Align human labels with scores from the set model that held out each training string."""
    skip = set(map(text_key, timing))
    rows = [r for r in read_jsonl("/fast/training_data/set_data/stage2.jsonl.gz") if text_key(r["s"]) not in skip]
    texts = [r["s"] for r in rows]
    x = table.prepare(texts, pool)
    with open("/fast/set_model/set_model_config.json") as f:
        cal = json.load(f)["calibration"]
    oof = {r["k"]: r for r in read_jsonl("/fast/training_data/set_model/oof.jsonl.gz")}
    y, teachers = [], []
    ids = table.m.retriever.ids
    for r, ix in zip(rows, x.index.tolist(), strict=True):
        gold = dict(zip(r["c"], r["y"], strict=True))
        teacher = oof[r["k"]]
        if teacher["c"] != r.get("c_raw", r["c"]):
            raise ValueError("OOF candidates do not match training data")
        soft = {a: calibrate(z, cal["a"], cal["b"]) for a, z in zip(teacher["c"], teacher["z"], strict=True)}
        # Never use a prediction of a held-out positive as a training label.
        soft = {a: v for a, v in soft.items() if not (a in held_out and v >= .5)}
        c = [ids[i] if i >= 0 else None for i in ix]
        y.append([gold.get(a, 0.) for a in c])
        teachers.append([soft.get(a, gold.get(a, 0.)) for a in c])
    teacher = torch.tensor(teachers, device=table.device)
    target = .75 * torch.tensor(y, device=table.device) + .25 * teacher
    if with_texts:
        return texts, x, target
    held = torch.tensor(list(map(reserve_for_gate, texts)), device=table.device)
    return x, target, teacher, held


def mixed_stage(table, pool, timing, labels):
    """Shuffle synthetic examples together with the teacher data, preserving NIL and hard negatives."""
    x, y, _, reserved = teacher_rows(table, labels)
    a, b, _, mask = synthetic_stage(table, pool, STAGE1, timing)
    print("Teacher and synthetic rows", len(y), len(b))
    target = torch.cat([y, b])
    return type(x).join([x, a]), target, target, torch.cat([reserved, mask])
