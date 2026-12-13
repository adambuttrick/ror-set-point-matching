"""Train and restore a second-pass mmBERT scorer for interaction-ranked shortlists."""
from copy import copy, deepcopy
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = {22: tuple(range(22))}


def _prepare_reviewer(teacher, depth, compile, *, copy_teacher):
    if depth not in LAYERS or len(teacher.model.enc.layers) != 22:
        raise ValueError("reviewer requires a 22-layer teacher and depth 22")
    if copy_teacher:
        student = copy(teacher)  # Reuse the same tokenized records and input limits.
        student.cfg = deepcopy(teacher.cfg)
        student.model = deepcopy(teacher.model)
    else:
        student = teacher
        student.cfg = deepcopy(teacher.cfg)
    student.cfg["calibration"] = {"a": 1., "b": 0.}
    enc = student.model.enc
    enc.config.num_hidden_layers = depth
    for module in (enc, enc.embeddings, *enc.layers):
        if hasattr(module, "config"):
            module.config.reference_compile = compile
    student.model.head.float()
    return student


def new_reviewer(teacher, depth=22):
    """Return an independent SetMatcher for fp32 training with the teacher's frozen embeddings."""
    student = _prepare_reviewer(teacher, depth, False, copy_teacher=True)
    student.model.requires_grad_(True)
    student.model.enc.embeddings.requires_grad_(False)
    student.model.float().train()
    return student


def _sha(path, file_hashes=None):
    from ror_set_point.common.io import sha256
    key = os.fspath(path)
    if file_hashes and key in file_hashes:
        return file_hashes[key]
    return sha256(path)


def _metadata(folder, scorer_path, depth=22, *, file_hashes=None):
    if depth not in LAYERS:
        raise ValueError("reviewer requires depth 22")
    folder = Path(folder)
    key = {"schema": "mmbert-reviewer-v1", "depth": str(depth), "scorer": _sha(scorer_path, file_hashes),
           "encoder": _sha(folder / "model.safetensors", file_hashes),
           "head": _sha(folder / "head.safetensors", file_hashes)}
    for name in ("config.json", "set_model_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json"):
        if (folder / name).is_file():
            key[name] = _sha(folder / name, file_hashes)
    return key


def _dtype(name):
    return torch.bfloat16 if name.startswith("enc.") else torch.float32


def save_reviewer(student, path, folder, scorer_path):
    """Store only the trained parameters. The released checkpoint supplies the embeddings."""
    key = _metadata(folder, scorer_path, len(student.model.enc.layers))
    weights = {name: p.detach().to(device="cpu", dtype=_dtype(name)).contiguous()
               for name, p in student.model.named_parameters() if p.requires_grad}
    save_file(weights, path, metadata=key)


@torch.no_grad()
def load_reviewer(teacher, path, folder, scorer_path, *, copy_teacher=True, file_hashes=None):
    """Check the teacher, shortlist scorer and weights before returning an inference SetMatcher."""
    if len(teacher.model.enc.layers) != 22:
        raise ValueError("reviewer requires a 22-layer teacher and depth 22")
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("depth") != "22":
            raise ValueError("invalid reviewer checkpoint depth")
        if meta != _metadata(folder, scorer_path, 22, file_hashes=file_hashes):
            raise ValueError("incompatible reviewer checkpoint")
        # Validate keys, shapes, and dtypes before mutating teacher in place.
        expected = {name: p for name, p in teacher.model.named_parameters() if not name.startswith("enc.embeddings.")}
        if expected.keys() != set(f.keys()):
            raise ValueError("reviewer weights do not match encoder depth and head")
        loaded = {}
        for name, p in expected.items():
            value = f.get_tensor(name)
            if value.shape != p.shape or value.dtype != _dtype(name):
                raise ValueError(f"unexpected shape or dtype for {name}")
            loaded[name] = value
    student = _prepare_reviewer(
        teacher, 22, getattr(teacher.model.enc.config, "reference_compile", False), copy_teacher=copy_teacher
    )
    for name, value in loaded.items():
        student.model.get_parameter(name).copy_(value)
    student.model.requires_grad_(False)
    student.model.eval()
    return student
