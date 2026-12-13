"""Train and restore a second-pass mmBERT scorer for interaction-ranked shortlists."""
from copy import copy, deepcopy
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ror_set_point.common.io import sha256


LAYERS = {13: (0, 1, 2, 3, 4, 5, 9, 10, 11, 18, 19, 20, 21), 22: tuple(range(22))}


def _copy_reviewer(teacher, depth, compile):
    if depth not in LAYERS or len(teacher.model.enc.layers) != 22:
        raise ValueError("reviewer requires a 22-layer teacher and depth 13 or 22")
    student = copy(teacher)  # Reuse the same tokenized records and input limits.
    student.cfg = deepcopy(teacher.cfg)
    student.cfg["calibration"] = {"a": 1., "b": 0.}
    student.model = deepcopy(teacher.model)
    enc = student.model.enc
    enc.layers = nn.ModuleList(enc.layers[i] for i in LAYERS[depth])
    enc.config.num_hidden_layers = depth
    for module in (enc, enc.embeddings, *enc.layers):
        if hasattr(module, "config"):
            module.config.reference_compile = compile
    student.model.requires_grad_(True)
    enc.embeddings.requires_grad_(False)
    student.model.head.float()
    return student


def new_reviewer(teacher, depth=22):
    """Return an independent SetMatcher for fp32 training with the teacher's frozen embeddings."""
    student = _copy_reviewer(teacher, depth, False)
    student.model.float().train()
    return student


def _metadata(folder, scorer_path, depth):
    folder = Path(folder)
    key = {"schema": "mmbert-reviewer-v1", "depth": str(depth), "scorer": sha256(scorer_path),
           "encoder": sha256(folder / "model.safetensors"), "head": sha256(folder / "head.safetensors")}
    for name in ("config.json", "set_model_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json"):
        if (folder / name).is_file():
            key[name] = sha256(folder / name)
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
def load_reviewer(teacher, path, folder, scorer_path):
    """Check the teacher, shortlist scorer and weights before returning an inference SetMatcher."""
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("depth") not in ("13", "22"):
            raise ValueError("invalid reviewer checkpoint depth")
        depth = int(meta["depth"])
        if meta != _metadata(folder, scorer_path, depth):
            raise ValueError("incompatible reviewer checkpoint")
        student = _copy_reviewer(teacher, depth, getattr(teacher.model.enc.config, "reference_compile", False))
        params = {name: p for name, p in student.model.named_parameters() if p.requires_grad}
        if params.keys() != set(f.keys()):
            raise ValueError("reviewer weights do not match encoder depth and head")
        for name, p in params.items():
            value = f.get_tensor(name)
            if value.shape != p.shape or value.dtype != _dtype(name):
                raise ValueError(f"unexpected shape or dtype for {name}")
            p.copy_(value)
    student.model.eval()
    return student
