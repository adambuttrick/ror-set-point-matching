from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ror_set_point.common.io import sha256
from ror_set_point.inference.reviewer import load_reviewer, new_reviewer, save_reviewer


@pytest.fixture
def teacher():
    enc = nn.Module()
    enc.config = SimpleNamespace(reference_compile=True, num_hidden_layers=22)
    enc.embeddings = nn.Embedding(8, 4)
    enc.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(22))
    enc.final_norm = nn.LayerNorm(4)
    for i, layer in enumerate(enc.layers):
        layer.config = enc.config
        nn.init.constant_(layer.bias, i)
    model = nn.Module()
    model.enc = enc.bfloat16()
    model.head = nn.Linear(4, 1)
    cfg = {"threshold": .5, "calibration": {"a": .8, "b": -.1}}
    return SimpleNamespace(model=model.eval().requires_grad_(False), cfg=cfg, packer=object(), packed=True)


@pytest.fixture
def files(tmp_path):
    for name in ("model.safetensors", "head.safetensors", "scorer.safetensors", "tokenizer.json"):
        (tmp_path / name).write_bytes(name.encode())
    return tmp_path / "reviewer.safetensors", tmp_path, tmp_path / "scorer.safetensors"


def test_reviewer_round_trip_preserves_teacher_and_frozen_embeddings(teacher, files):
    before = {k: p.clone() for k, p in teacher.model.named_parameters()}
    student = new_reviewer(teacher, 22)
    assert student.model.training and student.packer is teacher.packer
    assert student.cfg["calibration"] == {"a": 1., "b": 0.}
    enc = student.model.enc
    assert enc.config.num_hidden_layers == len(enc.layers) == 22
    assert not enc.config.reference_compile and not any(layer.config.reference_compile for layer in enc.layers)
    assert [layer.bias[0].item() for layer in enc.layers] == list(range(22))
    with torch.no_grad():
        for name, p in student.model.named_parameters():
            assert p.requires_grad == (not name.startswith("enc.embeddings."))
            assert p.dtype == torch.float32
            if p.requires_grad:
                p.add_(.12345)
    save_reviewer(student, *files)
    with safe_open(files[0], framework="pt") as f:
        assert set(f.keys()) == {k for k, p in student.model.named_parameters() if p.requires_grad}
        assert f.metadata()["depth"] == "22"
        assert f.get_tensor("head.weight").dtype == torch.float32
        assert f.get_tensor("enc.layers.0.weight").dtype == torch.bfloat16
    restored = load_reviewer(teacher, *files)
    assert restored.packed and not restored.model.training and restored.packer is teacher.packer
    assert restored.model.enc.config.reference_compile and restored.cfg == student.cfg
    assert not any(p.requires_grad for p in restored.model.parameters())
    for name, p in restored.model.named_parameters():
        torch.testing.assert_close(p, student.model.get_parameter(name).to(p.dtype))
        assert p.data_ptr() != teacher.model.get_parameter(name).data_ptr()
    assert teacher.model.enc.config.reference_compile and teacher.model.enc.config.num_hidden_layers == 22
    assert not teacher.model.training and teacher.cfg["calibration"] == {"a": .8, "b": -.1}
    torch.testing.assert_close(before, dict(teacher.model.named_parameters()))


def test_load_reviewer_in_place_reuses_teacher_model_and_disables_grad(teacher, files):
    student = new_reviewer(teacher)
    with torch.no_grad():
        student.model.head.bias.fill_(3.25)
    save_reviewer(student, *files)
    teacher_model = teacher.model
    ptr = teacher_model.enc.layers[0].weight.data_ptr()
    pre_hashes = {str(files[1] / name): sha256(files[1] / name)
                  for name in ("model.safetensors", "head.safetensors", "scorer.safetensors", "tokenizer.json")}
    restored = load_reviewer(teacher, *files, copy_teacher=False, file_hashes=pre_hashes)
    assert restored is teacher and restored.model is teacher_model
    assert restored.model.enc.layers[0].weight.data_ptr() == ptr
    assert not any(p.requires_grad for p in restored.model.parameters())
    assert restored.model.head.bias.item() == pytest.approx(3.25)
    assert restored.cfg["calibration"] == {"a": 1., "b": 0.}


@pytest.mark.parametrize("file", ["model.safetensors", "head.safetensors", "scorer.safetensors", "tokenizer.json"])
def test_reviewer_rejects_changed_dependencies(teacher, files, file):
    save_reviewer(new_reviewer(teacher), *files)
    (files[1] / file).write_bytes(b"changed")
    with pytest.raises(ValueError, match="incompatible"):
        load_reviewer(teacher, *files)


def test_reviewer_rejects_invalid_depth_schema_and_parameters(teacher, files):
    for bad_depth in (7, 13):
        with pytest.raises(ValueError, match="depth"):
            new_reviewer(teacher, bad_depth)
    save_reviewer(new_reviewer(teacher, 22), *files)
    with safe_open(files[0], framework="pt") as f:
        meta = f.metadata()
        weights = {k: f.get_tensor(k).clone() for k in f.keys()}
    before = {k: p.clone() for k, p in teacher.model.named_parameters()}
    for metadata, params, error in [
        ({}, weights, "depth"),
        (dict(meta, depth="13"), weights, "depth"),
        (dict(meta, schema="unknown"), weights, "incompatible"),
        (meta, dict(weights, extra=torch.zeros(1)), "weights"),
        (meta, weights | {"head.bias": torch.zeros(2)}, "shape"),
        (meta, weights | {"head.bias": torch.zeros(1).half()}, "dtype"),
    ]:
        save_file(params, files[0], metadata=metadata)
        with pytest.raises(ValueError, match=error):
            load_reviewer(teacher, *files, copy_teacher=False)
    torch.testing.assert_close(before, dict(teacher.model.named_parameters()))
