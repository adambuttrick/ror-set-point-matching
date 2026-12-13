import copy
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.inference.set_model import Packer, SetModel, flash_attn_available
from ror_set_point.training.set_model.packed import train_packed


class Tokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, strings, **kw):
        return {"input_ids": [[ord(c) - 94 for c in s] for s in strings]}


class Encoder(torch.nn.Module):
    config = SimpleNamespace(hidden_size=8)
    layers = ()

    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(32, 8)
        self.final_norm = torch.nn.Identity()

    def embeddings(self, input_ids):
        return self.emb(input_ids)


ROWS = [{"s": "x", "c": ["a", "b", "c"], "y": [1.0, 0.0, 0.4], "m": [1, 0, 1]},
        {"s": "yy", "c": ["b"], "y": [0.0]},
        {"s": "z", "c": ["c"], "y": [1.0], "m": [0]}]


def packer():
    return Packer(Tokenizer(), {"a": "a", "b": "b", "c": "c"}, 8, 8, 32)


def test_packed_step_matches_unmasked_candidates():
    model = SetModel(Encoder())
    ref = copy.deepcopy(model)
    opt = torch.optim.AdamW(ref.parameters(), lr=1e-3)
    # Each candidate has a single token. The unmasked candidates are a, c and b in that order.
    logits = ref.head(ref.enc.embeddings(torch.tensor([3, 5, 4]))).flatten()
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1., 0.4, 0.])).backward()
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
    opt.step()
    stats = train_packed(model, packer(), ROWS, epochs=1, lr=1e-3, seed=1)
    assert stats["steps"] == 1
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p, q)


def test_shared_lengths_bound_packed_batches_without_changing_tokens():
    model = SetModel(Encoder())
    # The two active rows normally fit together. The paired batch plan reserves more space.
    opts = dict(epochs=1, lr=1e-3, batch_tokens=16)
    assert train_packed(copy.deepcopy(model), packer(), ROWS, **opts)["steps"] == 1
    assert train_packed(model, packer(), ROWS, batch_lengths=[10, 10], **opts)["steps"] == 2
    for bad in ([10], [10, 2], [10, float("nan")]):
        with pytest.raises(ValueError, match="batch lengths"):
            train_packed(model, packer(), ROWS, batch_lengths=bad, **opts)


def test_packed_head_stays_float_under_autocast():
    model, pk = SetModel(Encoder()), packer()
    *args, longest = pk.pack(pk.plan([("x", ["a", "b"])]), [0])
    tensors = [torch.from_numpy(x) for x in args]
    expected = model.forward_packed(*tensors, longest)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.forward_packed(*tensors, longest)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packed_epochs_skip_fully_masked_rows_and_reject_misaligned_targets():
    model = SetModel(Encoder()).bfloat16()
    stats = train_packed(model, packer(), ROWS, epochs=2, batch_tokens=10, lr=1e-3)
    assert stats["steps"] == 4
    assert all(p.dtype == torch.float32 for p in model.parameters())
    with pytest.raises(ValueError, match="mask"):
        train_packed(model, packer(), [dict(ROWS[0], m=[1])], epochs=1, lr=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not flash_attn_available(),
                    reason="needs bf16 CUDA and flash-attention 2")
def test_modernbert_flash_training():
    from transformers import ModernBertConfig, ModernBertModel
    cfg = ModernBertConfig(vocab_size=32, pad_token_id=0, hidden_size=64, intermediate_size=128,
                           num_hidden_layers=2, num_attention_heads=1, reference_compile=False,
                           attn_implementation="flash_attention_2")
    model = SetModel(ModernBertModel(cfg)).cuda()
    qkv = model.enc.layers[0].attn.Wqkv.weight
    before = qkv.detach().clone()
    train_packed(model, packer(), ROWS, epochs=1, lr=1e-3)
    assert torch.isfinite(qkv).all() and not torch.equal(qkv, before)


def test_forward_packed_sliced_head_matches_full_fp32_on_bfloat16():
    torch.manual_seed(0)
    n_tokens, hidden, n_cands = 20000, 64, 50
    hidden_bf16 = torch.randn(n_tokens, hidden, dtype=torch.bfloat16)

    class LargeBf16SetModel(SetModel):
        def encode_packed(self, ids, cu_seqlens, max_seqlen):
            return hidden_bf16

    enc = SimpleNamespace(config=SimpleNamespace(hidden_size=hidden))
    model = LargeBf16SetModel(enc).eval()
    ids = torch.zeros(n_tokens, dtype=torch.int32)
    cand = torch.arange(n_tokens, dtype=torch.int32) % (n_cands + 1)
    cnt = torch.tensor([(cand == i).sum().item() for i in range(n_cands)], dtype=torch.float32).clamp_min(1.0)
    cu = torch.tensor([0, n_tokens], dtype=torch.int32)

    t_full = hidden_bf16.float() @ model.head.weight[0].float()
    want = torch.zeros(n_cands + 1, dtype=torch.float32).index_add_(0, cand.long(), t_full)[:-1] / cnt + model.head.bias.float()
    got = model.forward_packed(ids, cand, cnt, cu, n_tokens)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got_ac = model.forward_packed(ids, cand, cnt, cu, n_tokens)
    torch.testing.assert_close(got_ac, want, rtol=1e-6, atol=1e-6)


def test_train_packed_respects_max_steps():
    model = SetModel(Encoder())
    before = model.head.weight.detach().clone()
    stats = train_packed(model, packer(), ROWS, epochs=2, batch_tokens=10, lr=1e-3, max_steps=1)
    assert stats["steps"] == 1
    assert not torch.equal(model.head.weight, before)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with pytest.raises(ValueError, match="max_steps"):
        train_packed(model, packer(), ROWS, epochs=1, batch_tokens=10, lr=1e-3, max_steps=-1)


@pytest.mark.parametrize("no_packed", [False, True])
def test_train_main_packed_dispatch(tmp_path, monkeypatch, no_packed):
    import contextlib
    import json
    import sys
    import transformers
    from ror_set_point.common.io import write_jsonl, write_manifest
    from ror_set_point.training.set_model import train as train_mod

    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(str(data / "records.jsonl.gz"), [{"ror_id": k, "text": k} for k in ("a", "b", "c")])
    write_jsonl(str(data / "stage1.jsonl.gz"), [{"s": "x", "c": ["a", "b"], "y": [1.0, 0.0]}])
    write_jsonl(str(data / "stage2.jsonl.gz"), [
        {"k": "k0", "s": "x", "c": ["a", "b"], "y": [1.0, 0.0], "fold": 0},
        {"k": "k1", "s": "y", "c": ["b", "c"], "y": [0.0, 1.0], "fold": 1},
    ])
    write_jsonl(str(data / "eval.jsonl.gz"), [{"set": "ev", "k": "e0", "s": "x", "c": ["a", "b"]}])
    write_manifest(str(data), folds=2)

    seen = {"attn": None, "packed_train": [], "padded_train": 0, "packed_scores": [], "padded_scores": 0}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = Encoder()
            self.head = torch.nn.Linear(8, 1)

        def to(self, *args, **kw):
            return self

    def fake_load_encoder(base, rev=None, attn_implementation=None, **kw):
        seen["attn"] = attn_implementation
        return Encoder()

    def fake_train_packed(model, pk, rows, **kw):
        seen["packed_train"].append(kw)
        return {"steps": 1, "seconds": 0}

    def fake_train(model, pk, rows, *args, **kw):
        seen["padded_train"] += 1
        return {"steps": 1, "seconds": 0}

    def fake_packed_scores(model, pk, items, dev, batch_tokens=65536):
        seen["packed_scores"].append(batch_tokens)
        return [[1.0] * len(c) for _, c in items]

    def fake_scores(model, pk, items, dev, batch_size=32):
        seen["padded_scores"] += 1
        return [[1.0] * len(c) for _, c in items]

    monkeypatch.setattr(train_mod, "flash_attn_available", lambda: True)
    monkeypatch.setattr(train_mod, "load_encoder", fake_load_encoder)
    monkeypatch.setattr(train_mod, "SetModel", lambda enc: FakeModel())
    monkeypatch.setattr(train_mod, "train_packed", fake_train_packed)
    monkeypatch.setattr(train_mod, "train", fake_train)
    monkeypatch.setattr(train_mod, "packed_scores", fake_packed_scores)
    monkeypatch.setattr(train_mod, "scores", fake_scores)
    monkeypatch.setattr(train_mod, "save", lambda *args, **kw: None)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        classmethod(lambda cls, *args, **kw: SimpleNamespace(model_type="modernbert")))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *args, **kw: Tokenizer()))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "MockGPU")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kw: contextlib.nullcontext())

    out = tmp_path / ("out_nopacked" if no_packed else "out_packed")
    argv = [
        "train", "--data", str(data), "--out", str(out), "--base", "mock-modernbert",
        "--device", "cuda", "--steps1", "4", "--batch-tokens", "4096",
    ]
    if no_packed:
        argv.append("--no-packed")
    monkeypatch.setattr(sys, "argv", argv)
    train_mod.main()

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if no_packed:
        assert summary["packed"] is False
        assert seen["attn"] is None
        assert seen["packed_train"] == [] and seen["padded_train"] == 4
        assert seen["packed_scores"] == [] and seen["padded_scores"] == 3
    else:
        assert summary["packed"] is True
        assert seen["attn"] == "flash_attention_2"
        assert len(seen["packed_train"]) == 4 and seen["padded_train"] == 0
        assert [c["batch_tokens"] for c in seen["packed_train"]] == [4096] * 4
        assert [c["max_steps"] for c in seen["packed_train"]] == [4, 1, 1, 1]
        assert seen["packed_scores"] == [65536, 65536, 65536] and seen["padded_scores"] == 0
