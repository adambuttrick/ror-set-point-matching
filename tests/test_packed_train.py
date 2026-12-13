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
