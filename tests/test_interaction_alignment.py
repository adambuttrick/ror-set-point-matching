from types import SimpleNamespace

import pytest
import torch

from ror_set_point.inference.interaction import _quantize_int8
from ror_set_point.inference.interaction_alignment import AlignedInputs, TokenAlignment, alignment_columns


def inputs(t=4, s=3):
    torch.manual_seed(17)
    index = torch.arange(11).repeat(3, 1)
    index[:, -1] = -1
    index[2] = -1
    f = torch.zeros(3, 11, 60)
    f[..., 1] = torch.arange(11)
    f[:, 8:, 1] = 32
    f[..., 3] = 10
    # The best lexical hit already ranks in the dense top six.
    f[0, [2, 9, 8, 7], 3] = torch.arange(4.)
    f[index < 0] = 0
    ids = torch.full((3, t), -1, dtype=torch.int32)
    ids[0, :min(3, t)] = torch.arange(1, 1 + min(3, t), dtype=torch.int32)
    ids[2, :min(2, t)] = torch.arange(1, 1 + min(2, t), dtype=torch.int32)
    batch = AlignedInputs(index, torch.zeros(3, 4, 768), f, torch.randn(3, t, 768), ids)
    records = torch.full((10, s), -1, dtype=torch.int32)
    records[0, :min(2, s)] = torch.tensor([1, 2][:s], dtype=torch.int32)
    records[1, :min(2, s)] = torch.tensor([1, 3][:s], dtype=torch.int32)
    for i in range(3, 10):
        records[i, :min(2, s)] = torch.tensor([i, 4][:s], dtype=torch.int32)
    table = SimpleNamespace(tokens=torch.randn(10, s, 768), ids=records, idf=torch.arange(1., 11.))
    return batch, table


def test_alignment_prefers_six_dense_and_two_remaining_lexical_then_fills_from_dense():
    batch, _ = inputs()
    cols = alignment_columns(batch)
    assert cols[0].tolist() == [0, 1, 2, 3, 4, 5, 9, 8]
    assert cols[1].tolist() == list(range(8))
    batch.features[1, 9, 3] = 0
    assert alignment_columns(batch)[1].tolist() == [0, 1, 2, 3, 4, 5, 9, 6]


def test_configurable_alignment_columns_and_all_columns_fast_path():
    batch, table = inputs()
    cols_all = alignment_columns(batch, k=16, dense_k=10)
    assert cols_all[0].tolist() == list(range(11))
    model = TokenAlignment(align_k=16, align_dense_k=10).eval()
    evidence = model(batch, table)
    assert evidence.shape == (3, 11, 256) and evidence.isfinite().all()
    # Every valid non-empty record (0, 1, 3..9) gets evidence when align_k >= C.
    assert evidence[0].any(-1).nonzero().flatten().tolist() == [0, 1, 3, 4, 5, 6, 7, 8, 9]
    assert not evidence[1:].any()


@torch.no_grad()
def test_alignment_scatter_padding_and_cached_projection_are_permutation_equivariant():
    batch, table = inputs()
    model = TokenAlignment().eval()
    evidence = model(batch, table)
    assert evidence.shape == (3, 11, 256)
    assert evidence.isfinite().all()
    # The empty record, unselected hits, padded candidates and both empty inputs contribute nothing.
    assert evidence[0].any(-1).nonzero().flatten().tolist() == [0, 1, 3, 4, 5, 8, 9]
    assert not evidence[1:].any()
    batch.tokens[batch.ids < 0] = 100
    table.tokens[table.ids < 0] = -100
    torch.testing.assert_close(model(batch, table), evidence)
    projected = model.encode(table.tokens).masked_fill((table.ids < 0).unsqueeze(-1), 0)
    table.tokens = None
    torch.testing.assert_close(model(batch, table, projected), evidence)
    proj_q, proj_s = _quantize_int8(projected)
    torch.testing.assert_close(model(batch, table, proj_q, proj_s), evidence, atol=0.05, rtol=0.05)
    order = torch.randperm(batch.index.size(1))
    shuffled = batch._replace(index=batch.index[:, order], features=batch.features[:, order])
    torch.testing.assert_close(model(shuffled, table, projected), evidence[:, order])


@pytest.mark.parametrize("autocast", [False, True])
def test_alignment_gradients_reach_both_mentions_and_skip_padding(autocast):
    batch, table = inputs()
    model = TokenAlignment()
    batch.tokens.requires_grad_()
    table.tokens.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        evidence = model(batch, table)
    evidence.float().square().sum().backward()
    for x in (batch.tokens, table.tokens, *model.parameters()):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert not batch.tokens.grad[batch.ids < 0].any()
    assert not table.tokens.grad[table.ids < 0].any()
    assert not table.tokens.grad[6:8].any()
    assert table.tokens.grad[:2].abs().sum((1, 2)).gt(0).all()


@torch.no_grad()
def test_competing_record_changes_evidence_and_handles_asymmetric_and_padded_sentinel():
    batch, table = inputs(t=12, s=7)
    model = TokenAlignment().eval()
    batch = batch.select([0])
    pair = batch._replace(index=batch.index[:, :2], features=batch.features[:, :2])
    alone = batch._replace(index=batch.index[:, :1], features=batch.features[:, :1])
    padded = pair._replace(index=torch.tensor([[0, -1]]))
    three_with_pad = batch._replace(
        index=torch.tensor([[0, 1, -1]]),
        features=batch.features[:, :3],
    )
    single = model(alone, table)
    torch.testing.assert_close(model(padded, table)[:, :1], single)
    assert not torch.allclose(model(pair, table)[:, :1], single)
    out3 = model(three_with_pad, table)
    torch.testing.assert_close(out3[:, :2], model(pair, table))
    assert not out3[:, 2].any()
    # Empty batch and zero candidates return empty finite tensors.
    empty = batch.select([])
    assert model(empty, table).shape == (0, 11, 256)
