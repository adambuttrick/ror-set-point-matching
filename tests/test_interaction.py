from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference import interaction
from ror_set_point.inference.interaction import (Inputs, InteractionIndex, InteractionMatcher, InteractionScorer,
                                                 candidate_union, inverse_frequency)


def test_idf_counts_each_token_once_per_record_and_ignores_padding():
    ids = torch.tensor([[1, 2, 1, -1], [1, 1, 1, 1], [-1, -1, -1, -1]])
    expected = 1 + torch.log(4 / torch.tensor([1., 3., 2., 1.]))
    torch.testing.assert_close(inverse_frequency(ids, 4), expected)


def test_union_keeps_both_ranks_without_duplicating_dense_hits():
    dense = torch.tensor([[1, 2], [3, 0]])
    lexical = torch.tensor([[3, 1, 4], [0, -1, -1]])
    index, ranks = candidate_union(dense, lexical)
    assert index.tolist() == [[1, 2, 3, -1, 4], [3, 0, -1, -1, -1]]
    assert ranks.tolist() == [[1, 3, 0, 3, 2], [3, 0, 3, 3, 3]]


def test_prepare_reuses_passages_and_saved_candidates(tmp_path, monkeypatch):
    names = [f"r{i}" for i in range(34)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": x} for x in names])
    model = torch.nn.Linear(2, 2)
    model.tokenizer = ["pad", "token"]
    vectors = torch.stack((1 - torch.arange(len(names)) / 40, torch.zeros(len(names))), 1)
    retriever = SimpleNamespace(model=model, vectors=vectors, index={x: i for i, x in enumerate(names)},
                                device=torch.device("cpu"), query_length=512)
    lexical = SimpleNamespace(submit=Mock(return_value=iter([["r2", "r33", "r32"], []])))
    matcher = SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=lexical)
    prompts = []

    def encode(model, texts, prompt, max_length):
        prompts.append(prompt)
        n = len(texts)
        return (torch.tensor([[1., 0.]] * n), torch.ones(n, 4, 2),
                torch.tensor([[[1., 0.], [0., 0.]]] * n), torch.tensor([[1, -1]] * n))

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    cache = str(tmp_path / "cache" / "passages.safetensors")
    table = InteractionIndex(matcher, tmp_path, cache)
    pool = object()
    batch = table.prepare(["x", "y"], pool=pool)
    lexical.submit.assert_called_once_with(["x", "y"], 10, pool)
    assert batch.index[0].tolist() == list(range(32)) + [-1, 33, 32] + [-1] * 7
    assert batch.index[1].tolist() == list(range(32)) + [-1] * 10
    assert batch.features.shape == (2, 42, 48)
    assert (batch.features[batch.index < 0] == 0).all()
    assert batch.features[0, 2, [1, 3]].tolist() == [2., 0.]
    assert batch.features[0, 33, [1, 3]].tolist() == [32., 1.]
    assert batch.features[1, 1, 0] == vectors[1, 0]

    # Teacher lists bypass both retrieval and lexical search. Cached passages need no new encoder call.
    cached = InteractionIndex(matcher, tmp_path, cache)
    ranks = torch.full_like(batch.index, 10)
    ranks[0, [2, 33, 34]] = torch.arange(3)
    replay = cached.prepare(["x", "y"], saved=(batch.index, ranks))
    torch.testing.assert_close(replay, Inputs.join([batch.select([0]), batch.select([1])]))
    assert prompts == ["passage", "query", "query"]
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match="cache"):
        InteractionIndex(matcher, tmp_path, cache)


def test_scorer_checkpoint_preserves_gate_and_probabilities(tmp_path):
    torch.manual_seed(3)
    table = SimpleNamespace(slots=torch.randn(4, 4, 768), key={"records": "test", "weights": "frozen"},
                            device=torch.device("cpu"))
    batch = Inputs(torch.tensor([[1, -1, 0], [-1, -1, -1]]), torch.randn(2, 4, 768), torch.randn(2, 3, 48))
    scorer = InteractionScorer()
    scorer.mean.fill_(1.5)
    scorer.scale.fill_(0.5)
    p, risk = scorer.score(table.slots, batch)
    assert (p[batch.index < 0] == 0).all()
    assert ((risk >= 0) & (risk <= 1)).all()
    path = str(tmp_path / "model.safetensors")
    save_file(scorer.state_dict(), path, metadata=table.key)
    restored = InteractionMatcher.load(table, path)
    torch.testing.assert_close(restored.scorer.score(table.slots, batch), (p, risk))
    fast, no_risk = restored.scorer.score(table.slots, batch, risk=False)
    torch.testing.assert_close(fast, p)
    assert no_risk is None
    table.key["records"] = "other"
    with pytest.raises(ValueError, match="checkpoint"):
        InteractionMatcher.load(table, path)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for autocast and projected inference"))])
def test_alignment_weights_restore_projection_and_preserve_scores(tmp_path, device):
    from ror_set_point.inference.interaction_alignment import AlignedInputs, SCHEMA
    torch.manual_seed(1341)
    dtype = torch.float16 if device == "cuda" else torch.float32

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    table = SimpleNamespace(slots=rand(11, 4, 768), key={"schema": SCHEMA}, device=torch.device(device),
                            tokens=rand(11, 8, 768), ids=torch.arange(88, device=device).view(11, 8),
                            idf=torch.ones(88, device=device))
    index = torch.arange(11, device=device).repeat(3, 1)
    index[1, 3:] = index[2, :] = -1
    batch = AlignedInputs(index, rand(3, 4, 768), rand(3, 11, 60).float(), rand(3, 8, 768), table.ids[:3])
    scorer = InteractionScorer(table).to(device)
    logits = scorer(table.slots, batch)
    logits.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in scorer.model.parameters())
    before = scorer.score(table.slots, batch)
    path = str(tmp_path / "aligned.safetensors")
    save_file(scorer.cpu().state_dict(), path, metadata=table.key)
    engine = InteractionMatcher.load(table, path)
    assert engine.scorer.projected_tokens.shape == (11, 8, 64)
    actual = engine.scorer.score(table.slots, batch)
    torch.testing.assert_close(actual, before, atol=.01 if device == "cuda" else 1e-6, rtol=.001)
    assert not actual[0][index < 0].any()
