from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference import interaction
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.interaction import (
    InteractionIndex,
    InteractionMatcher,
    InteractionScorer,
    candidate_union,
    inverse_frequency,
)
from ror_set_point.inference.interaction_alignment import SCHEMA, SCHEMA_V3, AlignedInputs


def test_idf_counts_each_token_once_per_record_and_ignores_padding():
    ids = torch.tensor([[1, 2, 1, -1], [1, 1, 1, 1], [-1, -1, -1, -1]], dtype=torch.int32)
    expected = 1 + torch.log(4 / torch.tensor([1., 3., 2., 1.]))
    torch.testing.assert_close(inverse_frequency(ids, 4), expected)
    torch.testing.assert_close(inverse_frequency(torch.empty((0, 4), dtype=torch.int32), 3), torch.ones(3))


def test_union_keeps_both_ranks_without_duplicating_dense_hits():
    dense = torch.tensor([[1, 2], [3, 0]])
    lexical = torch.tensor([[3, 1, 4], [0, -1, -1]])
    index, ranks = candidate_union(dense, lexical)
    assert index.tolist() == [[1, 2, 3, -1, 4], [3, 0, -1, -1, -1]]
    assert ranks.tolist() == [[1, 3, 0, 3, 2], [3, 0, 3, 3, 3]]
    # Padded dense slots (-1) in small registries must not match padded lexical slots (-1).
    dense_pad = torch.tensor([[0, -1]])
    lex_pad = torch.tensor([[1, -1]])
    ix_p, rx_p = candidate_union(dense_pad, lex_pad)
    assert ix_p.tolist() == [[0, -1, 1, -1]]
    assert rx_p.tolist() == [[2, 2, 0, 2]]


def test_prepare_reuses_passages_and_saved_candidates(tmp_path, monkeypatch):
    names = [f"r{i}" for i in range(34)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": x} for x in names])
    model = torch.nn.Linear(2, 2)
    model.tokenizer = ["pad", "token"]
    vectors = torch.stack((1 - torch.arange(len(names)) / 40, torch.zeros(len(names))), 1)
    retriever = SimpleNamespace(model=model, vectors=vectors, ids=names, index={x: i for i, x in enumerate(names)},
                                device=torch.device("cpu"), query_length=512)
    lexical = SimpleNamespace(submit=Mock(return_value=iter([["r2", "r33", "r32"], []])))
    matcher = SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=lexical)
    prompts = []

    def encode(model, texts, prompt, max_length, token_layer=None, token_limit=48):
        prompts.append(prompt)
        n = len(texts)
        return (torch.tensor([[1., 0.]] * n), torch.ones(n, 4, 2),
                torch.tensor([[[1., 0.], [0., 0.]]] * n), torch.tensor([[1, -1]] * n, dtype=torch.int32),
                torch.ones(n, 2, 2))

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    with pytest.raises(ValueError, match="unaligned"):
        InteractionIndex(matcher, tmp_path, aligned=False)

    cache = str(tmp_path / "cache" / "passages.safetensors")
    table = InteractionIndex(matcher, tmp_path, cache)
    assert table.ids.dtype == torch.int32
    pool = object()
    batch = table.prepare(["x", "y"], pool=pool)
    lexical.submit.assert_called_once_with(["x", "y"], 10, pool)
    assert batch.index[0].tolist() == list(range(32)) + [-1, 33, 32] + [-1] * 7
    assert batch.index[1].tolist() == list(range(32)) + [-1] * 10
    assert batch.features.shape == (2, 42, 60)
    assert (batch.features[batch.index < 0] == 0).all()
    assert batch.features[0, 2, [1, 3]].tolist() == [2., 0.]
    assert batch.features[0, 33, [1, 3]].tolist() == [32., 1.]
    assert batch.features[1, 1, 0] == vectors[1, 0]

    # Teacher lists bypass both retrieval and lexical search. Cached passages need no new encoder call.
    cached = InteractionIndex(matcher, tmp_path, cache)
    ranks = torch.full_like(batch.index, 10)
    ranks[0, [2, 33, 34]] = torch.arange(3)
    replay = cached.prepare(["x", "y"], saved=(batch.index, ranks))
    torch.testing.assert_close(replay, AlignedInputs.join([batch.select([0]), batch.select([1])]))
    assert prompts == ["passage", "query", "query"]
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match="cache"):
        InteractionIndex(matcher, tmp_path, cache)


def _aligned_env(tmp_path, monkeypatch, n_records=34, device="cpu", token_dim=768, vec_dim=128):
    names = [f"r{i}" for i in range(n_records)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": f"org {i}"} for i, x in enumerate(names)])
    model = torch.nn.Linear(4, 4)
    model.tokenizer = [f"t{i}" for i in range(64)]
    dev = torch.device(device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    retriever = SimpleNamespace(model=model, vectors=None, ids=names,
                                index={x: i for i, x in enumerate(names)},
                                device=dev, query_length=512)
    lexical = SimpleNamespace(
        ror_ids=names,
        submit_indices=lambda texts, k, pool: iter([[n_records - 1] if n_records else [] for _ in texts]),
        many_indices=lambda texts, k: [[n_records - 1] if n_records else [] for _ in texts],
        top_many=lambda texts, k: [[names[-1]] if n_records else [] for _ in texts],
    )
    matcher = SimpleNamespace(k=32, lexical_k=10, cap=42, seed=1363, retriever=retriever, lexical=lexical)
    calls = []

    def encode(mdl, texts, prompt, max_length, token_layer=None, token_limit=48):
        calls.append((prompt, len(texts), token_limit))
        n = len(texts)
        gen = torch.Generator().manual_seed(101 if prompt == "passage" else 202)
        pooled = torch.nn.functional.normalize(torch.randn(n, 8, generator=gen), dim=-1).to(dev, dtype)
        slots = torch.nn.functional.normalize(torch.randn(n, 4, token_dim, generator=gen), dim=-1).to(dev, dtype)
        vec = torch.nn.functional.normalize(torch.randn(n, token_limit, vec_dim, generator=gen), dim=-1).to(dev, dtype)
        ids = torch.full((n, token_limit), -1, dtype=torch.int32)
        if n > 0:
            active_len = min(6, token_limit)
            ids[:, :active_len] = torch.randint(0, 64, (n, active_len), generator=gen, dtype=torch.int32)
        ids = ids.to(dev)
        vec = vec.masked_fill((ids < 0).unsqueeze(-1), 0)
        tokens = torch.randn(n, token_limit, token_dim, generator=gen).to(dev, dtype)
        tokens = tokens.masked_fill((ids < 0).unsqueeze(-1), 0)
        return pooled, slots, vec, ids, tokens

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    return matcher, calls


def test_streamed_preprojected_cache_quantize_and_allow_new_records(tmp_path, monkeypatch):
    torch.manual_seed(19)
    matcher, calls = _aligned_env(tmp_path, monkeypatch, n_records=34)
    # Build raw reference index + scorer checkpoint.
    raw_table = InteractionIndex(matcher, tmp_path)
    assert raw_table.slots is not None and raw_table.tokens is not None
    assert matcher.retriever.vectors is not None and matcher.retriever.vectors.shape == (34, 8)
    scorer = InteractionScorer(raw_table)
    scorer.mean.fill_(0.25)
    scorer.scale.fill_(1.2)
    ckpt = tmp_path / "scorer.safetensors"
    save_file(scorer.state_dict(), str(ckpt), metadata=raw_table.key)
    ref_engine = InteractionMatcher.load(raw_table, str(ckpt))
    ref_batch, ref_p, ref_risk = raw_table.prepare_scored(["alpha", "beta"], None, ref_engine.scorer)
    assert ref_risk is None
    # Verify t_eff trimming matches untrimmed scoring bit-for-bit.
    untrimmed_p, _ = ref_engine.scorer.score(raw_table.slots, ref_batch, risk=False)
    torch.testing.assert_close(ref_p, untrimmed_p, atol=1e-6, rtol=1e-6)

    # Streamed pre-projected load via from_checkpoint + cache: single E5 pass, no slots/tokens kept!
    matcher.retriever.vectors = None
    calls.clear()
    cache = tmp_path / "projected.safetensors"
    fast_engine = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt), cache=str(cache))
    assert fast_engine.table.slots is None and fast_engine.table.tokens is None
    assert fast_engine.table.ids.dtype == torch.int32
    assert matcher.retriever.vectors.shape == (34, 8)
    assert calls == [("passage", 34, 48)]
    _, fast_p, _ = fast_engine.table.prepare_scored(["alpha", "beta"], None, fast_engine.scorer)
    torch.testing.assert_close(fast_p, ref_p, atol=1e-5, rtol=1e-5)

    # Warm reload from cache runs 0 passage encoder calls and reproduces exact scores!
    matcher.retriever.vectors = None
    calls.clear()
    warm_engine = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt), cache=str(cache))
    assert calls == []
    assert warm_engine.table.slots is None and warm_engine.table.tokens is None
    assert matcher.retriever.vectors.shape == (34, 8)
    _, warm_p, _ = warm_engine.table.prepare_scored(["alpha", "beta"], None, warm_engine.scorer)
    torch.testing.assert_close(warm_p, ref_p, atol=1e-5, rtol=1e-5)

    # Quantized int8 index mode stores int8 tensors + fp16 scales and reloads from cache with 0 E5 calls.
    q_cache = tmp_path / "quantized.safetensors"
    matcher.retriever.vectors = None
    calls.clear()
    q_engine = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt), cache=str(q_cache), quantize=True)
    assert q_engine.table.vec.dtype == torch.int8 and q_engine.table.vec_scale.dtype == torch.float16
    assert q_engine.scorer.projected_tokens.dtype == torch.int8
    assert q_engine.scorer.projected_tokens_scale.dtype == torch.float16
    _, q_p, _ = q_engine.table.prepare_scored(["alpha", "beta"], None, q_engine.scorer)
    torch.testing.assert_close(q_p, ref_p, atol=0.05, rtol=0.05)

    matcher.retriever.vectors = None
    calls.clear()
    q_warm = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt), cache=str(q_cache), quantize=True)
    assert calls == []
    _, q_warm_p, _ = q_warm.table.prepare_scored(["alpha", "beta"], None, q_warm.scorer)
    torch.testing.assert_close(q_warm_p, q_p)

    # allow_new_records permits changed records hash while still rejecting changed weights.
    raw_table.key["records"] = "other-registry"
    with pytest.raises(ValueError, match="checkpoint"):
        InteractionMatcher.load(raw_table, str(ckpt))
    allowed = InteractionMatcher.load(raw_table, str(ckpt), allow_new_records=True)
    torch.testing.assert_close(allowed.scorer.score(raw_table.slots, ref_batch, risk=False)[0], untrimmed_p)
    raw_table.key["weights"] = "other-weights"
    with pytest.raises(ValueError, match="checkpoint"):
        InteractionMatcher.load(raw_table, str(ckpt), allow_new_records=True)


def test_configurable_v3_token_limits_and_align_k_round_trip(tmp_path, monkeypatch):
    torch.manual_seed(31)
    matcher, calls = _aligned_env(tmp_path, monkeypatch, n_records=34)
    table = InteractionIndex(matcher, tmp_path, query_tokens=96, record_tokens=64, align_k=16, align_dense_k=10)
    assert table.key["schema"] == SCHEMA_V3
    assert table.key["query_tokens"] == "96" and table.key["record_tokens"] == "64"
    assert table.key["align_k"] == "16" and table.key["align_dense_k"] == "10"
    assert table.ids.shape == (34, 64)
    scorer = InteractionScorer(table, align_k=16, align_dense_k=10)
    ckpt = tmp_path / "v3.safetensors"
    save_file(scorer.state_dict(), str(ckpt), metadata=table.key)
    calls.clear()
    restored = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt))
    assert restored.table.query_tokens == 96 and restored.table.record_tokens == 64
    assert restored.scorer.model.alignment.align_k == 16 and restored.scorer.model.alignment.align_dense_k == 10
    batch, p, risk = restored.table.prepare_scored(["hello world"], None, restored.scorer)
    assert batch.ids.shape == (1, 96) and p.shape == (1, 42) and risk is None
    assert ("query", 1, 96) in calls and ("passage", 34, 64) in calls


def test_empty_inputs_small_registry_and_review_indices_parity(tmp_path, monkeypatch):
    torch.manual_seed(5)
    matcher, _ = _aligned_env(tmp_path, monkeypatch, n_records=5)
    table = InteractionIndex(matcher, tmp_path)
    scorer = InteractionScorer(table)
    scorer.project_records()
    engine = InteractionMatcher(table, scorer, reviewer=SimpleNamespace(probabilities=lambda items: []))

    # Empty inputs work across all entry points without torch.cat([]) crashes.
    empty_batch = table.prepare([])
    assert empty_batch.index.shape == (0, 42)
    b_sc, p_sc, r_sc = table.prepare_scored([], None, scorer)
    assert b_sc.index.shape == (0, 42) and p_sc.shape == (0, 42) and r_sc is None
    assert list(table.scored_blocks([], None, scorer)) == []
    ep, er = scorer.score(table.slots, empty_batch, risk=True)
    assert ep.shape == (0, 42) and er.shape == (0,)
    assert engine.match([], benefit=BenefitRouter()) == []

    # Small registry (< 32 records) pads dense slots with -1 cleanly and supports risk=True.
    batch, p, risk = table.prepare_scored(["tiny"], None, scorer, risk=True)
    assert batch.index.shape == (1, 42) and (batch.index[0, 5:32] == -1).all()
    assert p.isfinite().all() and risk.isfinite().all() and (p[batch.index < 0] == 0).all()

    # Single-candidate gate_inputs does not crash on topk(2).
    single = batch.select([0])._replace(index=batch.index[:, :1], features=batch.features[:, :1])
    p1, r1 = scorer.score(table.slots, single, risk=True)
    assert p1.shape == (1, 1) and r1.shape == (1,) and r1.isfinite().all()

    # review_indices matches review_items bit-for-bit, including >width positives.
    ix = torch.tensor([[0, 1, 2, 3, 4, -1]])
    probs = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.55, 0.0]])
    b_mock = SimpleNamespace(index=ix)
    answers = engine.answers(ix, probs)
    str_items = engine.review_items(["org"], b_mock, probs, answers, [0], [2])
    int_items = engine.review_indices(["org"], b_mock, probs, [0], [2])
    assert int_items[0][0] == str_items[0][0]
    assert [matcher.retriever.ids[j] for j in int_items[0][1]] == str_items[0][1]
    assert len(int_items[0][1]) == 5


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for autocast and projected inference")),
    pytest.param("mps", marks=pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS required")),
])
def test_alignment_weights_restore_projection_and_preserve_scores(tmp_path, device):
    torch.manual_seed(1341)
    dtype = torch.float16 if device == "cuda" else torch.float32

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    table = SimpleNamespace(slots=rand(11, 4, 768), key={"schema": SCHEMA}, device=torch.device(device),
                            tokens=rand(11, 8, 768), ids=torch.arange(88, device=device, dtype=torch.int32).view(11, 8),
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
    actual = engine.scorer.score(None, batch)
    torch.testing.assert_close(actual, before, atol=.01 if device == "cuda" else 1e-5, rtol=.001)
    assert not actual[0][index < 0].any()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_end_to_end_streamed_index_and_scorer_on_mps(tmp_path, monkeypatch):
    torch.manual_seed(99)
    matcher, calls = _aligned_env(tmp_path, monkeypatch, n_records=16, device="mps")
    raw = InteractionIndex(matcher, tmp_path)
    scorer = InteractionScorer(raw).to("mps")
    ckpt = tmp_path / "mps_scorer.safetensors"
    save_file(scorer.cpu().state_dict(), str(ckpt), metadata=raw.key)
    matcher.retriever.vectors = None
    calls.clear()
    engine = InteractionMatcher.from_checkpoint(matcher, tmp_path, str(ckpt), cache=str(tmp_path / "mps.safetensors"))
    assert engine.table.device.type == "mps" and engine.table.slots is None
    batch, p, risk = engine.table.prepare_scored(["tokyo univ", "cern"], None, engine.scorer)
    assert p.device.type == "mps" and p.shape == (2, 42) and p.isfinite().all() and risk is None
    assert (p[batch.index < 0] == 0).all()
