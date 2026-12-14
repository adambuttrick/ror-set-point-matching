import contextlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import sha256, write_jsonl, write_manifest
from ror_set_point.inference import fast, interaction
from ror_set_point.inference.benefit import BenefitRouter, Policy
from ror_set_point.inference.interaction import (
    InteractionIndex,
    InteractionMatcher,
    InteractionScorer,
    _feature_chunk_size,
)


def _make_overlap_env(n_records=16):
    ids = [f"r{i}" for i in range(n_records)]
    retriever = SimpleNamespace(device=torch.device("cpu"), ids=ids)
    matcher_base = SimpleNamespace(seed=1363, retriever=retriever)
    policy = Policy(
        threshold=0.5,
        short_below=0.1,
        short2_below=0.0,
        bypass_top_above=0.95,
        bypass_second_below=0.02,
        bypass_nil_below=0.01,
    )
    benefit = BenefitRouter(policy=policy)
    return ids, matcher_base, benefit


def _synthetic_blocks(n_records=16):
    """Return 4 blocks exercising bypass-hit, bypass-NIL, width=4, width=8, all-bypass, and all-review."""
    blocks = []
    # Block 0: mixed bypass-hit (0), bypass-NIL (1), width=4 (2), width=8 (3)
    p0 = torch.tensor([
        [0.98, 0.005] + [0.001] * (n_records - 2),
        [0.002] * n_records,
        [0.72, 0.05] + [0.001] * (n_records - 2),
        [0.65, 0.45, 0.30] + [0.01] * (n_records - 3),
    ], dtype=torch.float32)
    ix0 = torch.arange(n_records).expand(4, -1).clone()
    blocks.append((["b0_hit", "b0_nil", "b0_w4", "b0_w8"], SimpleNamespace(index=ix0), p0, None))

    # Block 1: all bypass (no reviewer call for this block)
    p1 = torch.tensor([
        [0.99, 0.001] + [0.0] * (n_records - 2),
        [0.003] * n_records,
    ], dtype=torch.float32)
    ix1 = torch.arange(n_records).roll(3).expand(2, -1).clone()
    blocks.append((["b1_hit", "b1_nil"], SimpleNamespace(index=ix1), p1, None))

    # Block 2: all review (width=4 and width=8, with a padded -1 slot and extra positive > width)
    p2 = torch.tensor([
        [0.80, 0.04, 0.02] + [0.001] * (n_records - 3),
        [0.62, 0.61, 0.60, 0.59, 0.58, 0.57] + [0.01] * (n_records - 6),
        [0.55, 0.30, 0.20] + [0.01] * (n_records - 3),
    ], dtype=torch.float32)
    ix2 = torch.arange(n_records).roll(5).expand(3, -1).clone()
    ix2[2, -2:] = -1
    blocks.append((["b2_w4", "b2_multi_pos", "b2_w8_pad"], SimpleNamespace(index=ix2), p2, None))

    # Block 3: mixed again
    p3 = torch.tensor([
        [0.75, 0.25] + [0.005] * (n_records - 2),
        [0.97, 0.01] + [0.001] * (n_records - 2),
        [0.68, 0.03] + [0.001] * (n_records - 2),
    ], dtype=torch.float32)
    ix3 = torch.arange(n_records).roll(7).expand(3, -1).clone()
    blocks.append((["b3_w8", "b3_hit", "b3_w4"], SimpleNamespace(index=ix3), p3, None))
    return blocks


class _FakePackedReviewer:
    def __init__(self, ids, *, fail_on_call=None, block_delay=0.0):
        self.cfg = {"calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5}
        self.packed = True
        self.tok_threads = []
        self.predict_threads = []
        self.seen_pretok = []
        self.call_count = 0
        self._fail_on_call = fail_on_call
        self._block_delay = block_delay
        self._ids = ids

        outer = self

        class _Packer:
            ids_list = ids
            slen = 32

            @staticmethod
            def tok(texts, add_special_tokens=False, truncation=True, max_length=32):
                outer.tok_threads.append(threading.get_ident())
                return {"input_ids": [[len(t), sum(ord(ch) for ch in t) % 97] for t in texts]}

        self.packer = _Packer()

    def predict_indices(self, texts, cands, batch_size=32, batch_tokens=65536, *, pretokenized=None):
        self.predict_threads.append(threading.get_ident())
        self.seen_pretok.append((list(texts), pretokenized))
        idx = self.call_count
        self.call_count += 1
        if self._block_delay:
            time.sleep(self._block_delay)
        if self._fail_on_call is not None and idx == self._fail_on_call:
            raise RuntimeError(f"consumer failed on call {idx}")
        assert pretokenized is not None and len(pretokenized) == len(texts)
        out = []
        for t, cs, tok_ids in zip(texts, cands, pretokenized, strict=True):
            # Deterministic output depending on text, exact candidate order, and pretokenized ids.
            picked = [(self._ids[c], round(0.5 + ((c + tok_ids[0]) % 40) / 100.0, 4)) for c in cs[:2]]
            out.append(picked)
        return out


def test_overlapped_blocks_bit_identical_to_serial_and_thread_safe():
    ids, matcher_base, benefit = _make_overlap_env()
    raw_blocks = _synthetic_blocks()

    # Non-overlapped reference path (packed=False -> serial loop in match()).
    rev_serial = _FakePackedReviewer(ids)
    rev_serial.packed = False
    rev_serial.predict_indices = (
        lambda texts, cands, batch_size=32, batch_tokens=65536, *, pretokenized=None: [
            [(ids[c], round(0.5 + ((c + len(t)) % 40) / 100.0, 4)) for c in cs[:2]]
            for t, cs in zip(texts, cands, strict=True)
        ]
    )
    serial_table = SimpleNamespace(
        m=matcher_base,
        device=torch.device("cpu"),
        scored_blocks=lambda strings, pool, scorer, workers=1: iter(raw_blocks),
    )
    all_texts = [t for part, _, _, _ in raw_blocks for t in part]
    serial_engine = InteractionMatcher(serial_table, object(), reviewer=rev_serial)
    serial_out = serial_engine.match(all_texts, benefit=benefit)

    # Overlapped path via _match_overlapped_blocks across the same 4 blocks.
    rev_overlap = _FakePackedReviewer(ids, block_delay=0.01)
    producer_threads = []
    grad_states = []

    def gen_blocks():
        for item in _synthetic_blocks():
            producer_threads.append(threading.get_ident())
            grad_states.append(torch.is_grad_enabled())
            yield item

    overlap_table = SimpleNamespace(m=matcher_base, device=torch.device("cpu"))
    overlap_engine = InteractionMatcher(overlap_table, object(), reviewer=rev_overlap)
    main_tid = threading.get_ident()
    overlap_out = overlap_engine._match_overlapped_blocks(
        gen_blocks(), benefit, batch_size=32, batch_tokens=65536, stream_ctx=contextlib.nullcontext()
    )

    assert overlap_out == serial_out
    # Producer ran in a dedicated thread with torch.no_grad() active.
    assert len(set(producer_threads)) == 1
    assert producer_threads[0] != main_tid
    assert grad_states == [False, False, False, False]
    # packer.tok was ONLY touched by the producer thread; predict_indices ONLY by the main thread.
    assert rev_overlap.tok_threads and set(rev_overlap.tok_threads) == {producer_threads[0]}
    assert rev_overlap.predict_threads and set(rev_overlap.predict_threads) == {main_tid}
    # Block 1 was all-bypass, so reviewer was only invoked for blocks 0, 2, 3.
    assert len(rev_overlap.seen_pretok) == 3


def test_overlapped_blocks_producer_exception_propagates_without_deadlock():
    ids, matcher_base, benefit = _make_overlap_env()
    rev = _FakePackedReviewer(ids)
    closed = threading.Event()

    def failing_blocks():
        try:
            blocks = _synthetic_blocks()
            yield blocks[0]
            raise ValueError("stage1 exploded on block 1")
        finally:
            closed.set()

    engine = InteractionMatcher(
        SimpleNamespace(m=matcher_base, device=torch.device("cpu")),
        object(),
        reviewer=rev,
    )
    t0 = time.monotonic()
    with pytest.raises(ValueError, match="stage1 exploded on block 1"):
        engine._match_overlapped_blocks(
            failing_blocks(), benefit, batch_size=32, batch_tokens=65536, stream_ctx=contextlib.nullcontext()
        )
    assert time.monotonic() - t0 < 1.0
    assert closed.is_set()


def test_overlapped_blocks_consumer_exception_unblocks_full_queue_without_deadlock():
    ids, matcher_base, benefit = _make_overlap_env()
    producer_reached_block3 = threading.Event()
    generator_closed = threading.Event()

    class _BlockingFailReviewer(_FakePackedReviewer):
        def predict_indices(self, texts, cands, batch_size=32, batch_tokens=65536, *, pretokenized=None):
            # Wait until producer has filled the maxsize=2 queue (blocks 1 & 2) and reached block 3.
            assert producer_reached_block3.wait(timeout=1.0)
            time.sleep(0.03)  # let producer block inside q.put on block 3
            raise RuntimeError("stage2 failed on block 0")

    rev = _BlockingFailReviewer(ids)

    def many_blocks():
        base = _synthetic_blocks()
        try:
            for idx in range(6):
                if idx == 3:
                    producer_reached_block3.set()
                yield base[idx % len(base)]
        finally:
            generator_closed.set()

    engine = InteractionMatcher(
        SimpleNamespace(m=matcher_base, device=torch.device("cpu")),
        object(),
        reviewer=rev,
    )
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="stage2 failed on block 0"):
        engine._match_overlapped_blocks(
            many_blocks(), benefit, batch_size=32, batch_tokens=65536, stream_ctx=contextlib.nullcontext()
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert generator_closed.is_set()


def test_match_dispatch_overlapped_only_when_cuda_packed_and_multi_block(monkeypatch):
    ids, matcher_base, benefit = _make_overlap_env()
    rev = _FakePackedReviewer(ids)
    cuda_dev = torch.device("cuda:0")
    events = []

    class _FakeStream:
        def __init__(self, device=None, name="s1"):
            self.device = torch.device("cuda", device) if isinstance(device, int) else device
            self.name = name
            events.append(("Stream", device))

        def wait_stream(self, other):
            events.append(("wait_stream", self.name, getattr(other, "name", None)))

        def synchronize(self):
            events.append(("synchronize", self.name))

    caller_fake = _FakeStream.__new__(_FakeStream)
    caller_fake.device = cuda_dev
    caller_fake.name = "caller"

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        events.append(("stream_ctx", type(s).__name__))
        yield

    def _fake_set_device(d):
        # Match real PyTorch torch.cuda.set_device validation: indexless torch.device("cuda") raises ValueError!
        torch._utils._get_device_index(d)
        events.append(("set_device", d))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: caller_fake)
    monkeypatch.setattr(torch.cuda, "set_device", _fake_set_device)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.delenv("ROR_OVERLAP_STAGES", raising=False)

    def make_blocks(strings, pool, scorer, workers=1):
        for start in range(0, len(strings), 5120):
            part = strings[start:start + 5120]
            p = torch.zeros((len(part), len(ids)), dtype=torch.float32)
            p[:, 0] = 0.99  # all bypass-hit for speed
            ix = torch.arange(len(ids)).expand(len(part), -1)
            yield part, SimpleNamespace(index=ix), p, None

    table = SimpleNamespace(m=matcher_base, device=cuda_dev, scored_blocks=make_blocks)
    engine = InteractionMatcher(table, object(), reviewer=rev)

    # Single block (<= 5120): skips producer thread / CUDA stream completely.
    small = [f"s{i}" for i in range(10)]
    out_small = engine.match(small, benefit=benefit)
    assert len(out_small) == 10
    assert events == []

    # Multi-block (> 5120): enters two-stream producer thread on CUDA stream and syncs entry/exit.
    big = [f"q{i}" for i in range(5125)]
    out_big = engine.match(big, benefit=benefit)
    assert len(out_big) == 5125
    assert ("set_device", 0) in events
    assert ("Stream", 0) in events
    assert ("wait_stream", "s1", "caller") in events
    assert ("wait_stream", "caller", "s1") in events
    assert ("stream_ctx", "_FakeStream") in events

    # Second multi-block call on same engine REUSES cached self._stage1_stream (no new Stream allocation!).
    events.clear()
    assert engine.match(big, benefit=benefit) == out_big
    assert ("Stream", 0) not in events
    assert ("wait_stream", "s1", "caller") in events
    assert ("wait_stream", "caller", "s1") in events

    # Also verify indexless torch.device("cuda") resolves current_device() without raising ValueError.
    events.clear()
    table_no_idx = SimpleNamespace(m=matcher_base, device=torch.device("cuda"), scored_blocks=make_blocks)
    engine_no_idx = InteractionMatcher(table_no_idx, object(), reviewer=rev)
    assert engine_no_idx.match(big, benefit=benefit) == out_big
    assert ("set_device", 0) in events
    assert ("Stream", 0) in events

    # ROR_OVERLAP_STAGES=0 disables two-stream overlap even for > 5120 strings.
    events.clear()
    monkeypatch.setenv("ROR_OVERLAP_STAGES", "0")
    out_disabled = engine.match(big, benefit=benefit)
    assert out_disabled == out_big
    assert events == []


def test_feature_chunk_size_tiers_and_env_override(monkeypatch):
    monkeypatch.delenv("ROR_STAGE1_CHUNK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    gib = 1 << 30
    cuda = torch.device("cuda:0")

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (4 * gib, 8 * gib))
    assert _feature_chunk_size(cuda, 5120) == 512
    assert _feature_chunk_size(cuda, 5120, query_tokens=96, record_tokens=64) == 512

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (16 * gib, 24 * gib))
    assert _feature_chunk_size(cuda, 5120) == 2048
    assert _feature_chunk_size(cuda, 5120, query_tokens=96, record_tokens=64) == 1024

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (135 * gib, 141 * gib))
    assert _feature_chunk_size(cuda, 5120) == 4096
    assert _feature_chunk_size(cuda, 5120, query_tokens=96, record_tokens=64) == 2048

    # CPU always returns 512 when no env override is set.
    assert _feature_chunk_size(torch.device("cpu"), 5120) == 512

    # mem_get_info failure falls back safely to 512.
    def _boom(_dev):
        raise RuntimeError("no cuda driver")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _boom)
    assert _feature_chunk_size(cuda, 5120) == 512

    # Explicit positive env override wins over device and VRAM tiers.
    monkeypatch.setenv("ROR_STAGE1_CHUNK", "1024")
    assert _feature_chunk_size(cuda, 5120) == 1024
    assert _feature_chunk_size(torch.device("cpu"), 5120) == 1024

    # Non-positive or malformed override is ignored.
    monkeypatch.setenv("ROR_STAGE1_CHUNK", "0")
    assert _feature_chunk_size(torch.device("cpu"), 5120) == 512
    monkeypatch.setenv("ROR_STAGE1_CHUNK", "not-an-int")
    assert _feature_chunk_size(torch.device("cpu"), 5120) == 512


def _make_index_fixture(tmp_path, monkeypatch, n_records=36):
    names = [f"r{i}" for i in range(n_records)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": x} for x in names])
    model = torch.nn.Linear(2, 2)
    model.tokenizer = ["pad", "tok"]
    vectors = torch.stack((torch.linspace(1.0, 0.1, n_records), torch.zeros(n_records)), dim=1)
    retriever = SimpleNamespace(
        model=model,
        vectors=vectors,
        ids=names,
        index={x: i for i, x in enumerate(names)},
        device=torch.device("cpu"),
        query_length=512,
    )

    def encode(mdl, texts, prompt, max_length, token_layer=None, token_limit=48):
        n = len(texts)
        return (
            torch.tensor([[1.0, 0.0]] * n),
            torch.ones(n, 4, 2),
            torch.tensor([[[1.0, 0.0], [0.0, 0.0]]] * n),
            torch.tensor([[1, -1]] * n, dtype=torch.int32),
            torch.ones(n, 2, 2),
        )

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    return names, retriever


def test_gpu_lexical_hook_top_many_and_submit_tokenized_paths(tmp_path, monkeypatch):
    names, retriever = _make_index_fixture(tmp_path, monkeypatch, n_records=36)
    expected_lex = lambda s: [2, 32 + (int(s) % 4), 35] if int(s) % 2 == 0 else [34]

    # Reference CPU index.
    cpu_lex = SimpleNamespace(
        ror_ids=names,
        submit_indices=lambda texts, k, pool: iter(expected_lex(s) for s in texts),
        many_indices=lambda texts, k: [expected_lex(s) for s in texts],
    )
    cpu_table = InteractionIndex(
        SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=cpu_lex),
        tmp_path,
    )

    class _DummyScorer:
        def eval(self):
            return self

        def __call__(self, slots, part):
            return torch.zeros((part.index.size(0), part.index.size(1)), dtype=torch.float32)

        def decisions(self, batch, logits, risk=False):
            p = logits.sigmoid()
            return p, (torch.zeros(len(p)) if risk else None)

    scorer = _DummyScorer()

    # Verify _use_gpu_lexical() gating flags.
    monkeypatch.delenv("ROR_GPU_LEXICAL", raising=False)
    gpu_flag_calls = []

    class _FlagLex:
        ror_ids = names

        def submit_indices(self, texts, k, pool):
            raise AssertionError("CPU submit_indices must not run when GPU lexical is enabled")

        def can_use_gpu(self, device):
            gpu_flag_calls.append(device)
            return True

        def gpu_screener(self, device):
            return SimpleNamespace(top_many_indices=lambda texts, k, pool=None: [expected_lex(s) for s in texts])

    flag_table = InteractionIndex(
        SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=_FlagLex()),
        tmp_path,
    )
    assert not flag_table._use_gpu_lexical()  # CPU device -> False
    flag_table.device = torch.device("cuda:0")
    assert flag_table._use_gpu_lexical() is True  # auto + no pool + workers=1 -> True
    assert gpu_flag_calls == [torch.device("cuda:0")]
    assert flag_table._use_gpu_lexical(has_pool=True) is False  # auto + active CPU pool -> False
    assert flag_table._use_gpu_lexical(workers=4) is False  # auto + multi-worker -> False
    monkeypatch.setenv("ROR_GPU_LEXICAL", "1")
    assert flag_table._use_gpu_lexical(has_pool=True, workers=4) is True  # forced on
    monkeypatch.setenv("ROR_GPU_LEXICAL", "0")
    assert flag_table._use_gpu_lexical() is False
    monkeypatch.delenv("ROR_GPU_LEXICAL", raising=False)
    flag_table.shared_order = False
    assert flag_table._use_gpu_lexical() is False

    # Path 1: top_many_indices fallback (no submit_tokenized / screen_tokenized).
    top_many_calls = []

    class _ScreenerTopMany:
        def top_many_indices(self, texts, k, pool=None):
            top_many_calls.append((len(texts), k, pool))
            return [expected_lex(s) for s in texts]

    lex_top = SimpleNamespace(
        ror_ids=names,
        submit_indices=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CPU submit_indices called")),
        can_use_gpu=lambda dev: True,
        gpu_screener=lambda dev: _ScreenerTopMany(),
    )
    table_top = InteractionIndex(
        SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=lex_top),
        tmp_path,
    )
    monkeypatch.setattr(table_top, "_use_gpu_lexical", lambda **kw: True)

    texts_small = [str(i) for i in range(12)]
    pool_sentinel = object()
    _, cpu_batch, _, _ = next(iter(cpu_table.scored_blocks(texts_small, pool_sentinel, scorer)))
    _, gpu_top_batch, _, _ = next(iter(table_top.scored_blocks(texts_small, pool_sentinel, scorer)))
    assert top_many_calls == [(12, 10, pool_sentinel)]
    torch.testing.assert_close(gpu_top_batch.index, cpu_batch.index)
    torch.testing.assert_close(gpu_top_batch.features, cpu_batch.features)

    # Path 2: submit_tokenized + screen_tokenized streamed across 2 blocks (> 5120 strings).
    submit_tok_calls = []
    screen_tok_calls = []

    class _ScreenerTokenized:
        def top_many_indices(self, texts, k, pool=None):
            raise AssertionError("top_many_indices should not be called when submit_tokenized+screen_tokenized exist")

        def screen_tokenized(self, tok_block, k):
            screen_tok_calls.append((len(tok_block), k))
            return [expected_lex(tok["raw"]) for tok in tok_block]

    lex_tok = SimpleNamespace(
        ror_ids=names,
        submit_indices=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CPU submit_indices called")),
        can_use_gpu=lambda dev: True,
        gpu_screener=lambda dev: _ScreenerTokenized(),
        submit_tokenized=lambda texts, pool: (
            submit_tok_calls.append((len(texts), pool)) or iter({"raw": t} for t in texts)
        ),
    )
    table_tok = InteractionIndex(
        SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=lex_tok),
        tmp_path,
    )
    monkeypatch.setattr(table_tok, "_use_gpu_lexical", lambda **kw: True)
    monkeypatch.setenv("ROR_STAGE1_CHUNK", "2048")

    # Stub interaction_features to keep 5130-string test fast while preserving exact lexical rank checks.
    feat_chunk_sizes = []

    def fast_features(qvec, qids, rvec, rids, ix, scores, ranks, lex, idf, **kw):
        feat_chunk_sizes.append(len(ix))
        out = torch.zeros((*ix.shape, 48), dtype=torch.float32)
        out[..., 0], out[..., 1], out[..., 3] = scores, ranks.float(), lex.float()
        return out

    monkeypatch.setattr(interaction, "interaction_features", fast_features)

    texts_multi = [str(i) for i in range(5130)]
    tok_blocks = list(table_tok.scored_blocks(texts_multi, pool_sentinel, scorer))
    assert submit_tok_calls == [(5130, pool_sentinel)]
    assert screen_tok_calls == [(5120, 10), (10, 10)]
    assert feat_chunk_sizes == [2048, 2048, 1024, 10]
    assert [len(part) for part, _, _, _ in tok_blocks] == [5120, 10]

    # Verify exact candidate union & lexical rank feature on both blocks.
    b0, b1 = tok_blocks[0][1], tok_blocks[1][1]
    assert b0.index[0].tolist()[:35] == list(range(32)) + [-1, 32, 35]
    assert b0.features[0, [2, 33, 34], 3].tolist() == [0.0, 1.0, 2.0]
    assert b1.index[-1].tolist()[:34] == list(range(32)) + [34, -1]
    assert b1.features[-1, 32, 3].item() == 0.0

    # Also check 2D torch.Tensor return from screen_tokenized.
    class _TensorScreener:
        def screen_tokenized(self, tok_block, k):
            rows = torch.full((len(tok_block), k), -1, dtype=torch.long)
            for i, tok in enumerate(tok_block):
                vals = expected_lex(tok["raw"])
                rows[i, :len(vals)] = torch.tensor(vals, dtype=torch.long)
            return rows

    lex_tok.gpu_screener = lambda dev: _TensorScreener()
    tensor_block = list(table_tok.scored_blocks(texts_small, pool_sentinel, scorer))[0][1]
    torch.testing.assert_close(tensor_block.index, cpu_batch.index)


def test_scorer_compile_flags_compiled_features_hook_and_fast_compile_wiring(tmp_path, monkeypatch):
    monkeypatch.delenv("ROR_COMPILE_SCORER", raising=False)
    cuda_table = SimpleNamespace(device=torch.device("cuda:0"))
    cpu_table = SimpleNamespace(device=torch.device("cpu"))

    # Default is off unless ROR_COMPILE_SCORER=1 is explicitly enabled.
    s_default_off = InteractionScorer(cuda_table, compile=True)
    assert s_default_off._compile is False and s_default_off._compiled is False

    monkeypatch.setenv("ROR_COMPILE_SCORER", "1")
    s_cuda_on = InteractionScorer(cuda_table, compile=True)
    assert s_cuda_on._compile is True and s_cuda_on._compiled is True

    s_cuda_off = InteractionScorer(cuda_table, compile=False)
    assert s_cuda_off._compile is False and s_cuda_off._compiled is False

    s_cpu = InteractionScorer(cpu_table, compile=True)
    assert s_cpu._compile is True and s_cpu._compiled is False

    monkeypatch.setenv("ROR_COMPILE_SCORER", "0")
    s_env_off = InteractionScorer(cuda_table, compile=True)
    assert s_env_off._compile is False and s_env_off._compiled is False
    monkeypatch.delenv("ROR_COMPILE_SCORER", raising=False)

    # Verify compiled_interaction_features hook in _prepare passes compile_enabled=scorer._compiled.
    names, retriever = _make_index_fixture(tmp_path, monkeypatch, n_records=34)
    lex = SimpleNamespace(ror_ids=names, many_indices=lambda texts, k: [[33] for _ in texts], submit_indices=None)
    table = InteractionIndex(
        SimpleNamespace(k=32, lexical_k=10, cap=42, retriever=retriever, lexical=lex),
        tmp_path,
    )
    hook_calls = []

    def fake_compiled_feats(*args, compile_enabled=False, **kwargs):
        hook_calls.append(compile_enabled)
        return interaction.interaction_features(*args, **kwargs)

    monkeypatch.setattr(interaction, "compiled_interaction_features", fake_compiled_feats)

    class _CallableScorer:
        def __init__(self, compiled):
            self._compiled = compiled

        def eval(self):
            return self

        def __call__(self, slots, part):
            return torch.zeros((part.index.size(0), part.index.size(1)))

        def decisions(self, batch, logits, risk=False):
            return logits.sigmoid(), None

    # On CPU, compiled_interaction_features is NOT called.
    table.prepare_scored(["alpha"], None, _CallableScorer(True))
    assert hook_calls == []

    # On CUDA with scorer != None, compiled_interaction_features IS called with scorer._compiled.
    saved_ix = torch.arange(34).unsqueeze(0)
    saved_ix = torch.cat((saved_ix[:, :32], torch.full((1, 10), -1, dtype=torch.long)), dim=1)
    saved_lex = torch.full((1, 42), 10, dtype=torch.long)
    table.device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    table._prepare(["alpha"], None, (saved_ix, saved_lex), scorer=_CallableScorer(True))
    table._prepare(["alpha"], None, (saved_ix, saved_lex), scorer=_CallableScorer(False))
    # With scorer=None, falls back to interaction_features even on CUDA.
    table._prepare(["alpha"], None, (saved_ix, saved_lex), scorer=None)
    assert hook_calls == [True, False]

    # Verify FastMatcher forwards compile=True and compile=False to InteractionMatcher.from_checkpoint.
    folder = tmp_path / "fast_bundle"
    for name in fast.MODEL_FILES:
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name, encoding="utf-8")
    BenefitRouter().save(folder / "router.safetensors", folder / "scorer.safetensors", folder / "reviewer.safetensors")
    records = tmp_path / "rec_dir"
    records.mkdir()
    rec_file = records / "train.jsonl"
    write_jsonl(str(rec_file), [
        {"ror_id": f"r{i}", "name": f"Org {i}", "labels": [], "aliases": [], "acronyms": [], "places": [], "text": f"Org {i}"}
        for i in range(4)
    ])
    write_manifest(folder, schema="ror-fast-v1", records_sha256=sha256(rec_file))

    seen_compile = []
    base = SimpleNamespace(
        seed=1363,
        lexical=object(),
        retriever=SimpleNamespace(device=torch.device("cpu"), ids=["r0", "r1", "r2", "r3"]),
        set_model=object(),
    )
    rev = SimpleNamespace(
        model=SimpleNamespace(enc=SimpleNamespace(layers=range(22))),
        cfg={"calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5},
        device=torch.device("cpu"),
    )
    monkeypatch.setattr(fast, "Matcher", lambda *a, **kw: base)
    monkeypatch.setattr(fast, "load_reviewer", lambda *a, **kw: rev)

    def _capture_from_ckpt(m, r, p, **kw):
        seen_compile.append(kw.get("compile"))
        return InteractionMatcher(SimpleNamespace(m=m), object())

    monkeypatch.setattr(fast.InteractionMatcher, "from_checkpoint", _capture_from_ckpt)
    fast.FastMatcher(records, folder, device="cpu", compile=True)
    fast.FastMatcher(records, folder, device="cpu", compile=False)
    assert seen_compile == [True, False]


@pytest.fixture
def shards_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import shards as mod
    return mod


@pytest.fixture
def proc_dummy_python(tmp_path):
    """Stub python recording CUDA_VISIBLE_DEVICES and part filename, with optional failure on a specific part."""
    pkg = tmp_path / "fake_pkg"
    inf = pkg / "ror_set_point" / "inference"
    inf.mkdir(parents=True)
    (pkg / "ror_set_point" / "__init__.py").write_text("", encoding="utf-8")
    (inf / "__init__.py").write_text("", encoding="utf-8")
    (inf / "match.py").write_text(
        """
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--text-field", default="text")
ap.add_argument("--id-field", default="id")
ap.add_argument("--fail-part")
ap.add_argument("--fail-after", type=int, default=0)
ap.add_argument("--sentinel-dir")
ap.add_argument("--log-file")
a, _ = ap.parse_known_args()

gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
part_name = os.path.basename(a.input)
print(f"starting {part_name} on device {gpu}", flush=True)

done = 0
if a.resume and os.path.exists(a.out):
    with open(a.out, encoding="utf-8") as fp:
        done = sum(1 for _ in fp)

with open(a.input, encoding="utf-8") as fp:
    rows = [json.loads(line) for line in fp]

should_fail = False
if a.fail_part is not None and part_name == a.fail_part and a.sentinel_dir:
    sentinel = os.path.join(a.sentinel_dir, f"failed-{part_name}")
    if not os.path.exists(sentinel):
        should_fail = True
        with open(sentinel, "w", encoding="utf-8") as sf:
            sf.write("failed\\n")

mode = "a" if a.resume else "w"
written = 0
with open(a.out, mode, encoding="utf-8") as out:
    for row in rows[done:]:
        if should_fail and written >= a.fail_after:
            sys.exit(1)
        out.write(json.dumps({
            "id": row[a.id_field],
            "text": row[a.text_field],
            "gpu": gpu,
            "part": part_name,
        }, ensure_ascii=False) + "\\n")
        out.flush()
        if a.log_file:
            with open(a.log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"part": part_name, "gpu": gpu, "id": row[a.id_field]}) + "\\n")
        written += 1
if should_fail:
    sys.exit(1)
""",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake-python"
    wrapper.write_text(f'#!/bin/sh\nPYTHONPATH="{pkg}" exec "{sys.executable}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(wrapper)


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
def test_shards_procs_per_gpu_end_to_end_and_resume(
    shards_mod, proc_dummy_python, tmp_path, monkeypatch, capsys, partition
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6,7")
    texts = [f"Institution {i % 15} campus {i}" for i in range(45)]
    # Add exact repeats to confirm hash locality across intra-GPU parts.
    texts[5] = texts[0]
    texts[25] = texts[0]
    in_rows = [{"id": f"row-{i}", "text": t} for i, t in enumerate(texts)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in in_rows), encoding="utf-8")
    out = tmp_path / f"out_{partition}.jsonl"
    work = tmp_path / f"work_{partition}"
    sentinel = tmp_path / f"sentinel_{partition}"
    sentinel.mkdir()
    log_file = tmp_path / f"log_{partition}.jsonl"

    argv = [
        "--gpus", "1", "--procs-per-gpu", "3", "--partition", partition,
        "--input", str(inp), "--out", str(out), "--work", str(work),
        "--python", proc_dummy_python, "--", "run",
        "--fail-part", "part-01.jsonl", "--fail-after", "1",
        "--sentinel-dir", str(sentinel), "--log-file", str(log_file),
    ]
    with pytest.raises(SystemExit, match=r"GPUs \[1\]"):
        shards_mod.main(argv)

    err = capsys.readouterr().err
    assert "[gpu 0.0]" in err and "[gpu 0.1]" in err and "[gpu 0.2]" in err

    parts_dir = tmp_path / f"out_{partition}.jsonl.parts"
    plan = json.loads((parts_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["parts"] == 3
    assert plan["gpus"] == 1
    assert plan["procs_per_gpu"] == 3
    assert plan["rows"] == 45
    assert sum(plan["part_rows"]) == 45

    # Changing --procs-per-gpu (whether changing total_parts or keeping total_parts equal) is rejected!
    with pytest.raises(SystemExit, match="another input"):
        shards_mod.main([
            "--gpus", "1", "--procs-per-gpu", "2", "--partition", partition,
            "--input", str(inp), "--out", str(out), "--work", str(work),
            "--python", proc_dummy_python, "--", "run",
        ])
    with pytest.raises(SystemExit, match="another input"):
        shards_mod.main([
            "--gpus", "3", "--procs-per-gpu", "1", "--partition", partition,
            "--input", str(inp), "--out", str(out), "--work", str(work),
            "--python", proc_dummy_python, "--", "run",
        ])

    # Resume with matching --gpus 1 --procs-per-gpu 3 finishes only the remaining rows of part-01.
    before = len(log_file.read_text(encoding="utf-8").splitlines())
    shards_mod.main(argv)
    assert not parts_dir.exists()

    out_rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["text"]) for r in out_rows] == [(r["id"], r["text"]) for r in in_rows]
    # All 3 processes ran on the first masked GPU ("5").
    assert {r["gpu"] for r in out_rows} == {"5"}
    assert {r["part"] for r in out_rows} == {"part-00.jsonl", "part-01.jsonl", "part-02.jsonl"}
    if partition == "hash":
        assert out_rows[0]["part"] == out_rows[5]["part"] == out_rows[25]["part"]
    resumed = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()[before:]]
    assert len(resumed) == plan["part_rows"][1] - 1
    assert {e["part"] for e in resumed} == {"part-01.jsonl"}


def test_shards_multi_gpu_procs_mapping_and_validation(shards_mod, proc_dummy_python, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    in_rows = [{"id": str(i), "text": f"Uni {i}"} for i in range(24)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in in_rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"

    with pytest.raises(SystemExit, match="at least 1"):
        shards_mod.main([
            "--gpus", "1", "--procs-per-gpu", "0",
            "--input", str(inp), "--out", str(out), "--work", str(tmp_path / "w0"),
            "--python", proc_dummy_python, "--", "run",
        ])

    shards_mod.main([
        "--gpus", "2", "--procs-per-gpu", "2", "--partition", "contiguous",
        "--input", str(inp), "--out", str(out), "--work", str(tmp_path / "w2x2"),
        "--python", proc_dummy_python, "--", "run",
    ])
    err = capsys.readouterr().err
    for tag in ("[gpu 0.0]", "[gpu 0.1]", "[gpu 1.0]", "[gpu 1.1]"):
        assert tag in err
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    part_to_gpu = {r["part"]: r["gpu"] for r in rows}
    assert part_to_gpu == {
        "part-00.jsonl": "3",
        "part-01.jsonl": "3",
        "part-02.jsonl": "7",
        "part-03.jsonl": "7",
    }

    # Legacy plan (no procs_per_gpu key) remains resumable when --procs-per-gpu is omitted (default 1).
    legacy_out = tmp_path / "legacy.jsonl"
    legacy_parts = tmp_path / "legacy.jsonl.parts"
    legacy_parts.mkdir()
    (legacy_parts / "plan.json").write_text(json.dumps({
        "input": os.path.abspath(inp), "rows": 24, "parts": 2, "partition": "contiguous", "part_rows": [12, 12],
    }), encoding="utf-8")
    # Mismatching --procs-per-gpu 2 against legacy plan fails fast.
    with pytest.raises(SystemExit, match="another input"):
        shards_mod.main([
            "--gpus", "1", "--procs-per-gpu", "2", "--partition", "contiguous",
            "--input", str(inp), "--out", str(legacy_out), "--work", str(tmp_path / "wl"),
            "--python", proc_dummy_python, "--", "run",
        ])


def test_match_sh_procs_per_gpu_threading_and_prewarm(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    # Fake nvidia-smi returning 1 GPU, fake nproc returning 23 vCPUs.
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text('#!/bin/sh\nif [ "$1" = "-L" ]; then echo "GPU 0: H200"; else echo "H200, 143771 MiB"; fi\n')
    nvidia.chmod(0o755)
    nproc = fake_bin / "nproc"
    nproc.write_text("#!/bin/sh\necho 23\n")
    nproc.chmod(0o755)

    # Fake Python logger capturing every invocation and env vars.
    invocations = tmp_path / "invocations.jsonl"
    fake_py = tmp_path / "fake_py"
    fake_py.write_text(
        f"""#!{sys.executable}
import json, os, sys
entry = {{
    "argv": sys.argv[1:],
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
}}
with open({str(invocations)!r}, "a", encoding="utf-8") as fp:
    fp.write(json.dumps(entry) + "\\n")
if "--out" in sys.argv:
    out_path = sys.argv[sys.argv.index("--out") + 1]
    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write('{{"id": "0"}}\\n')
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    fast_dir = tmp_path / "fast"
    fast_dir.mkdir()
    (fast_dir / "manifest.json").write_text("{}", encoding="utf-8")
    rec_dir = tmp_path / "records"
    rec_dir.mkdir()
    (rec_dir / "records.jsonl").write_text('{"ror_id": "r0"}\n', encoding="utf-8")
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"id": "0", "text": "MIT"}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"

    env = dict(os.environ)
    env.update({
        "PATH": f"{fake_bin}:{env.get('PATH', '')}",
        "CODE": str(repo),
        "WORK": str(tmp_path / "work"),
        "PY": str(fake_py),
        "INPUT": str(inp),
        "OUT": str(out),
        "FAST": str(fast_dir),
        "RECORDS": str(rec_dir),
        "PROCS_PER_GPU": "3",
    })
    env.pop("WORKERS", None)
    env.pop("RAYON_NUM_THREADS", None)

    actual_cpus = int(
        subprocess.check_output(
            ["bash", "-c", f"source {str(repo / 'jobs/lib.sh')!r}; cpus"],
            env=env,
            text=True,
        ).strip()
    )
    per_proc = actual_cpus // 3
    expected_workers = str(max(1, per_proc - 1))
    expected_rayon = str(min(8, per_proc // 3) if per_proc > 4 else 1)

    res = subprocess.run(["bash", str(repo / "jobs" / "match.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    calls = [json.loads(line) for line in invocations.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    # Call 0: single-GPU ensure_fast_cache prewarm.
    assert calls[0]["argv"][0] == "-c"
    assert "ensure_fast_cache" in calls[0]["argv"][1]
    assert calls[0]["CUDA_VISIBLE_DEVICES"] == "0"
    assert calls[0]["RAYON_NUM_THREADS"] == expected_rayon
    # Call 1: shards.py invoked with --gpus 1 --procs-per-gpu 3 and budgeted --workers.
    shard_argv = calls[1]["argv"]
    assert shard_argv[0].endswith("jobs/shards.py")
    assert shard_argv[shard_argv.index("--gpus") + 1] == "1"
    assert shard_argv[shard_argv.index("--procs-per-gpu") + 1] == "3"
    assert shard_argv[shard_argv.index("--workers") + 1] == expected_workers

    # Verify gpus() in jobs/lib.sh honors CUDA_VISIBLE_DEVICES masks (including whitespace and empty mask).
    masked_2 = subprocess.check_output(
        ["bash", "-c", f"source {str(repo / 'jobs/lib.sh')!r}; CUDA_VISIBLE_DEVICES=' 2 , 5 ' gpus"],
        env=env,
        text=True,
    ).strip()
    assert masked_2 == "2"
    masked_0 = subprocess.check_output(
        ["bash", "-c", f"source {str(repo / 'jobs/lib.sh')!r}; CUDA_VISIBLE_DEVICES='' gpus"],
        env=env,
        text=True,
    ).strip()
    assert masked_0 == "0"

    # Resuming a sharded OUT.parts/plan.json with single-process PROCS_PER_GPU=1 fails fast instead of discarding shards.
    parts_dir = Path(f"{out}.parts")
    parts_dir.mkdir(exist_ok=True)
    (parts_dir / "plan.json").write_text('{"gpus": 1, "procs_per_gpu": 2}', encoding="utf-8")
    orphan_env = dict(env, PROCS_PER_GPU="1")
    orphan = subprocess.run(["bash", str(repo / "jobs" / "match.sh")], env=orphan_env, capture_output=True, text=True)
    assert orphan.returncode != 0 and "plan.json exists from a sharded run" in orphan.stderr
    shutil.rmtree(parts_dir)

    # Invalid PROCS_PER_GPU fails cleanly.
    bad_env = dict(env, PROCS_PER_GPU="0")
    bad = subprocess.run(["bash", str(repo / "jobs" / "match.sh")], env=bad_env, capture_output=True, text=True)
    assert bad.returncode != 0 and "positive integer" in bad.stderr

    # PROCS_PER_GPU > 1 with 0 GPUs fails cleanly.
    no_gpu_bin = tmp_path / "bin_nogpu"
    no_gpu_bin.mkdir()
    shutil.copy2(nproc, no_gpu_bin / "nproc")
    nvidia_zero = no_gpu_bin / "nvidia-smi"
    nvidia_zero.write_text("#!/bin/sh\nexit 0\n")
    nvidia_zero.chmod(0o755)
    nogpu_env = dict(env, PATH=f"{no_gpu_bin}:{os.environ.get('PATH', '')}", PROCS_PER_GPU="2")
    nogpu = subprocess.run(["bash", str(repo / "jobs" / "match.sh")], env=nogpu_env, capture_output=True, text=True)
    assert nogpu.returncode != 0 and "requires at least 1 GPU" in nogpu.stderr
