import pytest
import torch
import torch.nn as nn
from sentence_transformers.models import Dense, Normalize, Pooling
from tokenizers import Tokenizer, models as token_models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from ror_set_point.inference import interaction_encoder, interaction_features as feat_mod
from ror_set_point.inference.interaction import _quantize_int8
from ror_set_point.inference.interaction_encoder import (
    _can_use_unpadded_xlmr,
    _fused_qkv,
    _unpadded_xlmr_forward,
    encode_interactions,
)
from ror_set_point.inference.interaction_features import (
    compiled_interaction_features,
    interaction_features,
)


def _reference_varlen_qkvpacked_sdpa(qkv, cu_seqlens, max_seqlen, dropout_p=0.0):
    """Pure-PyTorch varlen SDPA reference matching flash_attn_varlen_qkvpacked_func."""
    assert dropout_p == 0.0
    total, three, num_heads, head_dim = qkv.shape
    assert three == 3
    cu = cu_seqlens.tolist()
    assert cu[0] == 0 and cu[-1] == total
    assert max(b - a for a, b in zip(cu[:-1], cu[1:])) == max_seqlen
    out = torch.empty((total, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    for start, end in zip(cu[:-1], cu[1:]):
        q = qkv[start:end, 0].transpose(0, 1).unsqueeze(0)
        k = qkv[start:end, 1].transpose(0, 1).unsqueeze(0)
        v = qkv[start:end, 2].transpose(0, 1).unsqueeze(0)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        out[start:end] = attn.squeeze(0).transpose(0, 1)
    return out


class _TransformerBlock(nn.Module):
    def __init__(self, auto_model, tokenizer, do_lower_case=True):
        super().__init__()
        self.auto_model = auto_model
        self.tokenizer = tokenizer
        self.do_lower_case = do_lower_case

    def get_word_embedding_dimension(self):
        return self.auto_model.config.hidden_size

    def forward(self, features):
        out = self.auto_model(
            input_ids=features["input_ids"],
            attention_mask=features["attention_mask"],
            return_dict=True,
        )
        features["token_embeddings"] = out.last_hidden_state
        return features


class _XLMRSentenceModel(nn.Sequential):
    def __init__(self, modules, tokenizer, prompts=None):
        super().__init__(*modules)
        self.tokenizer = tokenizer
        self.prompts = prompts or {"query": "query: ", "passage": "passage: "}

    @property
    def device(self):
        return self[0].auto_model.embeddings.word_embeddings.weight.device


def _build_tokenizer():
    words = (
        "<s> <pad> </s> <unk> query passage : , . ; ! ? - "
        "a b c d e f g h i j k l m n o p q r s t u v w x y z "
        "tokyo mit lab dept univ center institute hospital"
    ).split()
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(token_models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_input_names=["input_ids", "attention_mask"],
    )


def _build_model(
    *,
    num_layers=3,
    hidden_size=24,
    num_heads=3,
    intermediate_size=48,
    max_position_embeddings=96,
    pooling_kwargs=None,
    extra_modules=(),
    dtype=torch.float32,
    seed=17,
):
    torch.manual_seed(seed)
    tokenizer = _build_tokenizer()
    cfg = XLMRobertaConfig(
        vocab_size=tokenizer.vocab_size,
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        max_position_embeddings=max_position_embeddings,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    auto = XLMRobertaModel(cfg).to(dtype=dtype).eval()
    tr = _TransformerBlock(auto, tokenizer, do_lower_case=True)
    pool = Pooling(hidden_size, **(pooling_kwargs or {"pooling_mode_mean_tokens": True}))
    modules = [tr, pool, *extra_modules]
    return _XLMRSentenceModel(modules, tokenizer).eval()


def _enable_cpu_unpadded(monkeypatch):
    monkeypatch.setattr(interaction_encoder, "_get_flash_varlen_qkvpacked", lambda: _reference_varlen_qkvpacked_sdpa)
    monkeypatch.setattr(interaction_encoder, "_can_use_unpadded_xlmr", lambda model, device, packed: bool(packed))


def test_unpadded_xlmr_forward_matches_transformers_exactly():
    model = _build_model(num_layers=3, hidden_size=24, num_heads=3)
    auto = model[0].auto_model
    tok = model.tokenizer
    pad = tok.pad_token_id

    seqs = [
        tok("query: a b c tokyo")["input_ids"],
        tok("query: a <pad> b")["input_ids"],
        tok("query:")["input_ids"],
        tok("query: " + " ".join(["mit", "lab", "dept"] * 6))["input_ids"],
    ]
    width = max(len(s) for s in seqs)
    padded_ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, s in enumerate(seqs):
        padded_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[row, : len(s)] = 1

    with torch.no_grad():
        ref = auto(input_ids=padded_ids, attention_mask=mask, output_hidden_states=True, return_dict=True)

        flat_ids = torch.tensor([t for s in seqs for t in s], dtype=torch.int32)
        lens = torch.tensor([len(s) for s in seqs], dtype=torch.int32)
        cu = torch.zeros(len(seqs) + 1, dtype=torch.int32)
        cu[1:] = lens.cumsum(0)
        # Exact RoBERTa position IDs for packed sequences.
        pos_list = []
        for s in seqs:
            inc = 0
            for t in s:
                if t == pad:
                    pos_list.append(pad)
                else:
                    inc += 1
                    pos_list.append(pad + inc)
        flat_pos = torch.tensor(pos_list, dtype=torch.int32)

        final_h, layer2_h = _unpadded_xlmr_forward(
            auto,
            flat_ids,
            flat_pos,
            cu,
            int(lens.max()),
            token_layer=2,
            attn_fn=_reference_varlen_qkvpacked_sdpa,
        )

    for row, s in enumerate(seqs):
        start, end = int(cu[row]), int(cu[row + 1])
        torch.testing.assert_close(final_h[start:end], ref.last_hidden_state[row, : len(s)], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(layer2_h[start:end], ref.hidden_states[2][row, : len(s)], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("prompt", ["query", "passage"])
@pytest.mark.parametrize("token_layer", [None, 2, 3])
@pytest.mark.parametrize("batch_tokens", [131072, 24])
@pytest.mark.parametrize("with_normalize", [False, True])
def test_unpadded_encode_interactions_matches_padded_all_edge_cases(
    monkeypatch, prompt, token_layer, batch_tokens, with_normalize
):
    extra = (Normalize(),) if with_normalize else ()
    model = _build_model(num_layers=3, hidden_size=24, num_heads=3, max_position_embeddings=96, extra_modules=extra)
    _enable_cpu_unpadded(monkeypatch)

    texts = [
        "",                                              # empty string
        "   ",                                           # whitespace only
        "<pad> <unk> <s> </s>",                          # special tokens only -> counts == 0
        ", . ; ! ? -",                                   # punctuation
        "a",                                             # 1 content token (only quarter 0 non-zero)
        "a b",                                           # 2 content tokens (quarters 0, 2)
        "a b c",                                         # 3 content tokens (quarters 0, 1, 2)
        "a b c d",                                       # 4 content tokens (all 4 quarters)
        "a <pad> b <unk> c",                             # embedded special/pad tokens
        " ".join(["a", "b", "c", "d", "tokyo", "mit"] * 10),  # 60 tokens > token_limit=48 (fits max_length=72)
        " ".join(["univ", "center", "hospital", "lab"] * 25), # 100 tokens > max_length=72 (truncation!)
    ]

    ref = encode_interactions(
        model, texts, prompt, max_length=72, batch_size=3, token_limit=48, token_layer=token_layer, packed=False
    )
    got = encode_interactions(
        model,
        texts,
        prompt,
        max_length=72,
        batch_size=3,
        token_limit=48,
        token_layer=token_layer,
        packed=True,
        batch_tokens=batch_tokens,
    )

    assert len(got) == len(ref) == (4 if token_layer is None else 5)
    assert torch.equal(got[3], ref[3])
    for idx in (0, 1, 2):
        torch.testing.assert_close(got[idx], ref[idx], rtol=1e-5, atol=1e-5)
    if token_layer is not None:
        torch.testing.assert_close(got[4], ref[4], rtol=1e-5, atol=1e-5)

    # Explicit edge-case checks on slots and padding.
    pooled, slots, vectors, token_ids = got[:4]
    # Empty, whitespace, and special-only strings have zero slots and -1 IDs.
    for row in (0, 1, 2):
        assert not slots[row].any()
        assert (token_ids[row] == -1).all()
        assert not vectors[row].any()
    # 1-token string has only quarter 0 non-zero; quarters 1..3 are all zeros.
    assert slots[4, 0].norm().item() == pytest.approx(1.0, abs=1e-5)
    assert not slots[4, 1:].any()
    # 2-token string populates quarters 0 and 2, leaves 1 and 3 zero.
    assert slots[5, 0].norm().item() == pytest.approx(1.0, abs=1e-5)
    assert not slots[5, 1].any()
    assert slots[5, 2].norm().item() == pytest.approx(1.0, abs=1e-5)
    assert not slots[5, 3].any()
    # 3-token string populates quarters 0, 1, 2, leaves 3 zero.
    assert not slots[6, 3].any()
    # 4-token string populates all 4 quarters.
    torch.testing.assert_close(slots[7].norm(dim=-1), torch.ones(4), rtol=1e-5, atol=1e-5)
    # Long string (> token_limit=48) fills all 48 slots and stays normalized.
    assert (token_ids[9] >= 0).all()
    assert pooled.shape == (len(texts), 24)


def test_unpadded_encode_interactions_empty_list(monkeypatch):
    model = _build_model(num_layers=2, hidden_size=16, num_heads=2)
    _enable_cpu_unpadded(monkeypatch)

    for token_layer in (None, 2):
        ref = encode_interactions(model, [], "query", max_length=32, token_limit=48, token_layer=token_layer, packed=False)
        got = encode_interactions(model, [], "query", max_length=32, token_limit=48, token_layer=token_layer, packed=True)
        assert [tuple(x.shape) for x in got] == [tuple(x.shape) for x in ref]
        assert got[3].dtype == torch.int32


def test_ror_e5_packed_env_var_controls_default(monkeypatch):
    model = _build_model(num_layers=2, hidden_size=16, num_heads=2)
    calls = []

    def spy_can_use(m, dev, packed):
        calls.append(packed)
        return False

    monkeypatch.setattr(interaction_encoder, "_can_use_unpadded_xlmr", spy_can_use)
    monkeypatch.delenv("ROR_E5_PACKED", raising=False)
    encode_interactions(model, ["a b"], "query", max_length=16)
    assert calls[-1] is False

    monkeypatch.setenv("ROR_E5_PACKED", "0")
    encode_interactions(model, ["a b"], "query", max_length=16)
    assert calls[-1] is False

    encode_interactions(model, ["a b"], "query", max_length=16, packed=True)
    assert calls[-1] is True

    monkeypatch.setenv("ROR_E5_PACKED", "1")
    encode_interactions(model, ["a b"], "query", max_length=16)
    assert calls[-1] is True


def test_fused_qkv_cache_invalidation_on_inplace_weight_and_bias_edits():
    model = _build_model(num_layers=2, hidden_size=16, num_heads=2)
    auto = model[0].auto_model
    self_attn = auto.encoder.layer[0].attention.self

    w1, b1 = _fused_qkv(self_attn)
    w2, b2 = _fused_qkv(self_attn)
    assert w1 is w2 and b1 is b2

    flat_ids = torch.tensor([0, 4, 6, 7, 2], dtype=torch.int32)
    flat_pos = torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32)
    cu = torch.tensor([0, 5], dtype=torch.int32)

    with torch.no_grad():
        out_before, _ = _unpadded_xlmr_forward(
            auto, flat_ids, flat_pos, cu, 5, attn_fn=_reference_varlen_qkvpacked_sdpa
        )
        ref_before = auto(input_ids=flat_ids.unsqueeze(0).long()).last_hidden_state[0]
        torch.testing.assert_close(out_before, ref_before, rtol=1e-5, atol=1e-5)

        # In-place weight edit (non-constant so it is not in the nullspace of LayerNorm output)
        # must invalidate the fused QKV cache and match the updated XLMRobertaModel.
        delta_w = torch.linspace(-0.5, 0.5, self_attn.query.weight.numel()).view_as(self_attn.query.weight)
        self_attn.query.weight.add_(delta_w)
        w3, _ = _fused_qkv(self_attn)
        assert w3 is not w1
        out_after_w, _ = _unpadded_xlmr_forward(
            auto, flat_ids, flat_pos, cu, 5, attn_fn=_reference_varlen_qkvpacked_sdpa
        )
        ref_after_w = auto(input_ids=flat_ids.unsqueeze(0).long()).last_hidden_state[0]
        torch.testing.assert_close(out_after_w, ref_after_w, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out_after_w, out_before)

        # In-place bias edit must also invalidate the fused QKV cache.
        delta_b = torch.linspace(-0.4, 0.6, self_attn.value.bias.numel())
        self_attn.value.bias.add_(delta_b)
        _, b4 = _fused_qkv(self_attn)
        assert b4 is not b1
        out_after_b, _ = _unpadded_xlmr_forward(
            auto, flat_ids, flat_pos, cu, 5, attn_fn=_reference_varlen_qkvpacked_sdpa
        )
        ref_after_b = auto(input_ids=flat_ids.unsqueeze(0).long()).last_hidden_state[0]
        torch.testing.assert_close(out_after_b, ref_after_b, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out_after_b, out_after_w)

        # Replacing a weight tensor (new data_ptr) must also invalidate the fused QKV cache.
        self_attn.key.weight = nn.Parameter(self_attn.key.weight.detach().clone() * -1.5)
        w5, _ = _fused_qkv(self_attn)
        assert w5 is not w3
        out_after_replace, _ = _unpadded_xlmr_forward(
            auto, flat_ids, flat_pos, cu, 5, attn_fn=_reference_varlen_qkvpacked_sdpa
        )
        ref_after_replace = auto(input_ids=flat_ids.unsqueeze(0).long()).last_hidden_state[0]
        torch.testing.assert_close(out_after_replace, ref_after_replace, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out_after_replace, out_after_b)


def test_can_use_unpadded_xlmr_guards(monkeypatch):
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    monkeypatch.setattr(interaction_encoder, "_get_flash_varlen_qkvpacked", lambda: _reference_varlen_qkvpacked_sdpa)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))

    with torch.no_grad():
        fp16_model = _build_model(num_layers=2, hidden_size=16, num_heads=2, dtype=torch.float16)
        bf16_model = _build_model(num_layers=2, hidden_size=16, num_heads=2, dtype=torch.bfloat16)
        fp32_model = _build_model(num_layers=2, hidden_size=16, num_heads=2, dtype=torch.float32)
        norm_model = _build_model(
            num_layers=2, hidden_size=16, num_heads=2, dtype=torch.float16, extra_modules=(Normalize(),)
        )
        dense_model = _build_model(
            num_layers=2, hidden_size=16, num_heads=2, dtype=torch.float16, extra_modules=(Dense(16, 16),)
        )
        norm_dense_model = _build_model(
            num_layers=2,
            hidden_size=16,
            num_heads=2,
            dtype=torch.float16,
            extra_modules=(Normalize(), Dense(16, 16)),
        )
        cls_pool_model = _build_model(
            num_layers=2,
            hidden_size=16,
            num_heads=2,
            dtype=torch.float16,
            pooling_kwargs={"pooling_mode_mean_tokens": True, "pooling_mode_cls_token": True},
        )
        max_pool_model = _build_model(
            num_layers=2,
            hidden_size=16,
            num_heads=2,
            dtype=torch.float16,
            pooling_kwargs={"pooling_mode_mean_tokens": False, "pooling_mode_max_tokens": True},
        )

        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is True
        assert _can_use_unpadded_xlmr(bf16_model, cuda, packed=True) is True
        assert _can_use_unpadded_xlmr(norm_model, cuda, packed=True) is True

        # Pre-Ampere (< SM80, e.g. Turing T4 SM75) is rejected.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is True

        # Subclasses of nn.Linear (such as LoRA or quantized linears) and padding_idx=None are rejected.
        class _SubLinear(nn.Linear):
            pass

        orig_q = fp16_model[0].auto_model.encoder.layer[0].attention.self.query
        fp16_model[0].auto_model.encoder.layer[0].attention.self.query = _SubLinear(16, 16, dtype=torch.float16)
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False
        fp16_model[0].auto_model.encoder.layer[0].attention.self.query = orig_q

        orig_pad = fp16_model[0].auto_model.embeddings.padding_idx
        fp16_model[0].auto_model.embeddings.padding_idx = None
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False
        fp16_model[0].auto_model.embeddings.padding_idx = orig_pad

        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=False) is False
        assert _can_use_unpadded_xlmr(fp16_model, cpu, packed=True) is False
        assert _can_use_unpadded_xlmr(fp32_model, cuda, packed=True) is False
        assert _can_use_unpadded_xlmr(dense_model, cuda, packed=True) is False
        assert _can_use_unpadded_xlmr(norm_dense_model, cuda, packed=True) is False
        assert _can_use_unpadded_xlmr(cls_pool_model, cuda, packed=True) is False
        assert _can_use_unpadded_xlmr(max_pool_model, cuda, packed=True) is False

        # Non-absolute position embeddings or project_in are rejected.
        fp16_model[0].auto_model.config.position_embedding_type = "relative_key"
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False
        fp16_model[0].auto_model.config.position_embedding_type = "absolute"
        fp16_model[0].auto_model.embeddings.project_in = nn.Linear(16, 16)
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False
        fp16_model[0].auto_model.embeddings.project_in = None

        # Grad enabled is rejected.
        with torch.enable_grad():
            assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False

        # Missing flash_attn is rejected.
        monkeypatch.setattr(interaction_encoder, "_get_flash_varlen_qkvpacked", lambda: None)
        assert _can_use_unpadded_xlmr(fp16_model, cuda, packed=True) is False


def _make_feature_inputs(b, c, t=12, s=10, dim=16, vocab=25, seed=31):
    gen = torch.Generator().manual_seed(seed)
    qvec = torch.nn.functional.normalize(torch.randn(b, t, dim, generator=gen), dim=-1)
    rvec = torch.nn.functional.normalize(torch.randn(max(c + 4, 6), s, dim, generator=gen), dim=-1)
    qids = torch.randint(0, vocab, (b, t), generator=gen, dtype=torch.int32)
    if t > 2:
        qids[:, -2:] = -1
    rids = torch.randint(0, vocab, (rvec.shape[0], s), generator=gen, dtype=torch.int32)
    if s > 2:
        rids[:, -2:] = -1
    index = torch.randint(0, rvec.shape[0], (b, c), generator=gen, dtype=torch.int32)
    if b > 0 and c > 1:
        index[:, -1] = -1
    scores = torch.rand((b, c), generator=gen, dtype=torch.float32) * 2 - 1
    ranks = torch.randint(0, 33, (b, c), generator=gen, dtype=torch.int64)
    lex = torch.randint(0, 11, (b, c), generator=gen, dtype=torch.int64)
    idf = torch.linspace(1.0, 4.0, vocab)
    return qvec, qids, rvec, rids, index, scores, ranks, lex, idf


def test_compiled_interaction_features_matches_eager_across_modes():
    with torch.no_grad():
        # Standard batch, quantized int8 rvec_scale, single candidate, and empty batches.
        for b, c in ((0, 0), (0, 4), (4, 0), (2, 1), (8, 5), (64, 6)):
            args = _make_feature_inputs(b, c)
            ref = interaction_features(*args)
            got = compiled_interaction_features(*args)
            got_nocompile = compiled_interaction_features(*args, compile_enabled=False)
            assert got.shape == (b, c, 48) and got.dtype == torch.float32
            torch.testing.assert_close(got, ref)
            torch.testing.assert_close(got_nocompile, ref)

            qvec, qids, rvec, rids, index, scores, ranks, lex, idf = args
            rvec_q, rvec_scale = _quantize_int8(rvec)
            ref_q = interaction_features(qvec, qids, rvec_q, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale)
            got_q = compiled_interaction_features(
                qvec, qids, rvec_q, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale
            )
            torch.testing.assert_close(got_q, ref_q)

            # Verify padded -1 candidates are strictly zeroed.
            if b > 0 and c > 1:
                assert (got[:, -1] == 0).all()
                assert (got_q[:, -1] == 0).all()


def test_compiled_interaction_features_dynamic_compile_and_fallback(monkeypatch):
    monkeypatch.setattr(feat_mod, "_COMPILED_INTERACTION_FEATURES", None)
    monkeypatch.setattr(feat_mod, "_COMPILE_FAILED", False)
    monkeypatch.setattr(
        feat_mod,
        "_can_compile_features",
        lambda qvec, b, c, compile_enabled: (
            compile_enabled
            and b >= 64
            and c > 0
            and not torch.is_grad_enabled()
            and feat_mod.os.environ.get("ROR_COMPILE_FEATURES", "1") != "0"
        ),
    )

    # Exercise real torch.compile(interaction_features, dynamic=True) through compiled_interaction_features.
    with torch.no_grad():
        for b in (64, 70):
            args = _make_feature_inputs(b, 5, seed=b)
            ref = interaction_features(*args)
            got = compiled_interaction_features(*args)
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

            qvec, qids, rvec, rids, index, scores, ranks, lex, idf = args
            rvec_q, rvec_scale = _quantize_int8(rvec)
            ref_q = interaction_features(qvec, qids, rvec_q, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale)
            got_q = compiled_interaction_features(
                qvec, qids, rvec_q, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale
            )
            torch.testing.assert_close(got_q, ref_q, rtol=1e-5, atol=1e-5)
    assert feat_mod._COMPILED_INTERACTION_FEATURES is not None

    # Verify graceful fallback if compiled handle raises at runtime.
    calls = []

    def broken_compiled(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("simulated inductor failure")

    monkeypatch.setattr(feat_mod, "_COMPILED_INTERACTION_FEATURES", broken_compiled)
    monkeypatch.setattr(feat_mod, "_COMPILE_FAILED", False)
    args = _make_feature_inputs(64, 4, seed=99)
    with torch.no_grad():
        ref = interaction_features(*args)
        got1 = compiled_interaction_features(*args)
        got2 = compiled_interaction_features(*args)
        torch.testing.assert_close(got1, ref)
        torch.testing.assert_close(got2, ref)
    assert calls == [1]
    assert feat_mod._COMPILE_FAILED is True
    assert feat_mod._COMPILED_INTERACTION_FEATURES is None

    # Verify compile construction failure also degrades cleanly to eager.
    monkeypatch.setattr(feat_mod, "_COMPILED_INTERACTION_FEATURES", None)
    monkeypatch.setattr(feat_mod, "_COMPILE_FAILED", False)
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no compiler")))
    assert feat_mod._get_compiled_interaction_features() is None
    assert feat_mod._COMPILE_FAILED is True
    with torch.no_grad():
        got3 = compiled_interaction_features(*args)
        torch.testing.assert_close(got3, ref)


def test_can_compile_features_guards(monkeypatch):
    args = _make_feature_inputs(64, 4, seed=11)
    qvec = args[0]
    # On CPU, _can_compile_features is False.
    with torch.no_grad():
        assert feat_mod._can_compile_features(qvec, 64, 4, True) is False

    class _CudaDummy:
        is_cuda = True

    cuda_qvec = _CudaDummy()
    with torch.no_grad():
        monkeypatch.delenv("ROR_COMPILE_FEATURES", raising=False)
        assert feat_mod._can_compile_features(cuda_qvec, 64, 4, True) is False
        monkeypatch.setenv("ROR_COMPILE_FEATURES", "1")
        assert feat_mod._can_compile_features(cuda_qvec, 64, 4, True) is True
        assert feat_mod._can_compile_features(cuda_qvec, 63, 4, True) is False
        assert feat_mod._can_compile_features(cuda_qvec, 64, 0, True) is False
        assert feat_mod._can_compile_features(cuda_qvec, 64, 4, False) is False
        monkeypatch.setenv("ROR_COMPILE_FEATURES", "0")
        assert feat_mod._can_compile_features(cuda_qvec, 64, 4, True) is False
        monkeypatch.setenv("ROR_COMPILE_FEATURES", "1")
    with torch.enable_grad():
        assert feat_mod._can_compile_features(cuda_qvec, 64, 4, True) is False
