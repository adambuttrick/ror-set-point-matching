"""Frozen E5 features for matching query tokens against precomputed passage tokens."""
from collections import OrderedDict
from functools import lru_cache
import itertools
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import normalize


_DISALLOWED_POOLING_MODES = (
    "pooling_mode_cls_token",
    "pooling_mode_max_tokens",
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
    "pooling_mode_lasttoken",
)

_PIN_TRANSFERS = OrderedDict()
_PIN_LOCK = threading.Lock()
_MAX_PIN_TRANSFERS = 8


class _PinnedTransfer:
    """Double-buffered pinned host staging for asynchronous H2D copies on CUDA."""

    def __init__(self, device):
        self.device = device
        self._lock = threading.Lock()
        with torch.cuda.device(device):
            self._slots = [({}, torch.cuda.Event(), False), ({}, torch.cuda.Event(), False)]

    def sync_all(self):
        with self._lock:
            for idx, (bufs, ev, armed) in enumerate(self._slots):
                if armed:
                    ev.synchronize()
                    self._slots[idx] = (bufs, ev, False)

    def to_device(self, arrays, slot):
        with self._lock:
            idx = slot & 1
            bufs, ev, armed = self._slots[idx]
            if armed:
                ev.synchronize()
                self._slots[idx] = (bufs, ev, False)
            out = []
            enqueued = False
            try:
                for key, arr in enumerate(arrays):
                    src = torch.from_numpy(np.ascontiguousarray(arr))
                    n = src.numel()
                    bkey = (key, src.dtype)
                    buf = bufs.get(bkey)
                    if buf is None or buf.numel() < n:
                        cap = max(n, buf.numel() * 2 if buf is not None else 0)
                        buf = torch.empty(cap, dtype=src.dtype, pin_memory=True)
                        bufs[bkey] = buf
                    view = buf[:n].view(src.shape)
                    view.copy_(src)
                    enqueued = True
                    out.append(view.to(self.device, non_blocking=True))
            finally:
                if enqueued:
                    ev.record(torch.cuda.current_stream(self.device))
                    self._slots[idx] = (bufs, ev, True)
            return tuple(out)


def _to_device(arrays, device, slot):
    if device.type != "cuda":
        return tuple(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in arrays)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    resolved = torch.device("cuda", dev_idx)
    stream_handle = torch.cuda.current_stream(resolved).cuda_stream
    cache_key = (dev_idx, stream_handle)
    evicted = None
    with _PIN_LOCK:
        transfer = _PIN_TRANSFERS.get(cache_key)
        if transfer is not None:
            _PIN_TRANSFERS.move_to_end(cache_key)
        else:
            transfer = _PinnedTransfer(resolved)
            _PIN_TRANSFERS[cache_key] = transfer
            if len(_PIN_TRANSFERS) > _MAX_PIN_TRANSFERS:
                _, evicted = _PIN_TRANSFERS.popitem(last=False)
    if evicted is not None:
        evicted.sync_all()
    return transfer.to_device(arrays, slot)


def _get_flash_varlen_qkvpacked():
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func
    except ImportError:
        return None
    return flash_attn_varlen_qkvpacked_func


def _is_normalize_module(mod):
    try:
        from sentence_transformers.models import Normalize
        return isinstance(mod, Normalize)
    except ImportError:
        return type(mod).__name__ == "Normalize"


def _can_use_unpadded_xlmr(model, device, packed):
    """Return True when model can run through the unpadded varlen FlashAttention-2 XLM-R path."""
    dev = torch.device(device)
    if not packed or dev.type != "cuda" or torch.is_grad_enabled() or not torch.cuda.is_available():
        return False
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)[0] < 8:
        return False
    if _get_flash_varlen_qkvpacked() is None:
        return False
    try:
        n_mods = len(model)
    except TypeError:
        return False
    if n_mods == 3:
        if not _is_normalize_module(model[2]):
            return False
    elif n_mods != 2:
        return False
    pool = model[1]
    if not getattr(pool, "pooling_mode_mean_tokens", False):
        return False
    if any(getattr(pool, mode, False) for mode in _DISALLOWED_POOLING_MODES):
        return False
    auto = getattr(model[0], "auto_model", None)
    if auto is None or getattr(auto, "peft_config", None) is not None:
        return False
    cfg = getattr(auto, "config", None)
    if cfg is None or getattr(cfg, "model_type", None) != "xlm-roberta":
        return False
    if getattr(cfg, "position_embedding_type", "absolute") != "absolute":
        return False
    if getattr(cfg, "is_decoder", False) or getattr(cfg, "add_cross_attention", False):
        return False
    emb = getattr(auto, "embeddings", None)
    enc = getattr(auto, "encoder", None)
    if emb is None or enc is None or not getattr(enc, "layer", None):
        return False
    if getattr(emb, "project_in", None) is not None or not isinstance(getattr(emb, "padding_idx", None), int):
        return False
    w_dtype = emb.word_embeddings.weight.dtype
    w_dev = emb.word_embeddings.weight.device
    if w_dtype not in (torch.float16, torch.bfloat16) or (w_dev.type == "cuda" and w_dev != dev):
        return False
    for layer in enc.layer:
        self_attn = getattr(getattr(layer, "attention", None), "self", None)
        if self_attn is None:
            return False
        head_size = getattr(self_attn, "attention_head_size", 0)
        if not (0 < head_size <= 256):
            return False
        attn_out = getattr(getattr(layer, "attention", None), "output", None)
        inter = getattr(layer, "intermediate", None)
        out_mod = getattr(layer, "output", None)
        linears = (
            getattr(self_attn, "query", None),
            getattr(self_attn, "key", None),
            getattr(self_attn, "value", None),
            getattr(attn_out, "dense", None),
            getattr(inter, "dense", None),
            getattr(out_mod, "dense", None),
        )
        for lin in linears:
            if type(lin) is not torch.nn.Linear or lin.weight.dtype != w_dtype or lin.weight.device != w_dev:
                return False
    return True


def _tensor_sig(t):
    if t is None:
        return None
    return (t._version, t.data_ptr(), t.dtype, t.device, tuple(t.shape))


def _fused_qkv(self_attn):
    """Return cached fused (w_qkv, b_qkv) for XLMRobertaSelfAttention, invalidated on any weight change."""
    qw, kw, vw = self_attn.query.weight, self_attn.key.weight, self_attn.value.weight
    qb, kb, vb = self_attn.query.bias, self_attn.key.bias, self_attn.value.bias
    key = tuple(_tensor_sig(t) for t in (qw, kw, vw, qb, kb, vb))
    cached_key = getattr(self_attn, "_ror_fused_qkv_key", None)
    cached_w = getattr(self_attn, "_ror_fused_qkv_w", None)
    if (
        cached_key == key
        and cached_w is not None
        and cached_w.device == qw.device
        and cached_w.dtype == qw.dtype
    ):
        return cached_w, getattr(self_attn, "_ror_fused_qkv_b", None)
    w_qkv = torch.cat((qw, kw, vw), dim=0)
    if qb is None and kb is None and vb is None:
        b_qkv = None
    else:
        b_qkv = torch.cat(
            (
                torch.zeros(qw.shape[0], device=qw.device, dtype=qw.dtype) if qb is None else qb,
                torch.zeros(kw.shape[0], device=kw.device, dtype=kw.dtype) if kb is None else kb,
                torch.zeros(vw.shape[0], device=vw.device, dtype=vw.dtype) if vb is None else vb,
            ),
            dim=0,
        )
    if "_ror_fused_qkv_w" in self_attn._buffers:
        self_attn._ror_fused_qkv_w = w_qkv
        self_attn._ror_fused_qkv_b = b_qkv
    else:
        self_attn.register_buffer("_ror_fused_qkv_w", w_qkv, persistent=False)
        self_attn.register_buffer("_ror_fused_qkv_b", b_qkv, persistent=False)
    self_attn._ror_fused_qkv_key = key
    return w_qkv, b_qkv


def _unpadded_xlmr_forward(
    auto_model,
    flat_ids,
    flat_pos,
    cu_seqlens,
    max_seqlen,
    token_layer=None,
    attn_fn=None,
):
    """Run XLMRobertaModel layers directly on packed unpadded tokens.

    Returns (final_hidden_states, layer_tokens), where layer_tokens is the hidden state
    after 1-indexed token_layer (or None when token_layer is None).
    """
    if attn_fn is None:
        attn_fn = _get_flash_varlen_qkvpacked()
        if attn_fn is None:
            raise RuntimeError("flash_attn_varlen_qkvpacked_func is not available")
    emb = auto_model.embeddings
    tok_type_emb = emb.token_type_embeddings.weight[0]
    x = emb.word_embeddings(flat_ids) + tok_type_emb
    x = x + emb.position_embeddings(flat_pos)
    x = emb.LayerNorm(x)

    total_tokens = flat_ids.shape[0]
    layer_tokens = None
    for idx, layer in enumerate(auto_model.encoder.layer):
        self_attn = layer.attention.self
        num_heads = self_attn.num_attention_heads
        head_dim = self_attn.attention_head_size
        w_qkv, b_qkv = _fused_qkv(self_attn)
        qkv = F.linear(x, w_qkv, b_qkv).view(total_tokens, 3, num_heads, head_dim)
        attn_out = attn_fn(qkv, cu_seqlens, max_seqlen, 0.0).reshape(total_tokens, num_heads * head_dim)
        del qkv
        x = layer.attention.output.LayerNorm(layer.attention.output.dense(attn_out) + x)
        del attn_out
        inter = layer.intermediate.intermediate_act_fn(layer.intermediate.dense(x))
        x = layer.output.LayerNorm(layer.output.dense(inter) + x)
        del inter
        if token_layer is not None and idx + 1 == token_layer:
            layer_tokens = x
    return x, layer_tokens


def _encode_unpadded_xlmr(
    model,
    tokens,
    lengths,
    order,
    first,
    special_ids,
    projection,
    pooled,
    slots,
    vectors,
    token_ids,
    contextual,
    token_layer,
    token_limit,
    batch_tokens,
    *,
    attn_fn=None,
):
    auto = model[0].auto_model
    device = pooled.device
    dtype = pooled.dtype
    dim = pooled.shape[1]
    padding_idx = auto.embeddings.padding_idx
    t_range = torch.arange(token_limit, device=device)[None, :]

    lengths_list = lengths.tolist()
    batches = []
    cur = []
    cur_tokens = 0
    for idx in order.tolist():
        length = lengths_list[idx]
        if cur and cur_tokens + length > batch_tokens:
            batches.append(cur)
            cur = []
            cur_tokens = 0
        cur.append(idx)
        cur_tokens += length
    if cur:
        batches.append(cur)

    for step, part in enumerate(batches):
        bsz = len(part)
        lens_np = np.fromiter((lengths_list[i] for i in part), dtype=np.int32, count=bsz)
        cu_np = np.empty(bsz + 1, dtype=np.int32)
        cu_np[0] = 0
        np.cumsum(lens_np, out=cu_np[1:])
        total_tokens = int(cu_np[-1])
        max_seqlen = int(lens_np.max())
        flat_ids_np = np.fromiter(
            itertools.chain.from_iterable(tokens[i] for i in part),
            dtype=np.int32,
            count=total_tokens,
        )
        dest_np = np.asarray(part, dtype=np.int64)

        flat_ids, cu_seqlens, lens_t, dest = _to_device((flat_ids_np, cu_np, lens_np, dest_np), device, step)

        seq_idx = torch.repeat_interleave(
            torch.arange(bsz, device=device, dtype=torch.int64),
            lens_t.to(torch.int64),
            output_size=total_tokens,
        )
        tok_offset = torch.arange(total_tokens, device=device, dtype=torch.int32)
        rel_pos = tok_offset - cu_seqlens[seq_idx]

        # Exact XLMRobertaEmbeddings position IDs, handling any literal pad_token_id inside text.
        non_pad = (flat_ids != padding_idx).to(torch.int32)
        pos_cs = torch.cumsum(non_pad, dim=0, dtype=torch.int32)
        pos_base = torch.zeros(bsz, device=device, dtype=torch.int32)
        starts = cu_seqlens[1:-1].to(torch.int64) if bsz > 1 else None
        if bsz > 1:
            pos_base[1:] = pos_cs[starts - 1]
        flat_pos = (pos_cs - pos_base[seq_idx]) * non_pad + padding_idx

        x, layer_tokens = _unpadded_xlmr_forward(
            auto,
            flat_ids,
            flat_pos,
            cu_seqlens,
            max_seqlen,
            token_layer=token_layer,
            attn_fn=attn_fn,
        )

        # Mean pooling over all tokens (including prompt and special tokens).
        x_f = x.float()
        summed = torch.zeros((bsz, dim), device=device, dtype=torch.float32)
        summed.index_add_(0, seq_idx, x_f)
        pooled[dest] = normalize(summed / lens_t[:, None].float().clamp_min(1e-9), dim=1).to(dtype)

        # Content tokens: skip <s> + prompt and trailing </s>, and drop special tokens.
        content = (rel_pos >= first) & (rel_pos < (lens_t[seq_idx] - 1))
        for special in special_ids:
            content &= flat_ids != special
        content_i = content.to(torch.int64)
        content_cs = torch.cumsum(content_i, dim=0)
        content_base = torch.zeros(bsz, device=device, dtype=torch.int64)
        if bsz > 1:
            content_base[1:] = content_cs[starts - 1]
        rank = content_cs - content_base[seq_idx] - 1
        counts = content_cs[cu_seqlens[1:].to(torch.int64) - 1] - content_base

        # Quarter slots across all content tokens, with a sentinel row absorbing non-content tokens.
        quarter = (rank * 4) // counts[seq_idx].clamp_min(1)
        slot_sentinel = bsz * 4
        slot_flat = torch.where(content, seq_idx * 4 + quarter, slot_sentinel)
        slot_sums = torch.zeros((slot_sentinel + 1, dim), device=device, dtype=torch.float32)
        slot_sums.index_add_(0, slot_flat, x_f)
        slots[dest] = normalize(slot_sums[:slot_sentinel].view(bsz, 4, dim), dim=-1, eps=1e-6).to(dtype)
        del x_f, summed, slot_sums

        # First token_limit content tokens compacted on device via a sentinel slot (zero host sync).
        keep = content & (rank < token_limit)
        tok_sentinel = bsz * token_limit
        tok_flat = torch.where(keep, seq_idx * token_limit + rank, tok_sentinel)
        src_idx = torch.zeros((tok_sentinel + 1,), device=device, dtype=torch.int64)
        src_idx.scatter_(0, tok_flat, tok_offset.to(torch.int64))
        src_idx = src_idx[:tok_sentinel].view(bsz, token_limit)
        has_tok = t_range < counts[:, None]

        token_ids[dest] = flat_ids[src_idx].to(token_ids.dtype).masked_fill(~has_tok, -1)
        h = x if x.dtype == dtype else x.to(dtype)
        if total_tokens <= tok_sentinel:
            proj = normalize(h @ projection, dim=-1, eps=1e-6)
            vectors[dest] = proj[src_idx].masked_fill(~has_tok.unsqueeze(-1), 0)
            del proj
        else:
            vectors[dest] = normalize(h[src_idx] @ projection, dim=-1, eps=1e-6).masked_fill(
                ~has_tok.unsqueeze(-1), 0
            )
        if token_layer is not None:
            contextual[dest] = layer_tokens[src_idx].to(dtype).masked_fill(~has_tok.unsqueeze(-1), 0)
        del x, h, layer_tokens


@lru_cache(maxsize=4)
def _projection(width, device, dtype):
    """The same random projection for queries and passages, independent of training RNG state."""
    generator = torch.Generator().manual_seed(1363)
    return torch.randn(width, 128, generator=generator).to(device=device, dtype=dtype)


@torch.no_grad()
def encode_interactions(
    model,
    texts,
    prompt,
    max_length,
    batch_size=256,
    token_limit=48,
    token_layer=None,
    *,
    packed=None,
    batch_tokens=131072,
):
    """Return retrieval embeddings, four unit vectors for consecutive quarters of the content, and
    projected unit vectors and IDs for its first token_limit tokens. Empty slots and padding are zero,
    with -1 for padded IDs. Only retrieval pooling includes the prompt and special tokens.

    model is the released E5 SentenceTransformer. prompt is "query" or "passage".
    Batches group similar token counts, so fp16 scores can differ slightly from ordinary search.
    With token_layer, also return the full vectors after that many encoder layers, in ID order.
    """
    model.eval()
    tok, device = model.tokenizer, model.device
    if model[0].auto_model.config.model_type != "xlm-roberta" or tok.padding_side != "right":
        raise ValueError("interaction encoding needs E5 with right padding")
    if batch_size <= 0 or max_length < 2 or token_limit < 1 or batch_tokens <= 0:
        raise ValueError("invalid interaction encoder size")
    prefix = model.prompts[prompt]
    n, dim = len(texts), model[0].get_word_embedding_dimension()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pooled = torch.empty(n, dim, device=device, dtype=dtype)
    slots = pooled.new_empty(n, 4, dim)
    vectors = pooled.new_zeros(n, token_limit, 128)
    token_ids = torch.full((n, token_limit), -1, device=device, dtype=torch.int32)
    output = (pooled, slots, vectors, token_ids)
    layers = None
    contextual = None
    if token_layer is not None:
        layers = model[0].auto_model.encoder.layer
        if not 1 <= token_layer <= len(layers):
            raise ValueError("invalid interaction token layer")
        contextual = pooled.new_zeros(n, token_limit, dim)
        output += (contextual,)
    if n == 0:
        return output

    strings = [(prefix + text).strip() for text in texts]
    if model[0].do_lower_case:
        strings = [s.lower() for s in strings]
        prefix = prefix.lower()
    # XLM-R wraps one sequence in <s> and </s>. Skip <s> and the prompt, stopping before </s>.
    first = 1 + len(tok(prefix.strip(), add_special_tokens=False)["input_ids"])
    tokens = tok(strings, truncation="longest_first", max_length=max_length,
                 return_attention_mask=False)["input_ids"]
    lengths = np.array([len(t) for t in tokens], dtype=np.int64)
    order = np.argsort(-lengths, kind="stable")
    projection = _projection(dim, device, dtype)
    special_ids = tuple(tok.all_special_ids)

    use_packed = (os.environ.get("ROR_E5_PACKED", "0") == "1") if packed is None else bool(packed)
    if _can_use_unpadded_xlmr(model, device, use_packed):
        _encode_unpadded_xlmr(
            model,
            tokens,
            lengths,
            order,
            first,
            special_ids,
            projection,
            pooled,
            slots,
            vectors,
            token_ids,
            contextual,
            token_layer,
            token_limit,
            batch_tokens,
        )
        return output

    q_range = torch.arange(4, device=device)[None, :, None]
    t_range = torch.arange(token_limit, device=device)[None, :]

    capture = []
    hook = None
    if token_layer is not None:
        hook = layers[token_layer - 1].register_forward_hook(lambda m, args, out: capture.append(out[0]))

    try:
        start = 0
        step = 0
        while start < n:
            width = int(lengths[order[start]])
            size = max(1, min(4 * batch_size, batch_size * 96 // width)) if device.type == "cuda" else batch_size
            part = order[start:start + size]
            start += len(part)
            bsz = len(part)
            ids_np = np.full((bsz, width), tok.pad_token_id, dtype=np.int64)
            lens_np = lengths[part]
            for row, i in enumerate(part):
                ids_np[row, :lengths[i]] = tokens[i]
            ids_t, lens_t, dest = _to_device((ids_np, lens_np, part), device, step)
            step += 1
            pos = torch.arange(width, device=device)[None, :]
            mask_t = (pos < lens_t[:, None]).to(torch.int64)
            inputs = {"input_ids": ids_t, "attention_mask": mask_t}
            features = model(inputs)
            pooled[dest] = normalize(features["sentence_embedding"], dim=1).to(dtype)
            h = features["token_embeddings"].to(dtype)

            # Compact valid content tokens on device via a [B, token_limit + 1] sentinel slot
            # to avoid host-device syncs and repeated per-microbatch index copies.
            content = (pos >= first) & (pos < (lens_t[:, None] - 1))
            for special in special_ids:
                content &= ids_t != special
            rank = content.to(torch.int64).cumsum(1) - 1
            counts = content.sum(1, keepdim=True)
            quarter = torch.where(content, (rank * 4) // counts.clamp_min(1), -1)
            weights = (quarter[:, None, :] == q_range).to(dtype)
            slots[dest] = normalize(weights @ h, dim=-1, eps=1e-6)

            keep = content & (rank < token_limit)
            slot_idx = torch.where(keep, rank, token_limit)
            src_idx = torch.zeros((bsz, token_limit + 1), device=device, dtype=torch.long)
            src_idx.scatter_(1, slot_idx, pos.expand(bsz, width))
            src_idx = src_idx[:, :token_limit]
            has_tok = t_range < counts
            token_ids[dest] = ids_t.gather(1, src_idx).to(token_ids.dtype).masked_fill(~has_tok, -1)
            gather_idx = src_idx.unsqueeze(-1).expand(-1, -1, dim)
            vectors[dest] = normalize(h.gather(1, gather_idx) @ projection, dim=-1, eps=1e-6).masked_fill(
                ~has_tok.unsqueeze(-1), 0
            )
            if token_layer is not None:
                contextual[dest] = capture.pop().to(dtype).gather(1, gather_idx).masked_fill(
                    ~has_tok.unsqueeze(-1), 0
                )
            del features, h
    finally:
        if hook is not None:
            hook.remove()
    return output
