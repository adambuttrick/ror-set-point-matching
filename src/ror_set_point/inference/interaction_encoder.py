"""Frozen E5 features for matching query tokens against precomputed passage tokens."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import normalize


@lru_cache(maxsize=4)
def _projection(width, device, dtype):
    """The same random projection for queries and passages, independent of training RNG state."""
    generator = torch.Generator().manual_seed(1363)
    return torch.randn(width, 128, generator=generator).to(device=device, dtype=dtype)


@torch.no_grad()
def encode_interactions(model, texts, prompt, max_length, batch_size=256, token_limit=48, token_layer=None):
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
    if batch_size <= 0 or max_length < 2 or token_limit < 1:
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
    q_range = torch.arange(4, device=device)[None, :, None]
    t_range = torch.arange(token_limit, device=device)[None, :]
    special_ids = tuple(tok.all_special_ids)

    def tensor(x):
        return torch.from_numpy(x).to(device, non_blocking=True)

    capture = []
    hook = None
    if token_layer is not None:
        hook = layers[token_layer - 1].register_forward_hook(lambda m, args, out: capture.append(out[0]))

    try:
        start = 0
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
            ids_t = tensor(ids_np)
            lens_t = tensor(lens_np)
            pos = torch.arange(width, device=device)[None, :]
            mask_t = (pos < lens_t[:, None]).to(torch.int64)
            inputs = {"input_ids": ids_t, "attention_mask": mask_t}
            features = model(inputs)
            dest = tensor(part)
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
