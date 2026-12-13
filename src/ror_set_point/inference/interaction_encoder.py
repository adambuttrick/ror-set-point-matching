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
    token_ids = torch.full((n, token_limit), -1, device=device, dtype=torch.long)
    output = (pooled, slots, vectors, token_ids)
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
    lengths = np.array([len(t) for t in tokens])
    order = np.argsort(-lengths, kind="stable")
    projection = _projection(dim, device, dtype)

    def tensor(x):
        return torch.from_numpy(x).to(device, non_blocking=True)

    start = 0
    while start < n:
        width = int(lengths[order[start]])
        size = max(1, min(4 * batch_size, batch_size * 96 // width)) if device.type == "cuda" else batch_size
        part = order[start:start + size]
        start += len(part)
        ids = np.full((len(part), width), tok.pad_token_id, dtype=np.int64)
        for row, i in enumerate(part):
            ids[row, :lengths[i]] = tokens[i]
        pos = np.arange(width)
        mask = pos < lengths[part, None]
        # Capture only the needed states without retaining every layer of the encoder.
        inputs = {"input_ids": tensor(ids), "attention_mask": tensor(mask.astype(np.int64))}
        if token_layer is None:
            features = model(inputs)
        else:
            capture = []
            hook = layers[token_layer - 1].register_forward_hook(lambda m, args, out: capture.append(out[0]))
            try:
                features = model(inputs)
            finally:
                hook.remove()
        dest = tensor(part)
        pooled[dest] = normalize(features["sentence_embedding"], dim=1).to(dtype)
        h = features["token_embeddings"].to(dtype)

        # Compute the variable-length token indices on the CPU while the encoder runs. No CUDA
        # nonzero() or scalar reads are needed to compact the valid tokens.
        content = (pos >= first) & (pos < lengths[part, None] - 1)
        for special in tok.all_special_ids:
            content &= ids != special
        rank = content.cumsum(1) - 1
        quarter = np.where(content, rank * 4 // np.maximum(content.sum(1, keepdims=True), 1), -1)
        weights = (tensor(quarter)[:, None, :] == torch.arange(4, device=device)[None, :, None]).to(dtype)
        slots[dest] = normalize(weights @ h, dim=-1, eps=1e-6)

        r, c = np.nonzero(content & (rank < token_limit))
        target = tensor(part[r]), tensor(rank[r, c])
        source = tensor(r), tensor(c)
        vectors[target] = normalize(h[source] @ projection, dim=-1, eps=1e-6)
        if token_layer is not None:
            contextual[target] = capture.pop()[source].to(dtype)
        token_ids[target] = tensor(ids[r, c])
        del features, h
    return output
