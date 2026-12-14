"""Set scoring from a single query encoding and cached E5 passage tokens."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import itertools
import os
from pathlib import Path
import queue
import sys
import threading
import uuid

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ror_set_point.common.io import content_sha256, sha256
from ror_set_point.common.records import load_records, records_file
from .interaction_alignment import SCHEMA, SCHEMA_V3, AlignedInputs
from .interaction_encoder import encode_interactions
from .interaction_features import interaction_features
try:
    from .interaction_features import compiled_interaction_features
except ImportError:
    compiled_interaction_features = None
from .interaction_graph import RelationIndex
from .interaction_model import InteractionModel
from .match import order, unique
from .retriever import weights_sha256
from .set_model import cuda_amp_dtype

PROJECTED_CACHE_SCHEMA = "ror-fast-projected-cache-v1"
_BUILD_CHUNK = 8192
_DONE_SENTINEL = object()
_ERROR_SENTINEL = object()
_SCORER_COMPILE_LOCK = threading.Lock()


def _feature_chunk_size(device, n_queries=5120, query_tokens=48, record_tokens=48):
    """Pick the Stage 1 feature/scorer chunk size from free CUDA memory, or ROR_STAGE1_CHUNK."""
    raw = os.environ.get("ROR_STAGE1_CHUNK", "").strip()
    if raw:
        try:
            val = int(raw)
        except ValueError:
            val = 0
        if val > 0:
            return val
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 512
    try:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
    except Exception:
        return 512
    wide = max(int(query_tokens), int(record_tokens)) > 48
    if free_bytes >= 24 * (1 << 30):
        return 2048 if wide else 4096
    if free_bytes >= 12 * (1 << 30):
        return 1024 if wide else 2048
    return 512


def inverse_frequency(ids, vocab):
    """Smoothed IDF. Each token counts at most once per record."""
    if len(ids) == 0:
        return torch.ones(vocab, device=ids.device, dtype=torch.float32)
    tokens = ids.sort(dim=1).values
    first = tokens >= 0
    if tokens.size(1) > 1:
        # Out-of-place avoids a PyTorch MPS non-contiguous slice bitwise_and_ corruption bug.
        diff = torch.cat((torch.ones_like(first[:, :1]), tokens[:, 1:] != tokens[:, :-1]), dim=1)
        first = first & diff
    count = torch.bincount(tokens[first].long(), minlength=vocab)
    return ((len(ids) + 1) / (count.float() + 1)).log() + 1


def candidate_union(dense, lexical):
    """Keep the 32 dense records first, then novel lexical hits. Return both ranks on device."""
    n = lexical.shape[1]
    seen = (dense[:, :, None] >= 0) & (dense[:, :, None] == lexical[:, None, :])
    pos = torch.arange(n, device=dense.device)
    dense_lex = torch.where(seen, pos, n).amin(-1)
    novel = (lexical >= 0) & ~seen.any(1)
    index = torch.cat((dense, torch.where(novel, lexical, -1)), 1)
    lex = torch.cat((dense_lex, torch.where(novel, pos, n)), 1)
    return index, lex


def _quantize_int8(x):
    """Symmetric per-vector int8 quantization with fp16 scale."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = (xf / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def _module_sha256(module):
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _save_safetensors_atomic(tensors, path, metadata):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _index_key(records_sha, weights_sha, query_tokens, record_tokens, align_k, align_dense_k):
    if (query_tokens, record_tokens, align_k, align_dense_k) == (48, 48, 8, 6):
        return {"records": records_sha, "weights": weights_sha, "schema": SCHEMA}
    return {
        "records": records_sha,
        "weights": weights_sha,
        "schema": SCHEMA_V3,
        "query_tokens": str(query_tokens),
        "record_tokens": str(record_tokens),
        "align_k": str(align_k),
        "align_dense_k": str(align_dense_k),
    }


def _metadata_matches(meta, expected, *, allow_new_records=False):
    if meta.get("schema") not in (SCHEMA, SCHEMA_V3):
        return False
    if not allow_new_records:
        return meta == expected
    return ({k: v for k, v in meta.items() if k != "records"}
            == {k: v for k, v in expected.items() if k != "records"})


def _encoder_kwargs(token_limit):
    kw = {"token_layer": 8}
    if token_limit != 48:
        kw["token_limit"] = token_limit
    return kw


def _tokenize_queries(packer, texts):
    if not texts:
        return []
    return packer.tok(list(texts), add_special_tokens=False, truncation=True, max_length=packer.slen)["input_ids"]


class InteractionIndex:
    """The precomputed record table. The retriever owns the corresponding pooled vectors."""

    def __init__(self, matcher, records, cache=None, aligned=True, *, scorer=None, rows=None,
                 records_sha=None, scorer_sha=None, quantize=False,
                 query_tokens=None, record_tokens=None, align_k=8, align_dense_k=6):
        if not aligned:
            raise ValueError("unaligned interaction index is no longer supported")
        r = matcher.retriever
        if (matcher.k, matcher.lexical_k, matcher.cap) != (32, 10, 42):
            raise ValueError("the interaction model requires 32 dense and 10 lexical candidates")
        self.m, self.device = matcher, r.device
        self.aligned = True
        self.query_tokens = 48 if query_tokens is None else int(query_tokens)
        self.record_tokens = 48 if record_tokens is None else int(record_tokens)
        if scorer is not None and align_k == 8 and align_dense_k == 6:
            align_k = scorer.model.alignment.align_k
            align_dense_k = scorer.model.alignment.align_dense_k
        self.align_k = int(align_k)
        self.align_dense_k = int(align_dense_k)
        self.quantize = bool(quantize)
        self.slots = None
        self.tokens = None
        self.vec_scale = None

        rows = load_records(records) if rows is None else rows
        self.graph = RelationIndex(rows, self.device)
        self.shared_order = (
            hasattr(matcher.lexical, "submit_indices")
            and getattr(matcher.lexical, "ror_ids", None) == getattr(r, "ids", None)
        )
        rec_sha = content_sha256(records_file(records)) if records_sha is None else records_sha
        wt_sha = getattr(r, "weights_sha", None) or weights_sha256(r.model)
        self.key = _index_key(rec_sha, wt_sha, self.query_tokens, self.record_tokens,
                              self.align_k, self.align_dense_k)

        if scorer is not None:
            self._init_projected(r, rows, cache, scorer, rec_sha, wt_sha, scorer_sha)
        else:
            self._init_raw(r, rows, cache)

    def _init_projected(self, r, rows, cache, scorer, rec_sha, wt_sha, scorer_sha):
        scorer.table = self
        scorer._compiled = bool(
            getattr(scorer, "_compile", False)
            and self.device.type == "cuda"
            and os.environ.get("ROR_COMPILE_SCORER", "0") == "1"
        )
        scorer.eval()
        proj_key = {
            "schema": PROJECTED_CACHE_SCHEMA,
            "records": rec_sha,
            "weights": wt_sha,
            "scorer": scorer_sha or _module_sha256(scorer),
            "record_tokens": str(self.record_tokens),
            "quantize": "1" if self.quantize else "0",
        }
        if self.device.type == "cuda" and os.environ.get("ROR_E5_PACKED", "0") == "1":
            proj_key["e5_packed"] = "1"
        vec_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        amp_dtype = cuda_amp_dtype() if self.device.type == "cuda" else torch.float32
        if cache and Path(cache).is_file():
            with safe_open(cache, framework="pt", device=str(self.device)) as f:
                if f.metadata() == proj_key:
                    self.vec = f.get_tensor("vec")
                    self.ids = f.get_tensor("ids")
                    self.idf = f.get_tensor("idf")
                    scorer.projected_slots = f.get_tensor("projected_slots").to(amp_dtype)
                    scorer.projected_tokens = f.get_tensor("projected_tokens")
                    if self.quantize:
                        self.vec_scale = f.get_tensor("vec_scale")
                        scorer.projected_tokens_scale = f.get_tensor("projected_tokens_scale")
                    else:
                        self.vec = self.vec.to(vec_dtype)
                        scorer.projected_tokens = scorer.projected_tokens.to(amp_dtype)
                        self.vec_scale = None
                        scorer.projected_tokens_scale = None
                    if r.vectors is None:
                        r.vectors = f.get_tensor("retriever_vectors").to(vec_dtype)
                    return
            print(f"rebuilding fast cache {cache} (metadata differs)", file=sys.stderr, flush=True)

        texts = [row["text"] for row in rows]
        n = len(texts)
        enc_kw = _encoder_kwargs(self.record_tokens)
        vec_buf = ids_buf = slots_proj = toks_proj = vec_scale_buf = toks_scale_buf = rv_buf = None
        with torch.no_grad():
            if n == 0:
                pooled, slots_c, vec_c, ids_c, tokens_c = encode_interactions(
                    r.model, [], "passage", 128, **enc_kw
                )
                with torch.autocast("cuda", dtype=amp_dtype, enabled=self.device.type == "cuda"):
                    ps = scorer.model._slots(slots_c.float())
                    pt = scorer.model.alignment.encode(tokens_c)
                self.ids = ids_c.to(torch.int32)
                scorer.projected_slots = ps
                if r.vectors is None:
                    r.vectors = pooled
                if self.quantize:
                    self.vec = vec_c.to(torch.int8)
                    self.vec_scale = vec_c.new_empty((0, ids_c.shape[1], 1), dtype=torch.float16)
                    scorer.projected_tokens = pt.to(torch.int8)
                    scorer.projected_tokens_scale = pt.new_empty((0, ids_c.shape[1], 1), dtype=torch.float16)
                else:
                    self.vec = vec_c
                    scorer.projected_tokens = pt
                    scorer.projected_tokens_scale = None
            else:
                for start in range(0, n, _BUILD_CHUNK):
                    end = min(start + _BUILD_CHUNK, n)
                    pooled, slots_c, vec_c, ids_c, tokens_c = encode_interactions(
                        r.model, texts[start:end], "passage", 128, **enc_kw
                    )
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=self.device.type == "cuda"):
                        ps = scorer.model._slots(slots_c.float())
                        pt = torch.cat([scorer.model.alignment.encode(x) for x in tokens_c.split(2048)])
                        if self.quantize:
                            pt = pt.masked_fill((ids_c < 0).unsqueeze(-1), 0)
                    del slots_c, tokens_c
                    if self.quantize:
                        vec_q, vec_sc = _quantize_int8(vec_c)
                        pt_q, pt_sc = _quantize_int8(pt)
                        del vec_c, pt
                    if ids_buf is None:
                        s_len, v_dim = ids_c.shape[1], vec_q.shape[2] if self.quantize else vec_c.shape[2]
                        ids_buf = torch.empty((n, s_len), device=self.device, dtype=torch.int32)
                        slots_proj = torch.empty((n, 4, ps.shape[-1]), device=self.device, dtype=ps.dtype)
                        if r.vectors is None:
                            rv_buf = torch.empty((n, pooled.shape[-1]), device=self.device, dtype=pooled.dtype)
                        if self.quantize:
                            vec_buf = torch.empty((n, s_len, v_dim), device=self.device, dtype=torch.int8)
                            vec_scale_buf = torch.empty((n, s_len, 1), device=self.device, dtype=torch.float16)
                            toks_proj = torch.empty((n, s_len, pt_q.shape[-1]), device=self.device, dtype=torch.int8)
                            toks_scale_buf = torch.empty((n, s_len, 1), device=self.device, dtype=torch.float16)
                        else:
                            vec_buf = torch.empty((n, s_len, v_dim), device=self.device, dtype=vec_c.dtype)
                            toks_proj = torch.empty((n, s_len, pt.shape[-1]), device=self.device, dtype=pt.dtype)
                    ids_buf[start:end] = ids_c.to(torch.int32)
                    slots_proj[start:end] = ps
                    if rv_buf is not None:
                        rv_buf[start:end] = pooled
                    if self.quantize:
                        vec_buf[start:end] = vec_q
                        vec_scale_buf[start:end] = vec_sc
                        toks_proj[start:end] = pt_q
                        toks_scale_buf[start:end] = pt_sc
                        del vec_q, vec_sc, pt_q, pt_sc
                    else:
                        vec_buf[start:end] = vec_c
                        toks_proj[start:end] = pt
                        del vec_c, pt
                    del pooled, ids_c, ps
                self.vec = vec_buf
                self.ids = ids_buf
                self.vec_scale = vec_scale_buf
                scorer.projected_slots = slots_proj
                scorer.projected_tokens = toks_proj
                scorer.projected_tokens_scale = toks_scale_buf
                if rv_buf is not None:
                    r.vectors = rv_buf
        self.idf = inverse_frequency(self.ids, len(r.model.tokenizer))
        if cache:
            tensors = {
                "retriever_vectors": r.vectors.cpu(),
                "vec": self.vec.cpu(),
                "ids": self.ids.cpu(),
                "idf": self.idf.cpu(),
                "projected_slots": scorer.projected_slots.cpu(),
                "projected_tokens": scorer.projected_tokens.cpu(),
            }
            if self.quantize:
                tensors["vec_scale"] = self.vec_scale.cpu()
                tensors["projected_tokens_scale"] = scorer.projected_tokens_scale.cpu()
            _save_safetensors_atomic(tensors, cache, proj_key)

    def _init_raw(self, r, rows, cache):
        fields = ("slots", "vec", "ids", "idf", "tokens")
        raw_key = dict(self.key)
        if self.device.type == "cuda" and os.environ.get("ROR_E5_PACKED", "0") == "1":
            raw_key["e5_packed"] = "1"
        if cache and Path(cache).is_file():
            with safe_open(cache, framework="pt", device=str(self.device)) as f:
                if f.metadata() != raw_key:
                    raise ValueError("record cache differs from the retriever or records")
                keys = set(f.keys())
                if r.vectors is not None or "retriever_vectors" in keys:
                    for name in fields:
                        setattr(self, name, f.get_tensor(name))
                    target_dtype = (r.vectors.dtype if r.vectors is not None
                                    else (torch.float16 if self.device.type == "cuda" else torch.float32))
                    # A cache built on CUDA can also be read alongside a CPU retriever, and vice versa.
                    self.vec = self.vec.to(target_dtype)
                    self.slots = self.slots.to(target_dtype)
                    self.tokens = self.tokens.to(target_dtype)
                    if r.vectors is None:
                        r.vectors = f.get_tensor("retriever_vectors").to(target_dtype)
                    return

        texts = [row["text"] for row in rows]
        n = len(texts)
        enc_kw = _encoder_kwargs(self.record_tokens)
        if n == 0:
            pooled, self.slots, self.vec, ids_c, self.tokens = encode_interactions(
                r.model, [], "passage", 128, **enc_kw
            )
            self.ids = ids_c.to(torch.int32)
            if r.vectors is None:
                r.vectors = pooled
        else:
            slots_buf = vec_buf = ids_buf = tokens_buf = rv_buf = None
            for start in range(0, n, _BUILD_CHUNK):
                end = min(start + _BUILD_CHUNK, n)
                pooled, slots_c, vec_c, ids_c, tokens_c = encode_interactions(
                    r.model, texts[start:end], "passage", 128, **enc_kw
                )
                if ids_buf is None:
                    slots_buf = torch.empty((n, *slots_c.shape[1:]), device=self.device, dtype=slots_c.dtype)
                    vec_buf = torch.empty((n, *vec_c.shape[1:]), device=self.device, dtype=vec_c.dtype)
                    ids_buf = torch.empty((n, ids_c.shape[1]), device=self.device, dtype=torch.int32)
                    tokens_buf = torch.empty((n, *tokens_c.shape[1:]), device=self.device, dtype=tokens_c.dtype)
                    if r.vectors is None:
                        rv_buf = torch.empty((n, pooled.shape[-1]), device=self.device, dtype=pooled.dtype)
                slots_buf[start:end] = slots_c
                vec_buf[start:end] = vec_c
                ids_buf[start:end] = ids_c.to(torch.int32)
                tokens_buf[start:end] = tokens_c
                if rv_buf is not None:
                    rv_buf[start:end] = pooled
                del pooled, slots_c, vec_c, ids_c, tokens_c
            self.slots, self.vec, self.ids, self.tokens = slots_buf, vec_buf, ids_buf, tokens_buf
            if rv_buf is not None:
                r.vectors = rv_buf
        self.idf = inverse_frequency(self.ids, len(r.model.tokenizer))
        if cache:
            tensors = {name: getattr(self, name).cpu() for name in fields}
            if r.vectors is not None:
                tensors["retriever_vectors"] = r.vectors.cpu()
            _save_safetensors_atomic(tensors, cache, raw_key)

    def prepare(self, texts, pool=None, saved=None):
        """One E5 pass supplies both dense retrieval and token features. saved is for teacher rows only."""
        return self._prepare(texts, pool, saved)

    def prepare_scored(self, texts, pool, scorer, *, risk=False):
        """Score each aligned batch as soon as its lexical results arrive."""
        scorer.eval()
        return self._prepare(texts, pool, saved=None, scorer=scorer, risk=risk)

    def _use_gpu_lexical(self, *, has_pool=False, workers=1):
        mode = os.environ.get("ROR_GPU_LEXICAL", "auto").strip().lower()
        if mode in ("0", "false", "off"):
            return False
        if mode not in ("1", "true", "on") and (has_pool or workers > 1):
            return False
        return bool(
            self.device.type == "cuda"
            and self.shared_order
            and callable(getattr(self.m.lexical, "can_use_gpu", None))
            and self.m.lexical.can_use_gpu(self.device)
            and callable(getattr(self.m.lexical, "gpu_screener", None))
        )

    def scored_blocks(self, texts, pool, scorer, *, workers=1, risk=False):
        """Score texts in 5120-string blocks, overlapping lexical workers when available."""
        if not texts:
            return
        scorer.eval()
        cuda_live = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        )
        eff_workers = 1 if (pool is None and cuda_live) else workers
        if self._use_gpu_lexical(has_pool=pool is not None, workers=eff_workers):
            screener = self.m.lexical.gpu_screener(self.device)
            tok_iter = None
            if (pool is not None
                    and callable(getattr(self.m.lexical, "submit_tokenized", None))
                    and callable(getattr(screener, "screen_tokenized", None))):
                tok_iter = self.m.lexical.submit_tokenized(texts, pool)
            for start in range(0, len(texts), 5120):
                block = texts[start:start + 5120]
                yield block, *self._prepare(
                    block, pool, None, scorer, None, risk=risk,
                    tok_iter=tok_iter, gpu_screener=screener,
                )
            return
        if pool is None and eff_workers > 1 and len(texts) > 128 and hasattr(self.m.lexical, "pool"):
            with self.m.lexical.pool(eff_workers) as owned_pool:
                yield from self.scored_blocks(texts, owned_pool, scorer, workers=1, risk=risk)
            return
        if pool is not None:
            if self.shared_order:
                lex = self.m.lexical.submit_indices(texts, 10, pool)
            else:
                r = self.m.retriever
                lex = ([r.index[x] for x in row] for row in self.m.lexical.submit(texts, 10, pool))
            for start in range(0, len(texts), 5120):
                block = texts[start:start + 5120]
                yield block, *self._prepare(block, pool, None, scorer, lex, risk=risk)
            return
        for start in range(0, len(texts), 5120):
            block = texts[start:start + 5120]
            yield block, *self._prepare(block, None, None, scorer, None, risk=risk)

    @torch.no_grad()
    def _prepare(self, texts, pool, saved, scorer=None, lex=None, *, risk=False,
                 tok_iter=None, gpu_screener=None):
        r = self.m.retriever
        if not texts:
            v_dtype = r.vectors.dtype if r.vectors is not None else torch.float32
            dim = r.vectors.shape[1] if r.vectors is not None else 768
            empty = AlignedInputs(
                torch.empty((0, 42), device=self.device, dtype=torch.long),
                torch.empty((0, 4, dim), device=self.device, dtype=v_dtype),
                torch.empty((0, 42, 60), device=self.device, dtype=torch.float32),
                torch.empty((0, self.query_tokens, dim), device=self.device, dtype=v_dtype),
                torch.empty((0, self.query_tokens), device=self.device, dtype=torch.int32),
            )
            if scorer is None:
                return empty
            probs = torch.empty((0, 42), device=self.device, dtype=torch.float32)
            risk_out = torch.empty((0,), device=self.device, dtype=torch.float32) if risk else None
            return empty, probs, risk_out

        use_gpu_lex = (
            saved is None
            and lex is None
            and (gpu_screener is not None or self._use_gpu_lexical(has_pool=pool is not None))
        )
        screener = None
        if saved is None and lex is None:
            if use_gpu_lex:
                screener = gpu_screener if gpu_screener is not None else self.m.lexical.gpu_screener(self.device)
                if (tok_iter is None
                        and pool is not None
                        and callable(getattr(self.m.lexical, "submit_tokenized", None))
                        and callable(getattr(screener, "screen_tokenized", None))):
                    tok_iter = self.m.lexical.submit_tokenized(texts, pool)
            elif pool is not None:
                if self.shared_order:
                    lex = self.m.lexical.submit_indices(texts, 10, pool)
                else:
                    lex = ([r.index[x] for x in row] for row in self.m.lexical.submit(texts, 10, pool))
            elif self.shared_order and hasattr(self.m.lexical, "many_indices"):
                lex = iter(self.m.lexical.many_indices(texts, 10))
            else:
                lex = ([r.index[x] for x in row] for row in self.m.lexical.top_many(texts, 10))

        enc_kw = _encoder_kwargs(self.query_tokens)
        q, slots, vec, ids, tokens = encode_interactions(r.model, texts, "query", r.query_length, **enc_kw)
        lex_rows = None
        lex_dev = None
        if saved is None:
            n_rec = r.vectors.size(0)
            k_dense = min(32, n_rec)
            if k_dense == 32:
                dense = torch.cat([(x @ r.vectors.T).float().topk(32, 1).indices for x in q.split(1024)])
            else:
                dense = torch.full((len(q), 32), -1, device=q.device, dtype=torch.long)
                if k_dense > 0:
                    dense[:, :k_dense] = torch.cat(
                        [(x @ r.vectors.T).float().topk(k_dense, 1).indices for x in q.split(1024)]
                    )
            if use_gpu_lex:
                if tok_iter is not None:
                    tok_block = list(itertools.islice(tok_iter, len(texts)))
                    lex_rows = screener.screen_tokenized(tok_block, 10)
                else:
                    lex_rows = screener.top_many_indices(texts, 10, pool=pool)
                if isinstance(lex_rows, torch.Tensor) and lex_rows.ndim == 2 and lex_rows.shape[1] == 10:
                    lex_dev = lex_rows.to(self.device, dtype=torch.long, non_blocking=True)
                elif not isinstance(lex_rows, (list, tuple, np.ndarray)):
                    lex_rows = list(lex_rows)
            if lex_dev is None:
                hits = torch.full((len(q), 10), -1, dtype=torch.long, pin_memory=q.is_cuda)
                host = np.asarray(hits)

        q_len = ids.shape[1]
        trim_lens = None
        if saved is None and scorer is not None and q_len > 48:
            pos = torch.arange(1, q_len + 1, device=ids.device)
            trim_lens = ((ids >= 0) * pos).amax(1).cpu().tolist()

        feat_kw = {"rvec_scale": self.vec_scale} if self.vec_scale is not None else {}
        indices, features, logits = [], [], []
        ranks = torch.arange(42, device=q.device).clamp_max(32)
        step = _feature_chunk_size(self.device, len(q), self.query_tokens, self.record_tokens)
        use_compiled_feats = (
            compiled_interaction_features is not None
            and self.device.type == "cuda"
            and scorer is not None
        )
        for i in range(0, len(q), step):
            sel = slice(i, i + step)
            if saved is None:
                if lex_dev is not None:
                    ix, lexical = candidate_union(dense[sel], lex_dev[sel])
                elif lex_rows is not None:
                    for dest, row in zip(host[sel], lex_rows[sel], strict=True):
                        row_cut = row[:10]
                        dest[:len(row_cut)] = row_cut
                    ix, lexical = candidate_union(dense[sel], hits[sel].to(self.device, non_blocking=True))
                else:
                    # Queue each feature batch while the workers finish later strings.
                    for dest in host[sel]:
                        row = next(lex)
                        dest[:len(row)] = row
                    ix, lexical = candidate_union(dense[sel], hits[sel].to(self.device, non_blocking=True))
            else:
                ix, lexical = saved[0][sel], saved[1][sel]
            indices.append(ix)
            if r.vectors.size(0) > 0:
                scores = (r.vectors[ix.clamp_min(0)] @ q[sel, :, None]).squeeze(-1)
            else:
                scores = q.new_zeros(ix.shape)
            if trim_lens is not None:
                max_valid = max(trim_lens[sel], default=0)
                t_eff = min(q_len, max(8, ((max_valid + 7) // 8) * 8))
                vec_s, ids_s, toks_s = vec[sel, :t_eff], ids[sel, :t_eff], tokens[sel, :t_eff]
            else:
                vec_s, ids_s, toks_s = vec[sel], ids[sel], tokens[sel]
            if use_compiled_feats:
                feat_compile = getattr(
                    scorer,
                    "_compile_requested",
                    getattr(scorer, "_compiled", False),
                )
                f = compiled_interaction_features(
                    vec_s, ids_s, self.vec, self.ids, ix,
                    scores, ranks[:ix.size(1)].expand_as(ix), lexical, self.idf,
                    compile_enabled=feat_compile, **feat_kw,
                )
            else:
                f = interaction_features(vec_s, ids_s, self.vec, self.ids, ix,
                                         scores, ranks[:ix.size(1)].expand_as(ix), lexical, self.idf, **feat_kw)
            f = torch.cat((f, self.graph.features(ix, f)), -1)
            if scorer is not None:
                part = AlignedInputs(ix, slots[sel], f, toks_s, ids_s)
                logits.append(scorer(self.slots, part))
            features.append(f)
        batch = AlignedInputs(torch.cat(indices), slots, torch.cat(features), tokens, ids)
        if scorer is None:
            return batch
        probs, risk_out = scorer.decisions(batch, torch.cat(logits), risk=risk)
        return batch, probs, risk_out


class InteractionScorer(nn.Module):
    def __init__(self, table=None, *, align_k=8, align_dense_k=6, compile=False):
        super().__init__()
        self.table = table
        features = 60
        self.model = InteractionModel(features, align_k=align_k, align_dense_k=align_dense_k)
        self.projected_slots = self.projected_tokens = self.projected_tokens_scale = None
        self._compiled_model = None
        self._compile_requested = bool(compile)
        self._compile = self._compile_requested and os.environ.get("ROR_COMPILE_SCORER", "0") == "1"
        table_dev = getattr(table, "device", None)
        self._compiled = bool(
            self._compile and table_dev is not None and torch.device(table_dev).type == "cuda"
        )
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.gate = nn.Sequential(nn.Linear(2 * features + 8, 64), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    @torch.no_grad()
    def project_records(self):
        """Prepare fixed record projections once, after restoring the final model for inference."""
        if self.table is None or self.table.slots is None or self.table.tokens is None:
            raise ValueError("project_records requires raw slots and tokens on the interaction index")
        amp_dtype = cuda_amp_dtype() if self.table.slots.is_cuda else torch.bfloat16
        with torch.autocast("cuda", dtype=amp_dtype, enabled=self.table.slots.is_cuda):
            self.projected_slots = self.model._slots(self.table.slots.float())
            self.projected_tokens = torch.cat([self.model.alignment.encode(x) for x in self.table.tokens.split(2048)])
        self.projected_tokens_scale = None

    def standardized(self, batch):
        return ((batch.features.float() - self.mean) / self.scale).clamp(-8, 8)

    def forward(self, records, batch):
        if self.table is None:
            raise ValueError("InteractionScorer requires an aligned InteractionIndex table")
        if batch.index.size(0) == 0:
            return batch.features.new_empty((0, batch.index.size(1)), dtype=torch.float32)
        valid = batch.index >= 0
        amp_dtype = cuda_amp_dtype() if batch.index.is_cuda else torch.bfloat16
        with torch.autocast("cuda", dtype=amp_dtype, enabled=batch.index.is_cuda):
            cached = not self.training and self.projected_slots is not None
            extra = self.model.alignment(
                batch, self.table,
                self.projected_tokens if cached else None,
                self.projected_tokens_scale if cached else None,
            )
            ix = batch.index.clamp_min(0).long()
            slots = self.projected_slots[ix] if cached else records[ix].float()
            model_fn = self.model
            if (not self.training
                    and self._compile
                    and os.environ.get("ROR_COMPILE_SCORER", "0") == "1"
                    and batch.index.is_cuda):
                if self._compiled_model is None:
                    with _SCORER_COMPILE_LOCK:
                        if self._compiled_model is None:
                            self._compiled_model = torch.compile(self.model, dynamic=True)
                self._compiled = True
                model_fn = self._compiled_model
            return model_fn(batch.query.float(), slots, self.standardized(batch), valid,
                            evidence=extra, projected=cached)

    def gate_inputs(self, batch, logits):
        """Predict disagreement from the two strongest candidates and the whole decision's uncertainty."""
        p = logits.float().sigmoid()
        n, c = p.shape
        if n == 0:
            return logits.new_empty((0, 2 * len(self.mean) + 8), dtype=torch.float32)
        std = self.standardized(batch)
        if c >= 2:
            top, ix = p.topk(2, 1)
            feats = std.gather(1, ix[..., None].expand(-1, -1, len(self.mean))).flatten(1)
            first, second = top.unbind(1)
            is_zero = (ix[:, 0] == 0).float()
        elif c == 1:
            first = p[:, 0]
            second = p.new_zeros(n)
            f0 = std[:, 0]
            feats = torch.cat((f0, torch.zeros_like(f0)), 1)
            is_zero = torch.ones_like(first)
        else:
            first = second = is_zero = p.new_zeros(n)
            feats = p.new_zeros(n, 2 * len(self.mean))
        ambiguity = torch.minimum(p, 1 - p)
        amb_max = ambiguity.amax(1) if c > 0 else p.new_zeros(n)
        stats = torch.stack((first, second, first - second, p.sum(1), (p >= .5).float().sum(1),
                             ambiguity.sum(1), amb_max, is_zero), 1)
        return torch.cat((feats, stats), 1)

    @torch.no_grad()
    def score(self, records, batch, risk=True):
        self.eval()
        if len(batch.index) == 0:
            empty_p = batch.features.new_empty((0, batch.index.size(1)), dtype=torch.float32)
            return (empty_p, batch.features.new_empty((0,), dtype=torch.float32)) if risk else (empty_p, None)
        logits = torch.cat([self(records, batch.select(slice(i, i + 512))) for i in range(0, len(batch.index), 512)])
        return self.decisions(batch, logits, risk)

    def decisions(self, batch, logits, risk):
        probs = logits.float().sigmoid()
        if not risk:
            return probs, None
        x = self.gate_inputs(batch, logits)
        # Include uncertainty so a confident gate cannot suppress an ambiguous record score completely.
        return probs, .75 * self.gate(x).flatten().sigmoid() + .25 * x[:, -2]


class InteractionMatcher:
    def __init__(self, table, scorer, reviewer=None):
        self.table, self.scorer = table, scorer
        self.reviewer = reviewer
        self._stage1_stream = None

    @property
    def device(self):
        dev = getattr(self.table, "device", None)
        if dev is not None:
            return dev if isinstance(dev, torch.device) else torch.device(dev)
        m = getattr(self.table, "m", None)
        r = getattr(m, "retriever", None)
        dev = getattr(r, "device", None)
        if dev is None:
            return torch.device("cpu")
        return dev if isinstance(dev, torch.device) else torch.device(dev)

    @classmethod
    def from_checkpoint(cls, matcher, records, path, cache=None, *, rows=None, records_sha=None,
                        scorer_sha=None, allow_new_records=False, quantize=False, compile=False):
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            schema = meta.get("schema")
            if schema not in (SCHEMA, SCHEMA_V3):
                raise ValueError("incompatible interaction checkpoint")
            query_tokens = int(meta.get("query_tokens", 48))
            record_tokens = int(meta.get("record_tokens", 48))
            align_k = int(meta.get("align_k", 8))
            align_dense_k = int(meta.get("align_dense_k", 6))
            r = matcher.retriever
            rec_sha = content_sha256(records_file(records)) if records_sha is None else records_sha
            wt_sha = getattr(r, "weights_sha", None) or weights_sha256(r.model)
            expected = _index_key(rec_sha, wt_sha, query_tokens, record_tokens, align_k, align_dense_k)
            if not _metadata_matches(meta, expected, allow_new_records=allow_new_records):
                raise ValueError("incompatible interaction checkpoint")
            scorer = InteractionScorer(table=None, align_k=align_k, align_dense_k=align_dense_k, compile=compile)
            scorer.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
        scorer.to(r.device).eval().requires_grad_(False)
        table = InteractionIndex(
            matcher, records, cache, scorer=scorer, rows=rows, records_sha=rec_sha,
            scorer_sha=scorer_sha or sha256(path), quantize=quantize,
            query_tokens=query_tokens, record_tokens=record_tokens,
            align_k=align_k, align_dense_k=align_dense_k,
        )
        return cls(table, scorer)

    @classmethod
    def load(cls, table, path, *, allow_new_records=False, compile=False):
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if not _metadata_matches(meta, table.key, allow_new_records=allow_new_records):
                raise ValueError("incompatible interaction checkpoint")
            align_k = int(meta.get("align_k", 8))
            align_dense_k = int(meta.get("align_dense_k", 6))
            model = InteractionScorer(table, align_k=align_k, align_dense_k=align_dense_k, compile=compile)
            model.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
        model.to(table.device).eval().requires_grad_(False)
        model.project_records()
        return cls(table, model)

    def answers(self, index, probs, threshold=.5):
        ids = self.table.m.retriever.ids
        rows = [[] for _ in range(len(index))]
        i, j = torch.where((probs >= threshold) & (index >= 0))
        for n, x, p in zip(i.tolist(), index[i, j].tolist(), probs[i, j].tolist(), strict=True):
            rows[n].append((ids[x], round(p, 4)))
        return rows

    def review_indices(self, texts, batch, probabilities, hard, count, *, positive_threshold=.5):
        """Return [(text, [record index])] matching review_items without formatting ROR ID strings."""
        if not hard:
            return []
        m = self.table.m
        p = probabilities[hard]
        ids = batch.index[hard]
        widths = [count] * len(hard) if isinstance(count, int) else list(count)
        max_w = max(widths, default=0)
        valid_mask = ids >= 0
        pos_mask = (p >= positive_threshold) & valid_mask
        pos_counts = pos_mask.sum(1).tolist()
        ranked = p.masked_fill(~valid_mask, -1).argsort(dim=1, descending=True, stable=True)
        chosen = ids.gather(1, ranked[:, :max_w]).tolist() if max_w > 0 else [[] for _ in hard]
        extra_rows = [k for k, (pc, w) in enumerate(zip(pos_counts, widths, strict=True)) if pc > w]
        extra_by_row = {}
        if extra_rows:
            sub_pos = pos_mask[extra_rows]
            sub_ids = ids[extra_rows]
            ri, cj = torch.where(sub_pos)
            for r_idx, rec_idx in zip(ri.tolist(), sub_ids[ri, cj].tolist(), strict=True):
                extra_by_row.setdefault(extra_rows[r_idx], []).append(rec_idx)
        items = []
        for k, (i, indices, width) in enumerate(zip(hard, chosen, widths, strict=True)):
            candidates = [j for j in indices[:width] if j >= 0]
            if k in extra_by_row:
                candidates = list(dict.fromkeys(candidates + extra_by_row[k]))
            items.append((texts[i], order(candidates, texts[i], m.seed)))
        return items

    def review_items(self, texts, batch, probabilities, answers, hard, count):
        """Form the same shortlist for training and inference, retaining every predicted positive.

        Use a stable sort to break ties by the order of retrieval. The full encoder was trained on
        shuffled sets, so remove the interaction scorer's ranking before the second pass. For mixed
        training, count can be a list of widths in the order of hard.
        """
        if not hard:
            return []
        m = self.table.m
        p = probabilities[hard]
        ids = batch.index[hard]
        widths = [count] * len(hard) if isinstance(count, int) else count
        ranked = p.masked_fill(ids < 0, -1).argsort(dim=1, descending=True, stable=True)
        chosen = ids.gather(1, ranked[:, :max(widths)]).tolist()
        items = []
        for i, indices, width in zip(hard, chosen, widths, strict=True):
            candidates = [m.retriever.ids[j] for j in indices[:width] if j >= 0]
            candidates = list(dict.fromkeys(candidates + [x for x, _ in answers[i]]))
            items.append((texts[i], order(candidates, texts[i], m.seed)))
        return items

    def review(self, texts, batch, probabilities, answers, hard, count, *, batch_size=32, batch_tokens=65536):
        items = self.review_items(texts, batch, probabilities, answers, hard, count)
        model = self.table.m.set_model if self.reviewer is None else self.reviewer
        if (batch_size, batch_tokens) == (32, 65536):
            return model.probabilities(items)
        return model.probabilities(items, batch_size=batch_size, batch_tokens=batch_tokens)

    def _predict_indices(self, part_texts, cand_lists, benefit, batch_size, batch_tokens, pretokenized=None):
        cfg = self.reviewer.cfg
        cal = cfg.get("calibration", {"a": 1.0, "b": 0.0})
        orig_t = cfg.get("threshold", benefit.threshold)
        target_t = benefit.threshold if (cal.get("a") == 1.0 and cal.get("b") == 0.0) else orig_t
        if target_t != orig_t:
            cfg["threshold"] = target_t
        try:
            return self.reviewer.predict_indices(
                part_texts, cand_lists, batch_size=batch_size, batch_tokens=batch_tokens,
                pretokenized=pretokenized,
            )
        finally:
            if target_t != orig_t:
                cfg["threshold"] = orig_t

    def _finish_block(self, n_part, review_idx, bypass_answers, part_texts, cand_lists, benefit,
                      batch_size, batch_tokens, pretokenized=None):
        if review_idx:
            reviewed = self._predict_indices(
                part_texts, cand_lists, benefit, batch_size, batch_tokens, pretokenized=pretokenized
            )
        else:
            reviewed = []
        if not bypass_answers:
            return reviewed
        block_out = [None] * n_part
        for i, ans in bypass_answers.items():
            block_out[i] = ans
        for i, ans in zip(review_idx, reviewed, strict=True):
            block_out[i] = ans
        return block_out

    def _match_overlapped_blocks(self, blocks, benefit, batch_size, batch_tokens, stream_ctx=None):
        """Overlap Stage 1 (on its own CUDA stream) with Stage 2 via a bounded host-only queue."""
        q = queue.Queue(maxsize=2)
        stop_event = threading.Event()

        def _put(item):
            while not stop_event.is_set():
                try:
                    q.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        cuda_dev_idx = (
            (self.device.index if self.device.index is not None else torch.cuda.current_device())
            if use_cuda
            else None
        )
        caller_stream = None
        stage1_stream = None
        if stream_ctx is None and use_cuda:
            caller_stream = torch.cuda.current_stream(cuda_dev_idx)
            cached_stream = getattr(self, "_stage1_stream", None)
            cached_idx = getattr(getattr(cached_stream, "device", None), "index", None)
            if cached_stream is None or cached_idx != cuda_dev_idx:
                cached_stream = torch.cuda.Stream(device=cuda_dev_idx)
                self._stage1_stream = cached_stream
            stage1_stream = cached_stream
            stage1_stream.wait_stream(caller_stream)

        def _producer():
            try:
                if use_cuda:
                    torch.cuda.set_device(cuda_dev_idx)
                ctx = stream_ctx
                if ctx is None:
                    ctx = (
                        torch.cuda.stream(stage1_stream)
                        if stage1_stream is not None
                        else contextlib.nullcontext()
                    )
                with torch.no_grad(), ctx:
                    for part, batch, p, risk in blocks:
                        if stop_event.is_set():
                            del batch, p, risk
                            break
                        widths = benefit.choose(part, batch, p, risk).tolist()
                        bypass_idx = [i for i, w in enumerate(widths) if w == 0]
                        review_idx = [i for i, w in enumerate(widths) if w > 0]
                        bypass_answers = {}
                        if bypass_idx:
                            b_ans = self.answers(
                                batch.index[bypass_idx], p[bypass_idx],
                                threshold=benefit.policy.skip_threshold,
                            )
                            bypass_answers = dict(zip(bypass_idx, b_ans, strict=True))
                        items = self.review_indices(part, batch, p, review_idx, [widths[i] for i in review_idx])
                        del batch, p, risk
                        if stop_event.is_set():
                            break
                        part_texts = [t for t, _ in items]
                        cand_lists = [c for _, c in items]
                        pretokenized = _tokenize_queries(self.reviewer.packer, part_texts) if review_idx else None
                        if not _put((len(part), review_idx, bypass_answers, part_texts, cand_lists, pretokenized)):
                            break
                    else:
                        _put(_DONE_SENTINEL)
            except BaseException as exc:
                _put((_ERROR_SENTINEL, exc))
            finally:
                close = getattr(blocks, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

        worker = threading.Thread(target=_producer, name="ror-stage1-producer", daemon=True)
        worker.start()
        out = []
        completed_cleanly = False
        try:
            while True:
                item = q.get()
                if item is _DONE_SENTINEL:
                    completed_cleanly = True
                    break
                if isinstance(item, tuple) and len(item) == 2 and item[0] is _ERROR_SENTINEL:
                    raise item[1]
                p_len, p_rev, p_byp, p_texts, p_cands, p_pretok = item
                out.extend(self._finish_block(
                    p_len, p_rev, p_byp, p_texts, p_cands, benefit, batch_size, batch_tokens,
                    pretokenized=p_pretok,
                ))
        finally:
            stop_event.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            worker.join()
            if stage1_stream is not None:
                if completed_cleanly and caller_stream is not None:
                    caller_stream.wait_stream(stage1_stream)
                else:
                    stage1_stream.synchronize()
        return out

    def match(self, texts, pool=None, *, benefit, batch_size=32, batch_tokens=65536, workers=1):
        """Review every distinct string and restore the original input order."""
        if self.reviewer is None:
            raise ValueError("the fast matcher needs an aligned scorer and reviewer")
        if not texts:
            return []
        strings, at = unique(texts)
        cuda_live = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        )
        if (pool is None
                and workers > 1
                and not cuda_live
                and len(strings) > 128
                and not self.table._use_gpu_lexical(has_pool=False, workers=workers)
                and hasattr(self.table.m.lexical, "pool")):
            with self.table.m.lexical.pool(workers) as owned_pool:
                return self.match(
                    texts, pool=owned_pool, benefit=benefit,
                    batch_size=batch_size, batch_tokens=batch_tokens, workers=1,
                )
        use_indices = (
            hasattr(self.reviewer, "predict_indices")
            and hasattr(self.reviewer, "packer")
            and hasattr(self.reviewer, "cfg")
            and getattr(self.reviewer.packer, "ids_list", None) == getattr(self.table.m.retriever, "ids", None)
        )
        blocks = (
            self.table.scored_blocks(strings, pool, self.scorer, workers=workers)
            if workers != 1 and isinstance(self.table, InteractionIndex)
            else self.table.scored_blocks(strings, pool, self.scorer)
        )

        out = []
        if not use_indices:
            cfg = getattr(self.reviewer, "cfg", None) or {}
            cal = cfg.get("calibration", {"a": 1.0, "b": 0.0})
            cut = benefit.threshold if (cal.get("a") == 1.0 and cal.get("b") == 0.0) else cfg.get("threshold", benefit.threshold)
            for part, batch, p, risk in blocks:
                widths = benefit.choose(part, batch, p, risk).tolist()
                bypass_idx = [i for i, w in enumerate(widths) if w == 0]
                review_idx = [i for i, w in enumerate(widths) if w > 0]
                answers = self.answers(batch.index, p, threshold=benefit.policy.skip_threshold)
                if not bypass_idx:
                    scores = self.review(part, batch, p, answers, review_idx, widths,
                                         batch_size=batch_size, batch_tokens=batch_tokens)
                    del batch, p, risk
                    out.extend([pair for pair in row if pair[1] >= cut] for row in scores)
                else:
                    block_out = [None] * len(part)
                    for i in bypass_idx:
                        block_out[i] = answers[i]
                    if review_idx:
                        scores = self.review(part, batch, p, answers, review_idx, [widths[i] for i in review_idx],
                                             batch_size=batch_size, batch_tokens=batch_tokens)
                        for i, row in zip(review_idx, scores, strict=True):
                            block_out[i] = [pair for pair in row if pair[1] >= cut]
                    del batch, p, risk
                    out.extend(block_out)
            return [out[i] for i in at]

        overlap_tok = bool(getattr(self.reviewer, "packed", False))
        if (overlap_tok
                and self.device.type == "cuda"
                and torch.cuda.is_available()
                and len(strings) > 5120
                and os.environ.get("ROR_OVERLAP_STAGES", "1") != "0"):
            out = self._match_overlapped_blocks(blocks, benefit, batch_size, batch_tokens)
            return [out[i] for i in at]
        if not overlap_tok:
            for part, batch, p, risk in blocks:
                widths = benefit.choose(part, batch, p, risk).tolist()
                bypass_idx = [i for i, w in enumerate(widths) if w == 0]
                review_idx = [i for i, w in enumerate(widths) if w > 0]
                bypass_answers = {}
                if bypass_idx:
                    b_ans = self.answers(batch.index[bypass_idx], p[bypass_idx], threshold=benefit.policy.skip_threshold)
                    bypass_answers = dict(zip(bypass_idx, b_ans, strict=True))
                items = self.review_indices(part, batch, p, review_idx, [widths[i] for i in review_idx])
                del batch, p, risk
                out.extend(self._finish_block(
                    len(part), review_idx, bypass_answers,
                    [t for t, _ in items], [c for _, c in items],
                    benefit, batch_size, batch_tokens,
                ))
            return [out[i] for i in at]

        with ThreadPoolExecutor(max_workers=1) as tok_pool:
            pending = None
            for part, batch, p, risk in blocks:
                widths = benefit.choose(part, batch, p, risk).tolist()
                bypass_idx = [i for i, w in enumerate(widths) if w == 0]
                review_idx = [i for i, w in enumerate(widths) if w > 0]
                bypass_answers = {}
                if bypass_idx:
                    b_ans = self.answers(batch.index[bypass_idx], p[bypass_idx], threshold=benefit.policy.skip_threshold)
                    bypass_answers = dict(zip(bypass_idx, b_ans, strict=True))
                items = self.review_indices(part, batch, p, review_idx, [widths[i] for i in review_idx])
                del batch, p, risk
                part_texts = [t for t, _ in items]
                cand_lists = [c for _, c in items]
                fut = tok_pool.submit(_tokenize_queries, self.reviewer.packer, part_texts) if review_idx else None
                if pending is not None:
                    p_len, p_rev, p_byp, p_texts, p_cands, p_fut = pending
                    out.extend(self._finish_block(
                        p_len, p_rev, p_byp, p_texts, p_cands, benefit, batch_size, batch_tokens,
                        pretokenized=p_fut.result() if p_fut is not None else None,
                    ))
                pending = (len(part), review_idx, bypass_answers, part_texts, cand_lists, fut)
            if pending is not None:
                p_len, p_rev, p_byp, p_texts, p_cands, p_fut = pending
                out.extend(self._finish_block(
                    p_len, p_rev, p_byp, p_texts, p_cands, benefit, batch_size, batch_tokens,
                    pretokenized=p_fut.result() if p_fut is not None else None,
                ))
        return [out[i] for i in at]
