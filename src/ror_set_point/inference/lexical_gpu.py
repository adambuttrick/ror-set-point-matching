"""GPU-accelerated bit-identical lexical candidate screening for LexicalIndex."""
from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .lexical import LexicalIndex

SHORT_CAP = 16
DEFAULT_BATCH_QUERIES = 512
CUDA_PAIR_BUDGET = 4_000_000
CPU_PAIR_BUDGET = 250_000
CUDA_DENSE_WIN_BYTES = 536_870_912
CPU_DENSE_WIN_BYTES = 33_554_432
_INT32_MAX = 0x7FFFFFFF

# Python 3.12+ sum() uses Neumaier compensated float summation; older versions use plain left-to-right addition.
_PY_SUM_NEUMAIER = sum([1.0, 2.0**-54, 2.0**-54, 2.0**-54]) != (((1.0 + 2.0**-54) + 2.0**-54) + 2.0**-54)


def _clamp_gather_df(gather_df: int | float) -> int:
    if gather_df >= _INT32_MAX:
        return _INT32_MAX
    if gather_df < 0:
        return -1
    return int(math.floor(gather_df))


def _accumulate_neumaier(s: torch.Tensor, c: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Branchless Knuth TwoSum produces the exact IEEE 754 float64 rounding error of s + x, matching Neumaier bit-for-bit.
    t = s + x
    v = t - s
    c.add_((s - (t - v)) + (x - v))
    return t, c


class GpuLexicalScreener:
    """Resident tensor screener matching LexicalIndex.top_indices bit-for-bit on float64 devices (CUDA or CPU)."""

    def __init__(
        self,
        index: LexicalIndex,
        device: torch.device | str,
        *,
        batch_queries: int = DEFAULT_BATCH_QUERIES,
        pair_budget: int | None = None,
        dense_window_bytes: int | None = None,
    ):
        self.index = index
        self.device = torch.device(device)
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError(f"GpuLexicalScreener requires float64 support (cuda or cpu), got {self.device}")
        if batch_queries < 1:
            raise ValueError("batch_queries must be >= 1")
        self.batch_queries = int(batch_queries)
        default_budget = CUDA_PAIR_BUDGET if self.device.type == "cuda" else CPU_PAIR_BUDGET
        self.pair_budget = default_budget if pair_budget is None else int(pair_budget)
        if self.pair_budget < 1:
            raise ValueError("pair_budget must be >= 1")
        default_dense = CUDA_DENSE_WIN_BYTES if self.device.type == "cuda" else CPU_DENSE_WIN_BYTES
        self.dense_window_bytes = default_dense if dense_window_bytes is None else max(0, int(dense_window_bytes))

        self.n_records = len(getattr(index, "ror_ids", ()))
        if not index.can_use_gpu() or not hasattr(index, "vocab"):
            self.n_var = 0
            self.n_vocab = 0
            self.head_cap = 0
            self.has_tails = False
            return

        self.n_var = len(index.variants)
        self.n_vocab = len(index.vocab)

        with torch.inference_mode():
            self._build_tensors(index)

    def _build_tensors(self, index: LexicalIndex) -> None:
        dev = self.device
        n_var = self.n_var
        n_vocab = self.n_vocab

        self._zero_f64 = torch.tensor(0.0, dtype=torch.float64, device=dev)
        self._bonus_f64 = torch.tensor(0.25, dtype=torch.float64, device=dev)

        self.pre_start = torch.from_numpy(np.ascontiguousarray(index.pre_start, dtype=np.int64)).to(dev)
        self.pre_var = torch.from_numpy(np.ascontiguousarray(index.pre_var, dtype=np.int32)).to(dev)
        var_rec_np = np.fromiter((n for n, _ in index.variants), dtype=np.int32, count=n_var)
        self.var_rec = torch.from_numpy(var_rec_np).to(dev)
        self.var_tot = torch.from_numpy(np.ascontiguousarray(index.var_tot, dtype=np.float64)).to(dev)
        self.cut = torch.from_numpy(np.ascontiguousarray(index.cut, dtype=np.float64)).to(dev)
        self.df = torch.from_numpy(np.ascontiguousarray(index.df, dtype=np.int32)).to(dev)

        var_len_np = np.asarray(index.var_len, dtype=np.int64)
        self.var_len = torch.from_numpy(np.ascontiguousarray(var_len_np, dtype=np.int32)).to(dev)

        max_len = int(var_len_np.max(initial=0))
        head_cap = min(SHORT_CAP, max_len)
        self.head_cap = head_cap

        if n_var == 0 or n_vocab == 0 or head_cap == 0:
            self.head_tok_t = torch.empty((head_cap, n_var), dtype=torch.int32, device=dev)
            self.head_idf_t = torch.empty((head_cap, n_var), dtype=torch.float64, device=dev)
            self.has_tails = False
            return

        var_tok_np = np.asarray(index.var_tok, dtype=np.int32)
        var_start_np = np.asarray(index.var_start, dtype=np.int64)
        idf_of_np = np.asarray(index.idf_of, dtype=np.float64)

        row = np.repeat(np.arange(n_var, dtype=np.int64), var_len_np)
        col = np.arange(len(var_tok_np), dtype=np.int64) - var_start_np[row]

        head_tok_t_np = np.full((head_cap, n_var), -1, dtype=np.int32)
        head_idf_t_np = np.zeros((head_cap, n_var), dtype=np.float64)

        in_head = col < SHORT_CAP
        if in_head.any():
            h_row = row[in_head]
            h_col = col[in_head]
            h_tok = var_tok_np[in_head]
            head_tok_t_np[h_col, h_row] = h_tok
            head_idf_t_np[h_col, h_row] = idf_of_np[h_tok]

        self.head_tok_t = torch.from_numpy(head_tok_t_np).to(dev)
        self.head_idf_t = torch.from_numpy(head_idf_t_np).to(dev)

        tail_mask = ~in_head
        self.has_tails = bool(tail_mask.any())
        if self.has_tails:
            tail_tok_np = np.ascontiguousarray(var_tok_np[tail_mask], dtype=np.int32)
            tail_idf_np = np.ascontiguousarray(idf_of_np[tail_tok_np], dtype=np.float64)
            tail_len_np = np.maximum(var_len_np - SHORT_CAP, 0).astype(np.int32)
            tail_start_np = np.empty(n_var, dtype=np.int64)
            np.cumsum(tail_len_np, out=tail_start_np)
            tail_start_np -= tail_len_np
            self.tail_start = torch.from_numpy(tail_start_np).to(dev)
            self.tail_len = torch.from_numpy(tail_len_np).to(dev)
            self.tail_tok = torch.from_numpy(tail_tok_np).to(dev)
            self.tail_idf = torch.from_numpy(tail_idf_np).to(dev)

    def screen_tokenized(self, tokenized_batch, k: int = 10, gather_df: int = 20000) -> list[list[int]]:
        """Screen pre-tokenized (s, low, win_ids) queries and return top record indices per query."""
        if not isinstance(tokenized_batch, (list, tuple)):
            tokenized_batch = list(tokenized_batch)
        if not tokenized_batch:
            return []
        if k < 0 or not self.index.can_use_gpu():
            return [self.index.top_indices(s, k) for s, _, _ in tokenized_batch]
        if k == 0:
            return [[] for _ in tokenized_batch]

        k_eff = min(k, 100)
        gather_df_i32 = _clamp_gather_df(gather_df)
        if self.n_var == 0 or self.n_vocab == 0 or self.head_cap == 0 or gather_df_i32 < 1:
            acronyms = self.index.acronyms
            return [list(dict.fromkeys(acronyms(s, per=10, low=low)))[:k_eff] for s, low, _ in tokenized_batch]

        out: list[list[int]] = []
        step = self.batch_queries
        for start in range(0, len(tokenized_batch), step):
            out.extend(self._screen_subbatch(tokenized_batch[start:start + step], k_eff, gather_df_i32))
        return out

    def _screen_subbatch(self, subbatch, k_eff: int, gather_df_i32: int) -> list[list[int]]:
        u_flat: list[int] = []
        win_lens: list[int] = []
        win_query: list[int] = []
        for q, (_, _, win_ids) in enumerate(subbatch):
            for w_ids in win_ids:
                if w_ids:
                    u_flat.extend(w_ids)
                    win_lens.append(len(w_ids))
                    win_query.append(q)

        acronyms = self.index.acronyms
        if not u_flat:
            return [list(dict.fromkeys(acronyms(s, per=10, low=low)))[:k_eff] for s, low, _ in subbatch]

        packed = self._screen_subbatch_gpu(u_flat, win_lens, win_query, gather_df_i32)
        if packed is None:
            return [list(dict.fromkeys(acronyms(s, per=10, low=low)))[:k_eff] for s, low, _ in subbatch]

        qr_cpu = packed[0].numpy()
        cov_list = packed[1].view(torch.float64).tolist()
        q_arr, rec_arr = np.divmod(qr_cpu, self.n_records)
        rec_list = rec_arr.tolist()

        batch_len = len(subbatch)
        counts = np.bincount(q_arr, minlength=batch_len)
        offsets = np.empty(batch_len + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])

        here = self.index.here
        tie = self.index.tie
        out: list[list[int]] = []
        for q, (s, low, _) in enumerate(subbatch):
            lo_i = int(offsets[q])
            hi_i = int(offsets[q + 1])
            if lo_i == hi_i:
                ids: list[int] = []
            elif hi_i - lo_i == 1:
                ids = [rec_list[lo_i]]
            else:
                scored = [
                    (-(cov_list[i] + 0.15 * here(rec_list[i], low)), tie(s, rec_list[i]), rec_list[i])
                    for i in range(lo_i, hi_i)
                ]
                scored.sort()
                ids = [n for _, _, n in scored[:k_eff]]
            if len(ids) < k_eff:
                ids = list(dict.fromkeys(ids + acronyms(s, per=10, low=low)))[:k_eff]
            out.append(ids)
        return out

    @torch.inference_mode()
    def _screen_subbatch_gpu(
        self,
        u_flat: list[int],
        win_lens: list[int],
        win_query: list[int],
        gather_df_i32: int,
    ) -> torch.Tensor | None:
        dev = self.device
        u_total = len(u_flat)
        n_wins = len(win_lens)
        n_vocab = self.n_vocab
        n_var = self.n_var
        n_rec = self.n_records

        u_i64 = torch.tensor(u_flat, dtype=torch.int64, device=dev)
        win_lens_t = torch.tensor(win_lens, dtype=torch.int64, device=dev)
        win_query_t = torch.tensor(win_query, dtype=torch.int64, device=dev)
        m_of_u = torch.repeat_interleave(
            torch.arange(n_wins, dtype=torch.int64, device=dev),
            win_lens_t,
            output_size=u_total,
        )

        p_start = self.pre_start[u_i64]
        num = self.pre_start[u_i64 + 1] - p_start
        active_idx = torch.nonzero(num > 0, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return None

        p_start = p_start[active_idx]
        num = num[active_idx]
        active_m = m_of_u[active_idx]
        end = torch.cumsum(num, dim=0)
        total_expanded = int(end[-1].item())
        base_offset = p_start - (end - num)

        use_dense_win = 2 * n_wins * n_vocab <= self.dense_window_bytes
        if use_dense_win:
            win_has_tok = torch.zeros((n_wins, n_vocab), dtype=torch.bool, device=dev)
            win_has_tok[m_of_u, u_i64] = True
            win_has_gather = torch.zeros((n_wins, n_vocab), dtype=torch.bool, device=dev)
            gather_u = self.df[u_i64] <= gather_df_i32
            win_has_gather[m_of_u[gather_u], u_i64[gather_u]] = True
            sorted_win_keys = None
            last_win_key = 0
        else:
            win_has_tok = None
            win_has_gather = None
            sorted_win_keys, _ = torch.sort(m_of_u * n_vocab + u_i64)
            last_win_key = u_total - 1

        head_cap = self.head_cap
        zero_f64 = self._zero_f64
        bonus_f64 = self._bonus_f64
        pair_budget = self.pair_budget

        chunk_q: list[torch.Tensor] = []
        chunk_rec: list[torch.Tensor] = []
        chunk_cov: list[torch.Tensor] = []

        for lo in range(0, total_expanded, pair_budget):
            hi = min(lo + pair_budget, total_expanded)
            pos = torch.arange(lo, hi, dtype=torch.int64, device=dev)
            src = torch.searchsorted(end, pos, right=True)
            var_id = self.pre_var[pos + base_offset[src]].to(torch.int64)
            win_id = active_m[src]
            del pos, src

            unique_keys = torch.unique(win_id * n_var + var_id)
            win_id = torch.div(unique_keys, n_var, rounding_mode="floor")
            var_id = unique_keys - win_id * n_var
            del unique_keys

            s = None
            c = torch.zeros(var_id.numel(), dtype=torch.float64, device=dev) if _PY_SUM_NEUMAIER else None
            gathered = None
            for col in range(head_cap):
                tok_c = self.head_tok_t[col, var_id]
                valid_c = tok_c >= 0
                tok_i64 = tok_c.clamp_min(0).to(torch.int64)
                if win_has_tok is not None:
                    hit_c = valid_c & win_has_tok[win_id, tok_i64]
                    gath_c = valid_c & win_has_gather[win_id, tok_i64]
                else:
                    probe_c = win_id * n_vocab + tok_i64
                    idx_c = torch.searchsorted(sorted_win_keys, probe_c)
                    hit_c = valid_c & (idx_c < u_total) & (sorted_win_keys[idx_c.clamp_max(last_win_key)] == probe_c)
                    gath_c = hit_c & (self.df[tok_i64] <= gather_df_i32)
                val_c = torch.where(hit_c, self.head_idf_t[col, var_id], zero_f64)
                if col == 0:
                    s = val_c
                    gathered = gath_c
                else:
                    gathered = gathered | gath_c
                    if c is not None:
                        s, c = _accumulate_neumaier(s, c, val_c)
                    else:
                        s = s + val_c
                del tok_c, valid_c, tok_i64, hit_c, gath_c, val_c

            if self.has_tails:
                long_pos = torch.nonzero(self.var_len[var_id] > head_cap, as_tuple=False).squeeze(-1)
                if long_pos.numel() > 0:
                    l_var = var_id[long_pos]
                    l_win = win_id[long_pos]
                    l_start = self.tail_start[l_var]
                    l_len = self.tail_len[l_var]
                    l_max = int(l_len.max().item())
                    l_s = s[long_pos]
                    l_c = c[long_pos] if c is not None else None
                    l_gath = gathered[long_pos]
                    tail_last = self.tail_tok.numel() - 1
                    for block_start in range(0, l_max, SHORT_CAP):
                        block_w = min(SHORT_CAP, l_max - block_start)
                        col_offsets = torch.arange(block_start, block_start + block_w, dtype=torch.int64, device=dev)
                        in_bounds = col_offsets.unsqueeze(0) < l_len.unsqueeze(1)
                        t_idx = (l_start.unsqueeze(1) + col_offsets.unsqueeze(0)).clamp_max(tail_last)
                        t_tok_i64 = self.tail_tok[t_idx].to(torch.int64)
                        if win_has_tok is not None:
                            t_hit = in_bounds & win_has_tok[l_win.unsqueeze(1), t_tok_i64]
                            l_gath = l_gath | (in_bounds & win_has_gather[l_win.unsqueeze(1), t_tok_i64]).any(dim=1)
                        else:
                            probe_t = l_win.unsqueeze(1) * n_vocab + t_tok_i64
                            s_idx = torch.searchsorted(sorted_win_keys, probe_t)
                            t_hit = (
                                in_bounds
                                & (s_idx < u_total)
                                & (sorted_win_keys[s_idx.clamp_max(last_win_key)] == probe_t)
                            )
                            l_gath = l_gath | (t_hit & (self.df[t_tok_i64] <= gather_df_i32)).any(dim=1)
                        t_vals_t = torch.where(t_hit, self.tail_idf[t_idx], zero_f64).transpose(0, 1).contiguous()
                        for bcol in range(block_w):
                            if l_c is not None:
                                l_s, l_c = _accumulate_neumaier(l_s, l_c, t_vals_t[bcol])
                            else:
                                l_s = l_s + t_vals_t[bcol]
                    s[long_pos] = l_s
                    if c is not None and l_c is not None:
                        c[long_pos] = l_c
                    gathered[long_pos] = l_gath

            got = s + c if c is not None else s
            tot = self.var_tot[var_id]
            keep = gathered & (got >= self.cut[var_id]) & (tot > 0.0) & (got >= 5.0)
            keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if keep_idx.numel() == 0:
                continue

            k_win = win_id[keep_idx]
            k_var = var_id[keep_idx]
            k_got = got[keep_idx]
            k_tot = tot[keep_idx]
            cov = k_got / k_tot + torch.where(k_got >= k_tot - 1e-9, bonus_f64, zero_f64)
            cov_idx = torch.nonzero(cov >= 0.5, as_tuple=False).squeeze(-1)
            if cov_idx.numel() == 0:
                continue

            chunk_q.append(win_query_t[k_win[cov_idx]])
            chunk_rec.append(self.var_rec[k_var[cov_idx]].to(torch.int64))
            chunk_cov.append(cov[cov_idx])

        if not chunk_q:
            return None
        if len(chunk_q) == 1:
            all_q, all_rec, all_cov = chunk_q[0], chunk_rec[0], chunk_cov[0]
        else:
            all_q = torch.cat(chunk_q)
            all_rec = torch.cat(chunk_rec)
            all_cov = torch.cat(chunk_cov)

        qr_key = all_q * n_rec + all_rec
        o1 = torch.argsort(all_cov, descending=True)
        qr_sorted, o2 = torch.sort(qr_key[o1], stable=True)
        first = torch.ones(qr_sorted.numel(), dtype=torch.bool, device=dev)
        first[1:] = qr_sorted[1:] != qr_sorted[:-1]
        uniq_qr = qr_sorted[first]
        max_cov = all_cov[o1[o2[first]]]

        # Single D2H transfer carrying both (q_id, rec_id) and float64 max_cov.
        return torch.stack((uniq_qr, max_cov.contiguous().view(torch.int64)), dim=0).cpu()

    def top_many_indices(
        self,
        texts,
        k: int = 10,
        pool=None,
        chunk: int = 256,
        gather_df: int = 20000,
    ) -> list[list[int]]:
        """Tokenize texts in-process or via pool and screen on device, matching index.many_indices."""
        if not isinstance(texts, (list, tuple)):
            texts = list(texts)
        if not texts:
            return []
        if not self.index.can_use_gpu() or k < 0:
            return self.index.many_indices(texts, k, pool=pool)
        if k == 0:
            return [[] for _ in texts]

        out: list[list[int]] = []
        block_size = self.batch_queries
        if pool is not None:
            it = self.index.submit_tokenized(texts, pool, chunk=chunk)
            while block := list(itertools.islice(it, block_size)):
                out.extend(self.screen_tokenized(block, k=k, gather_df=gather_df))
            return out

        tokenize_query = self.index.tokenize_query
        for start in range(0, len(texts), block_size):
            block = [tokenize_query(s) for s in texts[start:start + block_size]]
            out.extend(self.screen_tokenized(block, k=k, gather_df=gather_df))
        return out
