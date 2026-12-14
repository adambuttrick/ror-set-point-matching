"""Summarize query and candidate token matches for a learned set scorer."""

import os
import threading

import torch

F_POOLED = 0
F_DENSE_RANK = 1
F_DENSE_RR = 2
F_LEX_RANK = 3
F_LEX_RR = 4
F_REC_EXACT_IDF = 32


def _margin(values):
    """Gap to the strongest other record, zero for ties and rows without competitors.

    Cosines are in [-1, 1]. A missing observation has the sentinel -2.
    """
    if values.shape[-1] == 1:
        return torch.zeros_like(values)
    best, second = values.topk(2, dim=-1).values.split(1, dim=-1)
    other = torch.where(values == best, second, best)
    return torch.where((second > -2) & (values > -2), values - other, 0.)


def _summaries(sim, exact, bigrams, valid, weights, count, total):
    """Twelve per-record features in one direction. The last axis is the source token."""
    mean = sim.sum(-1) / count
    low = sim.masked_fill(~valid, 2.).amin(-1)
    strong = sim >= .75
    overlap = exact.sum(-1, dtype=torch.float32)
    matched = weights * exact
    pairs = (valid[..., 1:] & valid[..., :-1]).sum(-1, dtype=torch.float32)
    return [
        mean, (sim * weights).sum(-1) / total, low.masked_fill(low == 2., 0.),
        ((sim * sim).sum(-1) / count - mean.square()).clamp_min(0),
        (sim >= .5).sum(-1, dtype=torch.float32) / count, strong.sum(-1, dtype=torch.float32) / count,
        (strong * weights).sum(-1) / total, overlap / count, matched.sum(-1) / total, matched.amax(-1),
        sim.masked_fill(exact, 0.).sum(-1) / (count - overlap).clamp_min(1),
        bigrams.sum(-1, dtype=torch.float32) / pairs.clamp_min(1),
    ]


@torch.no_grad()
def interaction_features(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, *, rvec_scale=None):
    """Return [batch, candidates, 48] float32 features. Token and candidate padding use -1.

    qvec and rvec are unit vectors for each token. scores are pooled cosines, ranks and lex
    are zero-based ranks with 32 and 10 for absence. IDF-weighted fractions use all valid
    source tokens as the denominator. Fractions with no evidence and padded rows are zero.
    """
    b, c = index.shape
    if not b or not c:
        return scores.new_zeros((b, c, 48), dtype=torch.float32)
    t, s = qids.shape[1], rids.shape[1]
    valid = index >= 0
    ix = index.clamp_min(0).long().reshape(-1)
    rid = rids.index_select(0, ix).reshape(b, c, s).masked_fill(~valid.unsqueeze(-1), -1)
    qmask, rmask = (qids >= 0).unsqueeze(1), rid >= 0
    qw = idf[qids.clamp_min(0).long()].float().unsqueeze(1) * qmask
    rw = idf[rid.clamp_min(0).long()].float() * rmask
    qn, rn = qmask.sum(-1, dtype=torch.float32), rmask.sum(-1, dtype=torch.float32)
    qi, ri = qw.sum(-1), rw.sum(-1)

    # 0..11: pooled score, ranks, competition, and query / record size.
    pooled = scores.float().masked_fill(~valid, -2.)
    gap = _margin(pooled)
    mean = pooled.masked_fill(~valid, 0.).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    ranks, lex = ranks.float(), lex.float()
    features = [
        pooled, ranks, (ranks < 32) / (1 + ranks), lex, (lex < 10) / (1 + lex),
        gap, pooled - mean, gap.amax(1, keepdim=True).expand_as(pooled),
        qn.expand_as(pooled), rn, qi.expand_as(pooled), ri,
    ]
    qn, rn = qn.clamp_min(1), rn.clamp_min(1)
    qi, ri = qi.clamp_min(1e-8), ri.clamp_min(1e-8)

    # Use one matrix product per query, without repeating the query for every candidate.
    # Keep the large [B,T,C,S] product in the input dtype. Only the maxima need float32.
    records = rvec.index_select(0, ix)
    if rvec_scale is not None:
        scale = rvec_scale.index_select(0, ix) if rvec_scale.ndim >= 1 and rvec_scale.shape[0] == rvec.shape[0] else rvec_scale
        records = records.to(qvec.dtype) * scale.to(qvec.dtype)
    elif records.dtype != qvec.dtype:
        records = records.to(qvec.dtype)
    records = records.reshape(b, c * s, -1)
    pairs = torch.bmm(qvec, records.transpose(1, 2)).view(b, t, c, s)
    pairs.masked_fill_((~qmask).transpose(1, 2).unsqueeze(-1) | (~rmask).unsqueeze(1), -2.)
    qmax, rmax = pairs.amax(-1).float(), pairs.amax(1).float()
    del pairs, records
    margin = _margin(qmax).transpose(1, 2)
    peak = qmax.amax(1)
    qsim = qmax.masked_fill(qmax == -2, 0.).transpose(1, 2).contiguous()
    rsim = rmax.masked_fill(rmax == -2, 0.)

    # Give padding a different ID on each side so it cannot count as an exact match.
    exact = qids[:, :, None, None] == rid.masked_fill(~rmask, -2)[:, None]
    bigrams = exact[:, 1:, :, 1:] & exact[:, :-1, :, :-1]
    qhit, rhit = exact.any(-1).transpose(1, 2).contiguous(), exact.any(1)
    qbi, rbi = bigrams.any(-1).transpose(1, 2), bigrams.any(1)
    del exact, bigrams

    # 12..23: query coverage by record. 24..35: record coverage by query.
    features.extend(_summaries(qsim, qhit, qbi, qmask, qw, qn, qi))
    features.extend(_summaries(rsim, rhit, rbi, rmask, rw, rn, ri))

    # 36..47: distinguish record-specific evidence from shared terms. A second
    # organization can explain tokens that the pooled leader does not cover.
    wins = margin > 0
    best_margin = margin.masked_fill(~qmask, -3.).amax(-1)
    shared = qhit.sum(1, keepdim=True, dtype=torch.float32)
    unique = qw * (qhit & (shared == 1))
    # Break pooled ties consistently with interaction_graph (dense rank, then lexical rank).
    leader = (11 * ranks + lex).masked_fill(pooled != pooled.amax(1, keepdim=True), 1e9).argmin(1)
    leader = leader[:, None, None].expand(b, 1, t)
    features.extend([
        peak.masked_fill(peak == -2, 0.), best_margin.masked_fill(best_margin == -3, 0.),
        (qw * margin.clamp_min(0)).sum(-1) / qi, wins.sum(-1, dtype=torch.float32) / qn,
        (qw * wins).sum(-1) / qi, (qw * margin).sum(-1) / qi,
        unique.sum(-1) / qi, unique.amax(-1), (qhit * (qw / shared.clamp_min(1))).sum(-1) / qi,
        (qw * (qhit & ~qhit.gather(1, leader))).sum(-1) / qi,
        (qw * (qsim - qsim.gather(1, leader)).clamp_min(0)).sum(-1) / qi,
        (qw * (~qhit & (shared > 0))).sum(-1) / qi,
    ])
    return torch.stack(features, dim=-1).masked_fill_(~valid.unsqueeze(-1), 0.)


_COMPILED_INTERACTION_FEATURES = None
_COMPILE_FAILED = False
_COMPILE_LOCK = threading.Lock()


def _get_compiled_interaction_features():
    global _COMPILED_INTERACTION_FEATURES, _COMPILE_FAILED
    if _COMPILE_FAILED:
        return None
    if _COMPILED_INTERACTION_FEATURES is not None:
        return _COMPILED_INTERACTION_FEATURES
    with _COMPILE_LOCK:
        if _COMPILE_FAILED:
            return None
        if _COMPILED_INTERACTION_FEATURES is None:
            try:
                _COMPILED_INTERACTION_FEATURES = torch.compile(interaction_features, dynamic=True)
            except Exception:
                _COMPILE_FAILED = True
                return None
        return _COMPILED_INTERACTION_FEATURES


def _can_compile_features(qvec, b, c, compile_enabled):
    return (
        compile_enabled
        and qvec.is_cuda
        and b >= 64
        and c > 0
        and not torch.is_grad_enabled()
        and os.environ.get("ROR_COMPILE_FEATURES", "0") == "1"
    )


def compiled_interaction_features(
    qvec,
    qids,
    rvec,
    rids,
    index,
    scores,
    ranks,
    lex,
    idf,
    *,
    rvec_scale=None,
    compile_enabled=True,
):
    """Run interaction_features through a lazily cached torch.compile handle on large CUDA batches."""
    global _COMPILED_INTERACTION_FEATURES, _COMPILE_FAILED
    b, c = index.shape
    if _can_compile_features(qvec, b, c, compile_enabled):
        fn = _get_compiled_interaction_features()
        if fn is not None:
            try:
                return fn(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale)
            except Exception:
                out = interaction_features(
                    qvec, qids, rvec, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale
                )
                with _COMPILE_LOCK:
                    _COMPILE_FAILED = True
                    _COMPILED_INTERACTION_FEATURES = None
                return out
    return interaction_features(qvec, qids, rvec, rids, index, scores, ranks, lex, idf, rvec_scale=rvec_scale)
