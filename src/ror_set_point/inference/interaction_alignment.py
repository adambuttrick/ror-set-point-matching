"""Learn token correspondences for multilingual names and evidence for multiple institutions."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "e5-layer8-alignment-48-v2"


class AlignedInputs(NamedTuple):
    index: torch.Tensor
    query: torch.Tensor
    features: torch.Tensor
    tokens: torch.Tensor
    ids: torch.Tensor

    def select(self, ix):
        return AlignedInputs(*(t[ix] for t in self))

    @classmethod
    def join(cls, parts):
        return cls(*(torch.cat(ts) for ts in zip(*parts, strict=True)))


def alignment_columns(batch):
    """Spend extra work on six dense hits, then the best two remaining lexical hits.

    Use dense rank to fill missing lexical hits. Every candidate still gets a set-model logit.
    """
    rank, lex = batch.features[..., 1], batch.features[..., 3]
    priority = torch.where(rank < 6, rank, torch.where(lex < 10, 6 + lex, 16 + rank))
    return priority.masked_fill(batch.index < 0, 100).topk(min(8, rank.size(1)), largest=False).indices


def pool_tokens(x, mask):
    """Concatenate mean evidence and peak evidence over real tokens."""
    x = x.masked_fill(~mask[..., None], 0)
    mean = x.sum(-2) / mask.sum(-1, keepdim=True).clamp_min(1)
    peak = x.masked_fill(~mask[..., None], -1e4).amax(-2)
    return torch.cat((mean, peak.masked_fill(~mask.any(-1, keepdim=True), 0)), -1)


class TokenAlignment(nn.Module):
    """Learn a common token space using contextual E5 states before the final retrieval layers."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(768, 128), nn.GELU(), nn.Linear(128, 64, bias=False))
        self.exact_bias = nn.Parameter(torch.tensor(1.))
        # Query evidence includes the advantage over competing records on the same token.
        self.query = nn.Sequential(nn.Linear(3 * 64 + 6, 64), nn.GELU())
        self.record = nn.Sequential(nn.Linear(3 * 64 + 4, 64), nn.GELU())
        self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))

    def encode(self, tokens):
        x = self.project(tokens)
        return (8 * F.normalize(x, dim=-1, eps=1e-6)).to(x.dtype)

    def forward(self, batch, table, projected=None):
        cols = alignment_columns(batch)
        ix = batch.index.gather(1, cols)
        safe = ix.clamp_min(0)
        ids = table.ids[safe]
        qmask = batch.ids >= 0
        rmask = (ids >= 0) & (ix >= 0).unsqueeze(-1)
        q = self.encode(batch.tokens.masked_fill(~qmask[..., None], 0))
        r = (self.encode(table.tokens[safe]) if projected is None else projected[safe])
        r = r.masked_fill(~rmask[..., None], 0)
        b, c, s, d = r.shape
        t = q.size(1)
        scores = (q @ r.flatten(1, 2).transpose(1, 2)).view(b, t, c, s).transpose(1, 2) / 8
        pairs = qmask[:, None, :, None] & rmask[:, :, None, :]
        exact = (batch.ids[:, None, :, None] == ids[:, :, None, :]) & pairs
        scores = (scores + self.exact_bias * exact.to(scores.dtype)).masked_fill(~pairs, -1e4)
        # Both directions are useful for partial names. Blank sequences contribute no evidence.
        q_to_r = scores.softmax(-1).masked_fill(~pairs, 0) @ r
        r_to_q = (scores.softmax(-2).masked_fill(~pairs, 0).transpose(-1, -2).flatten(1, 2) @ q).view_as(r)
        best = scores.amax(-1)
        gap = torch.zeros_like(best)
        if c > 1:
            a, z = best.topk(2, dim=1).values.split(1, dim=1)
            gap = (best - torch.where(best == a, z, a)).masked_fill(z < -100, 0)
        qhits = exact.any(-1)
        qidf = table.idf[batch.ids.clamp_min(0)][:, None, :].expand_as(best)
        qinfo = torch.stack((best.clamp_min(-10), gap, qhits, qhits & (qhits.sum(1, keepdim=True) == 1),
                             qidf, (gap > 0) * qidf), -1)
        rinfo = torch.stack((scores.amax(-2).clamp_min(-10), exact.any(-2), table.idf[ids.clamp_min(0)],
                             (r * r_to_q).sum(-1) / 8), -1)
        source = q[:, None].expand(-1, c, -1, -1)
        left = self.query(torch.cat((source, source * q_to_r, (source - q_to_r).abs(), qinfo.to(q.dtype)), -1))
        right = self.record(torch.cat((r, r * r_to_q, (r - r_to_q).abs(), rinfo.to(q.dtype)), -1))
        evidence = self.out(torch.cat((pool_tokens(left, pairs.any(-1)), pool_tokens(right, pairs.any(-2))), -1))
        evidence = evidence.masked_fill(~pairs.any((-1, -2)).unsqueeze(-1), 0)
        return evidence.new_zeros(b, batch.index.size(1), 256).scatter(1, cols[..., None].expand_as(evidence), evidence)
