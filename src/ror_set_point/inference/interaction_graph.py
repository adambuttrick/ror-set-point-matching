"""Direct ROR parent and child evidence for the interaction scorer."""
import numpy as np
import torch

from ror_set_point.common.records import load_records
from .interaction_features import (
    F_DENSE_RANK,
    F_DENSE_RR,
    F_LEX_RANK,
    F_LEX_RR,
    F_POOLED,
    F_REC_EXACT_IDF,
)


class RelationIndex:
    """Sparse parent links in the same record order as the retriever."""

    def __init__(self, records, device):
        # Start at one so a candidate index of -1 has no links or metadata.
        ids, edges = {}, set()
        n_records = 0
        for i, record in enumerate(load_records(records), 1):
            n_records = i
            rid = record["ror_id"]
            if rid in ids:
                raise ValueError(f"duplicate ror_id in records: {rid}")
            ids[rid] = i
            rel = record.get("relations", {})
            edges.update((rid, x["id"]) for x in rel.get("parent", ()))
            edges.update((x["id"], rid) for x in rel.get("child", ()))
        if len(ids) != n_records:
            raise ValueError("duplicate ror_id in records")

        # Each link can be listed on either or both records. Ignore missing endpoints.
        self.stride = len(ids) + 1
        keys = np.array(sorted(ids[c] * self.stride + ids[p] for c, p in edges
                               if c in ids and p in ids and c != p), dtype=np.int64)
        parents = np.bincount(keys // self.stride, minlength=self.stride)
        children = np.bincount(keys % self.stride, minlength=self.stride)
        degree = np.log1p(np.column_stack([parents, children])).astype(np.float32)
        self.degree = torch.from_numpy(degree).to(device)
        # A final sentinel above every candidate pair keeps insertion indices in bounds.
        self.keys = torch.from_numpy(np.append(keys, self.stride ** 2)).to(device)

    def relation(self, index):
        """+1 if the column is a parent, -1 if a child."""
        if self.keys.numel() <= 1:
            b, c = index.shape
            return torch.zeros((b, c, c), dtype=torch.int8, device=index.device)
        ix = index.long() + 1
        key = ix[:, :, None] * self.stride + ix[:, None, :]
        parent = (self.keys[torch.searchsorted(self.keys, key)] == key).to(torch.int8)
        return parent - parent.transpose(1, 2)

    @torch.no_grad()
    def features(self, index, features):
        """Appendable [B,C,12] features from the raw 48 interaction_features.

        The first two values are log(1 + number of parents/children) in ROR. For each direction
        (parents first), give the count in the list and the strongest relative's pooled score,
        dense and lexical reciprocal ranks minus the candidate's, and IDF-weighted fraction of
        its record tokens matched exactly by the query. Absent relatives give five zeros.
        """
        if not index.numel() or self.keys.numel() <= 1:
            return features.new_zeros((*index.shape, 12), dtype=torch.float32)
        rel = self.relation(index)
        f = features.float()
        score = f[:, None, :, F_POOLED]
        # Dense rank breaks ties in fp16 scores. Lexical rank distinguishes lexical-only hits.
        rank = (11 * f[..., F_DENSE_RANK] + f[..., F_LEX_RANK])[:, None, :]
        out = [self.degree[index.long() + 1]]
        for sign in (1, -1):
            linked = rel == sign
            count = linked.sum(-1, dtype=torch.float32)
            best = torch.where(linked, score, -2.).amax(-1)
            tied = linked & (score == best.unsqueeze(-1))
            col = torch.where(tied, rank, torch.inf).argmin(-1)
            dense = f[..., F_DENSE_RR].gather(1, col) - f[..., F_DENSE_RR]
            lex = f[..., F_LEX_RR].gather(1, col) - f[..., F_LEX_RR]
            coverage = f[..., F_REC_EXACT_IDF].gather(1, col)
            group = torch.stack([count, best, dense, lex, coverage], dim=-1)
            out.append(group.masked_fill_((count == 0).unsqueeze(-1), 0.))
        return torch.cat(out, dim=-1)
