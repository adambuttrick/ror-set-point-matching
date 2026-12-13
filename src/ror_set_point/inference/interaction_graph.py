"""Direct ROR parent and child evidence for the interaction scorer."""
import numpy as np
import torch

from ror_set_point.common.records import read_records


class RelationIndex:
    """Sparse parent links in the same record order as the retriever."""

    def __init__(self, records, device):
        # Start at one so a candidate index of -1 has no links or metadata.
        ids, edges = {}, set()
        for i, record in enumerate(read_records(records), 1):
            rid = record["ror_id"]
            ids[rid] = i
            rel = record.get("relations", {})
            edges.update((rid, x["id"]) for x in rel.get("parent", ()))
            edges.update((x["id"], rid) for x in rel.get("child", ()))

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

    def relation(self, index, anchors=None):
        """+1 if the column is a parent, -1 if a child. Optionally query only the first rows."""
        ix = index.long() + 1
        def linked(a, b):
            key = a * self.stride + b
            return (self.keys[torch.searchsorted(self.keys, key)] == key).to(torch.int8)
        row, col = ix[:, :anchors, None], ix[:, None, :]
        parent = linked(row, col)
        child = parent.transpose(1, 2) if anchors is None else linked(col, row)
        return parent - child

    @torch.no_grad()
    def features(self, index, features):
        """Appendable [B,C,12] features from the raw 48 interaction_features.

        The first two values are log(1 + number of parents/children) in ROR. For each direction
        (parents first), give the count in the list and the strongest relative's pooled score,
        dense and lexical reciprocal ranks minus the candidate's, and IDF-weighted fraction of
        its record tokens matched exactly by the query. Absent relatives give five zeros.
        """
        if not index.numel():
            return features.new_zeros((*index.shape, 12), dtype=torch.float32)
        rel = self.relation(index)
        f = features.float()
        score = f[:, None, :, 0]
        # Dense rank breaks ties in fp16 scores. Lexical rank distinguishes lexical-only hits.
        rank = (11 * f[..., 1] + f[..., 3])[:, None, :]
        out = [self.degree[index.long() + 1]]
        for sign in (1, -1):
            linked = rel == sign
            count = linked.sum(-1, dtype=torch.float32)
            best = torch.where(linked, score, -2.).amax(-1)
            tied = linked & (score == best.unsqueeze(-1))
            col = torch.where(tied, rank, torch.inf).argmin(-1)
            dense = f[..., 2].gather(1, col) - f[..., 2]
            lex = f[..., 4].gather(1, col) - f[..., 4]
            coverage = f[..., 32].gather(1, col)
            group = torch.stack([count, best, dense, lex, coverage], dim=-1)
            out.append(group.masked_fill_((count == 0).unsqueeze(-1), 0.))
        return torch.cat(out, dim=-1)
