"""Score sets of ROR records from cached E5 embeddings and token overlap features."""
import torch
import torch.nn.functional as F
from torch import nn

from .interaction_alignment import TokenAlignment


class _SetBlock(nn.Module):
    """Self-attention over the query and the candidates, with no candidate positions."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.qkv = nn.Linear(256, 3 * 256)
        self.out = nn.Linear(256, 256)
        self.ff = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))

    def forward(self, x, valid):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, 4, 64).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, 256))
        return x + self.ff(x)


class InteractionModel(nn.Module):
    """One independent logit per candidate, conditioned on the whole set.

    The four slots are unit vectors for consecutive parts of the text, zero for missing parts.
    The input features per candidate should already be standardized.
    """

    hidden_size = 256

    def __init__(self, feature_count=60, *, align_k=8, align_dense_k=6):
        super().__init__()
        self.project = nn.Linear(768, 64, bias=False)
        self.slot_bias = nn.Parameter(torch.zeros(4, 4))
        self.interaction = nn.Linear(4 * 2 * 64, 128)
        self.features = nn.Linear(feature_count + 4 * 4, 128)
        self.blocks = nn.ModuleList(_SetBlock() for _ in range(3))
        self.norm = nn.LayerNorm(self.hidden_size)
        self.head = nn.Linear(self.hidden_size, 1)
        self.alignment = TokenAlignment(align_k=align_k, align_dense_k=align_dense_k)

    def _slots(self, x):
        # Normalize the shared projection so its scaled dot product is 8 times cosine
        # similarity. Neither projection nor normalization adds a bias to missing slots.
        x = self.project(x)
        return (8 * F.normalize(x, dim=-1, eps=1e-6)).to(x.dtype)

    def forward(self, query_slots, record_slots, features, mask, evidence=None, projected=False):
        """[B,4,768], [B,C,4,768] (or [B,C,4,64] when projected), [B,C,F], [B,C] (true if valid).
        Return float32 logits [B,C].
        """
        b, c = mask.shape
        if b == 0:
            return torch.empty((0, c), dtype=torch.float32, device=mask.device)
        query_slots = query_slots.masked_fill(~mask.any(1)[:, None, None], 0)
        record_slots = record_slots.masked_fill(~mask[:, :, None, None], 0)
        if not torch.is_autocast_enabled(query_slots.device.type):
            query_slots = query_slots.to(self.project.weight.dtype)
            record_slots = record_slots.to(self.project.weight.dtype)
        q = self._slots(query_slots)
        r = record_slots if projected else self._slots(record_slots)

        # Align each record slot with the query. Flatten the records so the query
        # matrix is shared across all candidates in a single batched product.
        sim = (r.flatten(1, 2) @ q.transpose(1, 2)).view(b, c, 4, 4) / 8
        weights = (sim + self.slot_bias).masked_fill(~query_slots.any(-1)[:, None, None, :], -1e4)
        aligned = (weights.flatten(1, 2).softmax(-1).to(q.dtype) @ q).view_as(r)
        aligned = aligned.masked_fill(~r.any(-1, keepdim=True), 0)
        pairs = torch.cat((r * aligned, (r - aligned).abs()), dim=-1)
        values = features.masked_fill(~mask.unsqueeze(-1), 0).to(sim.dtype)
        x = torch.cat((self.interaction(pairs.flatten(2)), self.features(torch.cat((values, sim.flatten(2)), -1))), -1)
        if evidence is not None:
            x = x + evidence.to(x.dtype)

        # A query token gives the set a shared reference, even when every candidate is padding.
        x = torch.cat((q.flatten(1).unsqueeze(1), x), dim=1)
        valid = F.pad(mask, (1, 0), value=True)
        for block in self.blocks:
            x = block(x, valid)
        hidden = self.norm(x[:, 1:]).masked_fill(~mask.unsqueeze(-1), 0)
        return self.head(hidden).squeeze(-1).float().masked_fill(~mask, -1e4)
