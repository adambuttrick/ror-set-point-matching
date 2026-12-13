"""Set scoring from a single query encoding and cached E5 passage tokens."""
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from ror_set_point.common.io import sha256
from ror_set_point.common.records import read_records, records_file
from .interaction_alignment import SCHEMA, AlignedInputs, TokenAlignment
from .interaction_encoder import encode_interactions
from .interaction_features import interaction_features
from .interaction_model import InteractionModel
from .match import order, unique
from .retriever import weights_sha256


class Inputs(NamedTuple):
    index: torch.Tensor
    query: torch.Tensor
    features: torch.Tensor

    def select(self, ix):
        return Inputs(*(t[ix] for t in self))

    @classmethod
    def join(cls, parts):
        return cls(*(torch.cat(ts) for ts in zip(*parts, strict=True)))


def inverse_frequency(ids, vocab):
    """Smoothed IDF. Each token counts at most once per record."""
    tokens = ids.sort(dim=1).values
    first = tokens >= 0
    first[:, 1:] &= tokens[:, 1:] != tokens[:, :-1]
    count = torch.bincount(tokens[first], minlength=vocab)
    return ((len(ids) + 1) / (count.float() + 1)).log() + 1


def candidate_union(dense, lexical):
    """Keep the 32 dense records first, then novel lexical hits. Return both ranks on device."""
    n = lexical.shape[1]
    seen = dense[:, :, None] == lexical[:, None, :]
    pos = torch.arange(n, device=dense.device)
    dense_lex = torch.where(seen, pos, n).amin(-1)
    novel = (lexical >= 0) & ~seen.any(1)
    index = torch.cat((dense, torch.where(novel, lexical, -1)), 1)
    lex = torch.cat((dense_lex, torch.where(novel, pos, n)), 1)
    return index, lex


class InteractionIndex:
    """The precomputed record table. The retriever owns the corresponding pooled vectors."""

    def __init__(self, matcher, records, cache=None, aligned=False):
        r = matcher.retriever
        if (matcher.k, matcher.lexical_k, matcher.cap) != (32, 10, 42):
            raise ValueError("the interaction model requires 32 dense and 10 lexical candidates")
        self.m, self.device = matcher, r.device
        self.aligned = aligned
        self.encoder_args = {"token_layer": 8} if aligned else {}
        if aligned:
            from .interaction_graph import RelationIndex
            self.graph = RelationIndex(records, self.device)
        self.shared_order = hasattr(matcher.lexical, "submit_indices") and matcher.lexical.ror_ids == r.ids
        self.key = {"records": sha256(records_file(records)), "weights": weights_sha256(r.model),
                    "schema": SCHEMA if aligned else "e5-quarters-48-128-v1"}
        fields = ["slots", "vec", "ids", "idf"] + (["tokens"] if aligned else [])
        if cache and Path(cache).is_file():
            with safe_open(cache, framework="pt", device=str(self.device)) as f:
                if f.metadata() != self.key:
                    raise ValueError("record cache differs from the retriever or records")
                for name in fields:
                    setattr(self, name, f.get_tensor(name))
                # A cache built on CUDA can also be read alongside a CPU retriever, and vice versa.
                self.vec = self.vec.to(r.vectors.dtype)
                self.slots = self.slots.to(r.vectors.dtype)
                if aligned:
                    self.tokens = self.tokens.to(r.vectors.dtype)
            return
        texts = [row["text"] for row in read_records(records)]
        parts = [encode_interactions(r.model, texts[i:i+8192], "passage", 128, **self.encoder_args)[1:]
                 for i in range(0, len(texts), 8192)]
        self.slots, self.vec, self.ids, *extra = (torch.cat(ts) for ts in zip(*parts, strict=True))
        if aligned:
            self.tokens, = extra
        del parts
        self.idf = inverse_frequency(self.ids, len(r.model.tokenizer))
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            save_file({name: getattr(self, name).cpu() for name in fields},
                      cache, metadata=self.key)

    def prepare(self, texts, pool=None, saved=None):
        """One E5 pass supplies both dense retrieval and token features. saved is for teacher rows only."""
        return self._prepare(texts, pool, saved)

    def prepare_scored(self, texts, pool, scorer):
        """Score each aligned batch as soon as its lexical results arrive, then gate all rows together."""
        if not self.aligned:
            raise ValueError("pipelined scoring requires an aligned interaction index")
        scorer.eval()
        return self._prepare(texts, pool, saved=None, scorer=scorer)

    def scored_blocks(self, texts, pool, scorer):
        """Start every lexical lookup before the first block goes to the GPU for review."""
        if pool is None or not self.shared_order:
            yield texts, *self.prepare_scored(texts, pool, scorer)
            return
        scorer.eval()
        lex = self.m.lexical.submit_indices(texts, 10, pool)
        for start in range(0, len(texts), 5120):
            block = texts[start:start + 5120]
            yield block, *self._prepare(block, pool, None, scorer, lex)

    @torch.no_grad()
    def _prepare(self, texts, pool, saved, scorer=None, lex=None):
        r = self.m.retriever
        if saved is None and lex is None:
            if pool is not None and self.shared_order:
                lex = self.m.lexical.submit_indices(texts, 10, pool)
            else:
                rows = (self.m.lexical.submit(texts, 10, pool) if pool is not None
                        else self.m.lexical.top_many(texts, 10))
                lex = ([r.index[x] for x in row] for row in rows)
        q, slots, vec, ids, *extra = encode_interactions(r.model, texts, "query", r.query_length, **self.encoder_args)
        if saved is None:
            dense = torch.cat([(x @ r.vectors.T).float().topk(32, 1).indices for x in q.split(1024)])
            hits = torch.full((len(q), 10), -1, dtype=torch.long, pin_memory=q.is_cuda)
            host = np.asarray(hits)
        indices, features, logits = [], [], []
        ranks = torch.arange(42, device=q.device).clamp_max(32)
        for i in range(0, len(q), 512):
            sel = slice(i, i + 512)
            if saved is None:
                # Queue each feature batch while the workers finish later strings.
                for dest in host[sel]:
                    row = next(lex)
                    dest[:len(row)] = row
                ix, lexical = candidate_union(dense[sel], hits[sel].to(self.device, non_blocking=True))
            else:
                ix, lexical = saved[0][sel], saved[1][sel]
            indices.append(ix)
            scores = (r.vectors[ix.clamp_min(0)] @ q[sel, :, None]).squeeze(-1)
            f = interaction_features(vec[sel], ids[sel], self.vec, self.ids, ix,
                                     scores, ranks.expand_as(ix), lexical, self.idf)
            if self.aligned:
                f = torch.cat((f, self.graph.features(ix, f)), -1)
                if scorer is not None:
                    part = AlignedInputs(ix, slots[sel], f, extra[0][sel], ids[sel])
                    logits.append(scorer(self.slots, part))
            features.append(f)
        if not self.aligned:
            return Inputs(torch.cat(indices), slots, torch.cat(features))
        batch = AlignedInputs(torch.cat(indices), slots, torch.cat(features), extra[0], ids)
        if scorer is None:
            return batch
        probs, risk = scorer.decisions(batch, torch.cat(logits), risk=True)
        return batch, probs, risk


class InteractionScorer(nn.Module):
    def __init__(self, table=None):
        super().__init__()
        self.table = table
        features = 60 if table is not None else 48
        self.model = InteractionModel(features)
        if table is not None:
            self.model.alignment = TokenAlignment()
        self.projected_slots = self.projected_tokens = None
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.gate = nn.Sequential(nn.Linear(2 * features + 8, 64), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    @torch.no_grad()
    def project_records(self):
        """Prepare fixed record projections once, after restoring the final model for inference."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.table.slots.is_cuda):
            self.projected_slots = self.model._slots(self.table.slots.float())
            self.projected_tokens = torch.cat([self.model.alignment.encode(x) for x in self.table.tokens.split(2048)])

    def standardized(self, batch):
        return ((batch.features.float() - self.mean) / self.scale).clamp(-8, 8)

    def forward(self, records, batch):
        valid = batch.index >= 0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=records.is_cuda):
            extra = None
            cached = not self.training and self.projected_slots is not None
            if self.table is not None:
                extra = self.model.alignment(batch, self.table, self.projected_tokens if cached else None)
            ix = batch.index.clamp_min(0)
            slots = self.projected_slots[ix] if cached else records[ix].float()
            return self.model(batch.query.float(), slots, self.standardized(batch), valid,
                              evidence=extra, projected=cached)

    def gate_inputs(self, batch, logits):
        """Predict disagreement from the two strongest candidates and the whole decision's uncertainty."""
        p = logits.float().sigmoid()
        top, ix = p.topk(2, 1)
        feats = self.standardized(batch).gather(1, ix[..., None].expand(-1, -1, len(self.mean))).flatten(1)
        first, second = top.unbind(1)
        ambiguity = torch.minimum(p, 1 - p)
        stats = torch.stack((first, second, first - second, p.sum(1), (p >= .5).float().sum(1),
                             ambiguity.sum(1), ambiguity.amax(1), (ix[:, 0] == 0).float()), 1)
        return torch.cat((feats, stats), 1)

    @torch.no_grad()
    def score(self, records, batch, risk=True):
        self.eval()
        logits = torch.cat([self(records, batch.select(slice(i, i+512))) for i in range(0, len(batch.index), 512)])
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

    @classmethod
    def from_checkpoint(cls, matcher, records, path, cache=None):
        with safe_open(path, framework="pt", device="cpu") as f:
            aligned = (f.metadata() or {}).get("schema") == SCHEMA
        return cls.load(InteractionIndex(matcher, records, cache, aligned=aligned), path)

    @classmethod
    def load(cls, table, path):
        aligned = table.key.get("schema") == SCHEMA
        model = InteractionScorer(table if aligned else None)
        with safe_open(path, framework="pt", device="cpu") as f:
            if f.metadata() != table.key:
                raise ValueError("incompatible interaction checkpoint")
            model.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
        model.to(table.device).eval()
        if aligned:
            model.project_records()
        return cls(table, model)

    def answers(self, index, probs, threshold=.5):
        ids = self.table.m.retriever.ids
        rows = [[] for _ in range(len(index))]
        i, j = torch.where((probs >= threshold) & (index >= 0))
        for n, x, p in zip(i.tolist(), index[i, j].tolist(), probs[i, j].tolist(), strict=True):
            rows[n].append((ids[x], round(p, 4)))
        return rows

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

    def review(self, texts, batch, probabilities, answers, hard, count):
        items = self.review_items(texts, batch, probabilities, answers, hard, count)
        model = self.table.m.set_model if self.reviewer is None else self.reviewer
        return model.probabilities(items)


    def match(self, texts, pool=None, *, benefit):
        """Review every distinct string and restore the original input order."""
        if self.reviewer is None or not self.table.aligned:
            raise ValueError("the fast matcher needs an aligned scorer and reviewer")
        strings, at = unique(texts)
        out = []
        for start in range(0, len(strings), 20000):
            blocks = self.table.scored_blocks(strings[start:start + 20000], pool, self.scorer)
            for part, batch, p, risk in blocks:
                widths = benefit.choose(part, batch, p, risk).tolist()
                answers = self.answers(batch.index, p)
                scores = self.review(part, batch, p, answers, list(range(len(part))), widths)
                out.extend([pair for pair in row if pair[1] >= benefit.threshold] for row in scores)
        return [out[i] for i in at]
