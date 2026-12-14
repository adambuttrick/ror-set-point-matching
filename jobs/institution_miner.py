"""Train both mining passes from scratch on one fold's filtered training streams."""
import os
import random

import torch

from ror_set_point.common.records import read_records
from ror_set_point.inference.interaction import InteractionIndex, InteractionMatcher, InteractionScorer
from ror_set_point.inference.match import Matcher, chunks
from ror_set_point.inference.set_model import Packer, SetMatcher, SetModel, flash_attn_available, load_encoder
from ror_set_point.training.interaction import train_stage
from ror_set_point.training.set_model.packed import train_packed


BASE = "jhu-clsp/mmBERT-base"
REVISION = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
REVIEW_SAMPLE = 100_000
SHUFFLE_SEED = 1363


def _workers():
    return int(os.environ.get("WORKERS") or min(16, max(1, (os.cpu_count() or 2) - 1)))


class MiningReviewer(SetMatcher):
    """A packed reviewer with the base encoder, a new head and no learned calibration."""

    def __init__(self, records, device):
        from transformers import AutoTokenizer

        self.device = device
        self.packed = True
        self.cfg = dict(calibration={"a": 1., "b": 0.}, threshold=.4377,
                        string_max_tokens=96, card_max_tokens=64, max_tokens=3072)
        tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        texts = {row["ror_id"]: row["text"] for row in read_records(records)}
        self.packer = Packer(tokenizer, texts, self.cfg["string_max_tokens"],
                             self.cfg["card_max_tokens"], self.cfg["max_tokens"])
        # train_packed keeps master weights in fp32 and runs attention under bf16 autocast.
        encoder = load_encoder(BASE, REVISION, attn_implementation="flash_attention_2", compile=False)
        if encoder.config.model_type != "modernbert" or len(encoder.layers) != 22:
            raise ValueError("expected the 22-layer mmBERT base")
        self.model = SetModel(encoder).to(device)
        self.model.enc.embeddings.requires_grad_(False)


def natural_targets(rows, index, ids):
    """Keep only naturally retrieved candidates. Never transfer the teacher's inserted positives."""
    targets = []
    for row, ix in zip(rows, index, strict=True):
        by_id = dict(zip(row["c"], row["y"], strict=True))
        targets.append([by_id.get(ids[j], 0.) if j >= 0 else 0. for j in ix])
    return targets


def prepare(table, pool, source):
    texts, parts, values = [], [], []
    for rows in chunks(source, 10000):
        strings = [r["s"] for r in rows]
        batch = table.prepare(strings, pool)
        values.extend(natural_targets(rows, batch.index.tolist(), table.m.retriever.ids))
        texts.extend(strings)
        parts.append(batch)
        print("Prepared", len(texts), "rows")
    return texts, type(parts[0]).join(parts), torch.tensor(values, device=table.device, dtype=torch.float32)


def fit_fast(engine, x, y, train, initial):
    model = engine.scorer
    model.projected_slots = model.projected_tokens = None
    if initial:
        v = x.features[x.index >= 0].float()
        model.mean.copy_(v.mean(0))
        model.scale.copy_(v.std(0, unbiased=False).clamp_min(.001))
        del v
    multi = (y[train] >= .5).sum(1) > 1
    train = torch.cat((train, train[multi]))
    params = (4, .0005, 384) if initial else (5, .0001, 256)
    train_stage(model, engine.table.slots, x, y, train, *params)
    model.eval()
    model.project_records()


def fit_review(engine, data, train, initial, seed=SHUFFLE_SEED):
    texts, x, y = data
    p, _ = engine.scorer.score(engine.table.slots, x, risk=False)
    quick = engine.answers(x.index, p)
    rng = random.Random(seed)
    selected = train.tolist()
    widths = rng.choices([3, 4, 6, 8], weights=[1, 3, 3, 3], k=len(selected))
    items = engine.review_items(texts, x, p, quick, selected, widths)
    ids = engine.table.m.retriever.ids
    rows = []
    for (s, c), ix, target in zip(items, x.index[train].tolist(), y[train].tolist(), strict=True):
        by_id = {ids[j]: a for j, a in zip(ix, target, strict=True) if j >= 0}
        values = [by_id[rid] for rid in c]
        if not any(v >= 0 for v in values):
            continue
        rows.append(dict(s=s, c=c, y=[max(0., v) for v in values], m=[int(v >= 0.) for v in values]))
    reviewer = engine.reviewer
    train_packed(reviewer.model, reviewer.packer, rows, epochs=1 if initial else 2,
                 lr=2e-5 if initial else 7e-6, batch_tokens=16384 if initial else 8192, seed=seed)
    reviewer.model.eval()


def fit_stage(engine, pool, rows, initial, seed):
    # prepare retrieves with this fold's E5 and remaps labels by ID. It ignores the
    # original candidate order, inserted positives and global mention masks.
    stage_seed = seed if initial else seed + 100
    torch.manual_seed(stage_seed)
    data = prepare(engine.table, pool, rows)
    texts, batch, labels = data
    valid_labels = ((labels >= 0) & (labels <= 1)) | (labels == -1)
    if not texts or not valid_labels.all():
        raise ValueError("expected a nonempty stage with finite probability labels")
    indices = torch.arange(len(texts), device=engine.table.device)
    fit_fast(engine, batch, labels, indices, initial)
    if initial and len(texts) > REVIEW_SAMPLE:
        sample = random.Random(stage_seed).sample(range(len(texts)), REVIEW_SAMPLE)
        indices = torch.tensor(sample, device=engine.table.device)
    fit_review(engine, data, indices, initial, seed=stage_seed)
    return dict(scorer_rows=len(texts), reviewer_rows=len(indices), scorer_epochs=4 if initial else 5,
                reviewer_epochs=1 if initial else 2)


def fit_miner(records, retriever, initial, human, seed):
    """Use only the fold-specific E5, pinned mmBERT base and the two filtered iterables."""
    if torch.cuda.device_count() != 1 or not flash_attn_available():
        raise ValueError("institution mining requires one GPU with flash-attention 2")
    torch.manual_seed(seed)
    matcher = Matcher(records, str(retriever), None, device="cuda", seed=SHUFFLE_SEED,
                      skip_retriever_encode=True)
    table = InteractionIndex(matcher, records, aligned=True)
    reviewer = MiningReviewer(records, table.device)
    scorer = InteractionScorer(table).to(table.device)
    engine = InteractionMatcher(table, scorer, reviewer=reviewer)
    stats = dict(seed=seed, shuffle_seed=SHUFFLE_SEED, base=BASE, revision=REVISION, index=table.key)
    with matcher.lexical.pool(_workers()) as pool:
        for name, rows in (("stage1", initial), ("stage2", human)):
            stats[name] = fit_stage(engine, pool, rows, name == "stage1", seed)
            print("Trained mining models", name, stats[name], flush=True)
    # Mining reviews every row. There is no training signal for a disagreement gate.
    reviewer.model.enc.bfloat16()
    reviewer.model.eval()
    scorer.eval()
    if not all(p.isfinite().all() for model in (scorer.model, reviewer.model) for p in model.parameters()):
        raise ValueError("nonfinite mining weights")
    return engine, stats
