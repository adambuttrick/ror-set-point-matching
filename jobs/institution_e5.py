"""Train one fold's retriever from the pinned multilingual E5 checkpoint."""
import math
import os
import random
from collections import defaultdict
from types import SimpleNamespace

import torch

from ror_set_point.common.io import sha256
from ror_set_point.common.records import read_records
from ror_set_point.training.retriever.train import Encoder, reload_check, to_sentence_transformer, train


BASE = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


def training_inputs(rows, records, seed):
    """Replace synthetic negatives mined by the global retriever with record-only sampling."""
    rng = random.Random(seed)
    texts, groups, buckets = {}, {}, defaultdict(list)
    for r in read_records(records):
        rid = r["ror_id"]
        if rid in texts:
            raise ValueError("duplicate retriever record")
        texts[rid] = r["text"]
        groups[rid] = ((r["places"] or [{}])[0].get("cc"), (r["types"] or [""])[0])
        buckets[groups[rid]].append(rid)
    inputs, synthetic = [], 0
    for row in rows:
        positives = set(row["pos_all"])
        if (row["pos"] not in positives or len(positives) >= len(texts)
                or any(k not in texts for k in positives)):
            raise ValueError("invalid retriever positives")
        if row["src"] == "synthetic":
            synthetic += 1
            pool = buckets[groups[row["pos"]]]
            # Draw enough to leave three negatives when available, without scanning the whole bucket.
            draw = rng.sample(pool, min(len(pool), 3 + len(positives)))
            row = dict(row, negs=[k for k in draw if k not in positives][:3])
        elif row["src"] not in ("teacher", "labelled"):
            raise ValueError("unknown retriever source")
        if any(k in positives or k not in texts for k in row["negs"]):
            raise ValueError("invalid retriever negatives")
        inputs.append(row)
    return inputs, texts, synthetic


def fit_e5(rows, records, out, seed):
    """Consume prefiltered rows only. The complete ROR index remains available for negatives."""
    if out.exists():
        raise FileExistsError(out)
    settings = SimpleNamespace(base=BASE, base_revision=REVISION, loader="transformers", seed=seed,
                               query_prompt="query: ", record_prompt="passage: ", query_length=96,
                               record_length=128, search_query_length=512, steps=-1, batch_size=128,
                               negatives=3, lr=2e-5, temperature=.02, gradient_checkpointing=False,
                               log_every=100)
    inputs, texts, synthetic = training_inputs(rows, records, seed)
    if len(inputs) < settings.batch_size:
        raise ValueError("fold needs at least one full retriever batch")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    model = Encoder(BASE, REVISION, settings.loader).to(dev)
    ids = list(texts)
    stats = train(model, inputs, ids, texts, settings, dev, lambda msg: print(msg, flush=True))
    st = to_sentence_transformer(model, settings)
    st.half().save(str(out))
    del st
    check = reload_check(model, str(out), [r["q"] for r in inputs[:64]], [texts[k] for k in ids[:64]],
                         settings, dev)
    if any(not math.isfinite(x) or x < .99 for x in check.values()):
        raise ValueError("saved fold retriever differs from training encoder")
    return dict(**stats, settings=vars(settings), records=len(texts), train_rows=len(inputs),
                synthetic_rows=synthetic, reload_check=check, model_sha256=sha256(out / "model.safetensors"))
