"""The retriever: a dual encoder that finds candidate ROR records for an affiliation string. The model is a
sentence-transformers model with the prompts "query" (strings) and "passage" (record texts). A high dot product
means a good candidate.

    python -m ror_set_point.inference.retriever --model adambuttrick/ror-set-point-retriever-e5-base \
        --records records --queries strings.jsonl --k 32 --out top32.jsonl.gz

Each output row is {id, ids, scores}, with "set" when the query row has one, and "positive_scores" (the scores of
the records in --positives-field, in that order) when that option is given.

Without --queries, the command only encodes the record texts into --record-vectors (the matcher's index):

    python -m ror_set_point.inference.retriever --model adambuttrick/ror-set-point-retriever-e5-base \
        --records records --record-vectors record_vectors.pt
"""
import argparse
import hashlib
import os
import sys
import time

import torch

from ror_set_point.common.io import content_sha256, read_jsonl, write_jsonl
from ror_set_point.common.records import load_records, records_file


def load_model(name_or_path, device):
    """The model in its saved precision on CUDA (fp16, or bf16 for EmbeddingGemma, which fails in fp16), and in fp32
    on other devices."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(name_or_path, device=str(device), model_kwargs={"dtype": "auto"})
    if device.type != "cuda":
        m.float()
    return m.eval()


def weights_sha256(model):
    """The sha256 of the last 4 weight tensors of the model, in fp32. It changes when the weights change, also when
    the model name stays the same. It is the same on each device."""
    h = hashlib.sha256()
    for p in list(model.parameters())[-4:]:
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def encode(model, texts, prompt_name, max_length, batch_size):
    """Unit vectors for texts, as a tensor on the model's device."""
    model.max_seq_length = max_length
    v = model.encode(texts, prompt_name=prompt_name, batch_size=batch_size, convert_to_tensor=True,
                     normalize_embeddings=True, show_progress_bar=False)
    return v.half() if v.device.type == "cuda" else v.float()


class Retriever:
    def __init__(self, model, records_dir, device=None, batch_size=256, record_length=128, query_length=512,
                 vectors_path=None, *, rows=None, records_sha=None, skip_encode=False):
        """model: a model name or folder, or a loaded SentenceTransformer. vectors_path: a file that keeps the
        record vectors between runs. It is written again when the model name, the weights, the records file or the
        record length are different."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(model, self.device) if isinstance(model, str) else model
        self.batch_size, self.query_length = batch_size, query_length
        rows = load_records(records_dir) if rows is None else rows
        self.ids = [r["ror_id"] for r in rows]
        self.index = {x: j for j, x in enumerate(self.ids)}
        self.weights_sha = weights_sha256(self.model)
        self.records_sha = content_sha256(records_file(records_dir)) if records_sha is None else records_sha
        if skip_encode:
            self.vectors = None
            return
        key = {"model": model if isinstance(model, str) else None, "weights": self.weights_sha,
               "records": self.records_sha, "record_length": record_length}
        saved = torch.load(vectors_path, map_location="cpu") if vectors_path and os.path.exists(vectors_path) else None
        if saved and saved["key"] == key:
            self.vectors = saved["vectors"].to(self.device)
        else:
            self.vectors = encode(self.model, [r["text"] for r in rows], "passage", record_length, batch_size)
            if vectors_path:
                torch.save({"key": key, "vectors": self.vectors.cpu()}, vectors_path)

    def search(self, texts, k, positives=None, chunk=1024):
        """Yield (ids, scores, positive scores) for each text: the top k records by dot product. positives: one
        list of ROR ids for each text, or None."""
        yield from self._search(texts, k, chunk, positives, mode="full")

    def search_ids(self, texts, k, chunk=1024):
        """Yield the same ordered IDs as search, without copying scores to the CPU or rounding them."""
        yield from self._search(texts, k, chunk, None, mode="ids")

    def search_indices(self, texts, k, chunk=1024):
        """Yield the same ordered record offsets into self.ids as search_ids."""
        yield from self._search(texts, k, chunk, None, mode="indices")

    def _search(self, texts, k, chunk, positives, mode):
        if not len(texts):
            return
        k_eff = min(k, self.vectors.size(0))
        q = encode(self.model, texts, "query", self.query_length, self.batch_size)
        for s in range(0, len(texts), chunk):
            S = q[s:s + chunk] @ self.vectors.T
            # Keep the same dtype and k for both paths: a tie at the cut can change the candidate set.
            v, i = S.float().topk(k_eff, dim=1)
            scores = None if mode != "full" else v.cpu().tolist()
            for n, ii in enumerate(i.cpu().tolist()):
                if mode == "indices":
                    yield ii
                    continue
                ids = [self.ids[x] for x in ii]
                if mode == "ids":
                    yield ids
                    continue
                pos = None
                if positives is not None:
                    pos = [round(float(S[n, self.index[x]]), 4) for x in positives[s + n] if x in self.index]
                yield ids, [round(x, 4) for x in scores[n]], pos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a model folder or Hub repository")
    ap.add_argument("--records", required=True, help="a records folder")
    ap.add_argument("--queries", help="a JSON Lines file of strings (without it, only write --record-vectors)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--key-field", default="id", help='a field, or "line" for the line number')
    ap.add_argument("--positives-field", help="also give the scores of these records (for example ror_ids)")
    ap.add_argument("--k", type=int)
    ap.add_argument("--out")
    ap.add_argument("--device")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--query-length", type=int, default=512)
    ap.add_argument("--record-length", type=int, default=128)
    ap.add_argument("--record-vectors", help="a file that keeps the record vectors between runs")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not a.queries:
        if not a.record_vectors:
            ap.error("give --queries, or --record-vectors to only encode the records")
        t = time.perf_counter()
        r = Retriever(a.model, a.records, a.device, a.batch_size, a.record_length, a.query_length, a.record_vectors)
        print(f"{len(r.ids)} record vectors in {a.record_vectors} ({time.perf_counter() - t:.0f} s)", file=sys.stderr)
        return
    if a.k is None or not a.out:
        ap.error("--queries needs --k and --out")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    r = Retriever(a.model, a.records, a.device, a.batch_size, a.record_length, a.query_length, a.record_vectors)
    Q = list(read_jsonl(a.queries, a.limit))
    pos = [q[a.positives_field] for q in Q] if a.positives_field else None

    def rows():
        for n, (q, (ids, sc, ps)) in enumerate(zip(Q, r.search([q[a.text_field] for q in Q], a.k, pos))):
            out = {"set": q["set"]} if "set" in q else {}
            out.update({"id": n if a.key_field == "line" else q[a.key_field], "ids": ids, "scores": sc})
            if ps is not None:
                out["positive_scores"] = ps
            yield out
    write_jsonl(a.out, rows())


if __name__ == "__main__":
    main()
