"""Match affiliation strings to ROR records. The retriever and the lexical index give the candidates. The set model
selects the records that each string names.

    python -m ror_set_point.inference.match run --input strings.jsonl --records records \
        --retriever adambuttrick/ror-set-point-retriever-e5-base \
        --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --out answers.jsonl

Modes:
  candidates  writes {id, text, candidates}: the retriever's top --k, then the lexical top --lexical-k that are not
              already there, cut at --cap, in a fixed random order for each string
  answer      reads candidate rows (--input) and writes {id, ror_ids, p}: the candidates with p >= the threshold
  run         candidates, then answer. Use --fast with a model folder to score shortlists instead

--input is a JSON Lines file (fields --text-field and --id-field) or a .txt file with one string on each line (the
id is the line number). The input is done in chunks of --chunk-size rows, and the rows of each chunk are added to
--out, in the order of the input. Each distinct string of a chunk is done once. --resume continues a run that
stopped: it keeps the complete rows of --out and does the rest of the input.
"""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
import itertools
import json
import os
import random
import sys
import time

from ror_set_point.common.io import complete_rows, open_text
from ror_set_point.common.records import read_records

try:
    import orjson

    def _dumps_line(row):
        return orjson.dumps(row).decode("utf-8") + "\n"
except ImportError:
    def _dumps_line(row):
        return json.dumps(row, ensure_ascii=False) + "\n"


def order(cands, text, seed):
    """The candidates in a random order that depends only on the seed and the string."""
    c = list(cands)
    random.Random(f"{seed}:{text}").shuffle(c)
    return c


def unique(keys):
    """The distinct keys in order, and the place of each key among them."""
    u = {}
    at = [u.setdefault(x, len(u)) for x in keys]
    return list(u), at


class Matcher:
    def __init__(self, records_dir, retriever, set_model, device=None, k=32, lexical_k=10, cap=42, seed=1363,
                 record_vectors=None, *, lexical=None, records_rows=None, records_sha=None,
                 skip_retriever_encode=False, **set_model_kw):
        """records_dir: a records folder. retriever, set_model: a model folder or Hub repository (set_model may be
        None for candidates only). set_model_kw: compile and fp8 for SetMatcher."""
        from .lexical import LexicalIndex
        from .retriever import Retriever
        from .set_model import SetMatcher
        self.k, self.lexical_k, self.cap, self.seed = k, lexical_k, cap, seed
        rows = list(read_records(records_dir)) if records_rows is None else records_rows
        self.lexical = LexicalIndex(rows) if lexical is None else lexical
        self.retriever = Retriever(
            retriever, records_dir, device, vectors_path=record_vectors,
            rows=rows, records_sha=records_sha, skip_encode=skip_retriever_encode,
        )
        texts = {r["ror_id"]: r["text"] for r in rows}
        self.set_model = SetMatcher.from_pretrained(set_model, texts, device, **set_model_kw) if set_model else None

    def _can_use_indices(self):
        return (
            hasattr(self.lexical, "submit_indices")
            and hasattr(self.lexical, "many_indices")
            and hasattr(self.lexical, "ror_ids")
            and hasattr(self.retriever, "search_indices")
            and hasattr(self.retriever, "ids")
            and self.lexical.ror_ids == self.retriever.ids
        )

    def candidates(self, texts, workers=1, pool=None):
        """The candidates of each string. Each distinct string is done once. workers: processes for the lexical
        index. pool: processes from self.lexical.pool(), kept between calls."""
        u, at = unique(texts)
        out = self._prepare(u, workers, pool)
        return [out[i] for i in at]

    def _prepare(self, texts, workers, pool):
        """Start lexical lookup before dense retrieval. Consume both lists in input order."""
        if not texts:
            return []
        if pool is None and workers > 1 and len(texts) > 256:
            with self.lexical.pool(workers) as pool:
                return self._prepare(texts, workers, pool)
        if pool is None:
            lexical = self.lexical.top_many(texts, self.lexical_k)
        else:
            lexical = self.lexical.submit(texts, self.lexical_k, pool)
        dense = self.retriever.search_ids(texts, self.k)
        return [self._merge(text, ids, lex) for text, ids, lex in zip(texts, dense, lexical, strict=True)]

    def _merge(self, text, ids, extra):
        return order(list(dict.fromkeys(ids + extra))[:self.cap], text, self.seed)

    def _match_indices(self, texts, batch_size, workers, batch_tokens, pool):
        if pool is None and workers > 1 and len(texts) > 256:
            with self.lexical.pool(workers) as owned_pool:
                return self._match_indices(texts, batch_size, 1, batch_tokens, owned_pool)
        lex_all = self.lexical.submit_indices(texts, self.lexical_k, pool) if pool is not None else None
        out = []
        for start in range(0, len(texts), 5120):
            block = texts[start:start + 5120]
            lex = itertools.islice(lex_all, len(block)) if lex_all is not None else self.lexical.many_indices(block, self.lexical_k)
            dense = self.retriever.search_indices(block, self.k)
            cands = [self._merge(text, ids, lx) for text, ids, lx in zip(block, dense, lex, strict=True)]
            out.extend(self.set_model.predict_indices(block, cands, batch_size, batch_tokens))
        return out

    def match(self, texts, batch_size=32, workers=1, batch_tokens=65536, pool=None):
        """[(ROR id, p)] for each string: the records that it names. Each distinct string is done once."""
        if not texts:
            return []
        u, at = unique(texts)
        if type(self).candidates is not _BASE_CANDIDATES:
            candidates = self.candidates(u, workers, pool)
            out = self.set_model.predict(list(zip(u, candidates)), batch_size, batch_tokens)
        elif (self._can_use_indices()
              and hasattr(self.set_model, "predict_indices")
              and hasattr(self.set_model, "packer")
              and getattr(self.set_model.packer, "ids_list", None) == self.retriever.ids):
            out = self._match_indices(u, batch_size, workers, batch_tokens, pool)
        else:
            candidates = self._prepare(u, workers, pool)
            out = self.set_model.predict(list(zip(u, candidates)), batch_size, batch_tokens)
        return [out[i] for i in at]


_BASE_CANDIDATES = Matcher.candidates

def read_rows(path, skip=0):
    with open_text(path) as f:
        for line in itertools.islice(f, skip, None):
            yield json.loads(line)


def read_input(path, text_field, id_field, skip=0):
    if path.endswith(".txt"):
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(itertools.islice(f, skip, None), skip):
                yield str(n), line.rstrip("\r\n")
        return
    for r in read_rows(path, skip):
        yield r[id_field], r[text_field]


def chunks(rows, size, done=0):
    """Lists of up to size rows, cut at multiples of size from the start of the input. done: the number of rows
    before rows, so that a resumed run has the chunks of a run that did not stop."""
    it = iter(rows)
    n = size - done % size
    while part := list(itertools.islice(it, n)):
        yield part
        n = size


def answer_row(key, p):
    return {"id": key, "ror_ids": [x for x, _ in p], "p": [v for _, v in p]}


def _run_dedup(chunk_keys, compute_fn, lru, limit):
    if limit <= 0:
        return compute_fn(chunk_keys)
    u, at = unique(chunk_keys)
    cached = {}
    missing = []
    for k in u:
        if k in lru:
            lru.move_to_end(k)
            cached[k] = lru[k]
        else:
            missing.append(k)
    if missing:
        computed = compute_fn(missing)
        for k, v in zip(missing, computed, strict=True):
            lru[k] = v
            lru.move_to_end(k)
            cached[k] = v
        while len(lru) > limit:
            lru.popitem(last=False)
    return [cached[u[i]] for i in at]


def _write_chunk(f, out_rows):
    f.write("".join(_dumps_line(r) for r in out_rows))
    f.flush()
    os.fsync(f.fileno())
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["candidates", "answer", "run"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", required=True, help="a records folder")
    ap.add_argument("--retriever", help="candidates, run: a retriever folder or Hub repository")
    ap.add_argument("--set-model", help="answer, run: a set-model folder or Hub repository")
    ap.add_argument("--fast", metavar="DIR", help="run only: fast model folder with its retriever and reviewer")
    ap.add_argument("--fast-cache", metavar="PATH",
                    help="run --fast: save/load the compact pre-projected record index")
    ap.add_argument("--allow-new-records", action="store_true",
                    help="run --fast: allow a records folder differing from the fast model's registry")
    ap.add_argument("--raw-fast-scores", action="store_true",
                    help="run --fast: output raw uncalibrated reviewer scores and threshold")
    ap.add_argument("--quantize-index", action="store_true",
                    help="run --fast: store record token vectors in symmetric int8")
    ap.add_argument("--fp8", action="store_true",
                    help="use Hopper SM90+ dynamic rowwise FP8 for encoder linears when supported")
    ap.add_argument("--dedup-cache", type=int, default=200000,
                    help="bounded LRU cache of distinct strings across chunks (0 disables)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--id-field", default="id")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--lexical-k", type=int, default=10)
    ap.add_argument("--cap", type=int, default=42)
    ap.add_argument("--seed", type=int, default=1363)
    ap.add_argument("--device")
    ap.add_argument("--batch-size", type=int, default=32, help="strings in a padded batch (CPU, MPS, other encoders)")
    ap.add_argument("--batch-tokens", type=int, default=65536, help="tokens in a packed batch (CUDA, flash-attn)")
    ap.add_argument("--no-compile", action="store_true", help="do not torch.compile the set model (packed batches)")
    ap.add_argument("--record-vectors", help="a file that keeps the retriever's record vectors between runs")
    ap.add_argument("--workers", type=int, default=1, help="processes for the lexical index")
    ap.add_argument("--chunk-size", type=int, default=100000, help="input rows that are done and written at a time")
    ap.add_argument("--resume", action="store_true", help="keep the complete rows of --out, and do the rest")
    a = ap.parse_args()

    # Validate all flags before touching --out.
    if os.path.exists(a.out) and not a.resume:
        raise SystemExit(f"{a.out} exists (--resume continues it)")
    if a.resume and a.out.endswith(".gz"):
        ap.error("--resume needs an --out that is not gzip")
    if a.chunk_size < 1:
        ap.error("--chunk-size must be at least 1")
    if a.batch_size < 1:
        ap.error("--batch-size must be at least 1")
    if a.batch_tokens < 1:
        ap.error("--batch-tokens must be at least 1")
    if a.dedup_cache < 0:
        ap.error("--dedup-cache must be at least 0")
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    if a.fast:
        if a.mode != "run":
            ap.error("--fast requires run")
        if a.retriever or a.set_model or a.record_vectors:
            ap.error("--fast cannot be combined with --retriever, --set-model or --record-vectors")
        if (a.k, a.lexical_k, a.cap, a.seed) != (32, 10, 42, 1363):
            ap.error("--fast requires the default candidate settings and seed")
    else:
        if a.fast_cache or a.allow_new_records or a.raw_fast_scores or a.quantize_index:
            ap.error("--fast-cache, --allow-new-records, --raw-fast-scores and --quantize-index require --fast")
        if a.mode != "answer" and not a.retriever:
            ap.error("candidates and run need --retriever")
        if a.mode != "candidates" and not a.set_model:
            ap.error("answer and run need --set-model")

    done = complete_rows(a.out) if a.resume else 0
    rows = (read_rows(a.input, done) if a.mode == "answer"
            else read_input(a.input, a.text_field, a.id_field, done))
    if a.resume:
        rows_it = iter(rows)
        first = next(rows_it, None)
        if first is None:
            print("0 rows to do (already complete)", file=sys.stderr, flush=True)
            return 0
        rows = itertools.chain([first], rows_it)

    lru = OrderedDict()

    def run_loop(work_fn, pool):
        nonlocal done
        with open_text(a.out, "a" if a.resume else "w") as f, ThreadPoolExecutor(max_workers=1) as io_pool:
            pending = None

            def finish_pending():
                nonlocal done, pending
                if pending is None:
                    return
                fut, n_rows, t0 = pending
                pending = None
                t_done = fut.result()
                done += n_rows
                dt = max(t_done - t0, 1e-6)
                print(f"{done} rows done: {n_rows} in {dt:.1f} s, {n_rows / dt:.0f} each second",
                      file=sys.stderr, flush=True)

            for part in chunks(rows, a.chunk_size, done):
                t0 = time.perf_counter()
                out_rows = work_fn(part, pool)
                finish_pending()
                pending = (io_pool.submit(_write_chunk, f, out_rows), len(part), t0)
            finish_pending()

    if a.mode == "answer":
        from .set_model import SetMatcher
        texts = {r["ror_id"]: r["text"] for r in read_records(a.records)}
        m = SetMatcher.from_pretrained(a.set_model, texts, a.device, compile=not a.no_compile, fp8=a.fp8)

        def work_answer(part, pool):
            chunk_keys = [(r["text"], tuple(r["candidates"])) for r in part]
            if a.dedup_cache > 0:
                pred = _run_dedup(
                    chunk_keys,
                    lambda ks: m.predict([(s, list(c)) for s, c in ks], a.batch_size, a.batch_tokens),
                    lru, a.dedup_cache,
                )
                return [answer_row(r["id"], p) for r, p in zip(part, pred)]
            u, at = unique(chunk_keys)
            pred = m.predict([(s, list(c)) for s, c in u], a.batch_size, a.batch_tokens)
            return [answer_row(r["id"], pred[i]) for r, i in zip(part, at)]

        run_loop(work_answer, None)
        return 0

    # Parse records once and fork lexical workers BEFORE importing torch / initializing CUDA or Rayon.
    from .lexical import LexicalIndex
    rows_list = list(read_records(a.records))
    lexical = LexicalIndex(rows_list)
    pool_ctx = lexical.pool(a.workers) if a.workers > 1 else contextlib.nullcontext()
    with pool_ctx as pool:
        if a.fast:
            from .fast import FastMatcher
            m = FastMatcher(
                a.records, a.fast, a.device, compile=not a.no_compile,
                fast_cache=a.fast_cache, allow_new_records=a.allow_new_records,
                raw_scores=a.raw_fast_scores, quantize_index=a.quantize_index,
                fp8=a.fp8, lexical=lexical, records_rows=rows_list,
            )
        else:
            m = Matcher(
                a.records, a.retriever, a.set_model if a.mode == "run" else None, a.device,
                a.k, a.lexical_k, a.cap, a.seed, a.record_vectors,
                compile=not a.no_compile, fp8=a.fp8, lexical=lexical, records_rows=rows_list,
            )

        def work(part, active_pool):
            keys, texts = [k for k, _ in part], [s for _, s in part]
            if a.mode == "candidates":
                cands = _run_dedup(texts, lambda xs: m.candidates(xs, a.workers, active_pool), lru, a.dedup_cache)
                return [{"id": k, "text": s, "candidates": c} for k, s, c in zip(keys, texts, cands)]
            pred = _run_dedup(
                texts,
                lambda xs: m.match(xs, a.batch_size, a.workers, a.batch_tokens, active_pool),
                lru, a.dedup_cache,
            )
            return [answer_row(k, p) for k, p in zip(keys, pred)]

        run_loop(work, pool)
    return 0


if __name__ == "__main__":
    main()
