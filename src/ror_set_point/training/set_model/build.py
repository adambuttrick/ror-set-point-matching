"""Make the set model's rows: each row holds a string and its candidate records, in a random order.

    python -m ror_set_point.training.set_model.build --records records --retrieved retriever/topk.jsonl.gz \
        --teacher teacher_judgments/train.jsonl --labelled unseen/train.jsonl \
        --synthetic synthetic.jsonl --held-out unseen/held_out_records.jsonl \
        --eval unseen_validation unseen/validation.jsonl --eval affiliations_validation affiliations/validation.jsonl \
        --exclude-texts unseen/test.jsonl affiliations/test.jsonl datacite/test.jsonl openalex_sample/test.jsonl \
        --strict --mask-mentions --out set_data

  stage1.jsonl.gz  {s, c, y, src[, m]}                   teacher: the retriever's top --k, then the records the
                                                         teacher judged that are not in it (positives first), to --cap;
                                                         y = the teacher's p, 0 where it gave none. synthetic: the
                                                         retriever's top --k; y = 1 for the labels, 0 for other records
  stage2.jsonl.gz  {k, s, c, y, fold[, c_raw, y_raw,     the labeled train split: the retriever's top --k and the
                   missed]}                              lexical top --lexical-k; y = 1 for the labels; fold =
                                                         sha256(fold seed|norm text) mod --folds; when any gold label
                                                         is force-inserted, c_raw / y_raw / missed keep the raw
                                                         candidate list for OOF scoring and calibration
  eval.jsonl.gz    {set, k, s, c}                        each --eval split, as at run time, with no labels
In training rows, a label that is not among the candidates replaces a random candidate that is not a label (or is
added, when the list is shorter than --cap). Teacher strings that ror_set_point.common.exclusions leaves out are not
used. Labeled and synthetic strings equal to a string in --eval or --exclude-texts are left out. --strict leaves out
synthetic strings that name a held-out record (it never masks held-out records separately from other zero-positive
records). Omit --held-out to train on all institutions.

--mask-mentions adds m to stage 1 training rows that need it (1: the candidate is in the loss, 0: it is not). A
candidate gets 0 when its target is below 0.5, its record has no positive in any training row (stage 1 or stage 2), and
the string mentions the record (mention_test). Stage 2 rows are human-labeled and are never masked.

--retrieved is the training run's topk.jsonl.gz (ror_set_point.training.retriever.train), which has the queries of
ror_set_point.training.retriever.build. Each string that the step uses must have a search result in it, or the step
stops with an error. Writes into --out (which must not exist): those files, records.jsonl.gz {ror_id, text} and
manifest.json.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys

from ror_set_point.common.exclusions import evaluation_texts, held_out_records, teacher_exclusion
from ror_set_point.common.io import read_jsonl, sha256, write_jsonl, write_manifest
from ror_set_point.common.records import read_records
from ror_set_point.common.text import (contains_acronym, has_space_free_script, name_length, name_spans,
                                       normalize_name, text_key)
from ror_set_point.training.retriever.build import read_labelled


def mention_test(records):
    """A function mentions(s, x, gold) that is True when the string s mentions the record x. s mentions x when it
    contains one of the names of x (normalized preserving combining marks, at least 6 non-space characters, or at least
    3 for space-free scripts such as Chinese, Japanese, Korean, Thai, Lao, Khmer or Burmese) or one of its acronyms
    (at least 3 characters) as a whole case-sensitive token. Only names and acronyms of exactly one record count, so
    that a generic name (for example "Ministry of Health") is not a mention. A name occurrence inside a matched span
    of a gold record's name (for example "Universidade Federal do Rio Grande" inside "Universidade Federal do Rio
    Grande do Norte") is not a mention, while a separate occurrence outside that span still counts."""
    records = list(records)
    norm = {r["ror_id"]: {n for n in (normalize_name(x) for x in [r["name"]] + [l["v"] for l in r["labels"]]
                                      + r["aliases"]) if n}
            for r in records}
    n_count = collections.Counter(n for ns in norm.values() for n in ns)
    a_count = collections.Counter(x for r in records for x in dict.fromkeys(r["acronyms"]))
    names = {k: [n for n in ns if name_length(n) >= (3 if has_space_free_script(n) else 6) and n_count[n] == 1]
             for k, ns in norm.items()}
    acronyms = {r["ror_id"]: [x for x in r["acronyms"] if len(x) >= 3 and a_count[x] == 1] for r in records}

    def mentions(s, x, gold=()):
        if any(contains_acronym(s, w) for w in acronyms.get(x, ())):
            return True
        norm_s = normalize_name(s)
        gold_spans = [sp for g in gold for gn in norm.get(g, ()) for sp in name_spans(norm_s, gn)]
        for n in names.get(x, ()):
            for i, j in name_spans(norm_s, n):
                if not any(gi <= i and j <= gj for gi, gj in gold_spans):
                    return True
        return False
    return mentions


def mask_mentions(out, records, counts):
    """Add m to the rows of out/stage1.jsonl.gz (see --mask-mentions). Stage 2 rows are human-labeled and stay
    unmasked, though their positives contribute to the set of training-observable positive records pos."""
    s1_path = os.path.join(out, "stage1.jsonl.gz")
    s2_path = os.path.join(out, "stage2.jsonl.gz")
    pos = {x for p in (s1_path, s2_path) for r in read_jsonl(p) for x, t in zip(r["c"], r["y"]) if t >= 0.5}
    mentions = mention_test(records)

    def rows():
        for r in read_jsonl(s1_path):
            gold = [x for x, t in zip(r["c"], r["y"]) if t >= 0.5]
            m = [0 if t < 0.5 and x not in pos and mentions(r["s"], x, gold) else 1 for x, t in zip(r["c"], r["y"])]
            if not all(m):
                r["m"] = m
                counts["stage1_masked_rows"] += 1
                counts["stage1_masked_candidates"] += m.count(0)
            yield r
    tmp = os.path.join(out, "masked")  # the same file name, because gzip writes the name into the file
    os.makedirs(tmp)
    write_jsonl(os.path.join(tmp, os.path.basename(s1_path)), rows())
    os.replace(os.path.join(tmp, os.path.basename(s1_path)), s1_path)
    os.rmdir(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", required=True, help="a records folder")
    ap.add_argument("--retrieved", required=True, help="the retriever's topk.jsonl.gz")
    ap.add_argument("--teacher", required=True, help="the teacher_judgments train split")
    ap.add_argument("--labelled", nargs="+", required=True, help="one or more labeled train splits")
    ap.add_argument("--synthetic", required=True, help="synthetic strings (the synthetic_non_latin format)")
    ap.add_argument("--held-out", help="held_out_records.jsonl (omit for a full-institution model)")
    ap.add_argument("--held-out-min-p", type=float, default=0.5,
                    help="exclude teacher strings that give a held-out record at least this p")
    ap.add_argument("--eval", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                    help="evaluation splits to write into eval.jsonl.gz and exclude from training")
    ap.add_argument("--exclude-texts", nargs="+", default=[],
                    help="additional splits (such as test splits) to exclude from training without writing eval rows")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--lexical-k", type=int, default=10)
    ap.add_argument("--cap", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1363)
    ap.add_argument("--fold-seed", default="20261022")
    ap.add_argument("--workers", type=int, default=1, help="processes for the lexical index")
    ap.add_argument("--strict", action="store_true", help="leave out synthetic strings that name a held-out record")
    ap.add_argument("--mask-mentions", action="store_true",
                    help="leave out of the stage 1 loss negatives that the string mentions and that have no positive")
    ap.add_argument("--out", required=True)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    from ror_set_point.inference.lexical import LexicalIndex
    os.makedirs(a.out)
    rng = random.Random(a.seed)
    counts = collections.Counter()
    held = held_out_records(a.held_out)
    eval_norm = evaluation_texts([p for _, p in a.eval] + a.exclude_texts)
    write_jsonl(os.path.join(a.out, "records.jsonl.gz"),
                ({"ror_id": r["ror_id"], "text": r["text"]} for r in read_records(a.records)))
    top = {(d["set"], d["id"]): [sys.intern(x) for x in d["ids"][:a.k]] for d in read_jsonl(a.retrieved)}

    def retrieved(name, key):
        if (name, key) not in top:
            raise SystemExit(f"{a.retrieved} has no search result for the {name} string {key!r}. The search results "
                             "must come from the queries of ror_set_point.training.retriever.build with the same "
                             "inputs (for teacher strings: the same --teacher, --held-out and --eval files)")
        return top[(name, key)]
    labelled_rows = read_labelled(a.labelled, a.records, counts)
    index = LexicalIndex(a.records)
    texts = [r["text"] for r in labelled_rows] + [r["text"] for _, p in a.eval for r in read_jsonl(p)]
    lexical = dict(zip(texts, index.top_many(texts, a.lexical_k, a.workers)))

    def cands(base, extra, gold=(), return_raw=False):
        raw = list(dict.fromkeys(base + extra))[:a.cap]
        c = list(raw)
        missed = 0
        for g in gold:
            if g not in c:
                if len(c) < a.cap:
                    c.append(g)
                else:
                    c[rng.choice([i for i, x in enumerate(c) if x not in gold])] = g
                missed += 1
                counts["labels_inserted"] += 1
        rng.shuffle(c)
        if return_raw:
            if missed:
                c_raw = list(raw)
                rng.shuffle(c_raw)
                return c, c_raw, missed
            return c, None, 0
        return c

    def keep(s, src):
        if text_key(s) in eval_norm:
            counts[f"{src}_left_out: equal to an evaluation string"] += 1
            return False
        return True

    def stage1():
        for r in read_jsonl(a.teacher):
            why = teacher_exclusion(r, held, eval_norm, min_p=a.held_out_min_p)
            if why:
                counts[f"teacher_left_out: {why}"] += 1
                continue
            base = retrieved("teacher", r["id"])
            p = {j["ror_id"]: j["p"] for j in r["judgments"]}
            outside = [x for x in p if x not in base]
            rng.shuffle(outside)
            c = cands(base, sorted(outside, key=lambda x: p[x] < 0.5), [x for x in p if p[x] >= 0.5])
            counts["stage1_teacher"] += 1
            yield {"s": r["text"], "c": c, "y": [p.get(x, 0.0) for x in c], "src": "teacher"}
        for n, t in enumerate(read_jsonl(a.synthetic)):
            if a.strict and set(t["ror_ids"]) & held:
                counts["synthetic_left_out: names a held-out record"] += 1
                continue
            if not keep(t["text"], "synthetic"):
                continue
            gold = set(t["ror_ids"])
            c = cands(retrieved("synthetic", n), [], t["ror_ids"])
            counts["stage1_synthetic"] += 1
            yield {"s": t["text"], "c": c, "y": [float(x in gold) for x in c], "src": "synthetic"}

    def stage2():
        for r in labelled_rows:
            if not keep(r["text"], "labelled"):
                continue
            gold = set(r["ror_ids"])
            c, c_raw, missed = cands(retrieved("labelled", r["id"]), lexical[r["text"]], r["ror_ids"], return_raw=True)
            fold_key = text_key(r["text"]) or r["id"]
            fold = int(hashlib.sha256(f"{a.fold_seed}|{fold_key}".encode()).hexdigest(), 16) % a.folds
            counts[f"stage2_fold{fold}"] += 1
            row = {"k": r["id"], "s": r["text"], "c": c, "y": [float(x in gold) for x in c], "fold": fold}
            if c_raw is not None:
                row["c_raw"] = c_raw
                row["y_raw"] = [float(x in gold) for x in c_raw]
                row["missed"] = missed
            yield row

    def evaluation():
        for name, path in a.eval:
            for r in read_jsonl(path):
                c = cands(retrieved(name, r["id"]), lexical[r["text"]])
                counts[f"eval_{name}"] += 1
                counts[f"eval_{name}_candidates"] += len(c)
                yield {"set": name, "k": r["id"], "s": r["text"], "c": c}

    write_jsonl(os.path.join(a.out, "stage1.jsonl.gz"), stage1())
    write_jsonl(os.path.join(a.out, "stage2.jsonl.gz"), stage2())
    if a.mask_mentions:
        mask_mentions(a.out, read_records(a.records), counts)
    write_jsonl(os.path.join(a.out, "eval.jsonl.gz"), evaluation())
    inputs = {x: sha256(getattr(a, x)) for x in ("retrieved", "teacher", "synthetic", "held_out") if getattr(a, x)}
    inputs["labelled"] = sha256(a.labelled[0]) if len(a.labelled) == 1 else [sha256(p) for p in a.labelled]
    write_manifest(a.out, eval_sets=[n for n, _ in a.eval], folds=a.folds,
                   settings={x: getattr(a, x) for x in ("k", "lexical_k", "cap", "seed", "fold_seed", "strict",
                                                        "mask_mentions", "held_out_min_p")},
                   eval_inputs={n: sha256(p) for n, p in a.eval},
                   exclude_texts=[{"path": os.path.basename(p), "sha256": sha256(p)} for p in a.exclude_texts],
                   inputs=inputs, counts=dict(sorted(counts.items())))
    if a.verbose:
        print(json.dumps(dict(sorted(counts.items())), indent=1))


if __name__ == "__main__":
    main()
