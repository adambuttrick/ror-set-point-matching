"""Where a system errs: recall by class of gold link, and wrong links by class. Prints Markdown.

    python -m ror_set_point.evaluation.errors --gold unseen/validation.jsonl --records records \
        --train unseen/train.jsonl --system baseline baseline.jsonl --system "this model" answers.jsonl candidates.jsonl

Each gold link gets these classes:
  string     the string names one record, or several
  script     Latin or non-Latin
  record     known (a positive in --train) or new; needs --train
  type       the ROR type of the record (healthcare first)
  named by   a name, label or alias of the record occurs in the normalized string (substring for space-free scripts,
             phrase with spaces for others); else one of its acronyms occurs as a token; else neither (a translation,
             a short form or another form)
A third value after the answers file of a system gives its candidates ({id, candidates}, or {k, c} with --set). Its
misses then split into "not a candidate" and "a candidate below the threshold". Each wrong named link is on a string
that names no record, on a parent or child of a gold record, on another related record, or on an unrelated record.
--watch puts the strings that name one record into a block of their own. --exclude-equal-to drops gold strings equal
to a training string.
"""
import argparse
import collections
import sys

from ror_set_point.common.io import read_jsonl
from ror_set_point.common.records import Records, read_records
from ror_set_point.common.text import contains_acronym, contains_name, name_length, normalize_name, script, text_key
from ror_set_point.evaluation.score import check_coverage, load_answers, load_excluded_texts, load_known


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gold", required=True, help="a labeled split: {id, text, ror_ids}")
    ap.add_argument("--records", required=True, help="a records folder")
    ap.add_argument("--system", nargs="+", action="append", required=True, metavar="NAME ANSWERS [CANDIDATES]")
    ap.add_argument("--train", nargs="+", help="training files that define known records")
    ap.add_argument("--exclude-equal-to", nargs="+", default=[], help="training files (fields text, s or q)")
    ap.add_argument("--drop-unresolved-gold", action="store_true",
                    help="drop gold rows that have a label with no active or inactive successor")
    ap.add_argument("--set", help="read only the candidate rows of this set")
    ap.add_argument("--watch", help="a ROR id: the strings that name it make a block of their own")
    a = ap.parse_args()
    kinds = ["healthcare", "education", "facility", "government", "company", "nonprofit", "funder", "archive", "other"]
    ids, sink = Records(a.records), collections.Counter()
    card = {}
    for r in read_records(a.records):
        names = [r["name"]] + [x["v"] for x in r["labels"]] + r["aliases"]
        card[r["ror_id"]] = {"names": [n for n in (normalize_name(x) for x in names) if name_length(n) >= 3],
                             "acr": [x for x in r["acronyms"] if len(x) >= 2],
                             "type": next((t for t in kinds if t in r["types"]), "other"),
                             "rel": {x["id"]: k for k, xs in r["relations"].items() for x in xs}}
    known = load_known(a.train, ids) if a.train else None
    watch = (ids.resolve(a.watch) or a.watch) if a.watch else None
    seen = load_excluded_texts(a.exclude_equal_to) if a.exclude_equal_to else set()
    blocks = collections.defaultdict(dict)
    all_gold_keys, dropped_gold = set(), set()
    excluded_n = 0
    for r in read_jsonl(a.gold):
        k = str(r["id"])
        resolved = [ids.resolve(x) for x in r["ror_ids"]]
        if a.drop_unresolved_gold and any(y is None for y in resolved):
            dropped_gold.add(k)
            continue
        if seen and text_key(r["text"]) in seen:
            excluded_n += 1
            continue
        G = {y for y in resolved if y}
        title = ("all strings" if not watch else f"strings that name {watch}" if watch in G
                 else f"strings that do not name {watch}")
        blocks[title][k] = (r["text"], G)
        all_gold_keys.add(k)

    def candidates(path):
        out = {}
        for d in read_jsonl(path):
            if "set" in d and not a.set:
                raise SystemExit(f"{path} holds several sets; choose one with --set")
            if a.set and d.get("set") != a.set:
                continue
            if "candidates" in d:
                raw = d["candidates"]
            elif "c" in d:
                raw = d["c"]
            elif "ids" in d:
                raw = d["ids"]
            else:
                raise SystemExit(f"{path}: candidate row has no candidates, c or ids field")
            key = str(d["id"]) if "id" in d else str(d["k"])
            out[key] = {ids.resolve(x) or x for x in raw}
        if a.set and not out:
            raise SystemExit(f"{path} has no rows for --set {a.set!r}")
        return out
    systems = [(x[0], load_answers(x[1], ids, sink), candidates(x[2]) if len(x) > 2 else None) for x in a.system]

    def named_by(s, g):
        c = card.get(g)
        if not c:
            return "no record"
        norm_s = normalize_name(s)
        if any(contains_name("", norm_s, n) for n in c["names"]):
            return "name"
        if any(contains_acronym(s, x) for x in c["acr"]):
            return "acronym only"
        return "neither"

    names = [n for n, *_ in systems]
    if a.exclude_equal_to:
        print(f"Excluding {excluded_n:,} strings equal to a training string.")
    for name, ans, cands in systems:
        matched, missing, _ = check_coverage(all_gold_keys, set(ans) - dropped_gold)
        if missing:
            print(f"warning: {name} answers cover {matched:,} of {len(all_gold_keys):,} gold ids "
                  f"({missing:,} missing treated as empty)", file=sys.stderr)
        if cands is not None:
            cm, cmiss, _ = check_coverage(all_gold_keys, set(cands) - dropped_gold)
            if cmiss:
                print(f"warning: {name} candidates cover {cm:,} of {len(all_gold_keys):,} gold ids "
                      f"({cmiss:,} missing)", file=sys.stderr)
    for title, rows in sorted(blocks.items()):
        print(f"\n## {title}: {len(rows):,} strings, {sum(len(g) for _, g in rows.values()):,} gold links\n")
        tot, rec = collections.Counter(), {n: collections.Counter() for n in names}
        wrong = {n: collections.Counter() for n in names}
        for k, (s, G) in rows.items():
            for g in G:
                cls = [f"string: {'one record' if len(G) == 1 else 'several records'}", f"script: {script(s)}",
                       f"type: {card[g]['type'] if g in card else 'no record'}", f"named by: {named_by(s, g)}"]
                if known is not None:
                    cls.append(f"record: {'known' if g in known else 'new'}")
                tot.update(cls)
                for name, ans, cands in systems:
                    if g in ans.get(k, set()):
                        rec[name].update(cls)
                    elif cands is not None:
                        rec[name]["miss: not a candidate" if g not in cands.get(k, set())
                                  else "miss: a candidate below the threshold"] += 1
            for name, ans, _ in systems:
                for x in ans.get(k, set()) - G:
                    rel = {card[g]["rel"].get(x) for g in G if g in card} | {card[x]["rel"].get(g) for g in G if x in card}
                    rel.discard(None)
                    wrong[name]["on a string that names no record" if not G else
                                "parent or child of a gold record" if rel & {"parent", "child"} else
                                "other relation of a gold record" if rel else "unrelated"] += 1
        print("| Gold links | n | " + " | ".join(f"{n} recall" for n in names) + " | "
              + " | ".join(f"{n} misses" for n in names) + " |")
        print("|---|---:|" + "---:|" * (2 * len(names)))
        for c in sorted(tot, key=lambda c: (c.split(":")[0], -tot[c])):
            print(f"| {c} | {tot[c]:,} | " + " | ".join(f"{100 * rec[n][c] / tot[c]:.1f}" for n in names) + " | "
                  + " | ".join(f"{tot[c] - rec[n][c]:,}" for n in names) + " |")
        for name, _, cands in systems:
            if cands is not None:
                print(f"\n{name} misses: not a candidate {rec[name]['miss: not a candidate']:,}; a candidate below "
                      f"the threshold {rec[name]['miss: a candidate below the threshold']:,}.")
        print("\n| Wrong named links | " + " | ".join(names) + " |")
        print("|---|" + "---:|" * len(names))
        for c in ("on a string that names no record", "parent or child of a gold record",
                  "other relation of a gold record", "unrelated"):
            print(f"| {c} | " + " | ".join(f"{wrong[n][c]:,}" for n in names) + " |")
        print("| all | " + " | ".join(f"{sum(wrong[n].values()):,}" for n in names) + " |")


if __name__ == "__main__":
    main()
