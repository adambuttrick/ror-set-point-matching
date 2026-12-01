"""Score answer files against a labeled split: exact match, and micro precision and recall over ROR ids. Prints
Markdown.

    python -m ror_set_point.evaluation.score --gold unseen/test.jsonl --records records \
        --train unseen/train.jsonl --system baseline baseline.jsonl --system "this model" answers.jsonl --paired

Exact match is the share of strings whose answer is exactly the set of gold records. Gold labels are resolved in the
records folder (a withdrawn record goes to its successor; a label with no successor is dropped and counted, or the
row is dropped with --drop-unresolved-gold). Answer rows are {id, ror_ids}, resolved in the same way (an id with no
successor stays, and counts as wrong); rows with OpenAlex ids ({id, ids}) are resolved too, and an OpenAlex id with
no ROR record counts as wrong. A string with no answer row has an empty answer (and missing ids are reported).

--train (one or more training files: labeled/synthetic rows {ror_ids} or teacher judgment rows {judgments}) adds
columns for "known" records (resolved positive in a training file) and "new" records (none is). Recall splits by the
gold record, precision by the named record; a string is new when one of its gold records is new. Strings are
non-Latin when fewer than half of their letters are Latin.

--exclude-equal-to adds a block without the strings that are equal (after normalization) to a string of those files,
and applies that exclusion to --record-group, --paired and --bootstrap. --group-field adds a block for each value of
a field of --gold. --paired compares each pair of systems with the exact McNemar test, and gives the minimum
detectable effect (alpha 0.05, power 0.8). --bootstrap gives both string-level and institution-cluster 95% percentile
intervals (and paired cluster intervals for B - A when --paired is also set). --record-group NAME FILE adds a table
for a group of records (a file of ROR ids, one on each line, or JSON Lines rows with "ror" or "ror_id"): the micro
and macro recall of the gold links to these records, and the exact match of the strings that name one of them.
"""
import argparse
import collections
import json
import sys

from ror_set_point.common.io import read_jsonl
from ror_set_point.common.records import Records
from ror_set_point.common.text import script, text_key
from ror_set_point.evaluation.stats import (bootstrap, cluster_bootstrap, cluster_diagnostics, clusters, mcnemar_exact,
                                            mde_exact, paired_bootstrap)


def load_answers(path, ids, sink):
    out = {}
    for d in read_jsonl(path):
        if "ror_ids" in d:
            out[str(d["id"])] = {ids.resolve(x, sink, "answers") or x for x in d["ror_ids"]}
        else:
            out[str(d["id"])] = {ids.from_openalex(i, sink, "answers") or f"openalex:{i}" for i in d["ids"]}
    return out


def load_known(paths, ids):
    """Resolved ROR ids that appear as positives in one or more training files. Supports labeled/synthetic ({ror_ids}),
    teacher ({judgments} with p >= 0.5), retriever build ({pos_all} or {pos}) and set-model build ({c, y} with
    y >= 0.5). Raises SystemExit if a non-empty file has no rows matching any known schema."""
    out = set()
    for path in paths:
        total = matched = 0
        for r in read_jsonl(path):
            total += 1
            if "ror_ids" in r:
                matched += 1
                pos = r["ror_ids"]
            elif "judgments" in r:
                matched += 1
                pos = [j["ror_id"] for j in r["judgments"] if j["p"] >= 0.5]
            elif "pos_all" in r or "pos" in r:
                matched += 1
                pos = r.get("pos_all") or [r["pos"]]
            elif "c" in r and "y" in r:
                matched += 1
                pos = [x for x, y in zip(r["c"], r["y"]) if y >= 0.5]
            else:
                continue
            for x in pos:
                y = ids.resolve(x)
                if y:
                    out.add(y)
        if total and not matched:
            raise SystemExit(f"{path}: no rows with ror_ids, judgments, pos_all/pos or c/y")
    return out


def load_excluded_texts(paths):
    """Text keys from training files (fields text, s or q)."""
    seen = set()
    for path in paths:
        for d in read_jsonl(path):
            t = d.get("text") or d.get("s") or d.get("q")
            if t:
                k = text_key(t)
                if k:
                    seen.add(k)
    return seen


def check_coverage(gold_keys, pred_keys):
    """(matched, missing_from_pred, extra_in_pred) for gold_keys vs pred_keys."""
    g, p = set(gold_keys), set(pred_keys)
    return len(g & p), len(g - p), len(p - g)


def read_group(path):
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                d = json.loads(line)
                out.add(d.get("ror_id") or d["ror"])
            elif line:
                out.add(line)
    return out


def pct(x, n):
    return f"{100 * x / n:.1f}" if n else "–"


def p_value(p):
    return f"{p:.2g}" if p > 0 else "<1e-300"


def fmt_interval(lo, hi, signed=False):
    if lo != lo or hi != hi:
        return "–"
    if signed:
        return f"{100 * lo:+.1f} to {100 * hi:+.1f}"
    return f"{100 * lo:.1f}–{100 * hi:.1f}"


def cluster_counts(rows, ans, groups):
    """[(n_strings, exact_hits, tp, named, gold)] for each key cluster in groups."""
    out = []
    for ks in groups:
        ex = tp = named = gold = 0
        for k in ks:
            G = rows[k][1]
            P = ans.get(k, set())
            ex += P == G
            tp += len(P & G)
            named += len(P)
            gold += len(G)
        out.append((len(ks), ex, tp, named, gold))
    return out


def count(rows, ans, known, watch):
    c = collections.Counter()
    for k, (_, G, sc) in rows.items():
        P = ans.get(k, set())
        c["ex"] += P == G
        c["n_" + sc] += 1
        c["ex_" + sc] += P == G
        c["tp"] += len(P & G)
        c["named"] += len(P)
        c["gold"] += len(G)
        c["nil"] += not G
        c["nil_answered"] += not G and bool(P)
        if known is not None:
            grp = "nil" if not G else "new" if G - known else "known"
            c["n_" + grp] += 1
            c["ex_" + grp] += P == G
        for x in G:
            c["g_" + sc] += 1
            c["h_" + sc] += x in P
            if known is not None:
                kn = "known" if x in known else "new"
                c["g_" + kn] += 1
                c["h_" + kn] += x in P
            if x == watch:
                c["g_watch"] += 1
                c["h_watch"] += x in P
        if known is not None:
            for x in P:
                kn = "known" if x in known else "new"
                c["p_" + kn] += 1
                c["t_" + kn] += x in G
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gold", required=True, help="a labeled split: {id, text, ror_ids}")
    ap.add_argument("--records", required=True, help="a records folder")
    ap.add_argument("--system", nargs=2, action="append", required=True, metavar=("NAME", "ANSWERS"))
    ap.add_argument("--train", nargs="+", help="training files that define known records ({ror_ids} or {judgments})")
    ap.add_argument("--exclude-equal-to", nargs="+", default=[], help="training files (fields text, s or q)")
    ap.add_argument("--group-field", help="also score each value of this field")
    ap.add_argument("--drop-unresolved-gold", action="store_true",
                    help="drop gold rows that have a label with no active or inactive successor")
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0, help="resamples for intervals (0: none)")
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--watch", help="a ROR id whose recall is reported apart")
    ap.add_argument("--record-group", nargs=2, action="append", default=[], metavar=("NAME", "FILE"))
    a = ap.parse_args()
    ids, sink = Records(a.records), collections.Counter()
    known = load_known(a.train, ids) if a.train else None
    watch = (ids.resolve(a.watch) or a.watch) if a.watch else None
    rows, group, dropped_gold = {}, {}, set()
    unresolved_rows = unresolved_to_nil = 0
    for r in read_jsonl(a.gold):
        k = str(r["id"])
        resolved = [ids.resolve(x, sink, "gold") for x in r["ror_ids"]]
        G = {y for y in resolved if y}
        if any(y is None for y in resolved):
            unresolved_rows += 1
            unresolved_to_nil += not G
            if a.drop_unresolved_gold:
                dropped_gold.add(k)
                continue
        rows[k] = (r["text"], G, script(r["text"]))
        if a.group_field:
            group[k] = r.get(a.group_field)
    A = {name: load_answers(p, ids, sink) for name, p in a.system}

    blocks = [("all", list(rows))]
    active_keys = list(rows)
    excluded_n = 0
    if a.exclude_equal_to:
        seen = load_excluded_texts(a.exclude_equal_to)
        active_keys = [k for k, (s, _, _) in rows.items() if text_key(s) not in seen]
        excluded_n = len(rows) - len(active_keys)
        blocks.append(("not equal to a training string", active_keys))
    for v in sorted({x for x in group.values() if x is not None}):
        blocks.append((f"{a.group_field} = {v}", [k for k in active_keys if group[k] == v]))
    active = {k: rows[k] for k in active_keys}
    scope = (f"{len(active):,} strings (excluding {excluded_n:,} equal to a training string)"
             if a.exclude_equal_to else f"all {len(active):,} strings")

    head = ["Strings", "System", "Exact", "P", "R"]
    if known is not None:
        head += ["R known", "R new", "P known", "P new", "Exact known / new / NIL"]
    head += ["Exact Latin / non-Latin", "R Latin / non-Latin", "NIL answered"]
    print("| Block | " + " | ".join(head) + " |")
    print("|---|---:|---|" + "---:|" * 3 + ("---:|" * 4 + "---|" if known is not None else "") + "---|---|---:|")
    notes = []
    for title, keys in blocks:
        sub = {k: rows[k] for k in keys}
        for j, (name, ans) in enumerate(A.items()):
            c = count(sub, ans, known, watch)
            cells = [title if j == 0 else "", f"{len(keys):,}" if j == 0 else "", name, pct(c["ex"], len(keys)),
                     pct(c["tp"], c["named"]), pct(c["tp"], c["gold"])]
            if known is not None:
                cells += [pct(c["h_known"], c["g_known"]), pct(c["h_new"], c["g_new"]),
                          pct(c["t_known"], c["p_known"]), pct(c["t_new"], c["p_new"]),
                          f"{pct(c['ex_known'], c['n_known'])} / {pct(c['ex_new'], c['n_new'])} / "
                          f"{pct(c['ex_nil'], c['n_nil'])}"]
            cells += [f"{pct(c['ex_Latin'], c['n_Latin'])} / {pct(c['ex_non-Latin'], c['n_non-Latin'])}",
                      f"{pct(c['h_Latin'], c['g_Latin'])} / {pct(c['h_non-Latin'], c['g_non-Latin'])}",
                      pct(c["nil_answered"], c["nil"])]
            print("| " + " | ".join(cells) + " |")
            if j == 0:
                notes.append(f"- {title}: {len(keys):,} strings ({c['nil']:,} name no record, {c['n_non-Latin']:,} "
                             f"non-Latin), {c['gold']:,} gold links"
                             + (f" ({c['g_known']:,} known, {c['g_new']:,} new)" if known is not None else "") + ".")
            if c["g_watch"]:
                notes.append(f"  - {name}: recall of {watch} {c['h_watch']:,} of {c['g_watch']:,}.")
    for name, ans in A.items():
        matched, missing, extra = check_coverage(rows, set(ans) - dropped_gold)
        if missing or extra:
            msg = (f"warning: {name} answers cover {matched:,} of {len(rows):,} gold ids "
                   f"({missing:,} missing treated as empty, {extra:,} extra)")
            notes.append(f"- {msg}.")
            print(msg, file=sys.stderr)
    if unresolved_rows:
        action = "dropped" if a.drop_unresolved_gold else f"kept ({unresolved_to_nil:,} became NIL)"
        notes.append(f"- Gold rows with an unresolved label: {unresolved_rows:,} ({action}).")
    print("\n" + "\n".join(notes))

    if a.record_group:
        print(f"\nRecord groups on {scope}: micro and macro recall of the gold links to the records of the group, "
              "and exact match of the strings that name one of them.\n")
        print("| Group | Records | Links | Strings | "
              + " | ".join(f"{n} recall | {n} macro R | {n} exact" for n in A) + " |")
        print("|---|---:|---:|---:|" + "---:|---:|---:|" * len(A))
        for name, path in a.record_group:
            grp = {ids.resolve(x) or x for x in read_group(path)}
            links = [(k, x) for k, (_, G, _) in active.items() for x in G if x in grp]
            strings = [k for k, (_, G, _) in active.items() if G & grp]
            by_rec = collections.defaultdict(list)
            for k, x in links:
                by_rec[x].append(k)
            cells = []
            for ans in A.values():
                cells.append(pct(sum(x in ans.get(k, set()) for k, x in links), len(links)))
                macro = (sum(sum(x in ans.get(k, set()) for k in ks) / len(ks) for x, ks in by_rec.items())
                         if by_rec else 0.0)
                cells.append(pct(macro, len(by_rec)))
                cells.append(pct(sum(ans.get(k, set()) == active[k][1] for k in strings), len(strings)))
            print(f"| {name} | {len(by_rec):,} | {len(links):,} | {len(strings):,} | " + " | ".join(cells) + " |")
    if a.paired and len(A) > 1:
        print(f"\nPaired exact match on {scope} (exact McNemar assumes independent strings; use --bootstrap for "
              "institution-cluster intervals). psi is the share of strings where exactly one system is right. "
              "MDE is the smallest difference that the exact McNemar test detects (alpha 0.05, power 0.8).\n")
        print("| A | B | A only | B only | psi | MDE | p |")
        print("|---|---|---:|---:|---:|---:|---:|")
        names = list(A)
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                ax = sum(A[x].get(k, set()) == G and A[y].get(k, set()) != G for k, (_, G, _) in active.items())
                by = sum(A[y].get(k, set()) == G and A[x].get(k, set()) != G for k, (_, G, _) in active.items())
                psi = (ax + by) / len(active) if active else 0.0
                mde = mde_exact(len(active), psi) if active else float("nan")
                mde_s = f"{100 * mde:.1f}" if mde == mde else "–"
                print(f"| {x} | {y} | {ax:,} | {by:,} | {100 * psi:.1f}% | {mde_s} | {p_value(mcnemar_exact(ax, by))} |")
    if a.bootstrap:
        boot_notes = []
        print(f"\n{a.bootstrap:,} string-level bootstrap resamples on {scope} (seed {a.seed}), "
              "95% percentile intervals:\n")
        print("| System | Exact | P | R |")
        print("|---|---|---|---|")
        for name, ans in A.items():
            per = []
            for k, (_, G, _) in active.items():
                P = ans.get(k, set())
                per.append((int(P == G), len(P & G), len(P), len(G)))
            dropped = {}
            iv = bootstrap(per, a.bootstrap, a.seed, dropped=dropped)
            if dropped:
                boot_notes.append(f"string bootstrap ({name}) dropped undefined resamples: {dropped}")
            print(f"| {name} | " + " | ".join(fmt_interval(*iv[m]) for m in ("exact", "precision", "recall")) + " |")
        groups = clusters({k: G for k, (_, G, _) in active.items()}, {k: s for k, (s, _, _) in active.items()})
        n_cl, g_eff, max_share = cluster_diagnostics(groups)
        cc = {name: cluster_counts(active, ans, groups) for name, ans in A.items()}
        print(f"\n{a.bootstrap:,} institution-cluster bootstrap resamples on {n_cl:,} clusters "
              f"(G_eff {g_eff:.1f}, largest cluster {100 * max_share:.1f}% of {scope}, seed {a.seed}), "
              "95% percentile intervals:\n")
        print("| System | Exact | P | R |")
        print("|---|---|---|---|")
        for name in A:
            dropped = {}
            iv = cluster_bootstrap(cc[name], a.bootstrap, a.seed, dropped=dropped)
            if dropped:
                boot_notes.append(f"cluster bootstrap ({name}) dropped undefined resamples: {dropped}")
            print(f"| {name} | " + " | ".join(fmt_interval(*iv[m]) for m in ("exact", "precision", "recall")) + " |")
        if g_eff < 30 or max_share > 0.05:
            boot_notes.append(f"cluster skew warning: G_eff={g_eff:.1f}, largest cluster={100 * max_share:.1f}% "
                              "(cluster intervals may be multimodal)")
        if a.paired and len(A) > 1:
            print(f"\nPaired institution-cluster bootstrap (B - A, percentage points) on {n_cl:,} clusters:\n")
            print("| A | B | Exact diff | P diff | R diff |")
            print("|---|---|---|---|---|")
            names = list(A)
            for i, x in enumerate(names):
                for y in names[i + 1:]:
                    dropped = {}
                    iv = paired_bootstrap(list(zip(cc[x], cc[y])), a.bootstrap, a.seed, dropped=dropped)
                    if dropped:
                        boot_notes.append(f"paired bootstrap ({x} vs {y}) dropped undefined resamples: {dropped}")
                    print(f"| {x} | {y} | "
                          + " | ".join(fmt_interval(*iv[m], signed=True) for m in ("exact", "precision", "recall"))
                          + " |")
        for msg in boot_notes:
            print(f"- {msg}.")
    changed = {k: v for k, v in sorted(sink.items()) if not k.endswith(("_active", "_inactive"))}
    if changed:
        print(f"\nIds that were not active or inactive records: {changed}")


if __name__ == "__main__":
    main()
