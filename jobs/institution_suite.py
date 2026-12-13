"""Report aggregate source, script and label breakdowns of the audited four test splits."""
from collections import Counter, defaultdict

from institution_folds import checked
from strict_eval import SIZES, UNSEEN, held_out_metrics, save
from ror_set_point.common.io import read_jsonl
from ror_set_point.common.records import read_records
from ror_set_point.common.text import normalize, script
from ror_set_point.evaluation.score import count, load_known
from ror_set_point.evaluation.stats import cluster_diagnostics, clusters, held_out_intervals


SPLITS = {"affiliations": 1947, "datacite": 3000, "openalex_sample": 40000, UNSEEN: SIZES["test"]}
SOURCES = {"crossref": 447, "openalex": 751, "openalex_non_latin": 749}
INTERVAL_PREFIXES = ("all", "source", "script", "sample", "confidence", "name", "cardinality", "familiarity")
STRING_CI_EFFECTIVE_CLUSTERS = 20


def ratio(a, b):
    return a / b if b else None


def link_counts(tp, named, gold):
    return dict(tp=tp, fp=named - tp, fn=gold - tp, named=named, gold=gold,
                precision=ratio(tp, named), recall=ratio(tp, gold), f1=ratio(2 * tp, named + gold))


def metrics(gold, answers, known):
    c = count(gold, answers, known=known, watch=None)
    links = link_counts(c["tp"], c["named"], c["gold"])
    by_record = {g: link_counts(c["h_" + g], c["p_" + g], c["g_" + g]) for g in ("known", "new")}
    return dict(**links, exact_hits=c["ex"], exact=ratio(c["ex"], len(gold)),
                nil=c["nil"], nil_answered=c["nil_answered"], nil_rate=ratio(c["nil_answered"], c["nil"]),
                by_record=by_record)


def partitions(name, rows, gold, known, aliases):
    """All groups are defined by metadata, input text or gold records, independently of predictions."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        text, ids, alphabet = gold[i]
        groups["all"].append(i)
        groups["script/" + alphabet].append(i)
        size = "nil" if not ids else "single" if len(ids) == 1 else "multiple"
        groups["cardinality/" + size].append(i)
        if ids:
            groups["familiarity/" + ("any_new" if ids - known else "all_known")].append(i)
        if name in ("affiliations", UNSEEN):
            source = row["source"]
            if source not in SOURCES and not (name == UNSEEN and source in ("dev_v1", "dev_v2")):
                raise ValueError("unknown affiliation source")
            groups["source/" + source].append(i)
            groups["source_script/" + source + "/" + alphabet].append(i)
        elif name == "openalex_sample":
            version, label = row["sample"], row["confidence"]
            if version not in ("v1", "v2") or label not in ("high", "medium", "low"):
                raise ValueError("unexpected OpenAlex version or label confidence")
            groups["sample/" + version].append(i)
            groups["confidence/" + label].append(i)
            groups["sample_confidence/" + version + "/" + label].append(i)
            groups["sample_script/" + version + "/" + alphabet].append(i)
        elif name == "datacite":
            direct = len(ids) == 1 and normalize(text) in aliases.get(next(iter(ids)), set())
            groups["name/" + ("direct" if direct else "other")].append(i)
    return groups


def dataset(datadir, name, digest):
    path = checked(datadir / name / "test.jsonl", digest)
    rows = list(read_jsonl(str(path)))
    n = SPLITS[name]
    if len(rows) != n or len({str(r["id"]) for r in rows}) != n:
        raise ValueError("unexpected test size or duplicate keys")
    if name == "affiliations" and Counter(r["source"] for r in rows) != SOURCES:
        raise ValueError("affiliation source counts changed")
    if name == "openalex_sample" and (Counter(r["sample"] for r in rows) != {"v1": 20000, "v2": 20000}
                                     or sum(r["confidence"] == "high" for r in rows) != 35642):
        raise ValueError("OpenAlex sample counts changed")
    return rows


def evaluate(name, rows, methods, records, held, known, aliases):
    from suite_intervals import intervals

    texts = [r["text"] for r in rows]
    gold = {i: (r["text"], {y for x in r["ror_ids"] if (y := records.resolve(x))}, script(r["text"]))
            for i, r in enumerate(rows)}
    groups = partitions(name, rows, gold, known, aliases)
    answers, held_scores = {}, {}
    for key, fn in methods.items():
        scores = fn(texts)
        if len(scores) != len(rows):
            raise ValueError("prediction count differs from input count")
        answers[key] = {i: {records.resolve(x) or x for x, _ in pred} for i, pred in enumerate(scores)}
        if name == UNSEEN:
            held_scores[key] = held_out_metrics(rows, scores, records, held)
        del scores
        print("Scored", name, key, len(texts), flush=True)
    summaries = {}
    for tag, indices in groups.items():
        # No free-text metadata or identifiers are exported. Skip tiny intersections.
        if "_" in tag.partition("/")[0] and len(indices) < 10:
            continue
        subset = {i: gold[i] for i in indices}
        totals = {k: metrics(subset, pred, known) for k, pred in answers.items()}
        entry = dict(rows=len(indices), metrics=totals)
        if tag.partition("/")[0] in INTERVAL_PREFIXES:
            sub_texts = [texts[i] for i in indices]
            sub_gold = [gold[i][1] for i in indices]
            sub_answers = {k: [pred[i] for i in indices] for k, pred in answers.items()}
            _, effective, _ = cluster_diagnostics(clusters(dict(enumerate(sub_gold)), dict(enumerate(sub_texts))))
            entry["intervals"] = intervals(sub_texts, sub_gold, sub_answers,
                                           include_string_ci=effective < STRING_CI_EFFECTIVE_CLUSTERS)
        summaries[tag] = entry
    result = dict(groups=summaries, held_out=held_scores)
    if name == UNSEEN and held:
        all_gold = [gold[i][1] for i in range(len(rows))]
        all_answers = {k: [pred[i] for i in range(len(rows))] for k, pred in answers.items()}
        result["held_out_intervals"] = held_out_intervals(texts, all_gold, all_answers, held)
    return result


def run(datadir, train, methods, records, held, audit, out):
    if set(audit["test"]) != set(SPLITS) or set(methods) != {"baseline", "control", "hard"}:
        raise ValueError("expected all audited test splits and only the selected models")
    known = load_known([str(checked(train / name, audit["sha256"][name]))
                        for name in ("stage1.jsonl.gz", "stage2.jsonl.gz")], records)
    if known & held:
        raise ValueError("held-out positive in training data")
    aliases = {r["ror_id"]: {normalize(v) for v in [r["name"], *r["aliases"], *r["acronyms"],
                                                    *(x["v"] for x in r["labels"])] if normalize(v)}
               for r in read_records(records.path)}
    results = {}
    for name in SPLITS:
        digest = audit["test"][name]
        rows = dataset(datadir, name, digest)
        result = evaluate(name, rows, methods, records, held, known, aliases)
        result.update(split_sha256=digest, known_records=len(known))
        results[name] = result
        save(out, name, result)
        print("Aggregated", name, len(result["groups"]), flush=True)
    return results
