"""Statistics for paired comparisons of exact match, and string-level and cluster-level bootstrap intervals."""
import collections
import functools
import math
import random


_BOOTSTRAP_CHUNK = 64


def log_binom_pmf(k, n, p):
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log(1 - p))


def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    return min(1.0, sum(math.exp(log_binom_pmf(i, n, p)) for i in range(0, k + 1)))


def mcnemar_exact(a_only, b_only):
    """The two-sided p-value of the exact McNemar test: a binomial test of the discordant strings at p = 0.5."""
    d = a_only + b_only
    if not d:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(a_only, b_only), d, 0.5))


@functools.lru_cache(maxsize=None)
def upper_critical(d, alpha):
    """The smallest x for which the exact two-sided binomial(d, 0.5) test rejects when X >= x."""
    tail, x = 0.0, d + 1
    for k in range(d, -1, -1):
        t = tail + math.exp(log_binom_pmf(k, d, 0.5))
        if 2 * t <= alpha:
            tail, x = t, k
        else:
            break
    return x


def power_exact(n, psi, delta, alpha=0.05):
    """The power of the exact conditional McNemar test, for n strings, discordance psi and true gain delta.
    Only rejections in the right direction count."""
    q = (psi + delta) / (2 * psi)
    mu, sd = n * psi, math.sqrt(n * psi * (1 - psi))
    power = 0.0
    for d in range(max(0, int(mu - 10 * sd)), min(n, int(mu + 10 * sd) + 1) + 1):
        pd = math.exp(log_binom_pmf(d, n, psi))
        if pd < 1e-14:
            continue
        x = upper_critical(d, alpha)
        if x <= d:
            power += pd * (1 - binom_cdf(x - 1, d, q))
    return power


def mde_exact(n, psi, alpha=0.05, power=0.8):
    """The minimum detectable effect: the smallest exact-match gain that the exact McNemar test detects with the
    given power, for n strings and discordance psi (the share of strings where exactly one system is right). Returns
    nan when even delta = psi does not reach the requested power."""
    if psi <= 0 or power_exact(n, psi, psi, alpha) < power:
        return float("nan")
    lo, hi = 0.0, psi
    for _ in range(40):
        mid = (lo + hi) / 2
        if power_exact(n, psi, mid, alpha) < power:
            lo = mid
        else:
            hi = mid
    return hi


def _quantile(xs, q):
    if not xs:
        return float("nan")
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def _intervals(stats, level, dropped=None):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = {}
    for k, xs in stats.items():
        valid = sorted(x for x in xs if x == x)
        if dropped is not None and len(valid) < len(xs):
            dropped[k] = len(xs) - len(valid)
        out[k] = (_quantile(valid, lo), _quantile(valid, hi)) if valid else (float("nan"), float("nan"))
    return out


def clusters(gold_by_key, texts_by_key=None):
    """Group keys that share any gold ROR id into connected components. When texts_by_key is given, NIL keys with the
    same non-empty text_key also group together; otherwise each NIL key is its own cluster. Returns a list of key lists
    in deterministic order."""
    from ror_set_point.common.text import text_key

    keys = list(gold_by_key)
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    nil_first = {}
    for i, k in enumerate(keys):
        G = gold_by_key[k]
        if G:
            for x in G:
                if x in first:
                    parent[find(i)] = find(first[x])
                else:
                    first[x] = i
        elif texts_by_key is not None:
            tk = text_key(texts_by_key[k])
            if tk:
                if tk in nil_first:
                    parent[find(i)] = find(nil_first[tk])
                else:
                    nil_first[tk] = i
    groups = collections.defaultdict(list)
    for i, k in enumerate(keys):
        groups[find(i)].append(k)
    return list(groups.values())


def cluster_diagnostics(groups):
    """(n_clusters, effective_clusters, max_cluster_share) for a list of key clusters."""
    sizes = [len(g) for g in groups]
    total = sum(sizes)
    if not total:
        return 0, 0.0, 0.0
    g_eff = (total * total) / sum(s * s for s in sizes)
    return len(sizes), g_eff, max(sizes) / total


def cluster_bootstrap(per_cluster, n_resamples, seed, level=0.95, dropped=None):
    """Percentile intervals for exact match, precision and recall, resampling whole clusters with replacement.
    per_cluster: [(n_strings, exact_hits, true_positives, named, gold)] for each cluster."""
    rng = random.Random(seed)
    k = len(per_cluster)
    if not k:
        return {m: (float("nan"), float("nan")) for m in ("exact", "precision", "recall")}
    stats = {"exact": [], "precision": [], "recall": []}
    for _ in range(n_resamples):
        ns = ex = tp = named = gold = 0
        for _ in range(k):
            n, e, t, m, g = per_cluster[rng.randrange(k)]
            ns, ex, tp, named, gold = ns + n, ex + e, tp + t, named + m, gold + g
        stats["exact"].append(ex / ns if ns else float("nan"))
        stats["precision"].append(tp / named if named else float("nan"))
        stats["recall"].append(tp / gold if gold else float("nan"))
    return _intervals(stats, level, dropped=dropped)


def paired_bootstrap(cluster_pairs, n_resamples, seed, level=0.95, dropped=None):
    """Percentile intervals for B - A on exact match, precision and recall, resampling whole clusters with
    replacement. cluster_pairs: [(counts_a, counts_b)], each (n_strings, exact_hits, tp, named, gold)."""
    rng = random.Random(seed)
    k = len(cluster_pairs)
    if not k:
        return {m: (float("nan"), float("nan")) for m in ("exact", "precision", "recall")}
    stats = {"exact": [], "precision": [], "recall": []}
    for _ in range(n_resamples):
        ns = ex_a = tp_a = nm_a = g_a = ex_b = tp_b = nm_b = g_b = 0
        for _ in range(k):
            (n, ea, ta, ma, ga), (_, eb, tb, mb, gb) = cluster_pairs[rng.randrange(k)]
            ns += n
            ex_a, tp_a, nm_a, g_a = ex_a + ea, tp_a + ta, nm_a + ma, g_a + ga
            ex_b, tp_b, nm_b, g_b = ex_b + eb, tp_b + tb, nm_b + mb, g_b + gb
        stats["exact"].append((ex_b - ex_a) / ns if ns else float("nan"))
        stats["precision"].append(tp_b / nm_b - tp_a / nm_a if nm_a and nm_b else float("nan"))
        stats["recall"].append(tp_b / g_b - tp_a / g_a if g_a and g_b else float("nan"))
    return _intervals(stats, level, dropped=dropped)


def bootstrap(per_string, n_resamples, seed, level=0.95, dropped=None):
    """Percentile intervals for exact match, precision and recall. per_string: [(exact 0/1, true positives, named,
    gold)] for each string; strings are resampled with replacement."""
    return cluster_bootstrap([(1, e, t, m, g) for e, t, m, g in per_string], n_resamples, seed, level, dropped=dropped)


def held_out_metrics(rows, predictions, records, held):
    """Match score.py --record-group. Exact match still requires the full set on mixed rows."""
    hits, counts = collections.Counter(), collections.Counter()
    exact = strings = 0
    for row, pred in zip(rows, predictions, strict=True):
        gold = {y for x in row["ror_ids"] if (y := records.resolve(x))}
        targets = gold & held
        if targets:
            answer = {records.resolve(x) or x for x, _ in pred}
            counts.update(targets)
            hits.update(targets & answer)
            strings += 1
            exact += answer == gold
    if not strings:
        raise ValueError("split has no links to held-out institutions")
    macro = sum(hits[rid] / n for rid, n in counts.items()) / len(counts)
    return dict(rows=strings, records=len(counts), exact_hits=exact, exact_match=exact / strings,
                tp=hits.total(), gold=counts.total(), micro_recall=hits.total() / counts.total(), macro_recall=macro)


def _bootstrap_totals(table, n_cols, resamples, seed):
    """Draw whole clusters with replacement, sharing their multiplicities across models."""
    import numpy as np

    rng = np.random.default_rng(seed)
    k = len(table)
    totals = np.zeros((resamples, n_cols), dtype=np.int64)
    if k:
        for start in range(0, resamples, _BOOTSTRAP_CHUNK):
            block = totals[start:start + _BOOTSTRAP_CHUNK]
            # Offset each draw's IDs so one bincount yields a histogram per replicate.
            ids = rng.integers(k, size=(len(block), k))
            ids += np.arange(len(block))[:, None] * k
            weights = np.bincount(ids.ravel(), minlength=ids.size).reshape(ids.shape)
            block[:] = weights @ table
    return totals


def _quantile_bounds(level):
    if level == 0.95:
        return 0.025, 0.975
    alpha = (1 - level) / 2
    return alpha, 1 - alpha


def _summarize_rates(rates, models, primary, resamples, level):
    import numpy as np

    qs = list(_quantile_bounds(level))
    result = {"dropped": {}}
    for name in models:
        key = primary if name == primary else f"{primary}_vs_{name}"
        result[key], result["dropped"][key] = {}, {}
        for metric, base in rates[primary].items():
            values = base if name == primary else base - rates[name][metric]
            valid = values[np.isfinite(values)]
            if len(valid) < resamples:
                result["dropped"][key][metric] = resamples - len(valid)
            result[key][metric] = np.quantile(valid, qs).tolist() if len(valid) else [None, None]
    return result


def _group_counts(group, gold, answers, models):
    row = [len(group), sum(len(gold[i]) for i in group)]
    for name in models:
        pred = answers[name]
        row.extend((sum(gold[i] == pred[i] for i in group),
                    sum(len(gold[i] & pred[i]) for i in group),
                    sum(len(pred[i]) for i in group)))
    return row


def _rates_from_totals(totals, models):
    import numpy as np

    rows, links = totals[:, :2].T
    rates = {}
    for j, name in enumerate(models):
        exact, tp, named = totals[:, 2 + 3 * j:5 + 3 * j].T
        with np.errstate(invalid="ignore"):
            rates[name] = dict(exact=exact / rows, precision=tp / named,
                               recall=tp / links, f1=2 * tp / (named + links))
    return rates


def multi_model_intervals(texts, gold, answers, *, models=("hard", "control", "baseline"), primary="hard",
                          resamples=5000, seed=20261023, level=0.95, include_string_ci=False):
    """Return cluster percentile intervals for `primary` and paired differences against other models.
    When include_string_ci=True, also compute string-level intervals under 'string_intervals'."""
    import numpy as np

    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if primary not in models:
        raise ValueError(f"primary model {primary!r} not in models")
    if len(texts) != len(gold) or any(len(answers[name]) != len(gold) for name in models):
        raise ValueError("unaligned texts, gold or predictions")

    n_cols = 2 + 3 * len(models)
    groups = clusters(dict(enumerate(gold)), dict(enumerate(texts)))
    k, effective, share = cluster_diagnostics(groups)
    result = dict(clusters=k, effective_clusters=effective, max_cluster_share=share,
                  resamples=resamples, seed=seed)
    table = np.asarray([_group_counts(group, gold, answers, models) for group in groups], dtype=np.int64)
    totals = _bootstrap_totals(table, n_cols, resamples, seed)
    result.update(_summarize_rates(_rates_from_totals(totals, models), models, primary, resamples, level))
    if include_string_ci:
        s_table = np.asarray([_group_counts((i,), gold, answers, models) for i in range(len(gold))], dtype=np.int64)
        s_totals = _bootstrap_totals(s_table, n_cols, resamples, seed)
        s_summary = _summarize_rates(_rates_from_totals(s_totals, models), models, primary, resamples, level)
        result["string_intervals"] = dict(rows=len(gold), resamples=resamples, seed=seed, **s_summary)
    return result


def held_out_intervals(texts, gold, answers, held, *, models=("hard", "control", "baseline"), primary="hard",
                       resamples=5000, seed=20261023, level=0.95, include_string_ci=False):
    """Return cluster percentile intervals for held-out exact_match and micro_recall."""
    import numpy as np

    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if primary not in models:
        raise ValueError(f"primary model {primary!r} not in models")
    if len(texts) != len(gold) or any(len(answers[name]) != len(gold) for name in models):
        raise ValueError("unaligned texts, gold or predictions")

    idx = [i for i, g in enumerate(gold) if g & held]
    h_texts = [texts[i] for i in idx]
    h_gold = [gold[i] for i in idx]
    h_targets = [gold[i] & held for i in idx]
    h_answers = {name: [answers[name][i] for i in idx] for name in models}

    def _held_counts(group):
        row = [len(group), sum(len(h_targets[i]) for i in group)]
        for name in models:
            pred = h_answers[name]
            row.extend((sum(h_gold[i] == pred[i] for i in group),
                        sum(len(h_targets[i] & pred[i]) for i in group)))
        return row

    def _held_rates(totals):
        rows, links = totals[:, :2].T
        rates = {}
        for j, name in enumerate(models):
            exact, tp = totals[:, 2 + 2 * j:4 + 2 * j].T
            with np.errstate(invalid="ignore"):
                rates[name] = dict(exact_match=exact / rows, micro_recall=tp / links)
        return rates

    n_cols = 2 + 2 * len(models)
    groups = clusters(dict(enumerate(h_gold)), dict(enumerate(h_texts)))
    k, effective, share = cluster_diagnostics(groups)
    result = dict(rows=len(idx), clusters=k, effective_clusters=effective, max_cluster_share=share,
                  resamples=resamples, seed=seed)
    table = np.asarray([_held_counts(group) for group in groups], dtype=np.int64)
    totals = _bootstrap_totals(table, n_cols, resamples, seed)
    result.update(_summarize_rates(_held_rates(totals), models, primary, resamples, level))
    if include_string_ci:
        s_table = np.asarray([_held_counts((i,)) for i in range(len(idx))], dtype=np.int64)
        s_totals = _bootstrap_totals(s_table, n_cols, resamples, seed)
        s_summary = _summarize_rates(_held_rates(s_totals), models, primary, resamples, level)
        result["string_intervals"] = dict(rows=len(idx), resamples=resamples, seed=seed, **s_summary)
    return result
