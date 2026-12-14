"""Pure-stdlib sampling and gate-split helpers shared by CPU data jobs and training."""
from collections import defaultdict
import hashlib
import json
import random

from ror_set_point.common.text import text_key


def timing_texts(rows, size=20000, *, normalize_dedup=False):
    """Take the first `size` distinct teacher strings from stage 1 rows."""
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")
    if size == 0:
        return []
    texts = {}
    for row in rows:
        if row["src"] == "teacher":
            s = row["s"]
            key = text_key(s) if normalize_dedup else s
            if key not in texts:
                texts[key] = s
                if len(texts) == size:
                    return list(texts.values())
    raise ValueError(f"need {size} distinct teacher strings, found {len(texts)}")


def reserve_for_gate(text):
    """Keep a deterministic tenth of normalized strings out of both scorer training stages."""
    digest = hashlib.sha256(text_key(text).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10 == 0


def digest_set(items):
    """Deterministic SHA-256 over a sorted collection of JSON-serializable items."""
    return hashlib.sha256(json.dumps(sorted(items), ensure_ascii=False).encode()).hexdigest()


def sample_replay_arms(eligible, hard_keys, seed, *, exclude_normalized_hard=False, allow_smaller_shared=False):
    """Pair every hard row with a random draw from the same fold and shortlist width."""
    if (not hard_keys or len({r["k"] for r in eligible}) != len(eligible)
            or len({r["s"] for r in eligible}) != len(eligible)):
        raise ValueError("expected distinct eligible rows and nonempty hard set")
    rng = random.Random(seed)
    strata = defaultdict(list)
    hard = [r for r in eligible if r["k"] in hard_keys]
    if len(hard) != len(hard_keys):
        raise ValueError("missing hard examples")
    for r in eligible:
        strata[r["fold"], r["width"]].append(r)
    for group in strata.values():
        rng.shuffle(group)
    # Draw without replacement from all eligible rows, including those that were hard.
    control = [strata[r["fold"], r["width"]].pop() for r in hard]
    drawn = {r["k"] for r in control}
    if exclude_normalized_hard:
        blocked = {k for r in (*hard, *control) if (k := text_key(r["s"]))}
        rest = [
            r for r in eligible
            if r["k"] not in hard_keys and r["k"] not in drawn and text_key(r["s"]) not in blocked
        ]
    else:
        rest = [r for r in eligible if r["k"] not in hard_keys and r["k"] not in drawn]
    target_shared = 4 * len(hard)
    shared_count = min(len(rest), target_shared) if allow_smaller_shared else target_shared
    shared = rng.sample(rest, shared_count)
    arms = dict(random=shared + control, hard=shared + hard)
    report = dict(seed=seed, shared=len(shared), sample=len(hard), random_hard_overlap=len(hard_keys & drawn),
                  eligible=len(eligible), keys_sha256={}, short=sum(r["width"] == 4 for r in arms["hard"]))
    for name, rows in (("shared", shared), ("random", control), ("hard", hard)):
        report["keys_sha256"][name] = digest_set(str(r["k"]) for r in rows)
    return arms, report
