"""Pure-stdlib sampling and gate-split helpers shared by CPU data jobs and training."""
import hashlib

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
