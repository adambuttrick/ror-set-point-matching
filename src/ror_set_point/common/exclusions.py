"""Training strings that the models must not see.

A teacher string is left out when the teacher gives p >= min_p (default 0.5) to a held-out record, or when it is equal
to an evaluation string. Any other training string is left out when it is equal to an evaluation string. "Equal" means
equal after ror_set_point.common.text.normalize.
"""
from .io import read_jsonl
from .text import text_key


def held_out_records(path):
    if not path:
        return set()
    return {r["ror"] for r in read_jsonl(path)}


def evaluation_texts(paths):
    keys = (text_key(r["text"]) for p in paths for r in read_jsonl(p))
    return {k for k in keys if k}


def teacher_exclusion(row, held, eval_norm, min_p=0.5):
    """The reason to leave a teacher_judgments row out, or None."""
    if held and any(j["p"] >= min_p and j["ror_id"] in held for j in row["judgments"]):
        return "names a held-out record"
    k = text_key(row["text"])
    if k and k in eval_norm:
        return "equal to an evaluation string"
    return None
