"""Verify institution-dataset-v1 and rebuild reviewer supervision from strict training labels."""
import json
import os

from institution_dataset import conflicting_labels, plan, replay_rows
from institution_examples import SHORT_BELOW, THRESHOLD, summarize, validate_example
from institution_folds import AUDIT_SHA, checked, digest_set
from ror_set_point.common.io import read_jsonl
from ror_set_point.common.text import text_key


MANIFEST_SHA = "5eb7a91e960a00952e711ded8a1a288502912caee798a0da5caef1161be736a6"
REPLAY_SHA = "186415711036d8bee0b9ea3f036d9985d5e4c8af6de7d15d0e9ec27370cd4869"
STAGE2_SHA = "29fe01e8d4bdf189c21bfa1b7b705a0649ee83e5e4f8e1154048e4c8dd48c59e"
# digest_set on the strict held IDs and normalized benchmark exclusions, respectively.
HELD_SHA = "ccb8f5129052e8118a9c2138bce6f29cf00417efdfba862adfc70546a29f4abd"
TIMING_SHA = "dde26a1a1d0d881d1efe6d612bf170264f9fccb2ed0e32b51d8c1016cecb4693"

_DEFAULT = object()


def load(folder, stage2, timing, held, audit_sha, *, manifest_sha=None, verify_release=_DEFAULT):
    """Return all usable natural shortlists and the verified subset with reviewer errors."""
    verify = (os.environ.get("STRICT_VERIFY_RELEASE", "1") != "0") if verify_release is _DEFAULT else bool(verify_release)
    manifest_file = folder / "manifest.json"
    expected_manifest = manifest_sha if manifest_sha is not None else (MANIFEST_SHA if verify else None)
    if expected_manifest is not None:
        checked(manifest_file, expected_manifest)
    manifest = json.loads(manifest_file.read_text())
    expected_audit = AUDIT_SHA if verify else audit_sha
    if (manifest["schema"] != "institution-mining-v1" or manifest["audit_sha256"] != expected_audit
            or audit_sha != expected_audit or manifest["threshold"] != THRESHOLD
            or manifest["short_below"] != SHORT_BELOW):
        raise ValueError("unexpected mining schema, strict audit or policy")
    excluded = {k for s in timing if (k := text_key(s))}
    if verify:
        if digest_set(held) != HELD_SHA or digest_set(excluded) != TIMING_SHA:
            raise ValueError("wrong outer holdout or timing exclusions")
        checked(stage2, STAGE2_SHA)
    if set(manifest["sha256"]) != {f"{name}.jsonl.gz" for name in ("all", "hard", "retrieval", "ranking", "reviewer")}:
        raise ValueError("unexpected mining file set")
    for name, digest in manifest["sha256"].items():
        checked(folder / name, digest)

    human = [r for r in read_jsonl(str(stage2)) if not ((k := text_key(r["s"])) and k in excluded)]
    records_sha = manifest["folds"][0]["partition"].get("records_sha256") if manifest.get("folds") else None
    partitions, _, _ = plan(human, held, audit_sha=audit_sha, records_sha=records_sha if not verify else None)
    targets = {}
    for (rows, info), report in zip(partitions, manifest["folds"], strict=True):
        if info != report["partition"]:
            raise ValueError("mining partition differs from strict institution folds")
        targets.update({r["k"]: (r, info["fold"]) for r in rows})

    examples = list(read_jsonl(str(folder / "all.jsonl.gz")))
    texts = {r["k"]: r["s"] for r in human}
    conflicts = conflicting_labels(human)
    eligible, seen = {}, set()
    # The merged file follows the original stage 2 key order, including duplicate texts.
    for key, ex in zip(texts, examples, strict=True):
        row, fold = targets[key]
        validate_example(ex, row, fold)
        text, ids, gold = row["s"], ex["shortlist"], row["c"]
        mask = [int(k not in held) for k in ids]
        if key in conflicts or text in seen or not any(mask):
            continue
        seen.add(text)
        eligible[key] = dict(k=key, fold=fold, width=ex["width"], s=text, c=ids,
                             y=[float(k in gold) for k in ids], m=mask, gold=gold)
    if summarize(examples) != manifest["totals"] or len(conflicts) != manifest["conflicting_rows"]:
        raise ValueError("mining totals differ from strict training examples")

    hard_keys = set()
    expected = replay_rows(examples, texts, held, "reviewer", conflicts)
    saved = read_jsonl(str(folder / "reviewer.jsonl.gz"))
    for rebuilt, actual in zip(expected, saved, strict=True):
        key = rebuilt["k"]
        if actual != rebuilt or eligible.get(key) != rebuilt:
            raise ValueError("reviewer replay differs from natural shortlist or human labels")
        hard_keys.add(key)
    if len(hard_keys) != manifest["replay_rows"]["reviewer"]:
        raise ValueError("incomplete reviewer replay")
    return list(eligible.values()), hard_keys


def check_mix(folder, rows):
    """Check the primary training draw, including every candidate, target, mask and row position."""
    manifest = json.loads(checked(folder / "manifest.json", REPLAY_SHA).read_text())
    path = checked(folder / "train.jsonl.gz", manifest["sha256"]["train.jsonl.gz"])
    if list(read_jsonl(str(path))) != rows:
        raise ValueError("reviewer draw differs from the released training data")
