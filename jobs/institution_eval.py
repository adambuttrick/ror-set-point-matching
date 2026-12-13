"""Verify the fast release on unseen validation, then time it or run the aggregate test suite."""
import json
import os
from functools import partial
from pathlib import Path

import torch

from benchmark_match import baseline, timing_texts, throughput
from institution_folds import AUDIT_SHA, RECORDS_SHA, checked
from strict_eval import SIZES, UNSEEN, held_out_metrics, save
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import read_jsonl
from ror_set_point.common.records import Records, records_file
from ror_set_point.common.text import script
from ror_set_point.evaluation.score import count
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.fast import FastMatcher
from ror_set_point.inference.interaction import InteractionMatcher
from ror_set_point.inference.reviewer import load_reviewer


REPORT_SHA = "fb321268c3f7698b9bd675e2ba71d4f55e4b41cada3462fe9f6ebd926fe6f0a9"
WORKERS = 21


def selection(folder):
    """The training report fixes all three systems before any evaluation."""
    train = folder / "training_data"
    ref = json.loads(checked(train / "report.json", REPORT_SHA).read_text())
    audit = json.loads(checked(train / "fit/audit.json", AUDIT_SHA).read_text())
    if (ref["audit_sha256"] != AUDIT_SHA or ref["training"]["primary_seed"] != 1363
            or ref["validation_sha256"] != audit["validation"]["unseen_validation"]):
        raise ValueError("expected the primary run and audited validation split")
    for name, digest in audit["foundation"].items():
        if "/model/" in name:
            checked(folder / name.replace("/model/", "/"), digest)
    checked(folder / "scorer.safetensors", ref["scorer_sha256"])
    for model, root in (("control", train / "fit"), ("hard", folder)):
        for key in ("reviewer", "router"):
            checked(root / f"{key}.safetensors", ref["checkpoints"][model][key + "_sha256"])
    return ref, audit


def validation(path, digest, methods, records, held):
    """Compute counts only. The release must reproduce the original validation decisions in aggregate."""
    rows = list(read_jsonl(str(checked(path, digest))))
    if len(rows) != SIZES["validation"] or len({str(r["id"]) for r in rows}) != len(rows):
        raise ValueError("unexpected validation size or duplicate keys")
    texts = [r["text"] for r in rows]
    gold = {i: (r["text"], {y for x in r["ror_ids"] if (y := records.resolve(x))}, script(r["text"]))
            for i, r in enumerate(rows)}
    result = {}
    for name, method in methods.items():
        scores = method(texts)
        predictions = {i: {records.resolve(x) or x for x, _ in row} for i, row in enumerate(scores)}
        c = count(gold, predictions, known=None, watch=None)
        result[name] = dict(exact_hits=c["ex"], tp=c["tp"], fp=c["named"] - c["tp"],
                            held_out=held_out_metrics(rows, scores, records, held))
    return result


def measure(folder, data, out, final_eval=False):
    ref, audit = selection(folder)
    root, split = str(data / "ror_records"), data / UNSEEN
    checked(records_file(root), RECORDS_SHA)
    records = Records(root)
    path = checked(split / "held_out_records.jsonl", audit["inputs"]["held_out"])
    held = {records.resolve(k) or k for k in held_out_records(str(path))}
    if len(held) != 1255 or torch.cuda.device_count() != 1:
        raise ValueError("requires strict holdout and one GPU")
    fast = FastMatcher(root, folder, device="cuda")
    base = fast.engine.table.m
    if not base.set_model.packed:
        raise ValueError("expected packed inference")
    fit, scorer = folder / "training_data/fit", folder / "scorer.safetensors"
    reviewer = load_reviewer(base.set_model, fit / "reviewer.safetensors", folder / "set_model", scorer)
    router = BenefitRouter.load(fit / "router.safetensors", scorer, fit / "reviewer.safetensors")
    control = InteractionMatcher(fast.engine.table, fast.engine.scorer, reviewer=reviewer)
    train = folder / "training_data/set_data"
    with fast.lexical.pool(WORKERS) as pool:
        methods = {"baseline": partial(baseline, base, pool=pool),
                   "control": partial(control.match, pool=pool, benefit=router),
                   "hard": partial(fast.match, pool=pool)}
        val = validation(split / "validation.jsonl", ref["validation_sha256"], methods, records, held)
        save(out, "validation", val)
        for name, counts in val.items():
            if any(value != ref["validation"][name][key] for key, value in counts.items()):
                raise ValueError(f"{name}: frozen validation counts did not reproduce")
        print("Verified validation counts for all three models", flush=True)
        result = dict(training_report_sha256=REPORT_SHA, audit_sha256=AUDIT_SHA, validation=val,
                      gpu=torch.cuda.get_device_name(), workers=WORKERS)
        if final_eval:
            from institution_suite import run
            from suite_csv import export
            result["splits"] = run(data, train, methods, records, held, audit, out)
            export(result, out / "results.csv")
        else:
            stage = checked(train / "stage1.jsonl.gz", audit["sha256"]["stage1.jsonl.gz"])
            texts = timing_texts(read_jsonl(str(stage)))
            rates = throughput(methods, texts, 3)
            for rate in rates.values():
                rate["speedup"] = rate["strings_per_second"] / rates["baseline"]["strings_per_second"]
            result.update(timing=rates, distinct=len(texts))
            print("Timing", rates, flush=True)
        save(out, "report", result)


if __name__ == "__main__":
    measure(Path("/fast"), Path("/dataset/data"), Path(os.environ["RUN"]), os.getenv("FINAL_EVAL") == "1")
