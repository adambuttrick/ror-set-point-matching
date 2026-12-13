"""Verify the fast release on unseen validation, then time it or run the aggregate test suite."""
import json
import os
from functools import partial
from pathlib import Path

import torch

from benchmark_match import baseline, throughput
from institution_folds import AUDIT_SHA, RECORDS_SHA, checked
from strict_eval import SIZES, UNSEEN, held_out_metrics, save
from ror_set_point.common.exclusions import held_out_records
from ror_set_point.common.io import content_sha256, read_jsonl
from ror_set_point.common.records import Records, load_records, records_file
from ror_set_point.common.sampling import timing_texts
from ror_set_point.common.text import script
from ror_set_point.evaluation.score import count
from ror_set_point.inference.benefit import BenefitRouter
from ror_set_point.inference.fast import FastMatcher
from ror_set_point.inference.interaction import InteractionMatcher
from ror_set_point.inference.lexical import LexicalIndex
from ror_set_point.inference.match import Matcher, unique
from ror_set_point.inference.reviewer import load_reviewer


REPORT_SHA = "fb321268c3f7698b9bd675e2ba71d4f55e4b41cada3462fe9f6ebd926fe6f0a9"
WORKERS = int(os.environ.get("WORKERS", 21))


def selection(folder):
    """The training report fixes all three systems before any evaluation."""
    train = folder / "training_data"
    ref = json.loads(checked(train / "report.json", REPORT_SHA).read_text())
    audit = json.loads(checked(train / "fit/audit.json", AUDIT_SHA).read_text())
    if (ref["audit_sha256"] != AUDIT_SHA or ref["training"]["primary_seed"] != 1363
            or ref["validation_sha256"] != audit["validation"]["unseen_validation"]):
        raise ValueError("expected the primary run and audited validation split")
    for name, digest in audit.get("foundation", {}).items():
        if "/model/" in name:
            checked(folder / name.replace("/model/", "/"), digest)
    checked(folder / "scorer.safetensors", ref["scorer_sha256"])
    for model, root in (("control", train / "fit"), ("hard", folder)):
        for key in ("reviewer", "router"):
            checked(root / f"{key}.safetensors", ref["checkpoints"][model][key + "_sha256"])
    return ref, audit


def _score_block(matcher, benefit, part, batch, p, risk, batch_size=32, batch_tokens=65536):
    use_indices = (
        hasattr(matcher.reviewer, "predict_indices")
        and hasattr(matcher.reviewer, "packer")
        and hasattr(matcher.reviewer, "cfg")
        and getattr(matcher.reviewer.packer, "ids_list", None) == getattr(matcher.table.m.retriever, "ids", None)
    )
    widths = benefit.choose(part, batch, p, risk).tolist()
    bypass_idx = [i for i, w in enumerate(widths) if w == 0]
    review_idx = [i for i, w in enumerate(widths) if w > 0]
    if not use_indices:
        cfg = getattr(matcher.reviewer, "cfg", None) or {}
        cal = cfg.get("calibration", {"a": 1.0, "b": 0.0})
        cut = benefit.threshold if (cal.get("a") == 1.0 and cal.get("b") == 0.0) else cfg.get("threshold", benefit.threshold)
        answers = matcher.answers(batch.index, p, threshold=benefit.policy.skip_threshold)
        if not bypass_idx:
            scores = matcher.review(part, batch, p, answers, review_idx, widths)
            return [[pair for pair in row if pair[1] >= cut] for row in scores]
        block_out = [None] * len(part)
        for i in bypass_idx:
            block_out[i] = answers[i]
        if review_idx:
            scores = matcher.review(part, batch, p, answers, review_idx, [widths[i] for i in review_idx])
            for i, row in zip(review_idx, scores, strict=True):
                block_out[i] = [pair for pair in row if pair[1] >= cut]
        return block_out

    bypass_answers = {}
    if bypass_idx:
        b_ans = matcher.answers(batch.index[bypass_idx], p[bypass_idx], threshold=benefit.policy.skip_threshold)
        bypass_answers = dict(zip(bypass_idx, b_ans, strict=True))
    items = matcher.review_indices(part, batch, p, review_idx, [widths[i] for i in review_idx])
    return matcher._finish_block(
        len(part), review_idx, bypass_answers,
        [t for t, _ in items], [c for _, c in items],
        benefit, batch_size, batch_tokens,
    )


class SharedFirstPass:
    """Reuse one scored_blocks pass across control and hard reviewers on identical evaluation inputs."""

    def __init__(self, control, control_router, hard, hard_router, pool):
        self.models = {"control": (control, control_router), "hard": (hard, hard_router)}
        self.table = hard.table
        self.scorer = hard.scorer
        self.pool = pool
        self._last_texts = None
        self._cache = {}

    def predict(self, name, texts):
        if not texts:
            return []
        if self._last_texts is texts and name in self._cache:
            return self._cache.pop(name)
        strings, at = unique(texts)
        outs = {key: [] for key in self.models}
        for part, batch, p, risk in self.table.scored_blocks(strings, self.pool, self.scorer):
            for key, (matcher, router) in self.models.items():
                outs[key].extend(_score_block(matcher, router, part, batch, p, risk))
            del batch, p, risk
        self._last_texts = texts
        self._cache = {key: [rows[i] for i in at] for key, rows in outs.items()}
        return self._cache.pop(name)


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


def measure(folder, data, out, final_eval=False, *, records_dir=None):
    ref, audit = selection(folder)
    root = str(data / "ror_records") if records_dir is None else str(records_dir)
    split = data / UNSEEN
    rec_path = records_file(root)
    if content_sha256(rec_path) != RECORDS_SHA:
        raise ValueError(f"unexpected training artifact: {Path(rec_path).name}")
    records = Records(root)
    path = checked(split / "held_out_records.jsonl", audit["inputs"]["held_out"])
    held = {records.resolve(k) or k for k in held_out_records(str(path))}
    if len(held) != 1255 or torch.cuda.device_count() != 1:
        raise ValueError("requires strict holdout and one GPU")
    rows = load_records(root)
    lexical = LexicalIndex(rows)
    fit, scorer = folder / "training_data/fit", folder / "scorer.safetensors"
    train = folder / "training_data/set_data"
    with lexical.pool(WORKERS) as pool:
        # Build base first with Retriever.encode so baseline, control and hard share exact release record vectors.
        base = Matcher(
            root, str(folder / "retriever"), str(folder / "set_model"), device="cuda",
            lexical=lexical, records_rows=rows,
        )
        if not base.set_model.packed:
            raise ValueError("expected packed inference")
        fast = FastMatcher(
            root, folder, device="cuda", lexical=lexical, records_rows=rows,
            retriever_vectors=base.retriever.vectors,
        )
        reviewer = load_reviewer(base.set_model, fit / "reviewer.safetensors", folder / "set_model", scorer)
        router = BenefitRouter.load(fit / "router.safetensors", scorer, fit / "reviewer.safetensors")
        control = InteractionMatcher(fast.engine.table, fast.engine.scorer, reviewer=reviewer)
        shared = SharedFirstPass(control, router, fast.engine, fast.router, pool)
        eval_methods = {
            "baseline": partial(baseline, base, pool=pool),
            "control": partial(shared.predict, "control"),
            "hard": partial(shared.predict, "hard"),
        }
        val = validation(split / "validation.jsonl", ref["validation_sha256"], eval_methods, records, held)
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
            result["splits"] = run(data, train, eval_methods, records, held, audit, out)
            export(result, out / "results.csv")
        else:
            stage = checked(train / "stage1.jsonl.gz", audit["sha256"]["stage1.jsonl.gz"])
            texts = timing_texts(read_jsonl(str(stage)))
            timing_methods = {
                "baseline": partial(baseline, base, pool=pool),
                "control": partial(control.match, pool=pool, benefit=router),
                "hard": partial(fast.match, pool=pool),
            }
            rates = throughput(timing_methods, texts, 3)
            for rate in rates.values():
                rate["speedup"] = rate["strings_per_second"] / rates["baseline"]["strings_per_second"]
            result.update(timing=rates, distinct=len(texts))
            print("Timing", rates, flush=True)
        save(out, "report", result)


if __name__ == "__main__":
    measure(Path(os.environ.get("FAST_ROOT", "/fast")), Path("/dataset/data"),
            Path(os.environ["RUN"]), os.getenv("FINAL_EVAL") == "1",
            records_dir=os.environ.get("RECORDS"))
