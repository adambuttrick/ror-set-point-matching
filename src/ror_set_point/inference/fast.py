"""Load the fast matcher. The retriever, scorer, reviewer and review policy form one model."""
import json
import os
from pathlib import Path
import sys

import torch

from ror_set_point.common.io import content_sha256, sha256
from ror_set_point.common.records import load_records, records_file
from .benefit import BenefitRouter, threshold_shift_calibration
from .interaction import InteractionMatcher
from .match import Matcher
from .reviewer import load_reviewer


MODEL_FILES = (
    "scorer.safetensors", "reviewer.safetensors", "router.safetensors",
    "retriever/model.safetensors", "retriever/config.json", "retriever/config_sentence_transformers.json",
    "retriever/modules.json", "retriever/1_Pooling/config.json", "retriever/sentence_bert_config.json",
    "retriever/tokenizer.json", "retriever/tokenizer_config.json", "retriever/sentencepiece.bpe.model",
    "retriever/special_tokens_map.json", "set_model/model.safetensors", "set_model/head.safetensors",
    "set_model/config.json", "set_model/set_model_config.json", "set_model/tokenizer.json",
    "set_model/tokenizer_config.json", "set_model/special_tokens_map.json",
)


def verify_bundle(folder, records, *, allow_new_records=False):
    """Check all weights and tokenizer files before building the record index.

    Returns (manifest, actual_records_sha256) so downstream loaders reuse verified hashes.
    """
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "ror-fast-v1":
        raise ValueError("expected a ror-fast-v1 model folder")
    actual_records_sha = content_sha256(records_file(records))
    expected_records_sha = manifest.get("records_sha256")
    if actual_records_sha != expected_records_sha:
        if not allow_new_records:
            raise ValueError("the records file differs from the fast model's registry")
        print(
            f"warning: records file differs from the fast model's registry "
            f"({actual_records_sha[:12]} != {str(expected_records_sha)[:12]}); continuing with --allow-new-records",
            file=sys.stderr,
            flush=True,
        )
    hashes = manifest["sha256"]
    for name in MODEL_FILES:
        if not (folder / name).is_file() or sha256(folder / name) != hashes.get(name):
            raise ValueError(f"{name}: missing or differs from the fast model manifest")
    return manifest, actual_records_sha


def ensure_fast_cache(records_dir, model_dir, cache, *, allow_new_records=False, quantize_index=False, device="cuda"):
    """Validate or build a projected --fast-cache file, skipping SetModel and LexicalIndex."""
    from safetensors import safe_open
    from .interaction import (
        PROJECTED_CACHE_SCHEMA,
        SCHEMA,
        SCHEMA_V3,
        InteractionIndex,
        InteractionScorer,
        _index_key,
        _metadata_matches,
    )
    from .retriever import Retriever

    folder = Path(model_dir)
    manifest, actual_records_sha = verify_bundle(folder, records_dir, allow_new_records=allow_new_records)
    scorer_path = folder / "scorer.safetensors"
    scorer_sha = manifest["sha256"]["scorer.safetensors"]
    with safe_open(scorer_path, framework="pt", device="cpu") as f:
        s_meta = f.metadata() or {}
        if s_meta.get("schema") not in (SCHEMA, SCHEMA_V3):
            raise ValueError("incompatible interaction checkpoint")
        query_tokens = int(s_meta.get("query_tokens", 48))
        record_tokens = int(s_meta.get("record_tokens", 48))
        align_k = int(s_meta.get("align_k", 8))
        align_dense_k = int(s_meta.get("align_dense_k", 6))

    target_dev = torch.device(device)
    e5_packed = target_dev.type == "cuda" and os.environ.get("ROR_E5_PACKED", "0") == "1"
    cache_path = Path(cache)
    req_keys = {"retriever_vectors", "vec", "ids", "idf", "projected_slots", "projected_tokens"}
    if quantize_index:
        req_keys |= {"vec_scale", "projected_tokens_scale"}

    rows = load_records(records_dir)
    if cache_path.is_file():
        try:
            with safe_open(cache_path, framework="pt", device="cpu") as cf:
                c_meta = cf.metadata() or {}
                c_keys = set(cf.keys())
        except Exception:
            c_meta, c_keys = {}, set()
        if req_keys.issubset(c_keys) and c_meta.get("schema") == PROJECTED_CACHE_SCHEMA:
            r_cpu = Retriever(
                str(folder / "retriever"),
                records_dir,
                device="cpu",
                rows=rows,
                records_sha=actual_records_sha,
                skip_encode=True,
            )
            proj_key = {
                "schema": PROJECTED_CACHE_SCHEMA,
                "records": actual_records_sha,
                "weights": r_cpu.weights_sha,
                "scorer": scorer_sha,
                "record_tokens": str(record_tokens),
                "quantize": "1" if quantize_index else "0",
            }
            if e5_packed:
                proj_key["e5_packed"] = "1"
            if c_meta == proj_key:
                return False

    r = Retriever(
        str(folder / "retriever"),
        records_dir,
        device=target_dev,
        rows=rows,
        records_sha=actual_records_sha,
        skip_encode=True,
    )
    expected = _index_key(actual_records_sha, r.weights_sha, query_tokens, record_tokens, align_k, align_dense_k)
    if not _metadata_matches(s_meta, expected, allow_new_records=allow_new_records):
        raise ValueError("incompatible interaction checkpoint")
    with safe_open(scorer_path, framework="pt", device="cpu") as f:
        scorer = InteractionScorer(table=None, align_k=align_k, align_dense_k=align_dense_k, compile=False)
        scorer.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
    scorer.to(r.device).eval().requires_grad_(False)
    stub_matcher = type("_PrewarmMatcher", (), {"retriever": r, "lexical": None, "k": 32, "lexical_k": 10, "cap": 42})()
    InteractionIndex(
        stub_matcher,
        records_dir,
        cache_path,
        scorer=scorer,
        rows=rows,
        records_sha=actual_records_sha,
        scorer_sha=scorer_sha,
        quantize=quantize_index,
        query_tokens=query_tokens,
        record_tokens=record_tokens,
        align_k=align_k,
        align_dense_k=align_dense_k,
    )
    return True


class FastMatcher:
    """Match strings with the reviewer trained on hard examples from institution folds."""

    def __init__(self, records_dir, model_dir, device=None, compile=True, *,
                 fast_cache=None, allow_new_records=False, raw_scores=False,
                 quantize_index=False, fp8=False, lexical=None, records_rows=None,
                 retriever_vectors=None):
        folder = Path(model_dir)
        manifest, actual_records_sha = verify_bundle(folder, records_dir, allow_new_records=allow_new_records)
        hashes = manifest["sha256"]
        file_hashes = {os.fspath(folder / name): digest for name, digest in hashes.items()}
        rows = load_records(records_dir) if records_rows is None else records_rows
        scorer, reviewer = folder / "scorer.safetensors", folder / "reviewer.safetensors"
        self.router = BenefitRouter.load(
            folder / "router.safetensors", scorer, reviewer,
            scorer_sha=hashes.get("scorer.safetensors"),
            reviewer_sha=hashes.get("reviewer.safetensors"),
        )
        # Skip retriever passage encoding here; InteractionIndex populates r.vectors from cache or one E5 pass.
        # Defer FP8 wrapping until after reviewer weights are copied into the linear layers.
        base = Matcher(
            records_dir, str(folder / "retriever"), str(folder / "set_model"), device,
            compile=compile, fp8=False, lexical=lexical, records_rows=rows,
            records_sha=actual_records_sha, skip_retriever_encode=True,
        )
        if retriever_vectors is not None:
            base.retriever.vectors = retriever_vectors
        self.lexical = base.lexical
        model = load_reviewer(
            base.set_model, reviewer, folder / "set_model", scorer,
            copy_teacher=False, file_hashes=file_hashes,
        )
        if len(model.model.enc.layers) != 22:
            raise ValueError("the fast model requires a 22-layer reviewer")
        if (fp8 and getattr(model, "device", None) is not None and model.device.type == "cuda"
                and hasattr(torch, "_scaled_mm") and torch.cuda.get_device_capability(model.device)[0] >= 9):
            from .set_model import _apply_rowwise_fp8
            _apply_rowwise_fp8(model.model.enc)
            model.fp8 = True
        if hasattr(model, "cfg"):
            if raw_scores:
                model.cfg["calibration"] = {"a": 1.0, "b": 0.0}
                model.cfg["threshold"] = self.router.threshold
            elif self.router.calibration is not None:
                model.cfg["calibration"] = dict(self.router.calibration)
                model.cfg["threshold"] = 0.5
            else:
                model.cfg["calibration"] = threshold_shift_calibration(self.router.threshold)
                model.cfg["threshold"] = 0.5
        self.engine = InteractionMatcher.from_checkpoint(
            base, records_dir, scorer, cache=fast_cache, rows=rows,
            records_sha=actual_records_sha, scorer_sha=hashes.get("scorer.safetensors"),
            allow_new_records=allow_new_records, quantize=quantize_index, compile=compile,
        )
        self.engine.reviewer = model

    def match(self, texts, batch_size=32, workers=1, batch_tokens=65536, pool=None):
        """Return [(ROR ID, score)] for each input string. Reuse a lexical.pool() for large batches."""
        return self.engine.match(
            texts, pool=pool, benefit=self.router,
            batch_size=batch_size, batch_tokens=batch_tokens, workers=workers,
        )
