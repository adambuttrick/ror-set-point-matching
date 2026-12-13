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
