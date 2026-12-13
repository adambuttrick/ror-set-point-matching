"""Load the fast matcher. The retriever, scorer, reviewer and review policy form one model."""
import json
from pathlib import Path

from ror_set_point.common.io import sha256
from ror_set_point.common.records import records_file
from .benefit import BenefitRouter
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


def verify_bundle(folder, records):
    """Check all weights and tokenizer files before building the record index."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "ror-fast-v1":
        raise ValueError("expected a ror-fast-v1 model folder")
    if sha256(records_file(records)) != manifest.get("records_sha256"):
        raise ValueError("the records file differs from the fast model's registry")
    hashes = manifest["sha256"]
    for name in MODEL_FILES:
        if not (folder / name).is_file() or sha256(folder / name) != hashes.get(name):
            raise ValueError(f"{name}: missing or differs from the fast model manifest")


class FastMatcher:
    """Match strings with the reviewer trained on hard examples from institution folds."""

    def __init__(self, records_dir, model_dir, device=None, compile=True):
        folder = Path(model_dir)
        verify_bundle(folder, records_dir)
        scorer, reviewer = folder / "scorer.safetensors", folder / "reviewer.safetensors"
        base = Matcher(records_dir, str(folder / "retriever"), str(folder / "set_model"), device, compile=compile)
        self.lexical = base.lexical
        self.router = BenefitRouter.load(folder / "router.safetensors", scorer, reviewer, base.retriever.device)
        model = load_reviewer(base.set_model, reviewer, folder / "set_model", scorer)
        if len(model.model.enc.layers) != 22:
            raise ValueError("the fast model requires a 22-layer reviewer")
        self.engine = InteractionMatcher.from_checkpoint(base, records_dir, scorer)
        self.engine.reviewer = model

    def match(self, texts, pool=None):
        """Return [(ROR ID, score)] for each input string. Reuse a lexical.pool() for large batches."""
        return self.engine.match(texts, pool=pool, benefit=self.router)
