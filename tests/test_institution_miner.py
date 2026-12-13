from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def miner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_miner
    return institution_miner


def test_fresh_reviewer_uses_only_base_and_record_text(miner, monkeypatch):
    import transformers

    def tokenizer(name, revision):
        assert (name, revision) == (miner.BASE, miner.REVISION)
        return "tokenizer"

    def encoder(name, revision, *, attn_implementation, compile):
        assert (name, revision) == (miner.BASE, miner.REVISION)
        assert attn_implementation == "flash_attention_2" and not compile
        model = torch.nn.Module()
        model.config = SimpleNamespace(hidden_size=4, model_type="modernbert")
        model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(22)])
        model.embeddings = torch.nn.Embedding(8, 4)
        return model

    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=tokenizer))
    monkeypatch.setattr(miner, "read_records", lambda path: [{"ror_id": "r", "text": "record"}])
    monkeypatch.setattr(miner, "Packer", lambda *args: args)
    monkeypatch.setattr(miner, "load_encoder", encoder)
    reviewer = miner.MiningReviewer("records", torch.device("cpu"))
    assert reviewer.packed and reviewer.packer == ("tokenizer", {"r": "record"}, 96, 64, 3072)
    assert reviewer.model.head.weight.requires_grad
    assert reviewer.model.enc.layers[0].weight.requires_grad
    assert not reviewer.model.enc.embeddings.weight.requires_grad
    assert reviewer.cfg["calibration"] == {"a": 1., "b": 0.}


def test_fit_miner_uses_fold_retrieval_then_trains_both_stages(miner, monkeypatch):
    from ror_set_point.inference.interaction_alignment import AlignedInputs

    events = []

    @contextmanager
    def pool(workers):
        yield "active"
        events.append("closed")

    def matcher(records, retriever, model, *, device, seed):
        assert records == "records" and retriever == "fold/retriever"
        assert model is None and seed == 1363
        return SimpleNamespace(lexical=SimpleNamespace(pool=pool), retriever=SimpleNamespace(ids=["x", "y"]))

    def index(m, records, aligned):
        assert aligned

        def prepare(texts, pool):
            assert pool == "active"
            i = torch.tensor([[1, 0, -1]] * len(texts))
            return AlignedInputs(i, i, i, i, i)

        return SimpleNamespace(m=m, key={"weights": "fold"}, device="cpu", prepare=prepare)

    def scorer(table):
        model = torch.nn.Module()
        model.model = torch.nn.Linear(2, 1)
        return model

    def reviewer(records, device):
        model = torch.nn.Module()
        model.enc = torch.nn.Linear(2, 1)
        return SimpleNamespace(model=model)

    def fit_fast(engine, batch, labels, indices, initial):
        # The inserted "missing" gold ID is absent from natural retrieval.
        assert labels.tolist() == [[1., 0., 0.]] * len(indices)
        assert indices.tolist() == list(range(len(indices)))
        events.append(("scorer", initial, len(indices)))

    def fit_review(engine, data, indices, initial):
        assert len(set(indices.tolist())) == len(indices)
        events.append(("reviewer", initial, len(indices)))

    monkeypatch.setattr(miner.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(miner, "flash_attn_available", lambda: True)
    monkeypatch.setattr(miner, "Matcher", matcher)
    monkeypatch.setattr(miner, "InteractionIndex", index)
    monkeypatch.setattr(miner, "InteractionScorer", scorer)
    monkeypatch.setattr(miner, "MiningReviewer", reviewer)
    monkeypatch.setattr(miner, "fit_fast", fit_fast)
    monkeypatch.setattr(miner, "fit_review", fit_review)
    monkeypatch.setattr(miner, "REVIEW_SAMPLE", 2)
    row = dict(s="synthetic", c=["missing", "y"], y=[1., 1.], m=[0, 0])
    engine, report = miner.fit_miner("records", Path("fold/retriever"), iter([row] * 5), iter([row] * 3), 74)
    assert events == [("scorer", True, 5), ("reviewer", True, 2), ("scorer", False, 3),
                      ("reviewer", False, 3), "closed"]
    assert report["stage1"]["reviewer_rows"] == 2 and report["stage2"]["reviewer_rows"] == 3
    assert report["seed"] == 74 and report["index"]["weights"] == "fold"
    assert not engine.scorer.training and not engine.reviewer.model.training
    assert engine.reviewer.model.enc.weight.dtype == torch.bfloat16
