import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def job(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import institution_e5
    return institution_e5


@pytest.fixture
def records(tmp_path):
    folder = tmp_path / "records"
    folder.mkdir()
    rows = [dict(ror_id=k, text=k, places=[{"cc": cc}], types=[typ])
            for k, cc, typ in (("A", "de", "t"), ("B", "de", "t"), ("C", "de", "t"),
                               ("D", "fr", "t"), ("E", "de", "other"))]
    (folder / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def test_replace_globally_mined_negatives_only(job, records):
    synthetic = dict(q="x", pos="A", pos_all=["A", "B"], negs=["D", "E"], src="synthetic")
    human = dict(synthetic, src="labelled")
    teacher = dict(synthetic, src="teacher")
    data, texts, count = job.training_inputs([synthetic, human, teacher], records, 1)
    assert count == 1 and set(texts) == set("ABCDE")
    assert data[0]["negs"] == ["C"]
    assert data[1:] == [human, teacher] and synthetic["negs"] == ["D", "E"]


@pytest.mark.parametrize("override", [dict(pos="B"), dict(pos_all=["A", "unknown"]), dict(negs=["A"]),
                                      dict(negs=["unknown"]), dict(src="other")])
def test_invalid_supervision_fails_before_training(job, records, override):
    row = dict(q="x", pos="A", pos_all=["A"], negs=["B"], src="teacher")
    with pytest.raises(ValueError, match="retriever"):
        job.training_inputs([row | override], records, 1)


def test_fits_fresh_e5_on_supplied_rows_only(job, records, tmp_path, monkeypatch):
    out = tmp_path / "fold"
    rows = [dict(q="short", pos="A", pos_all=["A"], negs=["B"], src="labelled")] * 128
    calls = []

    def encoder(*args):
        calls.append(args)
        return SimpleNamespace(to=lambda device: "fresh")

    def train(model, inputs, ids, texts, config, device, log):
        assert model == "fresh" and inputs == rows and set(ids) == set(texts) == set("ABCDE")
        assert config.steps == -1 and config.batch_size == 128 and not config.gradient_checkpointing
        assert (config.seed, config.query_prompt, config.record_prompt) == (1363, "query: ", "passage: ")
        return {"steps": 1, "train_seconds": 1}

    def save(path):
        assert path == str(out)
        out.mkdir()
        (out / "model.safetensors").write_bytes(b"saved")

    def check(model, path, queries, texts, config, dev):
        assert queries == ["short"] * 64 and texts == list("ABCDE")
        return {"min_cosine_queries": .99999, "min_cosine_records": .99999}

    monkeypatch.setattr(job, "Encoder", encoder)
    monkeypatch.setattr(job, "train", train)
    monkeypatch.setattr(job, "to_sentence_transformer",
                        lambda *args: SimpleNamespace(half=lambda: SimpleNamespace(save=save)))
    monkeypatch.setattr(job, "reload_check", check)
    with pytest.raises(ValueError, match="full retriever batch"):
        job.fit_e5(rows[:2], records, out, 1363)
    stats = job.fit_e5(rows, records, out, 1363)
    assert calls == [("intfloat/multilingual-e5-base", job.REVISION, "transformers")]
    assert stats["train_rows"] == 128 and stats["steps"] == 1 and stats["records"] == 5
    assert stats["model_sha256"] == job.sha256(out / "model.safetensors")
    with pytest.raises(FileExistsError):
        job.fit_e5(rows, records, out, 1363)


def test_retriever_build_labelled_negatives_uses_top_many_with_workers(monkeypatch):
    from ror_set_point.inference import lexical
    from ror_set_point.training.retriever import build as retriever_build

    calls = []

    class FakeLexical:
        def __init__(self, records):
            calls.append(("init", records))

        def top_many(self, texts, k, workers=1):
            calls.append(("top_many", texts, k, workers))
            return [[f"hit-{i}"] for i in range(len(texts))]

    monkeypatch.setattr(lexical, "LexicalIndex", FakeLexical)
    args = SimpleNamespace(labelled_negatives=None, records="rec_dir", workers=4)
    rows = [dict(id="1", text="Alpha"), dict(id="2", text="Beta")]
    assert retriever_build.labelled_negatives(args, rows) == {"1": ["hit-0"], "2": ["hit-1"]}
    assert calls == [("init", "rec_dir"), ("top_many", ["Alpha", "Beta"], 10, 4)]
