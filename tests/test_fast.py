import contextlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import sha256, write_manifest
from ror_set_point.inference import fast, match


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / "model"
    for name in fast.MODEL_FILES:
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    fast.BenefitRouter().save(folder / "router.safetensors", folder / "scorer.safetensors",
                              folder / "reviewer.safetensors")
    records = tmp_path / "train.jsonl"
    records.write_text("registry")
    write_manifest(folder, schema="ror-fast-v1", records_sha256=sha256(records))
    return folder


@pytest.mark.parametrize("name", ["reviewer.safetensors", "router.safetensors", "scorer.safetensors",
                                  "retriever/model.safetensors", "set_model/tokenizer.json", "train.jsonl"])
def test_fast_rejects_mixed_releases_before_loading_models(tmp_path, bundle, name):
    root = tmp_path if name == "train.jsonl" else bundle
    (root / name).write_text("different")
    with pytest.raises(ValueError, match="differs"):
        fast.FastMatcher(tmp_path, bundle)


@pytest.mark.parametrize("mode, extra", [
    ("candidates", []), ("answer", []), ("run", ["--retriever", "-"]), ("run", ["--set-model", "-"]),
    ("run", ["--record-vectors", "cached.pt"]), ("run", ["--k", "31"]), ("run", ["--lexical-k", "9"]),
    ("run", ["--cap", "40"]), ("run", ["--seed", "2"]), ("run", ["--batch-tokens", "32"]),
])
def test_fast_rejects_incompatible_options(tmp_path, monkeypatch, mode, extra):
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["match", mode, "--records", "-", "--fast", "-", "--input", "-",
                                      "--out", str(out), *extra])
    with pytest.raises(SystemExit) as exc:
        match.main()
    assert exc.value.code == 2 and not out.exists()


def test_fast_run_uses_shortlists_and_resumes_in_input_order(tmp_path, bundle, monkeypatch):
    calls = []
    lexical = SimpleNamespace(pool=lambda n: contextlib.nullcontext(n))
    retriever = SimpleNamespace(device="cpu", ids=list("abcdefghi"))
    base = SimpleNamespace(seed=1363, lexical=lexical, retriever=retriever, set_model=object())
    scorer = bundle / "scorer.safetensors"
    reviewer = bundle / "reviewer.safetensors"

    def load_base(root, e5, teacher, device, compile):
        assert (root, e5, teacher) == (str(tmp_path), str(bundle / "retriever"), str(bundle / "set_model"))
        assert device == "cpu" and not compile
        return base

    def blocks(texts, pool, model):
        assert texts == ["short", "wide", "extra"] and pool == 3
        p = torch.tensor([[.9] + [.01] * 8, [.9] + [.1] * 8, [.8] * 9])
        yield texts, SimpleNamespace(index=torch.arange(9).expand(3, -1)), p, torch.zeros(3)

    def load_index(matcher, root, path):
        assert matcher is base and root == str(tmp_path) and path == scorer
        table = SimpleNamespace(m=matcher, aligned=True, scored_blocks=blocks)
        return fast.InteractionMatcher(table, object())

    def review(items):
        calls.append([(text, len(ids)) for text, ids in items])
        return [[("a", .4377), ("b", .4376)], [], [("i", .8)]]

    def load_reviewer(teacher, path, directory, first):
        assert (teacher, path, directory, first) == (base.set_model, reviewer, bundle / "set_model", scorer)
        return SimpleNamespace(model=SimpleNamespace(enc=SimpleNamespace(layers=range(22))), probabilities=review)

    monkeypatch.setattr(fast, "Matcher", load_base)
    monkeypatch.setattr(fast.InteractionMatcher, "from_checkpoint", load_index)
    monkeypatch.setattr(fast, "load_reviewer", load_reviewer)
    source, out = tmp_path / "in.txt", tmp_path / "out.jsonl"
    source.write_text("done\nshort\nwide\nshort\nextra\n")
    out.write_text('{"id": "0", "ror_ids": [], "p": []}\n{"partial":')
    monkeypatch.setattr(sys, "argv", ["match", "run", "--records", str(tmp_path), "--fast", str(bundle),
                                      "--device", "cpu", "--no-compile", "--workers", "3", "--resume",
                                      "--input", str(source), "--out", str(out)])
    match.main()
    assert calls == [[("short", 4), ("wide", 8), ("extra", 9)]]
    expected = [[], [("a", .4377)], [], [("a", .4377)], [("i", .8)]]
    assert [json.loads(s) for s in out.read_text().splitlines()] == [
        match.answer_row(str(i), row) for i, row in enumerate(expected)]
