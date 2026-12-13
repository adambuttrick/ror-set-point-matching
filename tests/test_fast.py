import contextlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from ror_set_point.common.io import content_sha256, sha256, write_jsonl, write_manifest
from ror_set_point.inference import fast, lexical as lexical_mod, match
from ror_set_point.inference.benefit import BenefitRouter, Policy, threshold_shift_calibration
from ror_set_point.inference.set_model import calibrate


def _record(i):
    return {"ror_id": f"r{i}", "name": f"Org {i}", "labels": [], "aliases": [],
            "acronyms": [], "places": [], "text": f"Org {i}"}


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / "model"
    for name in fast.MODEL_FILES:
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name)
    BenefitRouter().save(folder / "router.safetensors", folder / "scorer.safetensors",
                         folder / "reviewer.safetensors")
    records = tmp_path / "train.jsonl"
    write_jsonl(str(records), [_record(i) for i in range(9)])
    write_manifest(folder, schema="ror-fast-v1", records_sha256=sha256(records))
    return folder


@pytest.mark.parametrize("name", ["reviewer.safetensors", "router.safetensors", "scorer.safetensors",
                                  "retriever/model.safetensors", "set_model/tokenizer.json", "train.jsonl"])
def test_fast_rejects_mixed_releases_before_loading_models(tmp_path, bundle, name):
    root = tmp_path if name == "train.jsonl" else bundle
    (root / name).write_text("different")
    with pytest.raises(ValueError, match="differs"):
        fast.FastMatcher(tmp_path, bundle)


def test_verify_bundle_accepts_gzipped_records_and_allow_new_records_warns(tmp_path, bundle, capsys):
    rows = [_record(i) for i in range(9)]
    gz_dir = tmp_path / "gz_records"
    gz_dir.mkdir()
    write_jsonl(str(gz_dir / "records.jsonl.gz"), rows)
    manifest, actual_sha = fast.verify_bundle(bundle, gz_dir)
    assert actual_sha == content_sha256(tmp_path / "train.jsonl")
    assert manifest["records_sha256"] == actual_sha

    # Different records fail by default, warn when allow_new_records=True.
    other_dir = tmp_path / "new_records"
    other_dir.mkdir()
    write_jsonl(str(other_dir / "records.jsonl"), rows + [_record(99)])
    with pytest.raises(ValueError, match="differs"):
        fast.verify_bundle(bundle, other_dir)
    _, new_sha = fast.verify_bundle(bundle, other_dir, allow_new_records=True)
    assert new_sha != actual_sha
    assert "warning:" in capsys.readouterr().err


@pytest.mark.parametrize("mode, extra", [
    ("candidates", []), ("answer", []), ("run", ["--retriever", "-"]), ("run", ["--set-model", "-"]),
    ("run", ["--record-vectors", "cached.pt"]), ("run", ["--k", "31"]), ("run", ["--lexical-k", "9"]),
    ("run", ["--cap", "40"]), ("run", ["--seed", "2"]),
])
def test_fast_rejects_incompatible_options(tmp_path, monkeypatch, mode, extra):
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["match", mode, "--records", "-", "--fast", "-", "--input", "-",
                                      "--out", str(out), *extra])
    with pytest.raises(SystemExit) as exc:
        match.main()
    assert exc.value.code == 2 and not out.exists()


@pytest.mark.parametrize("flag", [["--fast-cache", "x"], ["--allow-new-records"],
                                  ["--raw-fast-scores"], ["--quantize-index"]])
def test_non_fast_rejects_fast_only_options(tmp_path, monkeypatch, flag):
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(sys, "argv", ["match", "run", "--records", "-", "--retriever", "-", "--set-model", "-",
                                      "--input", "-", "--out", str(out), *flag])
    with pytest.raises(SystemExit) as exc:
        match.main()
    assert exc.value.code == 2 and not out.exists()


def test_fast_run_uses_calibrated_predict_indices_and_unlocked_batch_tokens(tmp_path, bundle, monkeypatch):
    calls = []
    fake_lex = SimpleNamespace(pool=lambda n: contextlib.nullcontext(n))
    ids = [f"r{i}" for i in range(9)]
    retriever = SimpleNamespace(device=torch.device("cpu"), ids=ids)
    base = SimpleNamespace(seed=1363, lexical=fake_lex, retriever=retriever, set_model=object())
    scorer = bundle / "scorer.safetensors"
    reviewer = bundle / "reviewer.safetensors"
    captured_fast_kw = {}

    def load_base(root, e5, teacher, device, compile=True, **kw):
        assert (root, e5, teacher) == (str(tmp_path), str(bundle / "retriever"), str(bundle / "set_model"))
        assert device == "cpu" and not compile
        assert kw["lexical"] is fake_lex and kw["skip_retriever_encode"] is True
        return base

    def blocks(texts, pool, model):
        assert texts == ["short", "wide", "extra"] and pool == 3
        p = torch.tensor([[.9] + [.01] * 8, [.9] + [.1] * 8, [.8] * 9])
        yield texts, SimpleNamespace(index=torch.arange(9).expand(3, -1)), p, None

    def load_index(matcher, root, path, **kw):
        assert matcher is base and root == str(tmp_path) and path == scorer
        captured_fast_kw.update(kw)
        table = SimpleNamespace(m=matcher, aligned=True, scored_blocks=blocks)
        return fast.InteractionMatcher(table, object())

    class FakeReviewer:
        def __init__(self):
            self.model = SimpleNamespace(enc=SimpleNamespace(layers=range(22)))
            self.cfg = {"calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5}
            self.packer = SimpleNamespace(ids_list=ids)
            self.packed = False

        def predict_indices(self, texts, cand_lists, batch_size=32, batch_tokens=65536, *, pretokenized=None):
            calls.append(([(t, len(c)) for t, c in zip(texts, cand_lists)], batch_size, batch_tokens))
            a, b = self.cfg["calibration"]["a"], self.cfg["calibration"]["b"]
            t = self.cfg["threshold"]
            # Raw logits straddling the exact 0.4377 boundary: -0.2507 passes, -0.2508 fails.
            raw = [[(0, -0.2507), (1, -0.2508)], [], [(8, 1.3863)]]
            return [[(ids[idx], p) for idx, z in row if (p := calibrate(z, a, b)) >= t] for row in raw]

    rev_holder = []

    def fake_load_reviewer(teacher, path, directory, first, *, copy_teacher=True, file_hashes=None):
        assert (teacher, path, directory, first) == (base.set_model, reviewer, bundle / "set_model", scorer)
        assert copy_teacher is False and file_hashes
        rev = FakeReviewer()
        rev_holder.append(rev)
        return rev

    monkeypatch.setattr(lexical_mod, "LexicalIndex", lambda rows: fake_lex)
    monkeypatch.setattr(fast, "Matcher", load_base)
    monkeypatch.setattr(fast.InteractionMatcher, "from_checkpoint", load_index)
    monkeypatch.setattr(fast, "load_reviewer", fake_load_reviewer)

    source, out = tmp_path / "in.txt", tmp_path / "out.jsonl"
    source.write_text("done\nshort\nwide\nshort\nextra\n")
    out.write_text('{"id": "0", "ror_ids": [], "p": []}\n{"partial":')
    monkeypatch.setattr(sys, "argv", [
        "match", "run", "--records", str(tmp_path), "--fast", str(bundle),
        "--device", "cpu", "--no-compile", "--workers", "3", "--resume",
        "--batch-size", "16", "--batch-tokens", "12345",
        "--fast-cache", str(tmp_path / "fc.safetensors"), "--quantize-index",
        "--input", str(source), "--out", str(out),
    ])
    match.main()
    assert rev_holder[0].cfg["calibration"] == threshold_shift_calibration(0.4377)
    assert rev_holder[0].cfg["threshold"] == 0.5
    assert captured_fast_kw["cache"] == str(tmp_path / "fc.safetensors") and captured_fast_kw["quantize"] is True
    assert calls == [([("short", 4), ("wide", 8), ("extra", 9)], 16, 12345)]
    rows = [json.loads(s) for s in out.read_text().splitlines()]
    assert [r["ror_ids"] for r in rows] == [[], ["r0"], [], ["r0"], ["r8"]]
    assert all(p >= 0.5 for r in rows for p in r["p"])

    # --raw-fast-scores opts out back to raw calibration (a=1, b=0, threshold=0.4377) with identical decisions!
    out_raw = tmp_path / "out_raw.jsonl"
    monkeypatch.setattr(sys, "argv", [
        "match", "run", "--records", str(tmp_path), "--fast", str(bundle),
        "--device", "cpu", "--no-compile", "--workers", "3", "--raw-fast-scores",
        "--input", str(source), "--out", str(out_raw),
    ])
    source.write_text("short\nwide\nshort\nextra\n")
    match.main()
    assert rev_holder[1].cfg["calibration"] == {"a": 1.0, "b": 0.0}
    assert rev_holder[1].cfg["threshold"] == 0.4377
    raw_rows = [json.loads(s) for s in out_raw.read_text().splitlines()]
    assert [r["ror_ids"] for r in raw_rows] == [["r0"], [], ["r0"], ["r8"]]
    assert raw_rows[0]["p"] == [0.4377]


def test_fast_matcher_v2_router_bypass_skips_reviewer_for_width_zero(tmp_path, bundle, monkeypatch):
    # Replace router with a v2 policy enabling bypass and custom Platt calibration.
    policy = Policy(threshold=0.5, short_below=0.1, short2_below=0.01,
                    bypass_top_above=0.98, bypass_second_below=0.01, bypass_nil_below=0.005)
    BenefitRouter(policy=policy, calibration={"a": 1.2, "b": 0.1}).save(
        bundle / "router.safetensors", bundle / "scorer.safetensors", bundle / "reviewer.safetensors"
    )
    write_manifest(bundle, schema="ror-fast-v1", records_sha256=sha256(tmp_path / "train.jsonl"))
    ids = [f"r{i}" for i in range(9)]
    base = SimpleNamespace(seed=1363, lexical=object(),
                           retriever=SimpleNamespace(device=torch.device("cpu"), ids=ids),
                           set_model=object())

    def blocks(texts, pool, model):
        p = torch.tensor([
            [0.99, 0.002] + [0.0] * 7,    # bypass single hit -> r0 without reviewer
            [0.001] * 9,                  # bypass NIL -> [] without reviewer
            [0.7, 0.005] + [0.0] * 7,     # micro-shortlist width 2 -> reviewed
        ])
        yield texts, SimpleNamespace(index=torch.arange(9).expand(3, -1)), p, None

    reviewed = []

    class Rev:
        model = SimpleNamespace(enc=SimpleNamespace(layers=range(22)))
        cfg = {"calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5}
        packer = SimpleNamespace(ids_list=ids)
        packed = False

        def predict_indices(self, texts, cands, batch_size=32, batch_tokens=65536, *, pretokenized=None):
            reviewed.append((texts, [len(c) for c in cands]))
            return [[("r1", 0.77)]]

    monkeypatch.setattr(fast, "Matcher", lambda *a, **kw: base)
    monkeypatch.setattr(fast, "load_reviewer", lambda *a, **kw: Rev())
    monkeypatch.setattr(
        fast.InteractionMatcher, "from_checkpoint",
        lambda m, r, p, **kw: fast.InteractionMatcher(SimpleNamespace(m=m, aligned=True, scored_blocks=blocks), object()),
    )
    fm = fast.FastMatcher(tmp_path, bundle, device="cpu", compile=False)
    assert fm.engine.reviewer.cfg["calibration"] == {"a": 1.2, "b": 0.1}
    assert fm.engine.reviewer.cfg["threshold"] == 0.5
    out = fm.match(["clear_hit", "clear_nil", "micro"])
    assert reviewed == [(["micro"], [2])]
    assert out == [[("r0", 0.99)], [], [("r1", 0.77)]]


def test_fast_matcher_overlaps_packed_query_pretokenization_across_blocks(tmp_path, bundle, monkeypatch):
    ids = [f"r{i}" for i in range(9)]
    base = SimpleNamespace(seed=1363, lexical=object(),
                           retriever=SimpleNamespace(device=torch.device("cpu"), ids=ids),
                           set_model=object())

    def blocks(texts, pool, model):
        for start in range(0, len(texts), 2):
            part = texts[start:start + 2]
            p = torch.tensor([[0.9] + [0.01] * 8] * len(part))
            yield part, SimpleNamespace(index=torch.arange(9).expand(len(part), -1)), p, None

    seen_pretok = []

    class PackedRev:
        model = SimpleNamespace(enc=SimpleNamespace(layers=range(22)))
        cfg = {"calibration": {"a": 1.0, "b": 0.0}, "threshold": 0.5}
        packed = True

        class _Packer:
            ids_list = ids
            slen = 16

            @staticmethod
            def tok(texts, add_special_tokens=False, truncation=True, max_length=16):
                return {"input_ids": [[len(t)] for t in texts]}

        packer = _Packer()

        def predict_indices(self, texts, cands, batch_size=32, batch_tokens=65536, *, pretokenized=None):
            seen_pretok.append((list(texts), pretokenized))
            return [[("r0", 0.91)] for _ in texts]

    monkeypatch.setattr(fast, "Matcher", lambda *a, **kw: base)
    monkeypatch.setattr(fast, "load_reviewer", lambda *a, **kw: PackedRev())
    monkeypatch.setattr(
        fast.InteractionMatcher, "from_checkpoint",
        lambda m, r, p, **kw: fast.InteractionMatcher(SimpleNamespace(m=m, aligned=True, scored_blocks=blocks), object()),
    )
    fm = fast.FastMatcher(tmp_path, bundle, device="cpu", compile=False)
    out = fm.match(["a", "bb", "ccc", "dddd"])
    assert seen_pretok == [(["a", "bb"], [[1], [2]]), (["ccc", "dddd"], [[3], [4]])]
    assert out == [[("r0", 0.91)]] * 4
