import json
from pathlib import Path

import pytest

from ror_set_point.common.io import read_jsonl, sha256, write_jsonl
from ror_set_point.common.text import text_key
from ror_set_point.inference.match import order


@pytest.fixture
def mined(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import replay_inputs as inputs
    from institution_dataset import export, plan
    from institution_examples import SEED, _record

    folder, stage2 = tmp_path / "merged", tmp_path / "stage2.jsonl.gz"
    held, timing = {"outer"}, [" Timing "]
    rows = [dict(k=i, s=f"name {i}", c=[str(i), "ignored"], y=[1., 0.]) for i in range(14)]
    rows[1] = dict(rows[0], k=1)
    rows[3]["s"] = " NAME 2 "
    write_jsonl(str(stage2), rows + [dict(k=14, s="timing", c=["unrelated"], y=[1.])])
    examples, reports = [], []
    for target, info in plan(rows, held)[0]:
        reports.append(dict(partition=info))
        for row in target:
            i = row["k"]
            candidates = ["outer"] if i == 4 else ["other"] if i == 5 else row["c"] + ["outer"]
            shortlist = order(candidates, row["s"], SEED)
            second = [float(i >= 6 or k == "outer") for k in shortlist]
            examples.append(_record(row, info["fold"], candidates, [.7, .01][:len(candidates)],
                                    4, shortlist, second))
    export(folder, rows, examples, held, reports)
    monkeypatch.setattr(inputs, "MANIFEST_SHA", sha256(folder / "manifest.json"))
    monkeypatch.setattr(inputs, "STAGE2_SHA", sha256(stage2))
    monkeypatch.setattr(inputs, "HELD_SHA", inputs.digest_set(held))
    monkeypatch.setattr(inputs, "TIMING_SHA", inputs.digest_set(set(map(text_key, timing))))
    return inputs, (folder, stage2, timing, held, inputs.AUDIT_SHA)


def test_natural_shortlists_keep_easy_and_hard_examples_with_usable_labels(mined):
    inputs, args = mined
    rows, hard = inputs.load(*args)
    assert hard == {0}
    # Duplicate, both conflicting labels, all-masked and timing rows are excluded.
    assert [r["k"] for r in rows] == [0, *range(5, 14)]
    first, miss = rows[:2]
    assert set(first) == {"k", "fold", "width", "s", "c", "y", "m", "gold"}
    assert dict(zip(first["c"], first["y"])) == {"0": 1., "outer": 0.}
    assert dict(zip(first["c"], first["m"])) == {"0": 1, "outer": 0}
    assert miss["gold"] == ["5"] and miss["c"] == ["other"] and miss["y"] == [0.]


def test_rejects_different_holdout_timing_or_strict_audit(mined):
    inputs, (folder, stage2, timing, held, audit) = mined
    for changed in [(timing, held, "untrusted"), ([], held, audit), (timing, set(), audit)]:
        with pytest.raises(ValueError):
            inputs.load(folder, stage2, *changed)


@pytest.mark.parametrize("name", ["manifest.json", "all.jsonl.gz", "reviewer.jsonl.gz", "stage2.jsonl.gz"])
def test_rejects_unverified_bytes(mined, name):
    inputs, args = mined
    path = args[1] if name == "stage2.jsonl.gz" else args[0] / name
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="unexpected training artifact"):
        inputs.load(*args)


@pytest.mark.parametrize("name,field,value", [
    ("all.jsonl.gz", "fold", 99), ("all.jsonl.gz", "gold", []),
    ("reviewer.jsonl.gz", "y", [1., 1.]), ("reviewer.jsonl.gz", "m", [1, 1])])
def test_recomputes_membership_gold_and_masks_even_with_matching_hashes(mined, monkeypatch, name, field, value):
    inputs, args = mined
    path = args[0] / name
    rows = list(read_jsonl(str(path)))
    rows[0][field] = value
    write_jsonl(str(path), rows)
    manifest = args[0] / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["sha256"][name] = sha256(path)
    manifest.write_text(json.dumps(meta))
    monkeypatch.setattr(inputs, "MANIFEST_SHA", sha256(manifest))
    with pytest.raises(ValueError, match="differs"):
        inputs.load(*args)


def test_primary_training_draw_includes_order_and_masks(mined, monkeypatch):
    inputs, args = mined
    rows, _ = inputs.load(*args)
    mix = args[0] / "mix"
    mix.mkdir()
    file = mix / "train.jsonl.gz"
    write_jsonl(str(file), rows)
    manifest = mix / "manifest.json"
    manifest.write_text(json.dumps(dict(sha256={file.name: sha256(file)})))
    monkeypatch.setattr(inputs, "REPLAY_SHA", sha256(manifest))
    inputs.check_mix(mix, rows)
    with pytest.raises(ValueError, match="draw differs"):
        inputs.check_mix(mix, list(reversed(rows)))
    rows[0]["m"][0] = 1 - rows[0]["m"][0]
    with pytest.raises(ValueError, match="draw differs"):
        inputs.check_mix(mix, rows)
    write_jsonl(str(file), rows)
    with pytest.raises(ValueError, match="artifact"):
        inputs.check_mix(mix, rows)


def test_replay_inputs_imports_zero_torch():
    import os
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=f"{repo / 'src'}:{repo / 'jobs'}")
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, replay_inputs; assert 'torch' not in sys.modules"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_load_custom_release_without_hardcoded_sha_locks(mined, monkeypatch):
    inputs, (folder, stage2, timing, held, audit) = mined
    monkeypatch.setattr(inputs, "MANIFEST_SHA", "different")
    monkeypatch.setattr(inputs, "STAGE2_SHA", "different")
    monkeypatch.setattr(inputs, "HELD_SHA", "different")
    monkeypatch.setattr(inputs, "TIMING_SHA", "different")
    rows, hard = inputs.load(folder, stage2, timing, held, audit, verify_release=False)
    assert hard == {0} and [r["k"] for r in rows] == [0, *range(5, 14)]
