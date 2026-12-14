import gzip
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest


@pytest.fixture
def shards(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))
    import shards as mod
    return mod


@pytest.fixture
def dummy_python(tmp_path):
    """Create a wrapper executable whose `python -m ror_set_point.inference.match` runs a lightweight stub."""
    pkg = tmp_path / "fake_pkg"
    inf = pkg / "ror_set_point" / "inference"
    inf.mkdir(parents=True)
    (pkg / "ror_set_point" / "__init__.py").write_text("", encoding="utf-8")
    (inf / "__init__.py").write_text("", encoding="utf-8")
    (inf / "match.py").write_text(
        """
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--text-field", default="text")
ap.add_argument("--id-field", default="id")
ap.add_argument("--fail-device")
ap.add_argument("--fail-after", type=int, default=0)
ap.add_argument("--sentinel-dir")
ap.add_argument("--log-file")
a, _ = ap.parse_known_args()

gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
done = 0
if a.resume and os.path.exists(a.out):
    with open(a.out, encoding="utf-8") as fp:
        done = sum(1 for _ in fp)

with open(a.input, encoding="utf-8") as fp:
    rows = [json.loads(line) for line in fp]

should_fail = False
if a.fail_device is not None and gpu == a.fail_device and a.sentinel_dir:
    sentinel = os.path.join(a.sentinel_dir, f"failed-{gpu}")
    if not os.path.exists(sentinel):
        should_fail = True
        with open(sentinel, "w", encoding="utf-8") as sf:
            sf.write("failed\\n")

mode = "a" if a.resume else "w"
written = 0
with open(a.out, mode, encoding="utf-8") as out:
    for row in rows[done:]:
        if should_fail and written >= a.fail_after:
            sys.exit(1)
        out.write(json.dumps({"id": row[a.id_field], "text": row[a.text_field], "gpu": gpu},
                             ensure_ascii=False) + "\\n")
        out.flush()
        if a.log_file:
            with open(a.log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"gpu": gpu, "id": row[a.id_field]}) + "\\n")
        written += 1
if should_fail:
    sys.exit(1)
""",
        encoding="utf-8",
    )
    wrapper = tmp_path / "fake-python"
    wrapper.write_text(f'#!/bin/sh\nPYTHONPATH="{pkg}" exec "{sys.executable}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(wrapper)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def test_gpu_devices_respects_cuda_visible_devices(shards):
    assert shards.gpu_devices(3, {}) == ["0", "1", "2"]
    assert shards.gpu_devices(2, {"CUDA_VISIBLE_DEVICES": ""}) == ["0", "1"]
    assert shards.gpu_devices(2, {"CUDA_VISIBLE_DEVICES": "  "}) == ["0", "1"]
    assert shards.gpu_devices(2, {"CUDA_VISIBLE_DEVICES": "2,3"}) == ["2", "3"]
    assert shards.gpu_devices(1, {"CUDA_VISIBLE_DEVICES": "2, 3,"}) == ["2"]
    assert shards.gpu_devices(3, {"CUDA_VISIBLE_DEVICES": "MIG-a,MIG-b,MIG-c"}) == ["MIG-a", "MIG-b", "MIG-c"]
    assert shards.gpu_devices(2, {"CUDA_VISIBLE_DEVICES": "MIG-a, MIG-b, MIG-c"}) == ["MIG-a", "MIG-b"]
    with pytest.raises(SystemExit, match="exceeds visible"):
        shards.gpu_devices(3, {"CUDA_VISIBLE_DEVICES": "0,1"})
    with pytest.raises(SystemExit, match="at least 1"):
        shards.gpu_devices(0, {})


def test_hash_mode_locality_order_and_cuda_mask(shards, dummy_python, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5,7")
    texts = [
        "MIT", "Université de Paris", "MIT", "東京大学", "Stanford University",
        "MIT", "東京大学", "CERN", "Stanford University", "Université de Paris",
        "Oxford", "Cambridge", "MIT", "ETH Zürich", "CERN",
        "Max Planck Institute", "Oxford", "東京大学", "Caltech", "ETH Zürich",
    ]
    in_rows = [{"key": f"r{i}", "affiliation": t} for i, t in enumerate(texts)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in in_rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    work = tmp_path / "work"

    shards.main([
        "--gpus", "3", "--input", str(inp), "--out", str(out), "--work", str(work),
        "--python", dummy_python, "--", "run", "--text-field", "affiliation", "--id-field", "key",
    ])

    assert not (tmp_path / "out.jsonl.parts").exists()
    out_rows = _read_jsonl(out)
    assert [(r["id"], r["text"]) for r in out_rows] == [(r["key"], r["affiliation"]) for r in in_rows]
    seen_gpu = {}
    for row in out_rows:
        assert row["gpu"] in {"2", "5", "7"}
        prev = seen_gpu.setdefault(row["text"], row["gpu"])
        assert row["gpu"] == prev


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
@pytest.mark.parametrize("fmt", ["jsonl", "jsonl.gz", "txt_crlf"])
def test_formats_and_exact_order(shards, dummy_python, tmp_path, monkeypatch, partition, fmt):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    items = [
        ("0", "Alpha University"),
        ("1", "Beta Institute "),
        ("2", "Alpha University"),
        ("3", "東京大学"),
        ("4", "Gamma Lab"),
        ("5", "Delta College"),
        ("6", "Epsilon Center"),
        ("7", "Beta Institute "),
        ("8", "Zeta School"),
    ]
    if fmt == "jsonl":
        inp = tmp_path / "input.jsonl"
        # Omit trailing newline on final row to verify newline normalization.
        payload = "\n".join(json.dumps({"id": k, "text": t}, ensure_ascii=False) for k, t in items)
        inp.write_text(payload, encoding="utf-8")
    elif fmt == "jsonl.gz":
        inp = tmp_path / "input.jsonl.gz"
        with gzip.open(inp, "wt", encoding="utf-8") as fp:
            for k, t in items:
                fp.write(json.dumps({"id": k, "text": t}, ensure_ascii=False) + "\n")
    else:
        inp = tmp_path / "input.txt"
        raw = b"".join(t.encode("utf-8") + (b"\r\n" if i % 2 == 0 else b"\n") for i, (_, t) in enumerate(items))
        inp.write_bytes(raw)

    out = tmp_path / "answers.jsonl"
    work = tmp_path / "work"
    shards.main([
        "--gpus", "3", "--partition", partition, "--input", str(inp), "--out", str(out), "--work", str(work),
        "--python", dummy_python, "--", "run",
    ])

    out_rows = _read_jsonl(out)
    assert [(r["id"], r["text"]) for r in out_rows] == items
    assert all("\r" not in r["text"] for r in out_rows)


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
@pytest.mark.parametrize("wipe_work", [False, True])
def test_partial_failure_preserves_progress_and_resumes(shards, dummy_python, tmp_path, monkeypatch, partition,
                                                        wipe_work):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "10,11,12,13")
    in_rows = [{"id": f"id-{i}", "text": f"Institution {i % 23} variant {i}"} for i in range(40)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in in_rows), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    work = tmp_path / "work"
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    log_file = tmp_path / "processed.jsonl"

    argv = [
        "--gpus", "4", "--partition", partition, "--input", str(inp), "--out", str(out), "--work", str(work),
        "--python", dummy_python, "--", "run", "--fail-device", "12", "--fail-after", "1",
        "--sentinel-dir", str(sentinel), "--log-file", str(log_file),
    ]
    with pytest.raises(SystemExit, match=r"GPUs \[2\]"):
        shards.main(argv)

    parts_dir = tmp_path / "out.jsonl.parts"
    plan = json.loads((parts_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["partition"] == partition
    assert plan["rows"] == 40
    assert sum(plan["part_rows"]) == 40
    assert plan["part_rows"][2] > 1
    assert len(_read_jsonl(parts_dir / "part-02.jsonl")) == 1
    for i in (0, 1, 3):
        assert len(_read_jsonl(parts_dir / f"part-{i:02d}.jsonl")) == plan["part_rows"][i]

    before_count = len(_read_jsonl(log_file))
    if wipe_work:
        shutil.rmtree(work)
        work.mkdir()
    else:
        mtime_before = (work / "part-00.jsonl").stat().st_mtime_ns

    shards.main(argv)

    if not wipe_work:
        assert (work / "part-00.jsonl").stat().st_mtime_ns == mtime_before
    assert not parts_dir.exists()
    out_rows = _read_jsonl(out)
    assert [(r["id"], r["text"]) for r in out_rows] == [(r["id"], r["text"]) for r in in_rows]
    # Only the unfinished rows of shard 2 (device 12) should run on attempt 2.
    resumed_entries = _read_jsonl(log_file)[before_count:]
    assert len(resumed_entries) == plan["part_rows"][2] - 1
    assert {e["gpu"] for e in resumed_entries} == {"12"}


@pytest.mark.parametrize("partition", ["hash", "contiguous"])
def test_empty_input_and_fewer_rows_than_gpus(shards, dummy_python, tmp_path, monkeypatch, partition):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    empty_in = tmp_path / "empty.jsonl"
    empty_in.write_text("", encoding="utf-8")
    empty_out = tmp_path / "empty_out.jsonl"
    log_empty = tmp_path / "log_empty.jsonl"

    shards.main([
        "--gpus", "4", "--partition", partition, "--input", str(empty_in), "--out", str(empty_out),
        "--work", str(tmp_path / "w_empty"), "--python", dummy_python, "--", "run", "--log-file", str(log_empty),
    ])
    assert empty_out.read_text(encoding="utf-8") == ""
    assert not log_empty.exists()
    assert not (tmp_path / "empty_out.jsonl.parts").exists()

    small_in = tmp_path / "small.jsonl"
    rows = [{"id": "a", "text": "Only One"}, {"id": "b", "text": "Only Two"}]
    small_in.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    small_out = tmp_path / "small_out.jsonl"
    log_small = tmp_path / "log_small.jsonl"

    shards.main([
        "--gpus", "4", "--partition", partition, "--input", str(small_in), "--out", str(small_out),
        "--work", str(tmp_path / "w_small"), "--python", dummy_python, "--", "run", "--log-file", str(log_small),
    ])
    out_rows = _read_jsonl(small_out)
    assert [(r["id"], r["text"]) for r in out_rows] == [("a", "Only One"), ("b", "Only Two")]
    assert len({e["gpu"] for e in _read_jsonl(log_small)}) <= 2


def test_single_pass_no_rescan_and_plan_guards(shards, dummy_python, tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    in_rows = [{"id": str(i), "text": f"Uni {i}"} for i in range(12)]
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in in_rows), encoding="utf-8")

    # Hash mode reads input once and never rescans output after join.
    real_lines = shards.lines
    opened = []

    def tracking_lines(path):
        opened.append(os.path.abspath(path))
        yield from real_lines(path)

    monkeypatch.setattr(shards, "lines", tracking_lines)
    out_hash = tmp_path / "hash.jsonl"
    shards.main([
        "--gpus", "2", "--partition", "hash", "--input", str(inp), "--out", str(out_hash),
        "--work", str(tmp_path / "w_hash"), "--python", dummy_python, "--", "run",
    ])
    assert opened == [os.path.abspath(inp)]

    # Contiguous uncompressed JSONL uses single-pass binary byte splitting and never calls lines().
    opened.clear()
    out_cont = tmp_path / "cont.jsonl"
    shards.main([
        "--gpus", "2", "--partition", "contiguous", "--input", str(inp), "--out", str(out_cont),
        "--work", str(tmp_path / "w_cont"), "--python", dummy_python, "--", "run",
    ])
    assert opened == []

    # Complete output exits cleanly without re-running workers.
    shards.main([
        "--gpus", "2", "--partition", "hash", "--input", str(inp), "--out", str(out_hash),
        "--work", str(tmp_path / "w_hash"), "--python", dummy_python, "--", "run",
    ])

    # Plan mismatch on --gpus or --partition fails fast.
    parts_dir = tmp_path / "mismatch.jsonl.parts"
    parts_dir.mkdir()
    (parts_dir / "plan.json").write_text(json.dumps({
        "input": os.path.abspath(inp), "rows": 12, "parts": 2, "partition": "hash", "part_rows": [6, 6],
    }), encoding="utf-8")
    with pytest.raises(SystemExit, match="another input"):
        shards.main([
            "--gpus", "4", "--partition", "hash", "--input", str(inp), "--out", str(tmp_path / "mismatch.jsonl"),
            "--work", str(tmp_path / "w_mm"), "--python", dummy_python, "--", "run",
        ])
    with pytest.raises(SystemExit, match="another input"):
        shards.main([
            "--gpus", "2", "--partition", "contiguous", "--input", str(inp), "--out", str(tmp_path / "mismatch.jsonl"),
            "--work", str(tmp_path / "w_mm"), "--python", dummy_python, "--", "run",
        ])
