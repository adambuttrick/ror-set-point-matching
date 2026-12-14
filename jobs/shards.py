"""Run match on one or more GPUs, with one or more processes per GPU, each on a part of the input.

    python jobs/shards.py --gpus 8 --input strings.jsonl --out answers.jsonl --work /tmp/work -- run --records ...

By default (--partition hash), rows are streamed in a single pass and routed by crc32(text) % total_parts (where
total_parts = --gpus * --procs-per-gpu) so identical strings stay on one worker and share its deduplication cache,
while OUT.parts/order.bin restores exact input row order on join. --partition contiguous splits consecutive rows
(byte-balanced on line boundaries for uncompressed JSONL). Process i runs
`python -m ror_set_point.inference.match MODE --input part-i --out OUT.parts/part-i.jsonl --resume ...` with
CUDA_VISIBLE_DEVICES honoring any existing device mask. When all parts are complete, they are joined into --out in input
order and OUT.parts is removed.
"""
import argparse
import contextlib
import gzip
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import zlib


def lines(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        yield from f


def gpu_devices(n_gpus, env=None):
    """Resolve per-worker CUDA_VISIBLE_DEVICES values, honoring an existing device list when set."""
    if n_gpus < 1:
        raise SystemExit(f"--gpus must be at least 1 (got {n_gpus})")
    environ = os.environ if env is None else env
    raw = environ.get("CUDA_VISIBLE_DEVICES", "")
    visible = [x.strip() for x in raw.split(",") if x.strip()]
    if visible:
        if len(visible) < n_gpus:
            raise SystemExit(f"--gpus {n_gpus} exceeds visible CUDA devices ({len(visible)}): {raw!r}")
        return visible[:n_gpus]
    return [str(i) for i in range(n_gpus)]


def _order_width(n_parts):
    if n_parts <= 256:
        return 1
    if n_parts <= 65536:
        return 2
    return 4


def _write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(payload, fp)
    os.replace(tmp, path)


def _clear_dir(path):
    for name in os.listdir(path):
        entry = os.path.join(path, name)
        if os.path.isdir(entry) and not os.path.islink(entry):
            shutil.rmtree(entry)
        else:
            os.remove(entry)


def cut_hash(path, n_parts, work, order_path, text_field, id_field):
    """Stream path once into hash-partitioned shard inputs and write part order for exact restoration."""
    paths = [os.path.join(work, f"part-{i:02d}.jsonl") for i in range(n_parts)]
    is_txt = path.endswith((".txt", ".txt.gz"))
    part_counts = [0] * n_parts
    width = _order_width(n_parts)
    order_tmp = order_path + ".tmp"
    buf = bytearray()
    n = 0
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "w", encoding="utf-8")) for p in paths]
        order_fp = stack.enter_context(open(order_tmp, "wb"))
        for k, line in enumerate(lines(path)):
            if is_txt:
                text = line.rstrip("\r\n")
                out_line = json.dumps({id_field: str(k), text_field: text}, ensure_ascii=False) + "\n"
            else:
                text = json.loads(line)[text_field]
                out_line = line if line.endswith("\n") else line + "\n"
            part = zlib.crc32(text.encode("utf-8")) % n_parts
            files[part].write(out_line)
            part_counts[part] += 1
            n += 1
            if width == 1:
                buf.append(part)
            else:
                buf.extend(part.to_bytes(width, "little"))
            if len(buf) >= 65536:
                order_fp.write(buf)
                buf.clear()
        if buf:
            order_fp.write(buf)
    os.replace(order_tmp, order_path)
    print(f"{n} rows in {n_parts} parts (hash): {part_counts}", file=sys.stderr)
    return paths, n, part_counts


def cut_contiguous_bytes(path, n_parts, work):
    """Split an uncompressed JSONL file into byte-balanced contiguous shards on line boundaries in one pass."""
    paths = [os.path.join(work, f"part-{i:02d}.jsonl") for i in range(n_parts)]
    size = os.path.getsize(path)
    part_counts = [0] * n_parts
    if size == 0:
        for p in paths:
            open(p, "wb").close()
        print(f"0 rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
        return paths, 0, part_counts

    with open(path, "rb") as f:
        offsets = [0]
        for i in range(1, n_parts):
            pos = size * i // n_parts
            if pos <= offsets[-1]:
                offsets.append(offsets[-1])
            else:
                f.seek(pos - 1)
                f.readline()
                offsets.append(f.tell())
        offsets.append(size)
        f.seek(0)
        for i in range(n_parts):
            remaining = offsets[i + 1] - offsets[i]
            rows = 0
            saw_any = False
            last = 0
            with open(paths[i], "wb") as out:
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    rows += chunk.count(b"\n")
                    saw_any = True
                    last = chunk[-1]
                    remaining -= len(chunk)
                if saw_any and last != ord("\n"):
                    out.write(b"\n")
                    rows += 1
            part_counts[i] = rows
    n = sum(part_counts)
    print(f"{n} rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
    return paths, n, part_counts


def cut_contiguous_rows(path, n_parts, work, text_field, id_field):
    """Split input into consecutive equal-row shards (used for .txt, .gz, or legacy plans)."""
    n = sum(1 for _ in lines(path))
    bounds = [n * i // n_parts for i in range(n_parts + 1)]
    part_counts = [b - a for a, b in zip(bounds, bounds[1:])]
    paths = [os.path.join(work, f"part-{i:02d}.jsonl") for i in range(n_parts)]
    is_txt = path.endswith((".txt", ".txt.gz"))
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "w", encoding="utf-8")) for p in paths]
        part = 0
        for k, line in enumerate(lines(path)):
            while k >= bounds[part + 1]:
                part += 1
            if is_txt:
                line = json.dumps({id_field: str(k), text_field: line.rstrip("\r\n")}, ensure_ascii=False) + "\n"
            elif not line.endswith("\n"):
                line = line + "\n"
            files[part].write(line)
    print(f"{n} rows in {n_parts} parts (contiguous): {part_counts}", file=sys.stderr)
    return paths, n, part_counts


def cut_contiguous(path, n_parts, work, text_field, id_field, *, legacy=False):
    is_txt = path.endswith((".txt", ".txt.gz"))
    if not legacy and not is_txt and not path.endswith(".gz"):
        return cut_contiguous_bytes(path, n_parts, work)
    return cut_contiguous_rows(path, n_parts, work, text_field, id_field)


def join_hash(outs, order_path, tmp_out, n_parts, n):
    """Reassemble hash-partitioned shard outputs in exact original input order."""
    width = _order_width(n_parts)
    chunk_bytes = 65536 * width
    fmt = "<H" if width == 2 else "<I"
    written = 0
    with contextlib.ExitStack() as stack:
        readers = [stack.enter_context(open(p, "rb")) for p in outs]
        order_fp = stack.enter_context(open(order_path, "rb"))
        w = stack.enter_context(open(tmp_out, "wb"))
        while chunk := order_fp.read(chunk_bytes):
            parts_iter = chunk if width == 1 else (p for (p,) in struct.iter_unpack(fmt, chunk))
            for part in parts_iter:
                line = readers[part].readline()
                if not line:
                    raise SystemExit(f"shard {part} ended early while joining {tmp_out}")
                if not line.endswith(b"\n"):
                    line += b"\n"
                w.write(line)
                written += 1
        for i, r in enumerate(readers):
            if r.readline():
                raise SystemExit(f"shard {i} has extra rows while joining {tmp_out}")
    if written != n:
        raise SystemExit(f"order.bin had {written} entries, expected {n}")


def join_contiguous(outs, tmp_out, part_counts):
    """Concatenate contiguous shard outputs while verifying per-shard row counts."""
    with open(tmp_out, "wb") as w:
        for i, (out, expected) in enumerate(zip(outs, part_counts)):
            part_written = 0
            saw_any = False
            last = 0
            with open(out, "rb") as r:
                while chunk := r.read(1 << 20):
                    w.write(chunk)
                    part_written += chunk.count(b"\n")
                    saw_any = True
                    last = chunk[-1]
            if saw_any and last != ord("\n"):
                w.write(b"\n")
                part_written += 1
            if part_written != expected:
                raise SystemExit(f"shard {i} wrote {part_written} rows, expected {expected}")


def _can_reuse_work(existing_plan, work_plan_path, inputs, order_path, n_parts, partition, text_field, id_field):
    if existing_plan is None or "part_rows" not in existing_plan:
        return False
    if len(existing_plan["part_rows"]) != n_parts or not os.path.exists(work_plan_path):
        return False
    try:
        with open(work_plan_path, encoding="utf-8") as fp:
            work_plan = json.load(fp)
    except (OSError, ValueError):
        return False
    expected_work = dict(existing_plan, text_field=text_field, id_field=id_field)
    if work_plan != expected_work or not all(os.path.exists(p) for p in inputs):
        return False
    if partition == "hash":
        expected_bytes = existing_plan["rows"] * _order_width(n_parts)
        if not os.path.exists(order_path) or os.path.getsize(order_path) != expected_bytes:
            return False
    return True


def relay(proc, tag):
    for line in proc.stdout:
        sys.stderr.write(f"[{tag}] {line}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--procs-per-gpu", type=int, default=1,
                    help="worker processes to run on each GPU")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="a local folder for the parts of the input")
    ap.add_argument("--partition", choices=("hash", "contiguous"), default="hash",
                    help="how to assign input rows to GPUs")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("match_args", nargs=argparse.REMAINDER, help="-- MODE and the other options of match")
    a = ap.parse_args(argv)
    args = a.match_args[1:] if a.match_args[:1] == ["--"] else a.match_args
    fields = argparse.ArgumentParser(add_help=False)
    fields.add_argument("--text-field", default="text")
    fields.add_argument("--id-field", default="id")
    f, _ = fields.parse_known_args(args)
    if a.procs_per_gpu < 1:
        raise SystemExit(f"--procs-per-gpu must be at least 1 (got {a.procs_per_gpu})")
    if a.out.endswith(".gz"):
        raise SystemExit("--out must not be gzip (the parts use --resume)")
    base_devices = gpu_devices(a.gpus)
    total_parts = a.gpus * a.procs_per_gpu
    devices = [base_devices[i // a.procs_per_gpu] for i in range(total_parts)]

    parts_dir = a.out + ".parts"
    if os.path.exists(a.out):
        n = sum(1 for _ in lines(a.input))
        done = sum(1 for _ in lines(a.out))
        if done != n:
            raise SystemExit(f"{a.out} has {done} of {n} rows (from a run with one process?): continue it with one "
                             f"GPU, or remove it")
        print(f"{a.out} is complete: nothing to do", file=sys.stderr)
        shutil.rmtree(parts_dir, ignore_errors=True)
        return

    # A bucket can keep parts after they were removed, when the job ends at once. Parts with no plan are such parts,
    # or parts of a run that stopped before its plan: they are removed.
    os.makedirs(parts_dir, exist_ok=True)
    plan_path = os.path.join(parts_dir, "plan.json")
    order_path = os.path.join(parts_dir, "order.bin")
    work_plan_path = os.path.join(a.work, "plan.json")
    abs_input = os.path.abspath(a.input)

    existing_plan = None
    if os.path.exists(plan_path):
        with open(plan_path, encoding="utf-8") as fp:
            existing_plan = json.load(fp)
        if (existing_plan.get("input") != abs_input
                or existing_plan.get("parts") != total_parts
                or existing_plan.get("partition", "contiguous") != a.partition
                or existing_plan.get("procs_per_gpu", 1) != a.procs_per_gpu):
            raise SystemExit(
                f"{parts_dir} was made for another input, partition mode, or number of parts: remove it, "
                f"or use the same --gpus, --procs-per-gpu and --partition"
            )
    else:
        _clear_dir(parts_dir)

    inputs = [os.path.join(a.work, f"part-{i:02d}.jsonl") for i in range(total_parts)]
    if _can_reuse_work(existing_plan, work_plan_path, inputs, order_path, total_parts, a.partition,
                       f.text_field, f.id_field):
        n = existing_plan["rows"]
        part_counts = existing_plan["part_rows"]
    else:
        os.makedirs(a.work, exist_ok=True)
        if a.partition == "hash":
            inputs, n, part_counts = cut_hash(a.input, total_parts, a.work, order_path, f.text_field, f.id_field)
        else:
            legacy = existing_plan is not None and "part_rows" not in existing_plan
            inputs, n, part_counts = cut_contiguous(
                a.input, total_parts, a.work, f.text_field, f.id_field, legacy=legacy
            )
        if existing_plan is not None:
            if (existing_plan.get("rows") != n
                    or ("part_rows" in existing_plan and existing_plan["part_rows"] != part_counts)):
                raise SystemExit(f"{parts_dir} plan does not match {a.input}: remove {parts_dir} to restart")
        if n == 0:
            tmp_out = a.out + ".tmp"
            open(tmp_out, "wb").close()
            os.replace(tmp_out, a.out)
            shutil.rmtree(parts_dir, ignore_errors=True)
            print(f"{a.out}: 0 rows", file=sys.stderr)
            return
        want = {
            "input": abs_input, "rows": n, "parts": total_parts, "partition": a.partition,
            "part_rows": part_counts, "text_field": f.text_field, "id_field": f.id_field,
        }
        if a.procs_per_gpu > 1:
            want["gpus"] = a.gpus
            want["procs_per_gpu"] = a.procs_per_gpu
        _write_json_atomic(work_plan_path, want)
        if existing_plan is None:
            _write_json_atomic(plan_path, want)

    outs = [os.path.join(parts_dir, f"part-{i:02d}.jsonl") for i in range(total_parts)]
    launched, threads = [], []
    for i, (inp, out, count) in enumerate(zip(inputs, outs, part_counts)):
        if count == 0:
            open(out, "wb").close()
            continue
        cmd = [a.python, "-m", "ror_set_point.inference.match", *args, "--input", inp, "--out", out, "--resume"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[i])
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tag = f"gpu {i // a.procs_per_gpu}.{i % a.procs_per_gpu}" if a.procs_per_gpu > 1 else f"gpu {i}"
        t = threading.Thread(target=relay, args=(p, tag), daemon=True)
        t.start()
        launched.append((i, p))
        threads.append(t)
    codes = [p.wait() for _, p in launched]
    for t in threads:
        t.join()
    if any(codes):
        failed = [i for (i, _), c in zip(launched, codes) if c]
        raise SystemExit(f"match failed on GPUs {failed} (exit codes {codes})")

    tmp_out = a.out + ".tmp"
    if a.partition == "hash":
        join_hash(outs, order_path, tmp_out, total_parts, n)
    else:
        join_contiguous(outs, tmp_out, part_counts)
    os.replace(tmp_out, a.out)
    shutil.rmtree(parts_dir)
    print(f"{a.out}: {n} rows", file=sys.stderr)


if __name__ == "__main__":
    main()
