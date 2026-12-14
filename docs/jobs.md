# Run on Hugging Face Jobs

This document tells how to run the pipeline on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs). The pipeline has four steps. The scripts are in `jobs/`.

| Script | Step | Hardware |
|---|---|---|
| `ror_data.sh` | 1. Get a ROR release from Zenodo and make the records folder | CPU |
| `index.sh` | 2. Encode the record texts with the retriever (the index) | GPU |
| `match.sh` | 3. Match a file of strings, on one GPU or on all the GPUs of the job | GPU |
| `evaluate.sh` | 4. Score answers against a labeled split | CPU |
| `pipeline.sh` | Steps 1 to 4 in one job | GPU |
| `verify.sh` | Steps 1 to 4 on the test splits, compared with the published results | GPU |
| `relabel.sh` | Asks the teacher model about the pairs of one shard ([The teacher](#the-teacher)) | GPU |
| `train.sh` | Runs pytest, trains the retriever and set model (`MODE=smoke`, `unseen` or `full`), and scores validation | GPU |
| `strict_accelerated.sh` | [Audit](training-5-fast.md#check-the-training-split), [train the fast matcher](training-5-fast.md) or merge five folds (`STEP=audit`, `fit`, `merge` or `replay`) | GPU for training, CPU for audit and merge |
| `institution_crossfit.sh` | [Find difficult training examples](institution-mining.md) | One GPU per fold |
| `institution_eval.sh` | Check validation and measure speed. With `FINAL_EVAL=1`, run the [four tests](institution-suite.md) | One GPU |
| `submit.sh` | Starts a step as a job. It runs on your computer | |

`lib.sh` holds the parts that the steps share. `fetch.py` downloads the inputs and checks them, `shards.py` runs match on several GPUs, and `check.py` compares outputs with the published files.

## What you need

- The `hf` command line, logged in (`hf auth login`), with an account that can run Jobs. Use a recent `hf` CLI with support for Jobs and buckets. The project environment pins an older version for the models.
- `HF_TOKEN` in the environment. The model and dataset are public. The job needs access to your output bucket. The script passes the token as a secret.
- A bucket for the outputs. Set `BUCKET` to your bucket name. The default is `adambuttrick/ror-set-point-matching-jobs`.

  ```
  hf buckets create <your user>/ror-set-point-matching-jobs --private
  export BUCKET=<your user>/ror-set-point-matching-jobs
  ```

## Run the fast matcher

Set `BUCKET` to a bucket you can write to. Run the commands from the project folder. To charge jobs to an organization, put `--namespace` and its name after the step name. We used `--namespace cometadata`.

```sh
hf cp strings.jsonl "hf://buckets/$BUCKET/inputs/strings.jsonl"
jobs/submit.sh match --flavor h200 --timeout 1h --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e FAST=/fast -e WORKERS=21 -e INPUT=/bucket/inputs/strings.jsonl \
    -e OUT=/bucket/runs/fast/answers.jsonl
```

Use `FAST` with `MODE=run`. During startup, `FastMatcher` streams record projections in chunks and `torch.cuda.max_memory_allocated()` measures 3.91 GiB resident, `5.05 GiB` cold startup peak, and `8.47 GiB` runtime peak on H200 at `--batch-tokens 65536` (`5.18 GiB` with `ROR_STAGE1_CHUNK=512` and `ROR_OVERLAP_STAGES=0`), or 2.70 GiB resident and `3.85 GiB` startup peak with `--quantize-index`. Fast jobs therefore run on 12 GB to 24 GB Ampere and newer GPUs such as `l4x1` and `l4x4` as well as `h200`.

Pass `--fast-cache /bucket/index/fast_index.safetensors` in `MATCH_ARGS` (or `-e FAST_CACHE=/bucket/index/fast_index.safetensors`) to save and reuse the 2.76 GiB pre-projected record index so warm runs skip E5 record encoding (`11.4` to `14.5 s` warm load vs `35` to `43 s` cold on H200). On sharded jobs (multiple GPUs or `PROCS_PER_GPU > 1`), `jobs/match.sh` validates or builds this fast index cache once via `ensure_fast_cache` before starting the shards. Because the loader hashes decompressed record bytes, `records.jsonl.gz` from `ror_data.sh` works alongside `train.jsonl` automatically. To run the fast matcher against a newer ROR release such as v2.15 or later, point `RECORDS` at that folder and set `-e ALLOW_NEW_RECORDS=1` (or add `--allow-new-records` to `MATCH_ARGS`). You can also pass `--batch-tokens`, `--batch-size`, `--dedup-cache`, `--quantize-index` or `--raw-fast-scores` in `MATCH_ARGS`. To score a labeled validation file, use `pipeline` with the same options and add `-e GOLD=<path>`.

Use a new `OUT` path for each input or model. To continue an interrupted job, use the original settings and output path.

## Check the fast matcher

```sh
jobs/submit.sh institution_eval --flavor h200 --timeout 25m --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e RUN=/bucket/runs/fast-check
```

The job checks the published weights and the training audit. It scores the 1,914 strings in the [unseen validation split](institution-replay.md#unseen-validation). The counts must match the saved training report. It then [measures speed](inference.md#speed-on-one-h200) three times on 20,000 distinct training strings. Read `validation.json` and `report.json` in the output folder. This command does not run the test splits.

See [phase 5](training-5-fast.md) to repeat training. Use the [test procedure](institution-suite.md#reproduction) only for a final evaluation.

## How a job is made

`jobs/submit.sh STEP [options of hf jobs run]` copies the code into a new folder. It starts `bash /code/jobs/STEP.sh` in a job with three volumes.

| Path in the job | Content | Access |
|---|---|---|
| `/code` | `src`, `jobs`, `tests`, `pyproject.toml`, `uv.lock`, `README.md` and `.python-version`. `hf jobs run` uploads them to the bucket `<your user>/jobs-artifacts` | Read |
| `/bucket` | The bucket for the outputs | Read and write |
| `/dataset` | The dataset `adambuttrick/ror-set-point-matching-train-validation-test` | Read |

The image is `ghcr.io/astral-sh/uv:0.12.1-python3.12-trixie` (`IMAGE` changes it). Each job has its own copy of the code. Thus a change to the code does not change a job that has started.

The original data, merge and scoring steps use the Python in the image. The steps on a GPU first make the project's environment with `uv sync --locked --extra gpu`. This takes 40 to 60 seconds. They stop when flash-attn does not import, because the set model would then run 5.6 times slower.

Set the options with environment variables (`-e NAME=value`). All steps share these settings.

| Variable | Default | Content |
|---|---|---|
| `ROR_VERSION` | `v2.14` | The ROR release, for example `v2.15`. `latest` is the newest release on Zenodo |
| `RECORDS` | `/bucket/records/$ROR_VERSION` | The records folder |
| `DOWNLOADS` | `/bucket/downloads` | The ROR zip and `institutions.jsonl.gz` |
| `INSTITUTIONS` | `$DOWNLOADS/institutions.jsonl.gz` | The institutions file of openalex-affiliation-matcher v3.0.0. Step 1 makes `openalex_to_ror.json` (OpenAlex institution IDs to ROR IDs) from it |
| `RETRIEVER` | `adambuttrick/ror-set-point-retriever-e5-base` | A retriever folder or Hub repository |
| `SET_MODEL` | `adambuttrick/ror-set-point-set-model-mmbert-base-mask` | A set-model folder or Hub repository |
| `VECTORS` | `/bucket/index/<name of RECORDS>/<name of RETRIEVER>.pt` | The index |

Each step writes its output to the bucket.

```
downloads/v2.14-2026-10-06-ror-data.zip
downloads/institutions.jsonl.gz
records/v2.14/                                  records.jsonl.gz, withdrawn.json, openalex_to_ror.json, manifest.json
index/v2.14/ror-set-point-retriever-e5-base.pt
runs/<name>/                                    answers, candidates and scores
```

## Step 1: the records folder

Step 1 also works with the fast matcher. Its compressed `records.jsonl.gz` matches v2.14 `train.jsonl` automatically through decompressed content hashing, and newer releases such as v2.15 or later work with `--allow-new-records`. Step 2 builds the retriever-only index for the full matcher.

```
jobs/submit.sh ror_data --flavor cpu-basic --timeout 30m
```

The step finds the release on Zenodo, downloads its zip, and checks the md5 that Zenodo gives. For v2.14, it also checks the sha256 of the JSON file ([phase 1](training-1-data.md#inputs)). It downloads `institutions.jsonl.gz` and checks its sha256. Then it runs `ror_set_point.training.data.records`, and copies the folder to `RECORDS`. `manifest.json` is copied last, so a folder with a manifest is complete.

For v2.14, the step also compares the folder with `data/ror_records` of the dataset (`CHECK=1`). The rows of the 143,284 records and the two maps must be equal. The step does nothing when `RECORDS/manifest.json` exists. `FORCE=1` makes the folder again.

For a newer release, give `-e ROR_VERSION=v2.15` or `-e ROR_VERSION=latest`. `latest` is resolved to a version when the job starts, and the folder gets the name of that version. Use the same `ROR_VERSION` in the next steps. The released models trained on v2.14. With a newer release, the lexical index reads the names of the new records. The retriever and the set model read their texts.

## Step 2: the index

```
jobs/submit.sh index --flavor l4x1 --timeout 30m
```

The step runs `python -m ror_set_point.inference.retriever --records ... --record-vectors ...` with no `--queries`. It encodes the 143,284 record texts and writes `VECTORS` (210 MB). The file holds the name of the retriever, a sha256 of its weights and the sha256 of the records file. When they are the same, the step reads the file and does not encode the records again. Thus the step is fast when the index exists.

`match` makes the index too, when `VECTORS` does not exist. Thus step 2 is necessary only when you want the index before you match.

## Step 3: match

Upload the file to the bucket and start the matching job.

```
hf cp strings.jsonl hf://buckets/$BUCKET/inputs/strings.jsonl
jobs/submit.sh match --flavor h200 --timeout 3h \
    -e INPUT=/bucket/inputs/strings.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
```

When the job finishes, download the answers.

```
hf cp hf://buckets/$BUCKET/runs/my-run/answers.jsonl answers.jsonl
```

The input can also be in a dataset repository. Mount it with `-v hf://datasets/<org>/<name>:/input`, and give `-e INPUT=/input/<file>`.

| Variable | Default | Content |
|---|---|---|
| `INPUT` | | JSON Lines (`.jsonl` or `.jsonl.gz`, fields `id` and `text`), or `.txt` with one string on each line |
| `OUT` | | The answers. JSON Lines, not gzip |
| `MODE` | `run` | `run`, `candidates` or `answer` ([inference.md](inference.md#match-in-two-steps)) |
| `WORKERS` | The vCPUs for each match process, minus 1 | Processes for the lexical index, per match process |
| `PROCS_PER_GPU` | `1` | Match processes to run concurrently on each GPU via `jobs/shards.py --procs-per-gpu` |
| `FAST` | | Path to a fast model folder such as `/fast` (use with `MODE=run` only) |
| `FAST_CACHE` | `$WORK/fast_index.safetensors` on sharded fast runs | Optional path for the pre-projected fast index cache |
| `ALLOW_NEW_RECORDS` | `0` | Set `1` to pass `--allow-new-records` when `RECORDS` uses a newer ROR release than the fast bundle |
| `PARTITION` | `hash` | Sharded routing mode for `jobs/shards.py` (`hash` or `contiguous`) |
| `MATCH_ARGS` | | Other options of match, for example `--text-field affiliation --chunk-size 50000 --dedup-cache 200000` or `--fast-cache /bucket/index/fast_index.safetensors --quantize-index` |

The step uses the vCPUs of the job's cgroup, not `nproc`. On an h200 job, `nproc` gives the 224 CPUs of the host.

### When a job stops

`match.sh` always gives `--resume` to match. match writes the rows of each chunk (100,000 rows) to `OUT`, and syncs the file. The rows that are synced stay in the bucket when the job stops, also at the timeout. Thus the same command again continues `OUT` from the next row of the input.

`--attempts N` of `hf jobs run` starts the job again when it fails, up to N times in all. Each attempt continues `OUT`. A timeout ends the job with no other attempt. Thus give a `--timeout` that is longer than the run, and `--attempts 3` for other stops. When the timeout ends a job, give the same command again.

For example, if the job writes 14,000 rows before a timeout, increase `--timeout` and submit the command again. The job continues from row 14,001.

### Several GPUs

On a machine with several GPUs, or when `PROCS_PER_GPU` is greater than `1`, `match.sh` uses `jobs/shards.py` (`--gpus` and `--procs-per-gpu`) to start `GPUS * PROCS_PER_GPU` concurrent processes.

1. The full matcher checks its retriever index once. In fast mode, `jobs/match.sh` validates or builds the `--fast-cache` pre-projected record index once via `ensure_fast_cache` before starting the shards so each process loads the cached tensors instead of repeating E5 record encoding.
2. By default (`PARTITION=hash`, `jobs/shards.py --partition hash`), the script streams the input in one pass and routes each row by `crc32(text) % total_parts`. Identical strings land on the same shard and share its `--dedup-cache` (default `200000` distinct strings across chunks, `0` turns it off). It writes `OUT.parts/order.bin` so the join restores the original input row order. Set `PARTITION=contiguous` (or `--partition contiguous` on `jobs/shards.py`) to split consecutive rows instead (byte-balanced on line boundaries for uncompressed JSONL). A `.txt` input becomes JSON Lines rows with the line number as `id`, as match gives it.
3. Each process pins its target GPU from `CUDA_VISIBLE_DEVICES` (`part_idx // procs_per_gpu`), divides the cgroup vCPU budget and `RAYON_NUM_THREADS` across all concurrent processes, and writes `OUT.parts/part-i.jsonl` with `--resume`.
4. When all parts finish, `jobs/shards.py` joins them into `OUT` in exact input order and removes `OUT.parts`.

On high-memory GPUs such as H200, where each fast process holds `3.91 GiB` resident VRAM, setting `PROCS_PER_GPU=2` overlaps Python JSONL chunk I/O across two processes on the same GPU. On `100,000` distinct strings with `--dedup-cache 0`, `PROCS_PER_GPU=2` finished active chunk matching in `25.0` to `26.1 s` (`3,831` rows per second across the slower shard, `+16%` over `PROCS_PER_GPU=1` at `30.3 s` or `3,302` rows per second, with `0` output differences across all `100,000` rows, while `PROCS_PER_GPU=3` plateaued at `26.1 s` where H200 compute saturates). Because splitting shards, loading two processes, and joining outputs add fixed startup work, keep `PROCS_PER_GPU=1` for small files and use `PROCS_PER_GPU=2` on multi-million-row H200 runs.

`OUT.parts/plan.json` records the input path, total rows, partition mode, per-part row counts, and `gpus` and `procs_per_gpu` when `procs_per_gpu` exceeds `1`. When a job ends just after the join, the bucket can keep some files of `OUT.parts`. Parts with no plan are removed when a run starts, and `OUT.parts` is removed when `OUT` is complete.

If a process fails, the others continue. Resume with the same `--gpus`, `--procs-per-gpu`, and `--partition` settings. To change any of those settings, start a new job with a different output path.

The full matcher processed 40,000 strings in 199 seconds on four NVIDIA L4 GPUs (`l4x4`), including loading. Scores can vary slightly [across GPUs](#compare-results-across-gpus).

## Step 4: score

```
jobs/submit.sh evaluate --flavor cpu-basic --timeout 30m \
    -e GOLD=/dataset/data/affiliations/test.jsonl -e ANSWERS=/bucket/runs/my-run/affiliations_test.jsonl
```

The step runs `ror_set_point.evaluation.score` ([evaluation.md](evaluation.md#score-answer-files)) and writes the Markdown next to the answers (`<answers>.scores.md`). `REFERENCE` adds other answers of the same strings, and compares the two with the exact McNemar test. `EXCLUDE_EQUAL_TO` passes space-separated training files to `--exclude-equal-to` (left unset in `verify.sh` by default so reproducibility checks cover the full split, and validated up front if set). `SCORE_ARGS` gives more options, for example `--bootstrap 2000`.

## All steps in one job

```
jobs/submit.sh pipeline --flavor h200 --timeout 3h --attempts 3 \
    -e INPUT=/bucket/inputs/strings.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
```

The full pipeline runs steps 1, 2 and 3. The fast pipeline starts at step 3. Both run step 4 when you set `GOLD`. A step whose output exists is skipped or continued. Thus the same command again, or another attempt, continues the job.

## The teacher

`relabel.sh` asks the teacher model the question of phase 1 about each (string, ROR record) pair of one shard ([phase 1, step 4](training-1-data.md#step-4-ask-the-teacher)). The teacher is StartLux-Decision v1.1 27B Instant, at revision `32e7d35`. The job serves it with vLLM 0.31.0 and `startlux-decide` (commit `a99977d`), in an environment of its own. Each job needs one H200.

Use 8 jobs for the calibration pairs and 24 jobs for the teacher pairs.

```
SHARDS=8 jobs/submit.sh relabel --flavor h200 --timeout 2h --detach \
    -e STAGE2=/set_model/training_data/stage2.jsonl.gz \
    -v hf://adambuttrick/ror-set-point-set-model-mmbert-base-openalex-jev-distill:/set_model
SHARDS=24 jobs/submit.sh relabel --flavor h200 --timeout 4h --detach
```

With `SHARDS=N`, `submit.sh` starts N jobs, and gives `-e SHARD=i -e SHARDS=N` to job i. It needs `--detach`.

| Variable | Default | Content |
|---|---|---|
| `SHARD`, `SHARDS` | | The shard of the job, from 0 to `SHARDS` - 1 |
| `TEACHER` | `/dataset/data/teacher_judgments` | A `teacher_judgments` folder. The pairs are its judgments. The pairs of this config are the pairs of [phase 1, step 2](training-1-data.md#step-2-make-the-teacher-pairs), in the same order |
| `STAGE2` | | Stage 2 rows of the set model. The pairs are their candidates, with labels and folds. They replace `TEACHER` |
| `OUT` | `/bucket/runs/relabel/teacher`, or `/bucket/runs/relabel/stage2` with `STAGE2` | The folder of the run |
| `QUESTION` | `questions/v1.2.txt` of the code | The question |
| `CONCURRENCY` | 256 | The requests at a time |

Each job writes its files in `OUT/shard-II-of-NN/`. Read `requests.json` for counts, `scores.jsonl` for scores and `summary.json` for speed and errors. See `logs/` for details. The job stops when the server does not use the prompt attention of the `startlux-decide` plugin. When pairs have no p after the score step, the job does the step again, up to 3 times. A new job of the same shard continues the same `scores.jsonl`.

A job takes about 6 minutes to install vLLM, download the model and start the server. Then it answers 24 pairs each second, with about 514 tokens in each request. One of 24 shards of the teacher pairs (about 157,000 pairs) takes about 1.9 hours and costs about $9.50. One of 8 shards of the calibration pairs (about 77,000 pairs) takes about 1 hour.

When all jobs are complete, copy the `scores.jsonl` files of the two runs from the bucket (`hf buckets sync`). Then do parts 3 and 4 of [phase 1, step 4](training-1-data.md#step-4-ask-the-teacher) on a CPU.

## Check the pipeline

```
jobs/submit.sh verify --flavor h200 --timeout 1h -e RUN=/bucket/runs/verify-h200 \
    -v hf://adambuttrick/ror-set-point-set-model-mmbert-base-mask:/set_model
```

`verify.sh` checks the standard full matcher on the three test splits excluded from training. It builds the v2.14 records folder, compares it with the dataset and makes the index. For the strict split, use [the fast matcher check](#check-the-fast-matcher).

1. `match candidates`. The candidate lists are compared with `evaluation/candidates/` of the set model's repository.
2. `match run`. The answers are compared with `evaluation/predictions/` of that repository.
3. The scores of the answers, against the gold links, with the published answers as the reference.

`RUN/summary.md` holds the results. Use the check after a change to the code, the image or the versions of the packages.

### Compare results across GPUs

Use an H200 to reproduce the published results. The GPU type and batch size can change the retriever scores slightly. Records with similar scores can then change places near rank 32. This can change the candidate list and the order the set model reads it. Check both candidate lists and final answers when comparing GPUs. See [inference](inference.md#match-in-two-steps) for details.

## Times and costs

Use these figures to estimate the cost of the standard full matcher. They use job times and prices from October and November 2026. Check `hf jobs hardware` for current prices. For the fast matcher, see [speed on one H200](inference.md#speed-on-one-h200).

| Job | Flavor | Running time | Cost |
|---|---|---:|---:|
| `ror_data`, v2.14, with the comparison | `cpu-basic` | 42 s | < $0.01 |
| `ror_data`, v2.15 (145,275 records) | `cpu-basic` | 62 s | < $0.01 |
| `index`, v2.15 | `l4x1` | 135 s | $0.03 |
| `verify` | `h200` | 490 s | $0.68 |
| `verify` | `l4x4` | 706 s | $0.75 |
| `verify` | `l4x1` | 1,121 s | $0.25 |
| `pipeline`, 40,000 strings, in two jobs | `l4x1` | 296 s + 584 s | $0.20 |

Setup time and scoring speed vary by GPU.

| Part | `h200` | `l4x1` |
|---|---:|---:|
| `uv sync --locked --extra gpu` | 41 s | 48 s |
| Index of 143,284 records, with loading | 39 s | 71 s |
| Loading of match run with the index (lexical index, retriever, set model) | about 35 s | about 32 s |
| Set model | 602 strings each second | 66 strings each second |
| Cost of the set model for 1 million strings | $2.31 | $3.37 |

In these measurements, the H200 had the lowest cost per string for large files. For a few thousand strings, setup and loading can make `l4x1` cheaper for the full matcher.

## Watch the jobs

| Command | Effect |
|---|---|
| `hf jobs ps` | The running jobs (`-a` also gives the jobs that ended) |
| `hf jobs logs JOB_ID` | The log. `-f` follows it |
| `hf jobs inspect JOB_ID` | The settings, the stage and the times |
| `hf jobs cancel JOB_ID` | Stops the job |
| `hf buckets ls <bucket> -R` | The files in the bucket |

`submit.sh` follows the log until the job ends, and `--detach` returns at once. The log that `hf jobs run` follows can miss the last lines of a job, and it shows only the first attempt. On a slow network, it can stop with an error while the job goes on. `hf jobs logs` gives the full log of the last attempt, and `hf jobs inspect` gives the stage.

## Notes

- Zenodo can be slow. `fetch.py` tries each download 6 times. The zip stays in `DOWNLOADS`, so the next job does not download it again.
- Two jobs can write to the same bucket at the same time, but not to the same `OUT`.
- The copies of the code stay in the bucket `<your user>/jobs-artifacts`. Remove copies you no longer need.
- `BUCKET`, `DATASET` and `IMAGE` in the environment of `submit.sh` change the bucket, the dataset and the image.
