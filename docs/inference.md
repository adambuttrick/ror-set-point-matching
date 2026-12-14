# Inference

This document tells how to match affiliation strings to ROR records with the trained models. The code is in `src/ror_set_point/inference/`.

| Module | Content |
|---|---|
| `lexical.py` | Finds records whose names or acronyms occur in the string |
| `lexical_gpu.py` | Runs bit-identical lexical candidate screening on CUDA or CPU tensors |
| `retriever.py` | Finds records with the highest dot product. Use its command line to search or to build record vectors |
| `set_model.py` | Estimates the probability of a match for each candidate |
| `match.py` | The full matcher and the command line for both matchers |
| `fast.py` | The fast matcher and the checks for its model files |
| `interaction.py` | The scorer that ranks candidates with vectors from the retriever |
| `reviewer.py` | The set model that scores a short list |
| `benefit.py` | The rule that selects four or eight candidates |
| `bench.py` | Measures the speed of the set model, and compares its scores with the padded way |

## Fast matcher

Use [ror-set-point-fast](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) for large files on a GPU. Install the `gpu` extra on Linux with CUDA. Put one affiliation per line in `strings.txt`.

```sh
uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
    --include "data/ror_records/*" --local-dir dataset
uv run hf download adambuttrick/ror-set-point-matching-fast --local-dir fast \
    --exclude "training_data/*" "evaluation/*"
uv run python -m ror_set_point.inference.match run --fast fast \
    --records dataset/data/ror_records --fast-cache fast_index.safetensors \
    --input strings.txt --out answers.jsonl --workers 21
```

Keep all the model files in the same folder structure. The loader checks their SHA-256 hashes and hashes the decompressed bytes of the records file. A compressed `records.jsonl.gz` from `jobs/ror_data.sh` matches `train.jsonl` automatically when the records are identical. To run the fast matcher against a newer ROR release such as v2.15 or later, pass `--allow-new-records`.

The fast matcher uses the retriever and set model from the strict institution split. During startup, `FastMatcher` streams record projections in chunks in a single E5 pass without keeping unprojected layer-8 states in memory. Pass `--fast-cache fast_index.safetensors` to save the 2.76 GiB pre-projected record index so warm runs skip E5 record encoding. The scorer reuses the query vectors from retrieval and compares individual tokens in each string and record.

The matcher selects the top four candidates if the second-highest score is below 0.1. Otherwise, it selects the top eight. It adds any other candidate with a score of at least 0.5. It shuffles this list before the reviewer reads it with the string. By default, `FastMatcher` applies an exact decision-preserving monotone Platt shift (`a = 1.0`, `b = 0.25055`) that maps the 0.4377 reviewer cutoff to `p >= 0.5` without changing any binary match decision. Pass `--raw-fast-scores` to emit the unshifted reviewer sigmoids at the 0.4377 cutoff. Routers using the v2 schema (`review-benefit-v2`) can also store full out-of-fold Platt parameters `(a, b)`.

The output has the same fields as the full matcher. Because the default v1 bundle shifts the cutoff without re-fitting the slope, do not use default v1 values of `p` as out-of-fold calibrated probabilities. An empty list means no candidate passed the cutoff.

Use `--fast` only with `run`. Omit `--retriever`, `--set-model` and `--record-vectors`, and keep the default `--k`, `--lexical-k`, `--cap` and `--seed`. Batch flags (`--batch-tokens` and `--batch-size`), `--chunk-size`, `--workers`, `--dedup-cache`, `--fp8` and the input field names all work with `--fast`. Use a new output file if you change models.

| Option | Effect |
|---|---|
| `--fast-cache PATH` | Save or load the 2.76 GiB pre-projected record index (`1.56 GiB` with `--quantize-index`) so warm runs skip E5 record encoding (`--fast` only) |
| `--quantize-index` | Store record token vectors and projected tokens in symmetric int8, reducing resident GPU memory to 2.70 GiB (`3.85 GiB` startup peak) while matching the `1,564` exact, `2,876` TP (`2,875` standalone single-pass), and `97` FP unseen-validation counts (`--fast` only) |
| `--allow-new-records` | Allow a records folder whose decompressed hash differs from the fast model's registry, such as ROR v2.15 or later (`--fast` only) |
| `--raw-fast-scores` | Emit unshifted reviewer sigmoids at the 0.4377 cutoff instead of the default `p >= 0.5` shift (`--fast` only) |
| `--fp8` | Experimental dynamic rowwise FP8 for encoder linear layers on Hopper SM90+ GPUs (slower than default `bf16` on 768-wide `mmBERT-base` and 2 exact-match hits lower on unseen validation) |
| `--dedup-cache N` | Cache up to `N` distinct strings across chunks in a bounded LRU cache (default `200000`, `0` turns it off) |
| `--batch-tokens N` | Token limit per packed batch on CUDA with `flash-attn` (default `65536`, supported in full and fast modes) |
| `--batch-size N` | Strings per padded batch on CPU, MPS or non-ModernBERT encoders (default `32`, supported in full and fast modes) |

### Python example

Fork the lexical worker pool before loading CUDA models, and keep one matcher and one worker pool for all input batches. Pass `fast_cache` to reuse the pre-projected record index across runs. When you call `matcher.match` on CUDA without a worker pool and with `workers=1`, `FastMatcher` automatically uses `GpuLexicalScreener` (`73.6 MiB` VRAM, bit-identical to `LexicalIndex.top_indices`), which raised single-process 10,000-string throughput on an H200 from `846` to `1,810` strings per second (`2.14×`).

| Environment variable | Default | Effect |
|---|---|---|
| `ROR_OVERLAP_STAGES` | `1` | Overlap Stage 1 scoring on a dedicated CUDA stream with Stage 2 shortlist review when matching more than `5,120` distinct strings. Set `0` to run stages serially |
| `ROR_STAGE1_CHUNK` | auto | Stage 1 feature and scorer batch size (`4096` with at least `24 GiB` free CUDA memory, `2048` with at least `12 GiB`, `512` otherwise; halved to `2048` and `1024` when `query_tokens` or `record_tokens` exceeds `48`) |
| `ROR_GPU_LEXICAL` | `auto` | Use `GpuLexicalScreener` on CUDA when no CPU worker pool is active. Set `1` to force GPU lexical screening or `0` to force CPU lexical screening |
| `ROR_E5_PACKED` | `0` | Set `1` to encode E5 passages and queries with unpadded FlashAttention-2 (`18.5 s` vs `42.6 s` cold 143,284-record index build on H200; shifts `2` boundary exact hits on unseen validation relative to frozen padded fp16 checkpoints) |

```python
from ror_set_point.common.records import load_records
from ror_set_point.inference.fast import FastMatcher
from ror_set_point.inference.lexical import LexicalIndex

rows = load_records("dataset/data/ror_records")
lexical = LexicalIndex(rows)
with lexical.pool(21) as pool:
    matcher = FastMatcher(
        "dataset/data/ror_records",
        "fast",
        device="cuda",
        fast_cache="fast_index.safetensors",
        lexical=lexical,
        records_rows=rows,
    )
    answers = matcher.match(["University of Tokyo, Japan", "No affiliation"], pool=pool)
```

### Strict full matcher

Use the same files as the fast matcher to score every candidate with the strict full model. The command uses the retriever and set model from the institution holdout.

```sh
uv run python -m ror_set_point.inference.match run \
    --retriever fast/retriever --set-model fast/set_model --records dataset/data/ror_records \
    --input strings.txt --out strict-answers.jsonl --workers 21
```

The standard full models below trained on some unseen test strings. Use only the strict models to evaluate unseen institutions.

## What you need

The following steps use the standard weights for `ror-set-point`.

| Item | Source |
|---|---|
| A records folder | `data/ror_records` of the dataset, or [phase 1, step 1](training-1-data.md#step-1-make-the-records-folder). Use the ROR release of the models (v2.14 for the released models) |
| A retriever | A model folder from phase 3, or `adambuttrick/ror-set-point-retriever-e5-base` |
| A set model | A model folder from phase 4, or `adambuttrick/ror-set-point-set-model-mmbert-base-mask` |

The lexical index and the retriever read the records of the records folder. With a folder of a later release, they also find its new records. The models did not train on these records.

## Match a file

```
uv run python -m ror_set_point.inference.match run --input strings.jsonl --records dataset/data/ror_records \
    --retriever adambuttrick/ror-set-point-retriever-e5-base \
    --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --record-vectors record_vectors.pt \
    --out answers.jsonl
```

The input is a JSON Lines file, or a `.txt` file with one string on each line. In a JSON Lines file, the string is in the field `text` and the key is in `id`. Use `--text-field` and `--id-field` to read other fields.

Each output row is `{"id": ..., "ror_ids": [...], "p": [...]}`. `p` gives the probability of each record in `ror_ids`. An empty `ror_ids` means that the string names no organization.

The first run encodes all 143,284 record texts. `--record-vectors` saves these vectors. Later runs reuse the file if the model and records match. To make the file in advance, run the retriever without `--queries`.

```
uv run python -m ror_set_point.inference.retriever --model adambuttrick/ror-set-point-retriever-e5-base \
    --records dataset/data/ror_records --record-vectors record_vectors.pt
```

## Large files

`match` reads the input in chunks of 100,000 rows (`--chunk-size`). With more than one worker, the lexical index runs while the retriever searches. Then it adds the rows of the chunk to `--out` and writes them to the disk. The rows keep the order of the input. Thus the memory does not grow with the input, and a run that stops keeps the chunks that it finished. After each chunk, `match` gives the number of rows done and the speed.

Both matchers deduplicate strings within each chunk and keep a bounded cross-chunk LRU cache of distinct strings (`--dedup-cache`, default `200000`; set `0` to turn it off). Repeated strings within a chunk or still in the cache reuse their previous answer without re-running the models. The matcher scores a string again only after the cache evicts it.

The `--workers` processes of the lexical index fork once before PyTorch models or CUDA initialize, then handle all chunks.

`match` does not write over a file that exists. When a run stops, give the same command again with `--resume`. It keeps the complete rows of `--out`, removes a part of a row at the end, and continues from the next row of the input. Use the same input, model and chunk size. This keeps the batch boundaries unchanged. `--resume` needs an `--out` that is not gzip. `--chunk-size` and `--resume` work in the three modes.

## Match in two steps

Use the full matcher in two steps to keep the candidates. The fast matcher needs the features from retrieval in the same run.

1. Find candidates for each input string.

   ```
   uv run python -m ror_set_point.inference.match candidates --input strings.jsonl --records dataset/data/ror_records \
       --retriever adambuttrick/ror-set-point-retriever-e5-base --record-vectors record_vectors.pt \
       --out candidates.jsonl
   ```

   Each row is `{"id": ..., "text": ..., "candidates": [...]}`.

2. Select records from the candidate lists.

   ```
   uv run python -m ror_set_point.inference.match answer --input candidates.jsonl --records dataset/data/ror_records \
       --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --out answers.jsonl
   ```

The candidates are the retriever's top 32 (`--k`), then the lexical top 10 (`--lexical-k`) that are not already there. The list stops at 42 (`--cap`). The order of the candidates is random, but it is always the same for a given string and seed (`--seed`, 1363). The set model trained on candidates in a random order. Another order can change the answer for a small number of strings.

## Use from Python

```python
from ror_set_point.inference.match import Matcher

m = Matcher("records",
            "adambuttrick/ror-set-point-retriever-e5-base",
            "adambuttrick/ror-set-point-set-model-mmbert-base-mask",
            record_vectors="record_vectors.pt")
m.match(["Dept. of Physics, University of Tokyo, Japan"])
# -> [[("https://ror.org/057zh3y96", 0.99...)]]
```

`m.match` and `m.candidates` do each distinct string one time. The retriever keeps the vectors of all the strings of a call on the GPU, so give a large list in parts, as `match` does.

You can also call each component separately.

- `Retriever(model, records_dir).search(texts, k)` gives the top k records and their scores.
- `LexicalIndex(records_dir).top(text, k)` gives the lexical top k.
- `SetMatcher.from_pretrained(model, record_texts).probabilities(items)` gives the probability of every candidate. `items` is a list of `(string, [candidate ROR IDs])`. Pass all items in one call. The set model builds its own batches (`batch_tokens`). `compile=False` turns off torch.compile.

## Speed and memory

### Speed on one H200

Both matchers used the same strict retriever, one H200 and 21 lexical workers. Each measurement used 20,000 distinct training strings. The table gives the median rate in strings per second for three runs after warmup.

| Measurement | ror-set-point | ror-set-point-fast | Speedup |
|---|---:|---:|---:|
| [Validation job](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/blob/main/evaluation/validation-check.json) | 640 | 3,257 | 5.09× |
| [Test job](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/blob/main/evaluation/timing.json) | 623 | 3,139 | 5.03× |

The times include lexical search, retrieval, scoring and JSON output in memory. They exclude startup, indexing and disk access. Both published jobs above measured warm throughput on 20,000 distinct stage-1 teacher strings against the serial baseline (`jobs/benchmark_match.py`). With the current integer-index pipeline, adaptive `4,096`-row Stage 1 chunking, and two-stream Stage 1 and Stage 2 overlap, repeating `jobs/institution_eval.sh` on one H200 measured `621` strings per second for `ror-set-point` and **`3,560` strings per second** (**5.73×**) for `ror-set-point-fast` while reproducing the exact frozen validation counts (`3,716` strings per second standalone at `--batch-tokens 65536` and `3,752` at `--batch-tokens 131072`; `3,690` standard and `4,080` diverse strings per second on a full-institution fast bundle).

Those 20,000 stage-1 teacher strings are mostly single-institution, so most receive a 4-candidate shortlist. Workloads with higher multi-institution ambiguity route more strings to the 8-candidate shortlist, which lowers throughput relative to single-institution slices. Speed also depends on string length, hardware and how often input strings repeat. Use the [validation job](jobs.md#check-the-fast-matcher) to repeat the measurement without running the tests.

`FastMatcher` streams record projections in chunks during startup without keeping unprojected layer-8 states in memory. On an NVIDIA H200, `torch.cuda.max_memory_allocated()` measures **3.91 GiB** resident, `5.05 GiB` cold startup peak, and `8.47 GiB` runtime peak at `--batch-tokens 65536` (`7.53 GiB` with `ROR_OVERLAP_STAGES=0`, and `5.18 GiB` with both `ROR_STAGE1_CHUNK=512` and `ROR_OVERLAP_STAGES=0`). With `--quantize-index`, resident GPU memory drops to **2.70 GiB** with a `3.85 GiB` startup peak while matching the unseen-validation counts (`1,564` exact, `2,876` TP in `institution_eval` or `2,875` TP standalone single-pass, `97` FP). The fast matcher therefore runs comfortably on 12 GB to 24 GB Ampere and newer GPUs such as L4, verified on `l4x4`, A10G and RTX cards, as well as H200. Use `--fast-cache fast_index.safetensors` to write the 2.76 GiB pre-projected index, or 1.56 GiB quantized, to disk so warm runs load in `11.4` to `14.5 s` instead of `35` to `43 s` (`18.5 s` cold when `ROR_E5_PACKED=1`). On Hopper GPUs, `--fp8` is available as an experimental flag, though default compiled `bf16` is both faster and slightly more accurate on 768-wide `mmBERT-base` (`3,387` vs `2,654` strings per second and `1,564` vs `1,562` exact hits on H200). The memory figures below apply only to the full matcher.

### Full matcher on CPU and GPU

These measurements used the retriever and set model available on 9 November 2026.

| Part | CPU only (`cpu-upgrade` job: 8 vCPU, AMD EPYC 7R13) | NVIDIA H200 |
|---|---|---|
| Lexical index | 13 seconds to load. About 450 strings each second in one process | 5.3 seconds to load. 1,014 strings each second in one process, 12,195 with `--workers 16` |
| Retriever, all 143,284 record texts | About 4 hours (10 record texts each second) | Less than 1 minute |
| Set model | About 10.6 seconds for each string | 741 strings each second, with the `gpu` extra |

The CPU figures come from a Hugging Face Job. The lexical index read the 3,861 strings of the two validation splits, and the set model read 192 strings of `affiliations` validation. The retriever time comes from 5,000 record texts. The H200 figures for the lexical index are for the 46,904 strings of the four test splits. On a CPU, the set model is too slow for large files. Use a GPU for them.

Use `--record-vectors`, so that the record texts are encoded only one time. On a CUDA GPU, the retriever runs in fp16 and the set model in bf16. On other devices, both run in fp32. `--device` selects the device (for example `cpu`, `cuda` or `mps`).

On 1 × NVIDIA H200, `match run --workers 16` answered the 40,000 strings of `openalex_sample` test in 106 seconds, with loading. With one process for the lexical index (the default, `--workers 1`), it took 147 seconds. For the 46,904 strings of the four test splits, the set model took 65 seconds and the retriever 4.5 seconds. The lexical index took 4.6 seconds with 16 processes. Use `--workers` on a machine with many CPU cores.

### Chunks

These runs used `match run --workers 16` on 1 × NVIDIA H200. The runs used two groups of input strings in order. Together they contain 400,741 distinct strings.

1. Use the 267,105 distinct strings from the labeled splits and teacher judgments. They average 102 characters.
2. Add the 133,636 strings from `synthetic_non_latin`. They average 32 characters.

The table excludes the first chunk. The first chunk also compiles the set model, and takes about 1 second more.

| `--chunk-size` | Strings | Seconds for each chunk | Strings each second | GPU memory | Memory of all processes |
|---:|---|---|---|---:|---:|
| 10,000 | The first 100,000 | 16.3 | 612 | 3.5 GB | 7.7 GB |
| 50,000 | 400,741 | 80.9 (labeled), 63.7 (synthetic) | 618 (labeled), 786 (synthetic) | 3.5 GB | 8.3 GB |
| 400,741 | 400,741 | 601 (one chunk) | 667 (all) | 3.5 GB | 11.3 GB |

The GPU memory is the peak of `torch.cuda.max_memory_allocated` (nvidia-smi showed 7.0 GB at most). The memory of all processes is the peak of the total PSS of the main process and the 16 lexical processes, taken every 3 seconds. The main process alone used 2.9 GB with chunks of 50,000 rows, and 5.4 GB with one chunk of 400,741 rows. Thus each 100,000 rows of a chunk add about 0.7 GB. Loading took 27 seconds with `--record-vectors`, and 39 seconds when the record vectors were encoded.

The size of the chunk does not change the speed from 10,000 rows. A large chunk uses more memory, and loses more work when a run stops. A chunk of 100,000 labeled strings (the default) takes about 2.7 minutes.

At 618 strings each second, 100 million distinct strings take about 45 hours on 1 × H200. On a machine with 8 GPUs (h200x8 has 184 vCPU), `jobs/shards.py` automates multi-GPU execution. By default (`--partition hash`), it routes identical strings to the same GPU shard so they share that shard's `--dedup-cache`, and restores the original input row order on join. On Hugging Face Jobs, `jobs/match.sh` runs `jobs/shards.py` across all GPUs of the job ([jobs.md](jobs.md#several-gpus)).

The answers do not depend on the chunks, to within the noise of the GPU. On `openalex_sample` test, chunks of 7,000 rows and one chunk gave the same `ror_ids` for all 40,000 strings. The exact match, precision and recall were the same (90.8 / 96.3 / 93.2), and two values of `p` differed by 0.0001. On the 400,741 strings, chunks of 50,000 rows and one chunk gave the same `ror_ids` for each string. Only 20 values of `p` differed, by 0.0001. Two runs with the same chunks can also differ in this way, because the GPU does not always add numbers in the same order.

Both matchers deduplicate each distinct string within a chunk and across chunks via `--dedup-cache` (default `200000`, `0` turns it off). Increasing `--dedup-cache` saves more work on repetitive corpora without needing huge chunks.

### The lexical index

The index reads the records folder. The name variants of a record are its display name, its labels and its aliases. A name with a part in brackets also gives a variant without that part. The acronyms of a record match as whole words with the same case. The cities and countries of all the locations of a record give the place bonus.

The score of a record is the best score of its variants. The place bonus adds 0.15 when the string contains one of the record's cities or countries. The score has no other parts. The lexical generator of openalex-affiliation-matcher v3.0.0 also adds a bonus for the works count of each OpenAlex institution. That count comes from the links that the OpenAlex matchers made. Such a bonus moves the candidates to the institutions that those matchers found most often. It also moves them away from small and new records. This index has no such bonus.

Records with the same score are in the order of a hash of the string and the ROR ID. Ties are frequent, because many records have the same name. On the two validation splits, the cut at 10 falls in a tie for about 21% of the strings. A tie at the cut holds about 13 records on average. The order does not depend on the order of the records in the folder. No record is first in all ties, because the order changes from string to string. For each acronym, the index keeps up to 10 records. The records in the string's city or country come first, then the others in the order of the hash.

A window contains one segment or two adjacent segments. For a name to match, its tokens in the window must have a total IDF of at least 5. They must also account for at least half the IDF of the complete name.

The scores of the other variants are below the cut of 0.5. The index filters these variants before it calculates the full score.

1. The prefix tokens of a variant are its rarest tokens, without which its other tokens cannot reach the cut. The index takes the variants that have a prefix token in the window.
2. Arrays in numpy give the IDF of the window's tokens in each of these variants. The variants below the cut are left out. About 32 variants are left in each window, of about 4,600.
3. The index scores the variants that are left with the full rule, in Python.

The screen leaves out only variants below the cut. Thus the screen does not change the results. A check used the 3,861 strings of the `affiliations` and `affiliations_unseen_institutions` validation splits. For each string, the lexical top 100 (records and scores) was the same with and without the screen.

The table gives the speed for the 46,904 strings, in strings each second. The H200 job used 23 vCPUs on an Intel Xeon Platinum 8581C.

| Way | One process | `--workers 16` | `--workers 22` |
|---|---:|---:|---:|
| Without the screen, the index scores every variant that shares a token with the window | 20 | 221 | 287 |
| With the screen | 1,014 | 12,195 | 16,109 |

`--workers` gives parts of 256 strings to forked processes (not on Windows). The answers do not depend on the number of processes.

### The set model on a CUDA GPU

Install the `gpu` extra (`uv sync --extra gpu`, Linux and Python 3.12). It adds flash-attn. The set model uses five steps to score each batch.

1. The encoder runs in bf16 (or fp16 on pre-Ampere CUDA GPUs).
2. The inputs of a batch are one after the other in one sequence, with no padding. A batch holds up to 65,536 tokens (`--batch-tokens`). The longest inputs go first.
3. flash-attention 2 runs on each input. The global layers (one in three) read the whole input. The other layers read a window of 128 tokens.
4. The CPU makes the next batch while the GPU runs the current batch. One CPU core makes batches for about 120,000 strings each second.
5. torch.compile fuses the norms and the feed-forward blocks. The first batch takes a few seconds more. Use `--no-compile` to turn it off.

Without flash-attn, the set model runs in padded batches of `--batch-size` strings, in bf16 with bf16 autocast (or fp16 on pre-Ampere CUDA GPUs). A set model with an encoder that is not ModernBERT also runs in this way.

The speed on 1 × NVIDIA H200, for the 40,000 strings of `openalex_sample` test and their candidates. Each input has 1,547 tokens on average, and 0.41 TFLOP of useful work (the matrix products, and attention in each input). The bf16 peak of the H200 is 989 TFLOP/s. The time is from the strings and the candidate IDs to the scores, after a first batch.

| Way | Strings each second | TFLOP/s | Share of the peak |
|---|---:|---:|---:|
| Padded batches of 32 strings with fp32 weights, bf16 autocast, SDPA attention (`bench --reference`) | 132 | 54 | 5.5% |
| Packed, bf16 | 663 | 272 | 27% |
| Packed, bf16, torch.compile (the default) | 741 | 304 | 31% |

Three differences slow down padded batches.

- On these strings, padding gives the batches 1.38 times more tokens than the inputs.
- SDPA attention reads the whole input in all 22 layers, with a mask.
- Python makes the batches, one token list at a time.

Batch sizes of 32,768 to 262,144 tokens change the packed speed by less than 3%.

In the packed way, the matrix products take 37% of the GPU time, at about 720 TFLOP/s. Attention takes 33%. The global layers run near the limit of flash-attention 2, and the window layers are less efficient. Norms, the rotary embedding and the other element-wise work take 30%, near the limit of the GPU memory bandwidth.

Packed and padded batches can give slightly different scores in bf16. A small change near the cutoff can change the answer. See [evaluation](evaluation.md) for the scores of the released models.

Run the benchmark to compare speed and scores with padded batches.

```
uv run python -m ror_set_point.inference.bench --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask \
    --records dataset/data/ror_records --input candidates.jsonl --compile on,off --reference
```

`--input` holds candidate rows (`match candidates`, or `evaluation/candidates/<set>.jsonl.gz` of the set model's repository).

The retriever can change the order of records near rank 32 when you switch between fp16 and fp32. On Affiliations validation, both formats retained 98.7% of correct links in the top 32.

## Notes

- transformers can show a warning about an "incorrect regex pattern" when it loads the set model's tokenizer. Ignore it. The saved tokenizer gives the same tokens as the tokenizer of mmBERT-base (checked on 3,861 strings and 20,000 record texts). Do not set `fix_mistral_regex=True`, because that can change the tokens.
- The full-mode model has results for Affiliations, DataCite and the OpenAlex sample. Use [the strict evaluation](institution-suite.md) for unseen institutions. Download the [aggregate results](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) for scores by source and script.
