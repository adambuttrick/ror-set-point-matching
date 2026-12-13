# Inference

This document tells how to match affiliation strings to ROR records with the trained models. The code is in `src/ror_set_point/inference/`.

| Module | Content |
|---|---|
| `lexical.py` | The lexical index: records whose names or acronyms occur in the string |
| `retriever.py` | The retriever: the records with the highest dot product. It also has a command line for search, and for the record vectors alone |
| `set_model.py` | The set model: the probability of each candidate |
| `match.py` | The full matcher and the command line for both matchers |
| `fast.py` | The fast matcher and the checks for its model files |
| `interaction.py` | The first scorer. It ranks candidates with the vectors from the retriever |
| `reviewer.py` | The set model that scores a short list |
| `benefit.py` | The rule that selects four or eight candidates |
| `bench.py` | Measures the speed of the set model, and compares its scores with the padded way |

## Fast matcher

Use the [fast model](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) for large files on a GPU. Install the `gpu` extra on Linux with CUDA. Put one affiliation per line in `strings.txt`.

```sh
uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
    --include "data/ror_records/*" --local-dir dataset
uv run hf download adambuttrick/ror-set-point-matching-fast --local-dir fast \
    --exclude "training_data/*" "evaluation/*"
uv run python -m ror_set_point.inference.match run --fast fast \
    --records dataset/data/ror_records --input strings.txt --out answers.jsonl --workers 21
```

Keep all the model files in the same folder structure. The loader checks their SHA-256 hashes and the exact ROR v2.14 registry file. Use the dataset's `train.jsonl` in `data/ror_records`. A new export or a compressed copy has a different hash.

The fast matcher uses a separate retriever and set model from the strict training run. It builds the record index in memory at startup. The scorer reuses the query vectors from retrieval and compares individual tokens in each string and record.

The reviewer reads the string with four candidates if the second score is below 0.1. Otherwise, it reads eight. The list also includes each remaining candidate with a first score of at least 0.5. The reviewer returns each record with a final score of at least 0.4377.

The output has the same fields as the full matcher. Here `p` contains scores from the reviewer. Do not use these values as calibrated probabilities. An empty list means no candidate passed the cutoff.

Use `--fast` only with `run`. Omit `--retriever`, `--set-model` and `--record-vectors`. Keep the default seed, candidate limits and batch settings. You can set `--chunk-size`, `--workers` and the input field names. Use a new output file if you change models.

### Python example

Keep one matcher and one worker pool for all input batches. This avoids rebuilding the record index for each batch.

```python
from ror_set_point.inference.fast import FastMatcher

matcher = FastMatcher("dataset/data/ror_records", "fast", device="cuda")
with matcher.lexical.pool(21) as pool:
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

The following steps use the original full matcher.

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

Both matchers process each distinct string once per chunk. All copies in that chunk get the same answer. A string that comes again in a later chunk is done again. If a large file has many copies of the same strings, remove the copies before the run.

The `--workers` processes of the lexical index start one time, before the first chunk, and do all the chunks.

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

Each job timed three runs on 20,000 distinct training strings. The table gives the median number of strings per second. The runs include lexical search, retrieval, scoring and JSON output in memory. They exclude startup, indexing and disk access.

| Run | Strict full model | Fast matcher | Speedup |
|---|---:|---:|---:|
| [Original comparison](institution-replay.md#timing-in-the-test-job) | 623 | 3,139 | 5.03× |
| [Release check](https://huggingface.co/jobs/cometadata/6b1e14f3cc12545d656624c2) | 640 | 3,257 | 5.09× |

Both jobs used 21 lexical workers and one H200. Each comparison uses the original full scoring procedure and the same strict weights for retrieval. Speed depends on string length, hardware and the number of candidates. See [Jobs](jobs.md#check-the-fast-matcher) to repeat the measurement.

The fast matcher keeps token vectors for 143,284 records on the GPU. Loading can require more than 24 GB of GPU memory. We tested the fast model on an H200. The memory figures below apply only to the full matcher.

### Earlier measurements of the full matcher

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

At 618 strings each second, 100 million distinct strings take about 45 hours on 1 × H200. On a machine with 8 GPUs (h200x8 has 184 vCPU), split the input into 8 files. Run one `match` for each file, with its own GPU (`CUDA_VISIBLE_DEVICES`) and its own `--out`. This should take about 5.6 hours (not measured). On Hugging Face Jobs, `jobs/match.sh` does these steps on all the GPUs of the job ([jobs.md](jobs.md#several-gpus)).

The answers do not depend on the chunks, to within the noise of the GPU. On `openalex_sample` test, chunks of 7,000 rows and one chunk gave the same `ror_ids` for all 40,000 strings. The exact match, precision and recall were the same (90.8 / 96.3 / 93.2), and two values of `p` differed by 0.0001. On the 400,741 strings, chunks of 50,000 rows and one chunk gave the same `ror_ids` for each string. Only 20 values of `p` differed, by 0.0001. Two runs with the same chunks can also differ in this way, because the GPU does not always add numbers in the same order.

With chunks of 7,000 rows, `--resume` after a cut in the middle of a row gave the same file as a run that did not stop. After `kill -9` in the third chunk, `--resume` gave the same `ror_ids` for each row. One value of `p`, in a row from before the stop, differed by 0.0001, as between any two runs. An input with each of the 40,000 strings two times took 68 seconds for its chunk, against 70 seconds for each string one time. The set model did 40,000 strings, and each copy got the answer of the first row with its string.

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

The table gives the speed for the 46,904 strings, in strings each second. The CPU is that of an H200 job: 23 vCPU of an Intel Xeon Platinum 8581C.

| Way | One process | `--workers 16` | `--workers 22` |
|---|---:|---:|---:|
| Without the screen: the index scores every variant that has a token of the window | 20 | 221 | 287 |
| With the screen | 1,014 | 12,195 | 16,109 |

`--workers` gives parts of 256 strings to forked processes (not on Windows). The answers do not depend on the number of processes.

### The set model on a CUDA GPU

Install the `gpu` extra (`uv sync --extra gpu`, Linux and Python 3.12). It adds flash-attn. The set model uses five steps to score each batch.

1. The encoder runs in bf16.
2. The inputs of a batch are one after the other in one sequence, with no padding. A batch holds up to 65,536 tokens (`--batch-tokens`). The longest inputs go first.
3. flash-attention 2 runs on each input. The global layers (one in three) read the whole input. The other layers read a window of 128 tokens.
4. The CPU makes the next batch while the GPU runs the current batch. One CPU core makes batches for about 120,000 strings each second.
5. torch.compile fuses the norms and the feed-forward blocks. The first batch takes a few seconds more. Use `--no-compile` to turn it off.

Without flash-attn, the set model runs in padded batches of `--batch-size` strings, in bf16 with bf16 autocast. A set model with an encoder that is not ModernBERT also runs in this way.

The speed on 1 × NVIDIA H200, for the 40,000 strings of `openalex_sample` test and their candidates. Each input has 1,547 tokens on average, and 0.41 TFLOP of useful work (the matrix products, and attention in each input). The bf16 peak of the H200 is 989 TFLOP/s. The time is from the strings and the candidate IDs to the scores, after a first batch.

| Way | Strings each second | TFLOP/s | Share of the peak |
|---|---:|---:|---:|
| Padded batches of 32 strings: fp32 weights, bf16 autocast, SDPA attention (`bench --reference`) | 132 | 54 | 5.5% |
| Packed, bf16 | 663 | 272 | 27% |
| Packed, bf16, torch.compile (the default) | 741 | 304 | 31% |

Three differences slow down padded batches.

- On these strings, padding gives the batches 1.38 times more tokens than the inputs.
- SDPA attention reads the whole input in all 22 layers, with a mask.
- Python makes the batches, one token list at a time.

Batch sizes of 32,768 to 262,144 tokens change the packed speed by less than 3%.

In the packed way, the matrix products take 37% of the GPU time, at about 720 TFLOP/s. Attention takes 33%. The global layers run near the limit of flash-attention 2, and the window layers are less efficient. Norms, the rotary embedding and the other element-wise work take 30%, near the limit of the GPU memory bandwidth.

The packed way gives the same answers as the padded way, to within the noise of bf16. The scores differ by 0.026 on average (the padded way gives the head's output in bf16). On `openalex_sample` test, 75 of the 40,000 answers change. The table compares both methods with the same published candidates and gold links.

| Test split | Strings | Padded | Packed (published) | Only padded right | Only packed right |
|---|---:|---|---|---:|---:|
| `affiliations` | 1,947 | 91.4 / 96.8 / 93.2 | 91.5 / 96.8 / 93.2 | 0 | 3 |
| `affiliations_unseen_institutions` | 1,957 | 84.9 / 95.7 / 88.0 | 85.0 / 95.8 / 88.0 | 3 | 5 |
| `datacite` | 3,000 | 93.3 / 98.1 / 94.5 | 93.3 / 98.1 / 94.5 | 1 | 1 |
| `openalex_sample` | 40,000 | 90.8 / 96.3 / 93.2 | 90.8 / 96.3 / 93.2 | 29 | 27 |

The values are exact match / precision / recall, in percent. No difference is significant (exact McNemar test, p ≥ 0.25).

Run the benchmark to compare speed and scores with padded batches.

```
uv run python -m ror_set_point.inference.bench --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask \
    --records dataset/data/ror_records --input candidates.jsonl --compile on,off --reference
```

`--input` holds candidate rows (`match candidates`, or `evaluation/candidates/<set>.jsonl.gz` of the set model's repository).

The retriever's scores in fp32 and in fp16 differ by 0.0005 on average, and by 0.004 at most. Thus records near rank 32 can change places: the top 32 differ for 22% of the strings of `affiliations` validation. But recall does not change: the fp16 search and an fp32 search both hold 98.7% of gold links in the top 32. On the first 60 strings of `affiliations` validation, `match run` gave the published answer for 58 strings. In the other 2, a candidate with p = 0.55 in the published answers was below 0.5.

## Notes

- transformers can show a warning about an "incorrect regex pattern" when it loads the set model's tokenizer. Ignore it. The saved tokenizer gives the same tokens as the tokenizer of mmBERT-base (checked on 3,861 strings and 20,000 record texts). Do not set `fix_mistral_regex=True`, because that can change the tokens.
- The full-mode model has results for Affiliations, DataCite and the OpenAlex sample. Use [the strict evaluation](institution-suite.md) for unseen institutions. The fast model repository contains [aggregate results](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/tree/main/evaluation).
