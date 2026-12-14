# ROR set point matching

ROR set point matching links affiliation strings to [ROR](https://ror.org) records. An affiliation string comes from a research paper, for example "Dept. of Physics, University of Tokyo, Japan". The matcher finds the set of ROR records that the string names. A string can name zero, one or more organizations.

The repository contains the code that trains the models, runs the matcher and evaluates it. The data and the trained models are on the Hugging Face Hub (see [Data and models](#data-and-models)).

## Choose a matcher

| Matcher | What mmBERT reads | Strings per second | How to run it |
|---|---|---:|---|
| Full | All candidates together | 640 | [Standard weights](#full-matcher) or [strict weights](docs/inference.md#strict-full-matcher) |
| Fast | A shortlist of candidates | 3,257 | [Fast matcher](#fast-matcher) |

On one NVIDIA H200, the fast matcher processed **5.09×** as many distinct strings per second as the serial full-matcher baseline (`640` vs `3,257` strings per second on the released validation job; `623` vs `3,139`, or `5.03×`, on the test job, and `621` vs `3,560`, or `5.73×`, with the current two-stream overlapped integer-index pipeline). That [speed measurement](docs/inference.md#speed-on-one-h200) timed warm throughput on 20,000 distinct stage-1 teacher strings and excludes startup and disk access. Inputs with more multi-institution or ambiguous strings route a larger share of strings to 8-candidate shortlists instead of 4, which lowers throughput relative to single-institution slices.

With the same training exclusions, the full matcher had higher precision on all four tests. See the [results by source](#results) and [scores for the strict split](docs/institution-suite.md).

## How the matcher works

Both matchers use two searches to find candidate ROR records. The full matcher sends all candidates to mmBERT. The fast matcher ranks them first, so mmBERT reads fewer records for each string.

```mermaid
flowchart TB
    accTitle: How the full and fast matchers select ROR records
    accDescr: Both matchers combine vector and lexical search. The full matcher scores all candidates with mmBERT. The fast matcher uses E5 token vectors to select a shortlist for mmBERT. Both return ROR IDs and scores.
    S(["Affiliation string"])
    R["E5 retriever<br/>Top 32 records"]
    L["Lexical index<br/>Up to 10 records"]
    C["Remove duplicates<br/>32 to 42 candidates"]
    S --> R --> C
    S --> L --> C

    F["<b>Full matcher</b><br/>Shuffle all candidates"]
    M["mmBERT reads<br/>the string and all<br/>32 to 42 candidates"]
    P["Keep calibrated<br/>probabilities ≥ 0.5"]
    C --> F --> M --> P

    Q["<b>Fast matcher</b><br/>Rank with E5 vectors"]
    V["mmBERT reads<br/>the top 4 or 8 and any<br/>others scoring ≥ 0.5"]
    T["Keep shifted reviewer<br/>scores ≥ 0.5"]
    C --> Q --> V --> T

    A(["ROR IDs and scores"])
    P --> A
    T --> A

    classDef full fill:#21496b,stroke:#507fa6,color:#fff
    classDef fast fill:#116254,stroke:#349786,color:#fff
    class F full
    class Q fast
```

### Terms

| Term | Meaning |
|---|---|
| ROR record | One organization in the ROR registry. The matcher knows the 143,284 active and inactive records of ROR data release v2.14 |
| Record text | The names, acronyms, places, types, status and related records that the models read for one ROR record |
| Token | A unit of text, for example a word or a part of a word |
| Vector | A list of numbers that a model makes from a text. Texts with similar meanings get similar vectors |
| Candidate | A ROR record that stage 1 finds for a string. Stage 2 examines only the candidates |
| p | In full mode, the calibrated probability of a link. In fast mode, the reviewer's score shifted so the default cutoff is 0.5, or the raw reviewer sigmoid with `--raw-fast-scores` |
| Calibrated | p is calibrated when it is equal to the frequency of correct answers. For example, 80% of the candidates with p = 0.8 are correct |
| Answer | The ROR IDs that the matcher gives for a string. An answer can be empty |

### Stage 1: find the candidates

Both matchers search the same ROR registry in two ways.

- The **retriever** uses multilingual-e5-base to convert the string and each ROR record into vectors. It takes the 32 records with the highest dot product. This can find a name in another language or script. The matcher stores the record vectors and reuses them for each string. See [phase 3](docs/training-3-retriever.md).
- The **lexical index** looks for names and acronyms. It gives rare words more weight than common words. A city or country in the string can raise a record's score. The index returns up to ten records. See [the lexical index](docs/inference.md#the-lexical-index) for the scoring rules.

Each matcher adds only lexical records that the retriever missed. This gives 32 to 42 candidates, usually about 38. The standard full matcher and the fast matcher use different retriever weights, so their lists can differ.

### Stage 2: select the records

#### Score every candidate with the full matcher

The full matcher shuffles all candidates in an order that depends on the string and a fixed seed. This hides the search ranks from the set model.

The set model uses mmBERT-base to read the string and all candidate records together. This lets it compare similar records. For example, it can distinguish a hospital from the university in the hospital's name.

The model averages the token vectors for each record and gives the record a score. [Platt scaling](docs/training-4-set-model.md) converts each score into a calibrated probability. The full matcher returns each record with a probability of at least 0.5.

#### Review a shortlist with the fast matcher

A small model ranks the candidates using the retriever's token vectors and the search results. If the second-highest score is below 0.1, the matcher takes the top four candidates. Otherwise, it takes the top eight. It also keeps any other candidate with a score of at least 0.5.

The matcher shuffles this shortlist. The reviewer uses all 22 layers of mmBERT to read each string and its shortlist together. By default, `FastMatcher` applies an exact decision-preserving monotone Platt shift (`a = 1.0`, `b = 0.25055`) that maps the 0.4377 reviewer cutoff to `p >= 0.5` without changing any binary match decision. Pass `--raw-fast-scores` to emit the unshifted reviewer sigmoids at the 0.4377 cutoff. Routers using the v2 schema (`review-benefit-v2`) can also store full out-of-fold Platt parameters `(a, b)`. See [phase 5](docs/training-5-fast.md) for training details.

### The meaning of "set point"

The name comes from two parts of the matcher. The set model reads the candidates as one set. In both matchers, p = 0.5 is the default cutoff for a match.

## Relationship to openalex-affiliation-matcher

[openalex-affiliation-matcher](https://github.com/ourresearch/openalex-affiliation-matcher) v3.0.0 is the matcher that OpenAlex has used since September 2026. The projects share four components.

- The lexical candidate generator. `src/ror_set_point/inference/lexical.py` adapts its code (MIT license). Here it reads the ROR records, and it has no bonus for the works count of an institution.
- Its institutions file (`models/institutions.jsonl.gz`). It maps OpenAlex institution IDs to ROR IDs, for the teacher judgments and for answers with OpenAlex institution IDs.
- Its teacher pairs: the 3.8 million (string, institution) pairs that its pair scorer learns from. Here, [StartLux-Decision v1.1 27B Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant), a decision model with open weights, judges these pairs ([phase 1](docs/training-1-data.md#step-4-ask-the-teacher)).
- Its development and test samples of OpenAlex strings. The `openalex_sample` config holds them, relabeled under the same annotation guidelines as the other labeled strings of the dataset.

The table compares the full matcher with openalex-affiliation-matcher.

| Part | openalex-affiliation-matcher v3.0.0 | ROR set point matching |
|---|---|---|
| Registry | OpenAlex institutions, each linked to a ROR record | ROR data release v2.14: all 143,284 active and inactive records. 3,215 of them have no OpenAlex institution |
| Identifiers | OpenAlex institution IDs | ROR IDs |
| Candidates | Four generators: lexical, dense search over name variants, similar strings in OpenAlex, and the stored top 5 of the 2023 model. About 18 for each string | A trained retriever over the full text of each ROR record (top 32), and the lexical generator over the names and acronyms of the ROR records (top 10). About 38 for each string |
| Scoring | A pair scorer reads one string and one candidate at a time | A set model reads one string and all its candidates at a time |
| Decision | A gradient-boosted chooser with 21 hand-made features, for example ROR parent and child links | The calibrated probability from the set model. There are no hand-made features |
| Teacher | Jev, a closed commercial model. The pair scorer distills its judgments | [StartLux-Decision v1.1 27B Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant), a model with open weights |
| Training data | Teacher judgments for the pair scorer, and labeled samples for the chooser | Teacher judgments, synthetic strings in non-Latin scripts, and labeled strings |
| Services | The similar-strings generator needs the OpenAlex search index, which is not public | All parts use public files. The teacher, the retriever and the set model have open weights |
| Evaluation | Random OpenAlex strings and external sets | The same kinds of sets, and a split by institution. This split measures institutions that the training data does not contain |

## Results

Exact match is the percentage of strings for which the matcher returns the complete set of correct ROR IDs. Precision and recall count individual links across all strings. All three measures are percentages. The three source groups under `affiliations` contain the same 1,947 strings as that test.

- **v3.0.0, local** uses the public components of openalex-affiliation-matcher. Its training included some unseen test strings, so that row cannot measure performance on new institutions.
- **Baseline** uses the [retrained pair scorer and chooser](https://huggingface.co/adambuttrick/ror-set-point-pair-scorer-baseline). Its unseen result uses a separate model trained on the institution split.
- **ror-set-point** scores all candidates. It uses standard full-institution weights for Affiliations, DataCite and OpenAlex. Its unseen row uses a separate model trained with the strict 1,255-institution holdout.
- **ror-set-point-fast** uses [one model](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) trained with the strict 1,255-institution holdout for every row. Its training excluded all four tests, both validation splits and positive labels for 1,255 held-out institutions.

**Training protocol note.** In the table below, `ror-set-point` uses standard full-institution weights on Affiliations, DataCite and OpenAlex, while `ror-set-point-fast` uses the strict 1,255-institution holdout weights everywhere. To compare both matchers under the same strict holdout, see [docs/institution-suite.md](docs/institution-suite.md). Under matched strict exclusions, `ror-set-point-fast` differs from strict `ror-set-point` by 0.25 percentage points in exact match on `affiliations` (91.53% vs 91.78%) and leads by +0.50 percentage points in exact match on `datacite` (94.00% vs 93.50%).

| Test split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` | 1,947 | v3.0.0, local | 78.4 | 94.3 | 79.0 |
|  |  | Baseline | 86.1 | 96.1 | 88.1 |
|  |  | ror-set-point | 92.8 | 96.3 | 95.0 |
|  |  | ror-set-point-fast | 91.5 | 96.3 | 93.8 |
| `affiliations_crossref` | 447 | v3.0.0, local | 85.9 | 96.7 | 88.6 |
|  |  | Baseline | 91.7 | 97.9 | 93.9 |
|  |  | ror-set-point | 95.1 | 97.8 | 97.4 |
|  |  | ror-set-point-fast | 93.5 | 97.5 | 96.1 |
| `affiliations_openalex` | 751 | v3.0.0, local | 79.6 | 94.9 | 81.7 |
|  |  | Baseline | 87.5 | 96.4 | 90.3 |
|  |  | ror-set-point | 93.1 | 97.0 | 95.3 |
|  |  | ror-set-point-fast | 91.5 | 96.3 | 94.5 |
| `affiliations_openalex_non_latin` | 749 | v3.0.0, local | 72.6 | 91.0 | 68.3 |
|  |  | Baseline | 81.4 | 94.0 | 80.8 |
|  |  | ror-set-point | 91.2 | 94.4 | 92.9 |
|  |  | ror-set-point-fast | 90.4 | 95.2 | 91.1 |
| `affiliations_unseen_institutions` | 1,957 | v3.0.0, local | 77.0 | 95.9 | 80.0 |
|  |  | Baseline | 79.2 | 93.6 | 85.1 |
|  |  | ror-set-point (held-out run) | 85.2 | 95.4 | 88.1 |
|  |  | ror-set-point-fast | 84.3 | 94.6 | 87.4 |
| `datacite` | 3,000 | v3.0.0, local | 92.4 | 97.7 | 93.2 |
|  |  | Baseline | 91.9 | 95.1 | 95.6 |
|  |  | ror-set-point | 94.1 | 97.8 | 95.4 |
|  |  | ror-set-point-fast | 94.0 | 97.5 | 95.5 |
| `openalex_sample`, sample v1 | 20,000 | v3.0.0, local | 81.6 | 95.3 | 83.2 |
|  |  | Baseline | 86.9 | 95.6 | 90.0 |
|  |  | ror-set-point | 91.2 | 96.1 | 93.8 |
|  |  | ror-set-point-fast | 90.9 | 96.1 | 93.2 |
| `openalex_sample`, sample v2 | 20,000 | v3.0.0, local | 82.6 | 94.9 | 84.2 |
|  |  | Baseline | 88.0 | 95.2 | 91.5 |
|  |  | ror-set-point | 91.6 | 95.6 | 95.0 |
|  |  | ror-set-point-fast | 91.3 | 95.5 | 94.6 |

On the unseen test, 1,755 links point to held-out institutions. The strict full matcher found 90.2% of those links. The fast matcher found 89.6%. These figures cover only held-out institutions. The recall column above includes all links in the split.

The standard full model trained on 1,947 of the 1,957 unseen test strings. The table therefore uses the held-out run for that split. We evaluated the unseen split more than once. See [evaluation](docs/evaluation.md#use-of-the-test-splits) for the split rules and [the aggregate CSV](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) for detailed scores.

## Repository layout

```
src/ror_set_point/
  common/               files, text rules, ROR records, training exclusions
  training/data/        phase 1: the records folder, teacher judgments, the split by institution
  training/synthetic/   phase 2: synthetic strings in non-Latin scripts
  training/retriever/   phase 3: the retriever
  training/set_model/   phase 4: the set model
  training/interaction.py    phase 5: the candidate scorer for the fast matcher
  inference/            both matchers and the models they use
  evaluation/           scores, candidate recall, error classes and statistics
docs/                   one document for each training phase, for inference, for evaluation and for Jobs
jobs/                   scripts that run the pipeline as Hugging Face Jobs
tests/                  unit tests
```

## Install

Install the project with [uv](https://docs.astral.sh/uv/) from the repository folder.

```
uv sync
```

The versions of torch (2.6.0), transformers (4.57.6) and sentence-transformers (5.1.2) are fixed. These are the versions that trained the released models. Training needs a CUDA GPU. The full matcher can also run on a CPU.

On Linux with CUDA, install the `gpu` extra to use flash-attention.

```
uv sync --extra gpu
```

It adds flash-attn 2.7.4 (a prebuilt wheel for torch 2.6 and Python 3.12). The set model then puts the inputs of a batch one after the other with no padding, and runs flash-attention on each input. In a measurement of the set model alone, the H200 scored 741 strings per second. That was 5.6 times the rate without the extra ([docs/inference.md](docs/inference.md#the-set-model-on-a-cuda-gpu)).

Run the unit tests with `uv run pytest`.

The commands in this README and in `docs/` read and write files in the current folder. Run them in the root folder of the repository. `.gitignore` ignores the files and folders that they write.

## Quick start

Run the commands from the project folder. See [inference](docs/inference.md) for Python examples, large files and how to resume a run.

### Fast matcher

Put one affiliation per line in `strings.txt`. These commands use the dataset's ROR v2.14 records and the fast model. `FastMatcher` streams record projections in chunks during startup without keeping unprojected layer-8 states in memory. On an NVIDIA H200, `torch.cuda.max_memory_allocated()` measures **3.91 GiB** resident, `5.05 GiB` cold startup peak, and `8.47 GiB` runtime peak at `--batch-tokens 65536` (`4,096`-row Stage 1 chunks when free CUDA memory is at least `24 GiB`, `2,048` when at least `12 GiB`, and `512` otherwise, with two-stream Stage 1 and Stage 2 overlap active above `5,120` distinct strings; setting `ROR_STAGE1_CHUNK=512` and `ROR_OVERLAP_STAGES=0` keeps runtime peak at `5.18 GiB`). With `--quantize-index`, resident memory drops to **2.70 GiB** with a `3.85 GiB` startup peak while matching the `1,564` exact, `2,876` TP (`2,875` standalone single-pass), and `97` FP unseen-validation counts. It runs comfortably on 12 GB to 24 GB Ampere and newer GPUs such as L4, verified on `l4x4`, A10G and RTX cards, as well as H200.

```sh
uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
    --include "data/ror_records/*" --local-dir dataset
uv run hf download adambuttrick/ror-set-point-matching-fast --local-dir fast \
    --exclude "training_data/*" "evaluation/*"
uv run python -m ror_set_point.inference.match run --fast fast \
    --records dataset/data/ror_records --fast-cache fast_index.safetensors \
    --input strings.txt --out answers.jsonl --workers 21
```

`--fast-cache fast_index.safetensors` saves the 2.76 GiB pre-projected record index (`1.56 GiB` with `--quantize-index`) so warm runs skip E5 record encoding (`11.4` to `14.5 s` warm startup vs `35` to `43 s` cold on H200). The loader hashes decompressed record bytes, so `records.jsonl.gz` from `jobs/ror_data.sh` matches `train.jsonl` automatically. Pass `--allow-new-records` to run against a newer ROR release such as v2.15 or later. You can also set `--batch-tokens`, `--batch-size` and `--dedup-cache` (default `200000` distinct strings across chunks, `0` turns it off). See [inference](docs/inference.md#fast-matcher) for all options.

For JSON Lines input, use `--input strings.jsonl` with fields `id` and `text`. By default, `p` applies a decision-preserving monotone Platt shift (`a = 1.0`, `b = 0.25055`) so accepted matches have `p >= 0.5` with the exact binary decisions of the 0.4377 reviewer cutoff. Pass `--raw-fast-scores` to emit unshifted reviewer sigmoids at the 0.4377 cutoff. Because the v1 bundle shifts the cutoff without re-fitting the slope, do not treat default v1 scores as out-of-fold calibrated probabilities.

### Full matcher

These commands use the standard weights. Use the [strict weights](docs/inference.md#strict-full-matcher) for comparisons on unseen institutions.

1. Download the ROR records and their maps from the dataset.

   ```
   uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
       --include "data/ror_records/*" --local-dir dataset
   ```

2. Match the strings in a JSON Lines file with the fields `id` and `text`. For a `.txt` file, put one string on each line.

   ```
   uv run python -m ror_set_point.inference.match run --input strings.jsonl --records dataset/data/ror_records \
       --retriever adambuttrick/ror-set-point-retriever-e5-base \
       --set-model adambuttrick/ror-set-point-set-model-mmbert-base-mask --record-vectors record_vectors.pt \
       --out answers.jsonl
   ```

Each output row is `{"id": ..., "ror_ids": [...], "p": [...]}`.

### On Hugging Face Jobs

Set up your [output bucket](docs/jobs.md#what-you-need). To run the fast matcher, mount its model folder at `/fast`.

```sh
jobs/submit.sh match --flavor h200 --timeout 1h --detach \
    -v hf://models/adambuttrick/ror-set-point-matching-fast:/fast \
    -e FAST=/fast -e WORKERS=21 -e INPUT=/bucket/inputs/strings.jsonl \
    -e OUT=/bucket/runs/fast/answers.jsonl
```

For the full matcher, this job makes the records folder and the index before it matches the file.

```
jobs/submit.sh pipeline --flavor h200 --timeout 3h --attempts 3 \
    -e INPUT=/bucket/inputs/strings.jsonl -e OUT=/bucket/runs/my-run/answers.jsonl
```

## Training

The full matcher uses phases 1 to 4. The fast matcher uses the strict models from phases 3 and 4. You can start at phase 5 with the published weights and training data.

| Phase | Document | Output | Compute for the released models |
|---|---|---|---|
| 1. Data | [docs/training-1-data.md](docs/training-1-data.md) | The records folder, `affiliations_unseen_institutions`, `teacher_judgments` | CPU, a few minutes. The teacher used 32 jobs on one H200 each, about 50 GPU hours |
| 2. Synthetic strings | [docs/training-2-synthetic.md](docs/training-2-synthetic.md) | `synthetic_non_latin` | 816 calls to a language model, about 3.5 hours |
| 3. Retriever | [docs/training-3-retriever.md](docs/training-3-retriever.md) | The retriever, and its top 64 records for each string | 1 × NVIDIA H200, 30 minutes |
| 4. Set model | [docs/training-4-set-model.md](docs/training-4-set-model.md) | The set model and its calibration | 1 × NVIDIA H200, 3.3 hours |
| 5. Fast matcher | [docs/training-5-fast.md](docs/training-5-fast.md) | The scorer, reviewer and review rule | One H200 per job. The dataset includes the outputs from five training folds |

## Evaluation

[docs/evaluation.md](docs/evaluation.md) tells how to score answers, measure candidate recall and classify errors. It also gives the rules for the evaluation splits.

## Data and models

| Repository | Content |
|---|---|
| [ror-set-point-matching-fast](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) | Strict retriever and set model, scorer, reviewer, review rule and aggregate results |
| [ror-set-point-matching-train-validation-test](https://huggingface.co/datasets/adambuttrick/ror-set-point-matching-train-validation-test) (dataset) | Labeled strings, evaluation sets, the StartLux teacher judgments (`teacher_judgments`), synthetic strings, the [fast training examples](docs/training-1-data.md#training-data-for-the-fast-matcher), and the ROR records with their two maps (`data/ror_records` is a records folder) |
| [ror-set-point-retriever-e5-base](https://huggingface.co/adambuttrick/ror-set-point-retriever-e5-base) | The retriever |
| [ror-set-point-set-model-mmbert-base-mask](https://huggingface.co/adambuttrick/ror-set-point-set-model-mmbert-base-mask) | The set model |
| [ror-set-point-pair-scorer-baseline](https://huggingface.co/adambuttrick/ror-set-point-pair-scorer-baseline) | The baseline |
| Variants | The [collection](https://huggingface.co/collections/adambuttrick/ror-set-point-matching-6ada8733c9e6fb018f382d0b) also holds variants of the retriever and the set model. They learn from the judgments of Jev, the teacher of openalex-affiliation-matcher v3.0.0. The dataset `ror-set-point-matching-train-validation-test-openalex-jev-distill` holds these judgments. [Phase 3](docs/training-3-retriever.md#variants) and [phase 4](docs/training-4-set-model.md#variants) describe the variants `-openalex-jev-distill` |

The fast model repository includes the strict training inputs in `training_data/`. It gives aggregate results in `evaluation/`. The standard retriever and set model repositories also contain their training files.

## Licenses of the parts

| Part | License |
|---|---|
| `src/ror_set_point/inference/lexical.py` | MIT, from openalex-affiliation-matcher (the notice is in the file) |
| ROR records | CC0 |
| OpenAlex strings and institutions | CC0 |
| Teacher judgments | CC0. They come from [StartLux-Decision v1.1 27B Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) by StartLux Labs. Its weights (CC BY-NC 4.0) are not part of this project |
| Retriever weights | MIT, from multilingual-e5-base |
| Set model weights | MIT, from mmBERT-base |
