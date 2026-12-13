# ROR set point matching

ROR set point matching links affiliation strings to [ROR](https://ror.org) records. An affiliation string comes from a research paper, for example "Dept. of Physics, University of Tokyo, Japan". The matcher finds the set of ROR records that the string names. A string can name zero, one or more organizations.

The repository contains the code that trains the models, runs the matcher and evaluates it. The data and the trained models are on the Hugging Face Hub (see [Data and models](#data-and-models)).

## Choose a matcher

On one NVIDIA H200, the fast matcher processed **3,257 distinct strings per second**. The strict full model processed 640 in the same [release check](https://huggingface.co/jobs/cometadata/6b1e14f3cc12545d656624c2). This gives a 5.09× speedup. The [earlier comparison](docs/institution-replay.md#timing-in-the-test-job) gave 5.03×. Both measurements exclude startup and disk access.

| Matcher | When to use it | How to run it |
|---|---|---|
| Full | You want to score every candidate. The strict full model had the highest precision on all four tests | [Standard weights](#full-matcher) or [strict weights](docs/inference.md#strict-full-matcher) |
| Fast | You need to process large files. You accept some loss of precision for higher throughput | [Fast matcher](#fast-matcher) |

The [fast matcher](https://huggingface.co/adambuttrick/ror-set-point-matching-fast) uses a reviewer trained on difficult examples. This last training pass reduced false positives on all four tests. It also reduced recall. On unseen institutions, it prevented 11 incorrect links at a net cost of ten correct links.

The following results use **one fast model** for all four tests. The training procedure excluded the test strings and positive labels for 1,255 institutions.

| Test | Strings | Exact match | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Affiliations | 1,947 | 91.53% | 96.28% | 93.79% | 95.02% |
| DataCite | 3,000 | 94.00% | 97.50% | 95.47% | 96.47% |
| OpenAlex sample | 40,000 | 91.13% | 95.80% | 93.88% | 94.83% |
| Unseen institutions | 1,957 | 84.31% | 94.63% | 87.37% | 90.85% |

See the [comparison with the strict full model](docs/institution-suite.md) for Crossref, OpenAlex, DataCite and non-Latin strings. The [CSV](https://huggingface.co/adambuttrick/ror-set-point-matching-fast/resolve/main/evaluation/results.csv) contains all 207 aggregate rows.

## How the matcher works

Both matchers first find candidate records. The full matcher reads all candidates together. The fast matcher ranks them and sends a shorter list to the reviewer. The diagram shows the full matcher.

```mermaid
flowchart LR
    S(["Affiliation string"])
    subgraph stage1 ["Stage 1: find the candidates"]
        R["Retriever<br/>(dual encoder)"]
        L["Lexical index<br/>(names and acronyms)"]
        C["Candidate list<br/>(about 38 records,<br/>random order)"]
    end
    subgraph stage2 ["Stage 2: select the records"]
        M["Set model<br/>(cross-encoder)"]
        T["Threshold<br/>(keep p ≥ 0.5)"]
    end
    A(["Answer:<br/>ROR IDs and p"])
    S --> R
    S --> L
    R -- "top 32 records" --> C
    L -- "top 10 records" --> C
    C -- "string and<br/>candidates" --> M
    M -- "p for each<br/>candidate" --> T
    T --> A
```

### Terms

| Term | Meaning |
|---|---|
| ROR record | One organization in the ROR registry. The matcher knows the 143,284 active and inactive records of ROR data release v2.14 |
| Record text | The names, acronyms, places, types, status and related records that the models read for one ROR record |
| Token | A unit of text, for example a word or a part of a word |
| Vector | A list of numbers that a model makes from a text. Texts with similar meanings get similar vectors |
| Candidate | A ROR record that stage 1 finds for a string. Stage 2 examines only the candidates |
| p | In full mode, the calibrated probability of a link. In fast mode, the reviewer's score for that link |
| Calibrated | p is calibrated when it is equal to the frequency of correct answers. For example, 80% of the candidates with p = 0.8 are correct |
| Answer | The ROR IDs that the matcher gives for a string. An answer can be empty |

### Stage 1: find the candidates

The set model is too slow to read all 143,284 records for each string. Thus stage 1 uses two faster methods to find about 38 candidates.

The retriever is a dual encoder. Its base model is multilingual-e5-base. It changes the string and each record text separately into vectors. Thus the record vectors are made one time, and all strings use them. The retriever keeps the 32 records whose vectors have the highest dot product with the string vector. It finds records also when the string uses different words, for example a name in another language or script ([phase 3](docs/training-3-retriever.md)).

The lexical index finds records whose names or acronyms are in the string. Its code comes from openalex-affiliation-matcher v3.0.0. It reads the names, acronyms and places of the ROR records. It divides the string into windows of one or two segments, at commas and semicolons. A name matches a window when the window contains at least half the weight of the name's words. The weight of a word is its IDF (inverse document frequency). Rare words, for example "Tokyo", have a high weight. Frequent words, for example "University", have a low weight. Acronyms match as whole words with the same case. The index ranks the records by their matches. A record gets a bonus when the string contains one of its cities or countries. Records with the same score are in the order of a hash of the string and the ROR ID. Such ties are frequent, because many records have the same name. The index keeps the top 10 ([docs/inference.md](docs/inference.md#the-lexical-index)).

The lexical index finds exact names and acronyms that the retriever can miss. The retriever finds records whose names are not in the string, for example a translated or short name.

The candidate list starts with the 32 records of the retriever. The matcher then adds the lexical records that are not already in the list. It puts the list in a random order that depends only on the string. The set model trained on candidates in a random order. Thus the order does not tell it which method found a record. The set model can select only candidates. On the test splits, the candidate list holds 97.7% to 99.9% of the correct links.

### Stage 2: select the records

The set model is a cross-encoder. Its base model is mmBERT-base. It reads the string and the record texts of all its candidates together. The input has the form `[CLS] string [SEP] record 1 [SEP] record 2 [SEP] ...`. The encoder gives a vector for each token. Each of these vectors also contains information from the other parts of the input. For each candidate, a linear layer changes the mean of its token vectors into a score. Platt scaling then changes the score into a calibrated p ([phase 4](docs/training-4-set-model.md)).

The set model reads the candidates together. Thus it can learn rules that compare candidates. An example is "select the hospital, but not the university in the name of the hospital". A pair scorer reads one candidate at a time, so it cannot learn such rules.

The full matcher returns every candidate with p ≥ 0.5. Because p is calibrated, these records are more probably correct than incorrect. An empty answer means that the matcher finds no organization in the string.

### How the fast matcher selects records

The retriever also gives a vector for each token. A small model compares these vectors with the stored vectors of the candidate records. It uses the results to rank the candidates.

The reviewer reads the string with four candidates if the second score is below 0.1. Otherwise, it reads eight. The list also includes each remaining candidate with a first score of at least 0.5. The reviewer returns each record with a final score of at least 0.4377.

The reviewer uses all 22 layers of mmBERT. It saves time because it reads fewer records for each string. See [phase 5](docs/training-5-fast.md) for training details.

### The meaning of "set point"

The name comes from two parts of the matcher. The set model reads the candidates as one set. In the full matcher, p = 0.5 is the cutoff for a match.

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

See [Choose a matcher](#choose-a-matcher) for the fast model. The comparison below covers the original full matcher and the earlier systems. The training sets differ. Use the [strict comparison](docs/institution-suite.md) to measure the effect of the shorter candidate list and the reviewer.

The table gives exact match, precision and recall, in percent, on the test splits of the dataset. Exact match is the share of strings where the answer is exactly the set of records that the string names. Precision and recall are micro averages over ROR IDs. The scores come from `ror_set_point.evaluation.score`. The `affiliations_crossref`, `affiliations_openalex` and `affiliations_openalex_non_latin` configs hold the rows of `affiliations` from one source each. Thus their test splits are parts of `affiliations` test.

- "v3.0.0, local" is openalex-affiliation-matcher v3.0.0 as anyone can run it: lexical and dense candidates, the pair scorer and the chooser. It does not have the two generators that need OpenAlex services, or the teacher. Its own benchmark figures are higher, because they come from the production answers and use other labels. It trained on some strings of `affiliations_unseen_institutions`, so its row there is not a measure of new institutions.
- "Baseline" uses the design of v3.0.0: the same candidate generators, a pair scorer and a chooser ([ror-set-point-pair-scorer-baseline](https://huggingface.co/adambuttrick/ror-set-point-pair-scorer-baseline)). Its pair scorer starts from the pair scorer of v3.0.0 and also trains on teacher pairs. On `affiliations_unseen_institutions`, the baseline trained on the train split of that config. On the other splits, it trained on the labeled strings of all institutions.
- "ror-set-point" uses the released retriever and set model for Affiliations, DataCite and OpenAlex. Their training excludes the three corresponding test splits and Affiliations validation. The unseen-institutions split comes from the training pool for those models. Its row uses a separate run with all four tests, both validation splits and the 1,255 held-out institutions excluded from positive training examples. See the [evaluation protocols](docs/evaluation.md#use-of-the-test-splits).

| Test split | Strings | System | Exact match | Precision | Recall |
|---|---:|---|---:|---:|---:|
| `affiliations` | 1,947 | v3.0.0, local | 78.4 | 94.3 | 79.0 |
|  |  | Baseline | 86.1 | 96.1 | 88.1 |
|  |  | ror-set-point | 92.8 | 96.3 | 95.0 |
| `affiliations_crossref` | 447 | v3.0.0, local | 85.9 | 96.7 | 88.6 |
|  |  | Baseline | 91.7 | 97.9 | 93.9 |
|  |  | ror-set-point | 95.1 | 97.8 | 97.4 |
| `affiliations_openalex` | 751 | v3.0.0, local | 79.6 | 94.9 | 81.7 |
|  |  | Baseline | 87.5 | 96.4 | 90.3 |
|  |  | ror-set-point | 93.1 | 97.0 | 95.3 |
| `affiliations_openalex_non_latin` | 749 | v3.0.0, local | 72.6 | 91.0 | 68.3 |
|  |  | Baseline | 81.4 | 94.0 | 80.8 |
|  |  | ror-set-point | 91.2 | 94.4 | 92.9 |
| `affiliations_unseen_institutions` | 1,957 | v3.0.0, local | 77.0 | 95.9 | 80.0 |
|  |  | Baseline | 79.2 | 93.6 | 85.1 |
|  |  | ror-set-point (held-out run) | 85.2 | 95.4 | 88.1 |
| `datacite` | 3,000 | v3.0.0, local | 92.4 | 97.7 | 93.2 |
|  |  | Baseline | 91.9 | 95.1 | 95.6 |
|  |  | ror-set-point | 94.1 | 97.8 | 95.4 |
| `openalex_sample`, sample v1 | 20,000 | v3.0.0, local | 81.6 | 95.3 | 83.2 |
|  |  | Baseline | 86.9 | 95.6 | 90.0 |
|  |  | ror-set-point | 91.2 | 96.1 | 93.8 |
| `openalex_sample`, sample v2 | 20,000 | v3.0.0, local | 82.6 | 94.9 | 84.2 |
|  |  | Baseline | 88.0 | 95.2 | 91.5 |
|  |  | ror-set-point | 91.6 | 95.6 | 95.0 |

- On the 1,755 links of `affiliations_unseen_institutions` test to held-out institutions, recall of the held-out run is 90.2 micro (89.9 macro) against 86.3 micro (84.8 macro) for the baseline. On the validation split, recall is 87.6 micro (89.2 macro) against 84.9 for the baseline. On CNRS strings, recall is 84.6 (230 of 272 links). Without the CNRS strings, recall is 88.1 against 83.5. No training row of the held-out run has a held-out institution as a positive.
- On `affiliations` test, ror-set-point is right on 174 strings where the baseline is wrong. It is wrong on 44 strings where the baseline is right (exact McNemar p = 1.8 × 10⁻¹⁹). The 95% interval from the institution bootstrap is +5.2 to +8.2 points. On `affiliations_unseen_institutions` test, the counts for the held-out run are 193 and 74 (p = 2 × 10⁻¹³). The corresponding interval is +3.6 to +8.3 points.
- The full-mode run includes 1,947 strings from the unseen test in its training data. Do not use those weights to measure performance on unseen institutions. The separate strict run excluded both validation sets and all four tests. We repeated the unseen evaluation during development of the fast matcher.

[docs/evaluation.md](docs/evaluation.md) gives more results and the procedure.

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

Put one affiliation per line in `strings.txt`. These commands use the dataset's ROR v2.14 records and the fast model. Allow more than 24 GB of GPU memory for loading. We tested on an H200.

```sh
uv run hf download adambuttrick/ror-set-point-matching-train-validation-test --repo-type dataset \
    --include "data/ror_records/*" --local-dir dataset
uv run hf download adambuttrick/ror-set-point-matching-fast --local-dir fast \
    --exclude "training_data/*" "evaluation/*"
uv run python -m ror_set_point.inference.match run --fast fast \
    --records dataset/data/ror_records --input strings.txt --out answers.jsonl --workers 21
```

For JSON Lines input, use `--input strings.jsonl` with fields `id` and `text`. The output field `p` contains the reviewer scores. Do not interpret these scores as calibrated probabilities.

### Full matcher

The original full matcher uses the full-mode training data. Use the [strict weights](docs/inference.md#strict-full-matcher) for comparisons on unseen institutions.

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
| 1. Data | [docs/training-1-data.md](docs/training-1-data.md) | The records folder, `affiliations_unseen_institutions`, `teacher_judgments` | CPU, a few minutes. The teacher: 32 jobs on 1 × NVIDIA H200 each, about 50 GPU hours |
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

The fast model repository includes the strict training inputs in `training_data/`. It gives aggregate results in `evaluation/`. The original retriever and set model repositories also contain their training files.

## Licenses of the parts

| Part | License |
|---|---|
| `src/ror_set_point/inference/lexical.py` | MIT, from openalex-affiliation-matcher (the notice is in the file) |
| ROR records | CC0 |
| OpenAlex strings and institutions | CC0 |
| Teacher judgments | CC0. They come from [StartLux-Decision v1.1 27B Instant](https://huggingface.co/startlux-models/StartLux-Decision-v1.1-27B-Instant) by StartLux Labs. Its weights (CC BY-NC 4.0) are not part of this project |
| Retriever weights | MIT, from multilingual-e5-base |
| Set model weights | MIT, from mmBERT-base |
