# Training phase 2: synthetic strings in non-Latin scripts

Affiliations often use a local script. Many ROR records have few names in that script. For some institutions, the labeled data has few local examples. A language model writes extra strings for records in 51 countries. Each string gets the label of the source record and any other records that the model says it names. A separate check measures errors.

The dataset contains 133,757 strings in `synthetic_non_latin`. Use this configuration to train the retriever and set model. Follow the steps below only to generate new strings.

For the fast matcher, use the [strict exclusions](training-1-data.md#strings-that-training-does-not-use) in phases 3 and 4. They remove 2,871 strings with held-out labels and 8 more that match evaluation strings. This leaves 130,878 synthetic strings. The [difficult examples in phase 5](training-5-fast.md) come from human labels.

## Inputs

- Use `data/ror_records` from the dataset or the records folder from [phase 1](training-1-data.md).
- Sign in to the [Codex CLI](https://github.com/openai/codex). The released strings came from the model `gpt-6.1-sol` with reasoning effort `low`.

## Countries and scripts

The script selects active and inactive records by the country of the first place in each record.

| Script group | Countries |
|---|---|
| Han, kana and Hangul | CN, TW, HK, MO, JP, KR, KP |
| Cyrillic | RU, UA, BY, KZ, KG, TJ, MN, BG, RS, MK |
| Arabic script | IR, AF, EG, SA, AE, IQ, JO, LB, SY, PS, KW, QA, BH, OM, YE, LY, SD, DZ, MA, TN, MR |
| Other | TH, LA, KH, MM, GR, CY, IL, GE, AM, ET, BD, NP, LK |

`languages()` in `src/ror_set_point/training/synthetic/generate.py` gives the language for each country.

## Step 1: make the batches

```
uv run python -m ror_set_point.training.synthetic.generate batches --records dataset/data/ror_records --dir synthetic
```

The script sorts records by the SHA-256 hash of the ROR ID. It puts up to 40 records in each batch. For ROR v2.14, this gives 32,605 records in 816 batches.

Each record in a batch has its names, place, types, language and related records (a maximum of 8 for each relation).

## Step 2: run the language model

Run two batches first.

```
uv run python -m ror_set_point.training.synthetic.generate run --records dataset/data/ror_records --dir synthetic --limit 2 --workers 2 -v
```

Then run all batches.

```
uv run python -m ror_set_point.training.synthetic.generate run --records dataset/data/ror_records --dir synthetic --workers 8 -v
```

The script makes one `codex exec` call for each batch. It disables the shell, shell snapshots, skills and web search. It uses a read-only sandbox and discards the session. The prompt supplies the data. The output must follow a JSON schema.

For each record, the model writes four required forms. It can add a fifth form when a second script or language is common.

| Form | Content |
|---|---|
| `full` | The full local name, usually with the city or address |
| `unit` | A department, faculty or laboratory inside the organization, then the organization |
| `short` | A usual local abbreviation or short name |
| `mixed` | A mixed or transliterated form, for example a local-script name with an English unit |
| `other_script` | Only when a second script is usual in the country, for example Russian for a Kazakh organization |

The model lists the related records that each string names, and gives a confidence (`high` or `low`). It gives `low` when it does not know an established local name and must translate.

The script checks each result against these requirements.

- Include every record in the batch once.
- Give each record 4 or 5 strings, including `full`, `unit`, `short` and `mixed`.
- Give each string nonempty text.
- Use only the related records on the source card for additional labels.

By default, the script makes up to 3 attempts per batch. If the run stops, repeat the command. The script skips batches with saved results.

With 8 calls at a time and about 2 minutes for each call, the 816 batches take about 3.5 hours.

## Step 3: collect the strings

```
uv run python -m ror_set_point.training.synthetic.generate collect --records dataset/data/ror_records --dir synthetic -v
```

The script writes `synthetic/synthetic.jsonl`. Each row contains `id`, `text`, `ror_ids`, `ror_id` (the source record), `form`, `confidence` and `language`. The source record comes first in `ror_ids`. The related records follow. The guidelines include a parent organization if the string names it.

| Count | Value |
|---|---:|
| Strings | 133,757 |
| Strings with confidence high | 121,927 |
| Strings with confidence low | 11,830 |
| Strings of each of the forms `full`, `unit`, `short` and `mixed` | 32,605 |
| Strings of the form `other_script` | 3,337 |
| Strings that name a related record | 7,237 |
| Strings in Han, kana and Hangul | 92,072 |
| Strings in Cyrillic | 16,705 |
| Strings in Arabic script | 11,731 |
| Strings in other scripts | 13,249 |

## Step 4: check a sample

```
uv run python -m ror_set_point.training.synthetic.check sample --dir synthetic --synthetic synthetic/synthetic.jsonl \
    --records dataset/data/ror_records
```

The step takes 60 strings from each script group (240 in all). It writes `synthetic/check/items_<group>.json` for the judges. The judges see the string, the record (names, place, types, status and related records) and the names of the labeled records. They do not see the form, the confidence or the batch.

Give each file and the annotation guidelines v1.2 to a person or a model from a different family. Ask the judge to write one row per item in `synthetic/check/verdicts_<group>.jsonl`.

| Field | Values | Meaning |
|---|---|---|
| `id` | the item id | |
| `org` | `right`, `wrong`, `unsure` | Use `wrong` if the string names another organization or a local reader would not recognize this one |
| `form` | `natural`, `unnatural` | Use `unnatural` for wording a local researcher would avoid. An example is a literal translation of an established local name |
| `labels` | `right`, `missing`, `extra`, `both` | Use `missing` for a named organization without a label. Use `extra` for a label the text or guidelines do not support |
| `note` | text | |

Score the verdicts.

```
uv run python -m ror_set_point.training.synthetic.check score --dir synthetic --synthetic synthetic/synthetic.jsonl \
    --records dataset/data/ror_records
```

The script reports wrong organizations, uncertain organizations, unnatural forms and wrong labels. Each group has a Wilson 95% interval. The summary weights each group by its share of strings and uses a stratified Jeffreys 95% interval. This interval allows for errors even in groups with no observed errors. Use the strings only if the weighted rate of wrong organizations is at most 10%.

| Group | Strings | Wrong organization | Unnatural form | Wrong labels |
|---|---:|---:|---:|---:|
| Han, kana and Hangul | 92,072 | 0 of 60 | 2 of 60 | 2 of 60 |
| Cyrillic | 16,705 | 0 of 60 | 14 of 60 | 5 of 60 |
| Arabic script | 11,731 | 2 of 60 | 18 of 60 | 4 of 60 |
| Other | 13,249 | 0 of 60 | 15 of 60 | 0 of 60 |
| Weighted | 133,757 | 0.3% | 10.3% | 3.9% |

Most unnatural forms are the `mixed` form, which mixes an English unit with a local-script name. These strings are kept, because they occur in real affiliations too. The label errors had two patterns. Step 5 corrects them.

## Step 5: apply the label rules

```
uv run python -m ror_set_point.training.synthetic.fix_labels --synthetic synthetic/synthetic.jsonl --records dataset/data/ror_records \
    --out synthetic/synthetic_fixed.jsonl -v
```

| Rule | Strings | What changes | Count for the released strings |
|---|---|---|---|
| 1 | The source record is not healthcare, and the string names the Russian Academy of Sciences (РАН, or "Российская академия наук") | The Academy is added as a label. A named Siberian, Ural or Far Eastern branch is also added | 898 strings, 1,067 labels added |
| 2 | The source record is healthcare | Labels whose record is not healthcare are dropped. An organization that is only a part of a hospital's name is not labeled | 1,931 strings, 1,955 labels dropped |

The output has the same rows in the same order. This file is the `synthetic_non_latin` config, and phases 3 and 4 read it.

A check of 40 healthcare strings found 36 correct removals and 3 correct decisions to keep labels. In one case, rule 2 removed a parent agency that the string named as part of a research institute.

## IDs

`generate collect` gives each string the ID `<batch>:<record key>:<n>`. The command `check sample` uses this ID to find the source record. Keep the rows in their original order. Phases 3 and 4 identify each synthetic string by its line number.
