"""Unit tests for evaluation scripts, synthetic quality scoring, and stdlib training builders."""
import collections
import io
import json
import sys
import types
from contextlib import redirect_stderr, redirect_stdout

import pytest

from ror_set_point.common.exclusions import evaluation_texts, teacher_exclusion
from ror_set_point.common.io import read_jsonl, write_jsonl
from ror_set_point.common.records import Records
from ror_set_point.common.text import (contains_acronym, contains_name, has_space_free_script, normalize_name,
                                       text_key)
from ror_set_point.evaluation import errors as errors_mod
from ror_set_point.evaluation import recall as recall_mod
from ror_set_point.evaluation import score as score_mod
from ror_set_point.training.data import records as records_step
from ror_set_point.training.retriever import build as ret_build
from ror_set_point.training.set_model import build as sm_build
from ror_set_point.training.set_model.build import mask_mentions, mention_test
from ror_set_point.training.synthetic import check as synth_check


def rid(i):
    return f"https://ror.org/0{i:07d}"


def run_cli(module, args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x"] + args)
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        module.main()
    return out.getvalue(), err.getvalue()


def make_records(tmp_path, monkeypatch):
    dump = [
        {"id": rid(1), "status": "active", "types": ["education"],
         "names": [{"value": "Peking University", "types": ["ror_display", "label"], "lang": "en"},
                   {"value": "北京大学", "types": ["label"], "lang": "zh"},
                   {"value": "PKU", "types": ["acronym"], "lang": None}],
         "locations": [{"geonames_details": {"name": "Beijing", "country_subdivision_name": None,
                                             "country_name": "China", "country_code": "CN"}}],
         "relationships": []},
        {"id": rid(2), "status": "active", "types": ["education"],
         "names": [{"value": "Kyoto University", "types": ["ror_display", "label"], "lang": "en"},
                   {"value": "KU", "types": ["acronym"], "lang": None}],
         "locations": [{"geonames_details": {"name": "Kyoto", "country_subdivision_name": None,
                                             "country_name": "Japan", "country_code": "JP"}}],
         "relationships": []},
        {"id": rid(3), "status": "active", "types": ["facility"],
         "names": [{"value": "Seoul National University", "types": ["ror_display", "label"], "lang": "en"},
                   {"value": "서울대학교", "types": ["label"], "lang": "ko"},
                   {"value": "KAIST", "types": ["acronym"], "lang": None}],
         "locations": [{"geonames_details": {"name": "Seoul", "country_subdivision_name": None,
                                             "country_name": "South Korea", "country_code": "KR"}}],
         "relationships": []},
        {"id": rid(4), "status": "active", "types": ["education"],
         "names": [{"value": "Chulalongkorn University", "types": ["ror_display", "label"], "lang": "en"},
                   {"value": "จุฬาลงกรณ์มหาวิทยาลัย", "types": ["label"], "lang": "th"}],
         "locations": [{"geonames_details": {"name": "Bangkok", "country_subdivision_name": None,
                                             "country_name": "Thailand", "country_code": "TH"}}],
         "relationships": []},
        {"id": rid(901), "status": "withdrawn", "types": ["education"],
         "names": [{"value": "Old PKU", "types": ["ror_display"], "lang": None}],
         "locations": [], "relationships": [{"type": "successor", "id": rid(1), "label": "Peking University"}]},
        {"id": rid(902), "status": "withdrawn", "types": ["education"],
         "names": [{"value": "Gone Org", "types": ["ror_display"], "lang": None}],
         "locations": [], "relationships": []},
    ]
    (tmp_path / "ror.json").write_text(json.dumps(dump), encoding="utf-8")
    write_jsonl(str(tmp_path / "inst.jsonl.gz"), [
        {"id": "10", "ror": rid(1), "status": "active"},
        {"id": "20", "ror": rid(901), "status": "withdrawn"},
    ])
    run_cli(records_step, ["--ror", str(tmp_path / "ror.json"),
                           "--openalex-institutions", str(tmp_path / "inst.jsonl.gz"),
                           "--out", str(tmp_path / "records")], monkeypatch)
    return str(tmp_path / "records")


def test_space_free_name_matching_thai_combining_marks_acronyms_and_punctuation_keys():
    assert has_space_free_script("北京大学")
    assert has_space_free_script("서울대학교")
    assert has_space_free_script("จุฬาลงกรณ์มหาวิทยาลัย")
    assert not has_space_free_script("Kyoto University")

    # Combining marks in Thai stay attached instead of becoming spaces
    thai_name = normalize_name("จุฬาลงกรณ์มหาวิทยาลัย")
    assert " " not in thai_name
    assert contains_name("", normalize_name("คณะวิทยาศาสตร์จุฬาลงกรณ์มหาวิทยาลัย"), thai_name)

    # Mixed-script alias enforces space boundary on its Latin edge
    assert not contains_name("", normalize_name("mit東京大学"), normalize_name("it東京"))
    assert contains_name("", normalize_name("dept it東京大学"), normalize_name("it東京"))

    # ASCII acronyms match when adjacent to CJK/Hangul, not inside ASCII words
    assert contains_acronym("KAIST전산학부", "KAIST")
    assert not contains_acronym("SKAIST전산학부", "KAIST")
    assert not contains_acronym("kaist전산학부", "KAIST")

    # Punctuation-only strings do not collide with one another
    assert text_key("-") != text_key("---")
    assert text_key("-") != text_key(".")
    assert text_key("  ") == ""


def test_score_excludes_equal_to_in_paired_bootstrap_and_groups_and_resolves_train(tmp_path, monkeypatch):
    rec = make_records(tmp_path, monkeypatch)
    gold = [
        {"id": "g1", "text": "Leaked String", "ror_ids": [rid(1)]},
        {"id": "g2", "text": "Fresh PKU, Beijing", "ror_ids": [rid(1)]},
        {"id": "g3", "text": "Fresh Kyoto, Japan", "ror_ids": [rid(2)]},
        {"id": "g4", "text": "Fresh Seoul", "ror_ids": [rid(3)]},
        {"id": "g5", "text": "Gone Org Only", "ror_ids": [rid(902)]},
    ]
    train_lab = [{"id": "t1", "text": "Leaked String", "ror_ids": [rid(901)]}]  # withdrawn -> rid(1)
    train_stage1 = [{"s": "Some Teacher", "c": [rid(2), rid(3)], "y": [0.9, 0.1]}]  # compiled stage1 format
    sys_a = [
        {"id": "g1", "ror_ids": [rid(1)]},  # leaked: only A gets right if not excluded
        {"id": "g2", "ror_ids": [rid(1)]},
        {"id": "g3", "ror_ids": []},
        {"id": "g4", "ror_ids": []},
    ]
    sys_b = [
        {"id": "g1", "ror_ids": []},
        {"id": "g2", "ror_ids": [rid(901)]},  # withdrawn -> resolves to rid(1) and logged in sink
        {"id": "g3", "ror_ids": [rid(2)]},
        {"id": "g4", "ror_ids": [rid(3)]},
        {"id": "g5", "ror_ids": []},  # matches dropped gold row: must NOT emit spurious extra warning
    ]
    for name, rows in (("gold", gold), ("train_lab", train_lab), ("train_stage1", train_stage1),
                       ("sys_a", sys_a), ("sys_b", sys_b)):
        write_jsonl(str(tmp_path / f"{name}.jsonl"), rows)
    (tmp_path / "grp.txt").write_text(f"{rid(1)}\n{rid(3)}\n", encoding="utf-8")

    out, err = run_cli(score_mod, [
        "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
        "--train", str(tmp_path / "train_lab.jsonl"), str(tmp_path / "train_stage1.jsonl"),
        "--exclude-equal-to", str(tmp_path / "train_lab.jsonl"),
        "--record-group", "held", str(tmp_path / "grp.txt"),
        "--system", "A", str(tmp_path / "sys_a.jsonl"),
        "--system", "B", str(tmp_path / "sys_b.jsonl"),
        "--paired", "--bootstrap", "100", "--drop-unresolved-gold",
    ], monkeypatch)

    # Zero spurious warnings on stderr (even for sys_b which contains dropped g5)
    assert err == ""
    assert "Gold rows with an unresolved label: 1 (dropped)." in out
    assert "3 strings (excluding 1 equal to a training string)" in out
    assert "| A | B | 0 | 2 |" in out
    assert "| held | 2 | 2 | 2 | 50.0 | 50.0 | 50.0 | 100.0 | 100.0 | 100.0 |" in out
    assert "(2 known, 1 new)" in out
    assert "institution-cluster bootstrap resamples" in out
    assert "G_eff" in out
    assert "Paired institution-cluster bootstrap" in out
    assert "answers_withdrawn_to_successor" in out


def test_load_known_reads_compiled_formats_and_rejects_unknown_schema(tmp_path, monkeypatch):
    rec = make_records(tmp_path, monkeypatch)
    ids = Records(rec)
    write_jsonl(str(tmp_path / "ret.jsonl"), [{"q": "x", "pos": rid(901), "pos_all": [rid(901), rid(2)]}])
    write_jsonl(str(tmp_path / "s1.jsonl"), [{"s": "y", "c": [rid(3), rid(4)], "y": [0.8, 0.2]}])
    assert score_mod.load_known([str(tmp_path / "ret.jsonl"), str(tmp_path / "s1.jsonl")], ids) == {rid(1), rid(2), rid(3)}

    write_jsonl(str(tmp_path / "bad.jsonl"), [{"foo": "bar"}])
    with pytest.raises(SystemExit, match="no rows with ror_ids"):
        score_mod.load_known([str(tmp_path / "bad.jsonl")], ids)


def test_score_warns_on_missing_answer_ids(tmp_path, monkeypatch):
    rec = make_records(tmp_path, monkeypatch)
    write_jsonl(str(tmp_path / "gold.jsonl"), [
        {"id": "1", "text": "Kyoto University", "ror_ids": [rid(2)]},
        {"id": "2", "text": "Peking University", "ror_ids": [rid(1)]},
    ])
    write_jsonl(str(tmp_path / "ans.jsonl"), [{"id": "1", "ror_ids": [rid(2)]}])
    out, err = run_cli(score_mod, [
        "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
        "--system", "m", str(tmp_path / "ans.jsonl"),
    ], monkeypatch)
    assert "1 missing treated as empty" in err
    assert "1 missing treated as empty" in out


def test_recall_deduplicates_resolved_handles_eval_format_and_lexical_cap(tmp_path, monkeypatch):
    class FakeLexical:
        def __init__(self, records):
            pass

        def top_many(self, texts, k, workers=1):
            return [[rid(3), rid(4)] for _ in texts]

    fake_mod = types.ModuleType("ror_set_point.inference.lexical")
    fake_mod.LexicalIndex = FakeLexical
    monkeypatch.setitem(sys.modules, "ror_set_point.inference.lexical", fake_mod)

    rec = make_records(tmp_path, monkeypatch)
    write_jsonl(str(tmp_path / "gold.jsonl"), [
        {"id": "1", "text": "Leaked", "ror_ids": [rid(2)]},
        {"id": "2", "text": "Peking and Kyoto", "ror_ids": [rid(1), rid(2)]},
        {"id": "3", "text": "Only Lexical", "ror_ids": [rid(3)]},  # absent from dense lists -> lexical fallback!
    ])
    write_jsonl(str(tmp_path / "train.jsonl"), [{"id": "t", "text": "Leaked", "ror_ids": [rid(901)]}])
    # rid(901) resolves to rid(1), colliding with rid(1) at rank 2: deduplication keeps rid(2) at top 2
    write_jsonl(str(tmp_path / "cands.jsonl"), [
        {"set": "val", "id": "1", "ids": [rid(3)]},
        {"set": "val", "id": "2", "ids": [rid(901), rid(1), rid(2)]},
    ])
    out, err = run_cli(recall_mod, [
        "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
        "--train", str(tmp_path / "train.jsonl"),
        "--exclude-equal-to", str(tmp_path / "train.jsonl"),
        "--candidates", "ret", str(tmp_path / "cands.jsonl"), "--set", "val",
        "--ks", "2", "--lexical", "--union-k", "2", "--lexical-k", "2", "--cap", "3",
    ], monkeypatch)
    # Row 2 top-2 hits BOTH rid(1) and rid(2) (2 of 3 total links = 66.7%)
    assert "| ret top 2 | 1.0 | 66.7 |" in out
    # Union keeps lexical rid(3) for row 3 (missing from dense) -> 3 of 3 links = 100.0%, capped at 3 per string
    assert "| ret top 2 + lexical top 2 | 2.5 | 100.0 |" in out
    assert "excluding 1 equal to a training string" in out
    assert "1 missing" in err

    # Also accepts eval.jsonl.gz format ({set, k, s, c})
    write_jsonl(str(tmp_path / "eval_c.jsonl"), [
        {"set": "val", "k": "2", "s": "Peking and Kyoto", "c": [rid(901), rid(2)]},
        {"set": "val", "k": "3", "s": "Only Lexical", "c": [rid(3)]},
    ])
    out_ev, _ = run_cli(recall_mod, [
        "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
        "--exclude-equal-to", str(tmp_path / "train.jsonl"),
        "--candidates", "ev", str(tmp_path / "eval_c.jsonl"), "--set", "val",
    ], monkeypatch)
    assert "| ev | 1.5 | 100.0 |" in out_ev

    with pytest.raises(SystemExit, match="has no rows for --set 'typo'"):
        run_cli(recall_mod, [
            "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
            "--candidates", "ret", str(tmp_path / "cands.jsonl"), "--set", "typo",
        ], monkeypatch)


def test_errors_resolves_answers_openalex_thai_kaist_and_ids_candidates(tmp_path, monkeypatch):
    rec = make_records(tmp_path, monkeypatch)
    write_jsonl(str(tmp_path / "gold.jsonl"), [
        {"id": "1", "text": "北京大学物理学院", "ror_ids": [rid(1)]},
        {"id": "2", "text": "คณะวิทยาศาสตร์จุฬาลงกรณ์มหาวิทยาลัย", "ror_ids": [rid(4)]},
        {"id": "3", "text": "KAIST전산학부", "ror_ids": [rid(3)]},
    ])
    write_jsonl(str(tmp_path / "ans_oa.jsonl"), [
        {"id": "1", "ids": ["20"]},  # OpenAlex 20 -> withdrawn rid(901) -> active rid(1)
        {"id": "2", "ids": []},
        {"id": "3", "ids": []},
    ])
    write_jsonl(str(tmp_path / "cands_ids.jsonl"), [
        {"id": "1", "ids": [rid(1)]},
        {"id": "2", "ids": [rid(4)]},
        {"id": "3", "ids": [rid(1)]},
    ])
    out, _ = run_cli(errors_mod, [
        "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
        "--system", "oa", str(tmp_path / "ans_oa.jsonl"), str(tmp_path / "cands_ids.jsonl"),
    ], monkeypatch)
    assert "| named by: name | 2 | 50.0 | 1 |" in out
    assert "| named by: acronym only | 1 | 0.0 | 1 |" in out
    assert "named by: neither" not in out
    assert "not a candidate 1; a candidate below the threshold 1." in out

    write_jsonl(str(tmp_path / "bad_cands.jsonl"), [{"id": "1", "foo": []}])
    with pytest.raises(SystemExit, match="has no candidates, c or ids field"):
        run_cli(errors_mod, [
            "--gold", str(tmp_path / "gold.jsonl"), "--records", rec,
            "--system", "oa", str(tmp_path / "ans_oa.jsonl"), str(tmp_path / "bad_cands.jsonl"),
        ], monkeypatch)


def test_synthetic_check_weighted_interval_zero_clamping_renorm_and_unsure(tmp_path, monkeypatch):
    # All-zero strata: 0.0% must lie inside its own interval (lo == 0.0) and hi > 0.01
    lo0, hi0 = synth_check.weighted_interval([(0.688, 0, 60), (0.125, 0, 60), (0.088, 0, 60), (0.099, 0, 60)])
    assert lo0 == 0.0 and hi0 > 0.01

    # 3 strata 0/60, 1 stratum 2/60 -> upper bound reflects 68.8% mass at 0/60
    lo, hi = synth_check.weighted_interval([(0.688, 0, 60), (0.125, 0, 60), (0.088, 2, 60), (0.099, 0, 60)])
    assert 0.0 <= lo < hi and hi > 0.015

    # Active-stratum weight renormalization when a stratum has n == 0
    lo_r, hi_r = synth_check.weighted_interval([(0.5, 30, 60), (0.5, 0, 0)])
    assert 0.35 < lo_r < 0.5 < hi_r < 0.65

    rec = make_records(tmp_path, monkeypatch)
    synth = [{"id": "b0000:c1:0", "text": "北京大学", "ror_ids": [rid(1)], "ror_id": rid(1),
              "form": "full", "confidence": "high", "language": "Chinese (Simplified)"}]
    write_jsonl(str(tmp_path / "synth.jsonl"), synth)
    chk = tmp_path / "work" / "check"
    chk.mkdir(parents=True)
    write_jsonl(str(chk / "key.jsonl"), [{"item": "han000", "group": "han_kana_hangul", **synth[0]}])
    for g in synth_check.script_groups():
        rows = ([{"id": "han000", "org": "unsure", "form": "natural", "labels": "right", "note": ""}]
                if g == "han_kana_hangul" else [])
        write_jsonl(str(chk / f"verdicts_{g}.jsonl"), rows)
    out, _ = run_cli(synth_check, [
        "score", "--dir", str(tmp_path / "work"), "--synthetic", str(tmp_path / "synth.jsonl"),
        "--records", rec,
    ], monkeypatch)
    assert "unsure organization" in out
    assert "high 0 wrong / 1 unsure of 1" in out


def test_exclusions_full_institution_build_and_strict_does_not_shield_negatives(tmp_path, monkeypatch):
    rec = make_records(tmp_path, monkeypatch)
    # Soft held-out score p=0.2 is kept at default min_p=0.5, excluded at min_p=0.1
    row = {"text": "Some Lab", "judgments": [{"ror_id": rid(3), "p": 0.2}]}
    assert teacher_exclusion(row, {rid(3)}, set(), min_p=0.5) is None
    assert teacher_exclusion(row, {rid(3)}, set(), min_p=0.1) == "names a held-out record"

    # Punctuation-only eval string "-" does not exclude "."
    write_jsonl(str(tmp_path / "punct.jsonl"), [{"id": "p", "text": "-", "ror_ids": []}])
    ev_norm = evaluation_texts([str(tmp_path / "punct.jsonl")])
    assert teacher_exclusion({"text": "-", "judgments": []}, set(), ev_norm) == "equal to an evaluation string"
    assert teacher_exclusion({"text": ".", "judgments": []}, set(), ev_norm) is None

    write_jsonl(str(tmp_path / "held.jsonl"), [{"ror": rid(3)}])
    write_jsonl(str(tmp_path / "teacher.jsonl"), [
        {"id": "t1", "text": "Peking University",
         "judgments": [{"ror_id": rid(1), "p": 0.95}, {"ror_id": rid(3), "p": 0.01}, {"ror_id": rid(2), "p": 0.01}]},
        {"id": "t2", "text": "Secret Test String", "judgments": [{"ror_id": rid(1), "p": 0.95}]},
    ])
    # Two labeled files with colliding id "1" and an unresolved withdrawn id rid(901) -> rid(1)
    write_jsonl(str(tmp_path / "lab_a.jsonl"), [
        {"id": "1", "text": "Old PKU Lab", "ror_ids": [rid(901)]},
        {"id": "2", "text": "Secret Test String", "ror_ids": [rid(2)]},
    ])
    write_jsonl(str(tmp_path / "lab_b.jsonl"), [
        {"id": "1", "text": "Kyoto University", "ror_ids": [rid(2)]},
    ])
    write_jsonl(str(tmp_path / "lab_negs.jsonl"), [
        {"id": "0:1", "ror_ids": [rid(3), rid(2)]},
        {"id": "1:1", "ror_ids": [rid(3), rid(1)]},
    ])
    write_jsonl(str(tmp_path / "val.jsonl"), [{"id": "v1", "text": "Val Org", "ror_ids": [rid(1)]}])
    write_jsonl(str(tmp_path / "test.jsonl"), [{"id": "te1", "text": "Secret Test String", "ror_ids": [rid(1)]}])

    # Full-institution build (no --held-out, multiple --labelled files with withdrawn IDs)
    run_cli(ret_build, [
        "--records", rec, "--teacher", str(tmp_path / "teacher.jsonl"),
        "--labelled", str(tmp_path / "lab_a.jsonl"), str(tmp_path / "lab_b.jsonl"),
        "--labelled-negatives", str(tmp_path / "lab_negs.jsonl"),
        "--eval", "val", str(tmp_path / "val.jsonl"),
        "--exclude-texts", str(tmp_path / "test.jsonl"),
        "--out", str(tmp_path / "ret_full"),
    ], monkeypatch)
    train_full = list(read_jsonl(str(tmp_path / "ret_full" / "train.jsonl.gz")))
    queries_full = list(read_jsonl(str(tmp_path / "ret_full" / "queries.jsonl.gz")))
    manifest_full = json.loads((tmp_path / "ret_full" / "manifest.json").read_text(encoding="utf-8"))
    # Withdrawn rid(901) was resolved to active rid(1)
    assert any(r["q"] == "Old PKU Lab" and r["pos"] == rid(1) for r in train_full)
    assert all(r["pos"] != rid(901) for r in train_full)
    # Colliding IDs were namespaced "0:1" and "1:1"
    assert {q["id"] for q in queries_full if q["set"] == "labelled"} == {"0:1", "1:1"}
    # Test string excluded from training and absent from queries; manifest hashes eval & exclude_texts
    assert all(r["q"] != "Secret Test String" for r in train_full)
    assert all(q["text"] != "Secret Test String" for q in queries_full)
    assert "val" in manifest_full["eval_inputs"]
    assert len(manifest_full["exclude_texts"]) == 1 and manifest_full["exclude_texts"][0]["path"] == "test.jsonl"

    # --strict build: leaves held-out out of synthetic positives, but does NOT shield held-out from negatives
    write_jsonl(str(tmp_path / "synth.jsonl"), [
        {"text": "北京大学", "ror_ids": [rid(1)], "ror_id": rid(1)},
        {"text": "서울대학교", "ror_ids": [rid(3)], "ror_id": rid(3)},
    ])
    run_cli(ret_build, [
        "--records", rec, "--teacher", str(tmp_path / "teacher.jsonl"),
        "--labelled", str(tmp_path / "lab_a.jsonl"), str(tmp_path / "lab_b.jsonl"),
        "--labelled-negatives", str(tmp_path / "lab_negs.jsonl"),
        "--synthetic", str(tmp_path / "synth.jsonl"),
        "--held-out", str(tmp_path / "held.jsonl"), "--strict",
        "--eval", "val", str(tmp_path / "val.jsonl"),
        "--exclude-texts", str(tmp_path / "test.jsonl"),
        "--out", str(tmp_path / "ret_strict"),
    ], monkeypatch)
    train_strict = list(read_jsonl(str(tmp_path / "ret_strict" / "train.jsonl.gz")))
    assert all(r["pos"] != rid(3) for r in train_strict)
    assert any(rid(3) in r["negs"] for r in train_strict)


def test_set_model_build_cap_overwrite_c_raw_normalized_folds_and_stage1_only_mask(tmp_path, monkeypatch):
    class FakeLexical:
        def __init__(self, records):
            pass

        def top_many(self, texts, k, workers=1):
            return [[rid(2), rid(4)] for _ in texts]

    fake_mod = types.ModuleType("ror_set_point.inference.lexical")
    fake_mod.LexicalIndex = FakeLexical
    monkeypatch.setitem(sys.modules, "ror_set_point.inference.lexical", fake_mod)

    rec = make_records(tmp_path, monkeypatch)
    write_jsonl(str(tmp_path / "held.jsonl"), [{"ror": rid(3)}])
    write_jsonl(str(tmp_path / "teacher.jsonl"), [
        {"id": "t1", "text": "KAIST전산학부, Peking University",
         "judgments": [{"ror_id": rid(1), "p": 0.9}, {"ror_id": rid(3), "p": 0.0}]},
        {"id": "t2", "text": "Secret Test String", "judgments": [{"ror_id": rid(1), "p": 0.9}]},
    ])
    write_jsonl(str(tmp_path / "labelled.jsonl"), [
        {"id": "l1", "text": "Kyoto University!", "ror_ids": [rid(901)]},  # withdrawn -> rid(1), missing from cap=2
        {"id": "l2", "text": "kyoto   university", "ror_ids": [rid(2)]},  # same normalized text -> same fold
        {"id": "l3", "text": "Secret Test String", "ror_ids": [rid(2)]},
    ])
    write_jsonl(str(tmp_path / "synth.jsonl"), [
        {"text": "北京大学", "ror_ids": [rid(1)], "ror_id": rid(1)},
        {"text": "서울대학교", "ror_ids": [rid(3)], "ror_id": rid(3)},  # held-out -> dropped by --strict
    ])
    write_jsonl(str(tmp_path / "val.jsonl"), [{"id": "v1", "text": "Val Org", "ror_ids": [rid(1)]}])
    write_jsonl(str(tmp_path / "test.jsonl"), [{"id": "te1", "text": "Secret Test String", "ror_ids": [rid(1)]}])
    write_jsonl(str(tmp_path / "topk.jsonl.gz"), [
        {"set": "teacher", "id": "t1", "ids": [rid(1), rid(3)]},
        {"set": "labelled", "id": "l1", "ids": [rid(2), rid(3)]},  # fills cap=2; rid(1) overwrites one real candidate
        {"set": "labelled", "id": "l2", "ids": [rid(2), rid(3)]},
        {"set": "synthetic", "id": 0, "ids": [rid(1), rid(2)]},
        {"set": "val", "id": "v1", "ids": [rid(1), rid(2)]},
    ])

    run_cli(sm_build, [
        "--records", rec, "--retrieved", str(tmp_path / "topk.jsonl.gz"),
        "--teacher", str(tmp_path / "teacher.jsonl"), "--labelled", str(tmp_path / "labelled.jsonl"),
        "--synthetic", str(tmp_path / "synth.jsonl"), "--held-out", str(tmp_path / "held.jsonl"),
        "--eval", "val", str(tmp_path / "val.jsonl"),
        "--exclude-texts", str(tmp_path / "test.jsonl"),
        "--cap", "2", "--strict", "--mask-mentions", "--out", str(tmp_path / "set_data"),
    ], monkeypatch)

    s1 = list(read_jsonl(str(tmp_path / "set_data" / "stage1.jsonl.gz")))
    s2 = list(read_jsonl(str(tmp_path / "set_data" / "stage2.jsonl.gz")))
    ev = list(read_jsonl(str(tmp_path / "set_data" / "eval.jsonl.gz")))
    manifest = json.loads((tmp_path / "set_data" / "manifest.json").read_text(encoding="utf-8"))

    # Test string excluded everywhere and hashed in manifest
    assert all(r["s"] != "Secret Test String" for r in s1 + s2 + ev)
    assert [r["set"] for r in ev] == ["val"]
    assert "val" in manifest["eval_inputs"] and manifest["exclude_texts"][0]["path"] == "test.jsonl"
    # Stage 1 teacher row masks mentioned zero-positive rid(3) via "KAIST전산학부"; stage 2 stays unmasked
    t1 = next(r for r in s1 if r["src"] == "teacher")
    assert t1["m"][t1["c"].index(rid(3))] == 0
    assert all("m" not in r for r in s2)
    # Duplicate normalized strings l1 and l2 get the exact same fold
    by_k = {r["k"]: r for r in s2}
    assert by_k["l1"]["fold"] == by_k["l2"]["fold"]
    # l1 had rid(901)->rid(1) inserted by overwriting one candidate at cap=2; c_raw keeps BOTH original raw candidates
    assert rid(1) in by_k["l1"]["c"] and len(by_k["l1"]["c"]) == 2
    assert set(by_k["l1"]["c_raw"]) == {rid(2), rid(3)}
    assert by_k["l1"]["y_raw"] == [0.0, 0.0] and by_k["l1"]["missed"] == 1
    assert "c_raw" not in by_k["l2"]


def test_mention_test_cooccurring_cjk_standalone_and_superstring(tmp_path):
    records = [
        {"ror_id": "r10", "name": "Tsinghua University", "acronyms": [],
         "labels": [{"v": "清华大学", "lang": "zh"}], "aliases": []},
        {"ror_id": "r11", "name": "Beijing Tsinghua Changgung Hospital", "acronyms": [],
         "labels": [{"v": "清华大学附属北京清华长庚医院", "lang": "zh"}], "aliases": []},
        # Non-unique gold name still suppresses contained candidate name
        {"ror_id": "r20", "name": "Shared Superstring Hospital", "acronyms": [], "labels": [], "aliases": []},
        {"ror_id": "r21", "name": "Shared Superstring Hospital", "acronyms": [], "labels": [], "aliases": []},
        {"ror_id": "r22", "name": "Superstring", "acronyms": [], "labels": [], "aliases": []},
    ]
    m = mention_test(records)
    assert not m("清华大学附属北京清华长庚医院", "r10", gold=["r11"])
    assert m("清华大学物理系; 清华大学附属北京清华长庚医院", "r10", gold=["r11"])
    assert not m("Shared Superstring Hospital, City", "r22", gold=["r20"])
