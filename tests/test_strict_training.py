import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from ror_set_point.common.io import sha256
from ror_set_point.inference.interaction_alignment import AlignedInputs


@pytest.fixture
def jobs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "jobs"))


def test_filtered_teacher_rows_preserve_candidate_and_text_alignment(jobs, tmp_path, monkeypatch):
    import interaction
    from interaction_teacher import filter_distillation

    idx = np.full((3, 42), -1, dtype=np.int32)
    idx[:, :2] = [[0, 1], [0, 1], [1, 0]]
    p = np.zeros_like(idx, dtype=np.float32)
    p[:, :2] = [[.9, .49], [.99, .5], [.01, .8]]
    filtered = filter_distillation(dict(index=idx, prob=p, lex=idx), np.array([False, True]))
    assert filtered["keep"].tolist() == [True, False, True]
    save_file(filtered, str(tmp_path / "0000.safetensors"))
    path = tmp_path / "stage1"
    path.write_text("train")
    monkeypatch.setattr(interaction, "STAGE1", str(path))
    monkeypatch.setattr(interaction, "examples", lambda *_: iter(["keep", "drop", "last"]))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(
        rows=3, stage1=sha256(path), threshold=.5, weights="w", records="r", held_out="h", dropped=1)))

    def prepare(texts, saved):
        assert texts == ["keep", "last"]
        return AlignedInputs(saved[0], saved[1], saved[1], saved[1], saved[1])

    table = SimpleNamespace(device="cpu", key={"weights": "w", "records": "r"}, prepare=prepare)
    texts, batch, y = interaction.teacher_rows(table, tmp_path, with_texts=True)
    assert texts == ["keep", "last"] and batch.index[:, 0].tolist() == [0, 1]
    np.testing.assert_allclose(y.numpy(), p[[0, 2]])


def test_unseen_teacher_predictions_are_masked_from_gate_and_removed_from_student(jobs, monkeypatch):
    import interaction
    from strict_fit import check_stage

    batch = SimpleNamespace(index=torch.tensor([[0, 1, -1]]))
    ids = ["held", "other"]
    table = SimpleNamespace(prepare=lambda *args: batch, device="cpu", aligned=True,
                            m=SimpleNamespace(retriever=SimpleNamespace(ids=ids)))
    human = dict(s="training", k="id", c=ids, y=[0., 1.])
    oof = dict(k="id", c=ids, z=[2., 2.])
    monkeypatch.setattr(interaction, "read_jsonl", lambda path: [oof if "oof" in path else human])
    monkeypatch.setattr(interaction, "open", lambda *_: io.StringIO('{"calibration":{"a":1,"b":0}}'), raising=False)
    held = torch.tensor([True, False])
    full = interaction.labelled_rows(table, None, [], held_out=set())
    with pytest.raises(ValueError, match="held-out positive"):
        check_stage(full, held)
    clean = interaction.labelled_rows(table, None, [], held_out={"held"})
    # Held-out OOF positive keeps human gold negative 0.0 in target while masking teachers to -1.0 so gate_data ignores it.
    assert clean[1][0, 0] == 0 and clean[2][0, 0] == -1
    assert clean[1][0, 1] == full[1][0, 1]
    assert check_stage(clean, held)["held_out_positives"] == 0
    texts, _, targets = interaction.labelled_rows(table, None, [], held_out={"held"}, with_texts=True)
    assert texts == ["training"] and torch.equal(targets, clean[1])
    oof.update(c=["held"], z=[-1.])
    human.update(c_raw=["held"])
    stage = interaction.labelled_rows(table, None, [], held_out={"held"})
    assert 0 < stage[2][0, 0] < .5 and stage[2][0, 1] == 1


def test_check_stage_handles_negative_padding_when_last_record_is_held(jobs):
    from strict_fit import check_stage

    batch = SimpleNamespace(index=torch.tensor([[0, -1]]))
    labels = torch.tensor([[0.0, 0.9]])
    teacher = torch.tensor([[0.0, 0.9]])
    reserved = torch.tensor([False])
    # held[-1] is True, so unguarded held[batch.index] would read index -1 as held-out.
    held = torch.tensor([False, True])
    assert check_stage((batch, labels, teacher, reserved), held)["held_out_positives"] == 0


def test_replay_verifies_both_checkpoints_and_audit(jobs, tmp_path, monkeypatch):
    import strict_prepare

    fit = tmp_path / "training_data/fit"
    fit.mkdir(parents=True)
    audit = fit / "audit.json"
    audit.write_text(json.dumps(dict(inputs=dict(held_out="h"), sha256={"stage1.jsonl.gz": "one"})))
    monkeypatch.setattr(strict_prepare, "AUDIT_SHA", sha256(audit))
    scorer = tmp_path / "scorer.safetensors"
    reviewer = fit / "reviewer.safetensors"
    scorer.write_text("scorer")
    reviewer.write_text("reviewer")
    report = dict(audit_sha256=sha256(audit), teacher=dict(held_out="h", stage1="one"),
                  reviewer=dict(human=dict(rows=16260), depth=22), stages=[dict(held_out_positives=0)],
                  scorer_sha256=sha256(scorer), reviewer_sha256=sha256(reviewer))
    (fit / "fit.json").write_text(json.dumps(report))
    monkeypatch.setattr(strict_prepare, "FIT_SHA", sha256(fit / "fit.json"))
    assert strict_prepare.check_fit(tmp_path) == (scorer, reviewer)
    scorer = scorer.rename(fit / scorer.name)
    assert strict_prepare.check_fit(tmp_path, fit) == (scorer, reviewer)
    scorer.write_text("wrong")
    with pytest.raises(ValueError, match="scorer"):
        strict_prepare.check_fit(tmp_path, fit)
    audit.write_text("{}")
    with pytest.raises(ValueError, match="audit"):
        strict_prepare.check_fit(tmp_path, fit)


def test_precomputed_labels_require_the_published_scores_and_support_override(jobs, tmp_path, monkeypatch):
    import strict_prepare

    manifest, scores, checksums = [tmp_path / name for name in ("manifest.json", "0000.safetensors", "checksums.json")]
    manifest.write_text("{}")
    scores.write_text("scores")
    checksums.write_text(json.dumps({scores.name: sha256(scores)}))
    monkeypatch.setattr(strict_prepare, "LABELS_SHA", sha256(manifest))
    monkeypatch.setattr(strict_prepare, "CHECKSUMS_SHA", sha256(checksums))
    strict_prepare.check_labels(tmp_path)
    scores.write_text("wrong")
    with pytest.raises(ValueError, match="0000"):
        strict_prepare.check_labels(tmp_path)
    checksums.write_text(json.dumps({scores.name: sha256(scores)}))
    with pytest.raises(ValueError, match="checksums"):
        strict_prepare.check_labels(tmp_path)
    # Custom release mode still verifies shard hashes against checksums.json without v2.14 SHA locks.
    strict_prepare.check_labels(tmp_path, expected_manifest_sha=None, expected_checksums_sha=None)
    scores.write_text("tampered")
    with pytest.raises(ValueError, match="0000"):
        strict_prepare.check_labels(tmp_path, expected_manifest_sha=None, expected_checksums_sha=None)
