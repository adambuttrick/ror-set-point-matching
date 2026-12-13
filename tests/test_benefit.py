import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from ror_set_point.common.io import sha256
from ror_set_point.inference.benefit import BenefitRouter, Policy, V1_POLICY_DICT, threshold_shift_calibration
from ror_set_point.inference.set_model import calibrate


def test_fixed_width_reviews_every_string_even_at_zero_risk():
    p = torch.tensor([[.0999, .7], [.1, .5], [.9, .99], [0, 0]])
    assert BenefitRouter().choose(None, None, p, torch.zeros(4)).tolist() == [4, 8, 8, 4]


def test_choose_handles_empty_and_single_candidate_batches():
    router = BenefitRouter()
    assert router.choose(None, None, torch.empty(0, 4)).tolist() == []
    assert router.choose(None, None, torch.tensor([[.9], [.05]])).tolist() == [4, 4]
    assert router.choose(None, None, torch.empty(2, 0)).tolist() == [4, 4]


def test_policy_rejects_mixed_weights_and_changed_threshold(tmp_path):
    path = tmp_path / "policy.safetensors"
    scorer, reviewer = tmp_path / "scorer", tmp_path / "reviewer"
    scorer.write_text("rank")
    reviewer.write_text("review")
    router = BenefitRouter()
    router.save(path, scorer, reviewer)
    assert BenefitRouter.load(path, scorer, reviewer, "cpu").threshold == .4377
    assert BenefitRouter.load(path, scorer, reviewer, scorer_sha=sha256(scorer),
                              reviewer_sha=sha256(reviewer)).threshold == .4377
    with pytest.raises(ValueError, match="incompatible"):
        BenefitRouter.load(path, reviewer, scorer)
    meta = dict(schema="review-benefit-v1", scorer=sha256(scorer), reviewer=sha256(reviewer),
                policy=json.dumps(dict(V1_POLICY_DICT, threshold=.5)))
    save_file({}, path, metadata=meta)
    with pytest.raises(ValueError, match="incompatible"):
        BenefitRouter.load(path, scorer, reviewer)


def test_v2_policy_supports_micro_shortlists_bypass_and_calibration(tmp_path):
    path = tmp_path / "v2.safetensors"
    scorer, reviewer = tmp_path / "scorer", tmp_path / "reviewer"
    scorer.write_text("rank")
    reviewer.write_text("review")
    policy = Policy(threshold=0.5, short_below=0.1, short2_below=0.01,
                    bypass_top_above=0.99, bypass_second_below=0.005, bypass_nil_below=0.002)
    router = BenefitRouter(policy=policy, calibration={"a": 1.12, "b": -0.05})
    assert router.schema == "review-benefit-v2"
    router.save(path, scorer, reviewer)
    loaded = BenefitRouter.load(path, scorer, reviewer)
    assert loaded.schema == "review-benefit-v2"
    assert loaded.policy == policy
    assert loaded.calibration == {"a": 1.12, "b": -0.05}
    p = torch.tensor([
        [0.995, 0.001, 0.0],   # high-margin single hit -> bypass (0)
        [0.001, 0.0005, 0.0],  # ultra-clean NIL -> bypass (0)
        [0.85, 0.004, 0.0],    # runner_up < 0.01 -> micro-shortlist (2)
        [0.85, 0.05, 0.0],     # 0.01 <= runner_up < 0.1 -> short (4)
        [0.85, 0.25, 0.0],     # runner_up >= 0.1 -> full width (8)
    ])
    assert loaded.choose(None, None, p).tolist() == [0, 0, 2, 4, 8]


def test_threshold_shift_calibration_is_exact_across_all_4_decimal_logits():
    cal = threshold_shift_calibration(0.4377)
    assert cal == {"a": 1.0, "b": 0.25055}
    mismatches = 0
    for k in range(-100000, 100001):
        zr = k / 10000
        if (calibrate(zr, 1.0, 0.0) >= 0.4377) != (calibrate(zr, cal["a"], cal["b"]) >= 0.5):
            mismatches += 1
    assert mismatches == 0
    assert threshold_shift_calibration(0.5) == {"a": 1.0, "b": 0.0}
    other = threshold_shift_calibration(0.3)
    assert all((calibrate(k / 10000, 1.0, 0.0) >= 0.3) == (calibrate(k / 10000, other["a"], other["b"]) >= 0.5)
               for k in range(-50000, 50001, 7))
