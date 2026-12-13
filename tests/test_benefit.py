import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from ror_set_point.common.io import sha256
from ror_set_point.inference.benefit import BenefitRouter


def test_fixed_width_reviews_every_string_even_at_zero_risk():
    p = torch.tensor([[.0999, .7], [.1, .5], [.9, .99], [0, 0]])
    assert BenefitRouter().choose(None, None, p, torch.zeros(4)).tolist() == [4, 8, 8, 4]


def test_policy_rejects_mixed_weights_and_changed_threshold(tmp_path):
    path = tmp_path / "policy.safetensors"
    scorer, reviewer = tmp_path / "scorer", tmp_path / "reviewer"
    scorer.write_text("rank")
    reviewer.write_text("review")
    router = BenefitRouter()
    router.save(path, scorer, reviewer)
    assert BenefitRouter.load(path, scorer, reviewer).threshold == .4377
    with pytest.raises(ValueError, match="incompatible"):
        BenefitRouter.load(path, reviewer, scorer)
    meta = dict(schema="review-benefit-v1", scorer=sha256(scorer), reviewer=sha256(reviewer),
                policy=json.dumps(dict(asdict(router.policy), threshold=.5)))
    save_file({}, path, metadata=meta)
    with pytest.raises(ValueError, match="incompatible"):
        BenefitRouter.load(path, scorer, reviewer)
