"""The fixed shortlist policy used by the fast reviewer."""
import json
from dataclasses import asdict, dataclass

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ror_set_point.common.io import sha256


@dataclass(frozen=True)
class Policy:
    # The released checkpoint stores these fields, including the zero cost for review.
    mode: str = "risk"
    width: int = 8
    price: float = 0.
    related: bool = False
    boost: float = 1.
    threshold: float = .4377
    skip_threshold: float = .5
    short_below: float = .1


class BenefitRouter:
    """Review every string. The second score alone determines the shortlist width.

    The original checkpoint contains unused experimental weights. Only its policy and the
    identities of the scorer and reviewer are needed. New checkpoints store only metadata.
    """

    policy = Policy()
    threshold = policy.threshold
    calibration = None

    @torch.no_grad()
    def choose(self, texts, batch, p, risk):
        runner_up = p.topk(2, dim=1).values[:, 1]
        return torch.where(runner_up < self.policy.short_below, 4, self.policy.width)

    def save(self, path, scorer, reviewer):
        meta = dict(schema="review-benefit-v1", scorer=sha256(scorer), reviewer=sha256(reviewer),
                    policy=json.dumps(asdict(self.policy)))
        save_file({}, str(path), metadata=meta)

    @classmethod
    def load(cls, path, scorer, reviewer, device=None):
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if (meta.get("schema") != "review-benefit-v1" or meta.get("scorer") != sha256(scorer)
                or meta.get("reviewer") != sha256(reviewer)
                or json.loads(meta.get("policy", "{}")) != asdict(cls.policy)):
            raise ValueError("incompatible reviewer policy or weights")
        return cls()
