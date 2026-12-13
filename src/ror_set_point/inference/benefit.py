"""The shortlist policy used by the fast reviewer."""
import json
import math
from dataclasses import asdict, dataclass, fields

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ror_set_point.common.io import sha256
from .set_model import calibrate

V1_POLICY_DICT = {
    "mode": "risk",
    "width": 8,
    "price": 0.0,
    "related": False,
    "boost": 1.0,
    "threshold": 0.4377,
    "skip_threshold": 0.5,
    "short_below": 0.1,
}


def threshold_shift_calibration(threshold, a=1.0):
    """Exact decision-preserving monotone Platt shift mapping raw threshold -> 0.5."""
    if not (0.0 < threshold < 1.0) or not (a > 0.0):
        raise ValueError("threshold must be in (0, 1) and a > 0")
    if threshold == 0.5 and a == 1.0:
        return {"a": 1.0, "b": 0.0}
    if threshold == 0.4377 and a == 1.0:
        return {"a": 1.0, "b": 0.25055}
    z0 = math.log(threshold / (1.0 - threshold))
    k = round(z0 * 10000)
    while calibrate(k / 10000, 1.0, 0.0) >= threshold:
        k -= 1
    while calibrate((k + 1) / 10000, 1.0, 0.0) < threshold:
        k += 1
    z_mid = (k + 0.5) / 10000
    b = round(math.log(0.49995 / 0.50005) - a * z_mid, 5)
    return {"a": float(a), "b": float(b)}


@dataclass(frozen=True)
class Policy:
    # The released v1 checkpoint stores the first eight fields, including zero review cost.
    mode: str = "risk"
    width: int = 8
    price: float = 0.0
    related: bool = False
    boost: float = 1.0
    threshold: float = 0.4377
    skip_threshold: float = 0.5
    short_below: float = 0.1
    # v2 optional micro-shortlist and conservative first-pass bypass thresholds.
    short2_below: float = 0.0
    bypass_top_above: float = 2.0
    bypass_second_below: float = -1.0
    bypass_nil_below: float = -1.0


_POLICY_FIELDS = {f.name for f in fields(Policy)}


def _is_v1_policy(policy):
    return (
        {k: getattr(policy, k) for k in V1_POLICY_DICT} == V1_POLICY_DICT
        and policy.short2_below == 0.0
        and policy.bypass_top_above == 2.0
        and policy.bypass_second_below == -1.0
        and policy.bypass_nil_below == -1.0
    )


class BenefitRouter:
    """Select each string's shortlist width from first-pass scorer probabilities.

    Released v1 checkpoints review every string at width 4 or 8 based on the runner-up score.
    v2 checkpoints also support width-2 micro-shortlists, conservative width-0 bypass, and
    fitted Platt calibration parameters.
    """

    def __init__(self, policy=None, calibration=None, schema=None):
        self.policy = Policy() if policy is None else policy
        self.threshold = self.policy.threshold
        self.calibration = dict(calibration) if calibration is not None else None
        if schema is None:
            self.schema = "review-benefit-v1" if (_is_v1_policy(self.policy) and self.calibration is None) else "review-benefit-v2"
        else:
            if schema not in ("review-benefit-v1", "review-benefit-v2"):
                raise ValueError(f"unsupported router schema: {schema}")
            self.schema = schema

    @torch.no_grad()
    def choose(self, texts, batch, p, risk=None):
        n = p.size(0)
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=p.device)
        c = p.size(1)
        if c >= 2:
            top2 = p.topk(2, dim=1).values
            top, runner_up = top2[:, 0], top2[:, 1]
        elif c == 1:
            top = p[:, 0]
            runner_up = p.new_zeros(n)
        else:
            top = runner_up = p.new_zeros(n)
        widths = torch.where(runner_up < self.policy.short_below, 4, self.policy.width)
        if self.policy.short2_below > 0:
            widths = torch.where(runner_up < self.policy.short2_below, 2, widths)
        bypass = (
            ((top > self.policy.bypass_top_above) & (runner_up < self.policy.bypass_second_below))
            | (top < self.policy.bypass_nil_below)
        )
        return torch.where(bypass, 0, widths)

    def save(self, path, scorer, reviewer):
        if self.schema == "review-benefit-v1":
            if not _is_v1_policy(self.policy) or self.calibration is not None:
                raise ValueError("v1 schema requires the fixed v1 policy with no calibration")
            meta = dict(schema="review-benefit-v1", scorer=sha256(scorer), reviewer=sha256(reviewer),
                        policy=json.dumps(V1_POLICY_DICT))
        else:
            meta = dict(schema="review-benefit-v2", scorer=sha256(scorer), reviewer=sha256(reviewer),
                        policy=json.dumps(asdict(self.policy)))
            if self.calibration is not None:
                meta["calibration"] = json.dumps(self.calibration)
        save_file({}, str(path), metadata=meta)

    @classmethod
    def load(cls, path, scorer, reviewer, device=None, *, scorer_sha=None, reviewer_sha=None):
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        s_sha = sha256(scorer) if scorer_sha is None else scorer_sha
        r_sha = sha256(reviewer) if reviewer_sha is None else reviewer_sha
        if meta.get("scorer") != s_sha or meta.get("reviewer") != r_sha:
            raise ValueError("incompatible reviewer policy or weights")
        schema = meta.get("schema")
        raw_policy = json.loads(meta.get("policy", "{}"))
        if schema == "review-benefit-v1":
            if raw_policy != V1_POLICY_DICT:
                raise ValueError("incompatible reviewer policy or weights")
            return cls(Policy(), calibration=None, schema="review-benefit-v1")
        if schema == "review-benefit-v2":
            if not isinstance(raw_policy, dict) or not set(raw_policy).issubset(_POLICY_FIELDS):
                raise ValueError("incompatible reviewer policy or weights")
            policy = Policy(**raw_policy)
            cal = None
            if "calibration" in meta:
                cal = json.loads(meta["calibration"])
                if (not isinstance(cal, dict) or "a" not in cal or "b" not in cal
                        or not (math.isfinite(cal["a"]) and math.isfinite(cal["b"]) and cal["a"] > 0)):
                    raise ValueError("incompatible reviewer calibration")
                cal = {"a": float(cal["a"]), "b": float(cal["b"])}
            return cls(policy=policy, calibration=cal, schema="review-benefit-v2")
        raise ValueError("incompatible reviewer policy or weights")
