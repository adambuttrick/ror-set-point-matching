from types import SimpleNamespace

import pytest
import torch

from ror_set_point.inference.interaction import InteractionScorer
from ror_set_point.inference.interaction_alignment import AlignedInputs
from ror_set_point.training.interaction import (
    fit_reviewer_calibration,
    replay_scorer,
    reserve_for_gate,
    set_loss,
    train_scorer,
)


def _mock_table(n=5, s=4):
    torch.manual_seed(6)
    return SimpleNamespace(
        slots=torch.randn(n, 4, 768),
        tokens=torch.randn(n, s, 768),
        ids=torch.arange(n * s, dtype=torch.int32).view(n, s),
        idf=torch.ones(n * s),
        device=torch.device("cpu"),
        m=SimpleNamespace(retriever=SimpleNamespace(ids=[f"r{i}" for i in range(n)])),
    )


def test_masked_secondary_links_and_soft_targets_do_not_create_margin_cliff():
    z = torch.tensor([[0., -1., 1., 3., 5.], [-1.] * 5], requires_grad=True)
    target = torch.tensor([[1., 1., 0., -1., 0.], [0.] * 5])
    valid = torch.tensor([[True] * 4 + [False], [True] * 5])
    loss = set_loss(z, target, valid)
    loss.backward()
    assert (z.grad[0, :2] < 0).all() and z.grad[0, 2] > 0
    assert not z.grad[0, 3:].any()
    assert (z.grad[1] > 0).all()

    # Soft distillation target (0.4) is excluded from confident negatives (y < 0.1).
    z_soft = torch.tensor([[1.0, 0.8]], requires_grad=True)
    y_soft = torch.tensor([[1.0, 0.4]])
    v_soft = torch.tensor([[True, True]])
    loss_soft = set_loss(z_soft, y_soft, v_soft)
    loss_soft.backward()
    assert torch.isfinite(loss_soft) and torch.isfinite(z_soft.grad).all()
    # Without ranking against the 0.4 soft target, its gradient matches pure BCE + count only.
    z_ref = z_soft.detach().clone().requires_grad_(True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z_ref, y_soft, reduction="none").sum(1)
    cnt = torch.nn.functional.smooth_l1_loss(z_ref.sigmoid().sum(1), y_soft.sum(1), reduction="none")
    (bce + 0.3 * cnt).mean().backward()
    torch.testing.assert_close(z_soft.grad, z_ref.grad)


def test_gate_never_influences_scorer_normalization_or_parameters():
    assert reserve_for_gate("Ｘ-University") == reserve_for_gate("X university")
    table = _mock_table(5, 4)
    torch.manual_seed(6)
    ix = torch.tensor([[0, 1, 2, -1], [2, 3, 4, 0], [2, 0, 3, -1], [1, 3, 4, 2]])
    query = torch.randn(4, 4, 768)
    features = torch.randn(4, 4, 60)
    tokens = torch.randn(4, 4, 768)
    qids = torch.arange(16, dtype=torch.int32).view(4, 4)
    targets = (ix == 0).float()
    reserve = torch.tensor([False, False, True, True])

    with pytest.raises(ValueError, match="table"):
        train_scorer(table.slots, [(AlignedInputs(ix, query, features, tokens, qids), targets, targets, reserve)] * 2)

    def fit():
        batch = AlignedInputs(ix, query, features, tokens, qids)
        model = train_scorer(table.slots, [(batch, targets, targets, reserve)] * 2, table=table)
        p, risk = model.score(table.slots, batch)
        assert torch.isfinite(risk).all() and (p[ix == -1] == 0).all()
        return model

    model = fit()
    features[reserve] += 10.
    targets[reserve] = 0.
    other = fit()
    torch.testing.assert_close(model.mean, other.mean)
    torch.testing.assert_close(model.scale, other.scale)
    for a, b in zip(model.model.parameters(), other.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    assert any(not torch.equal(a, b) for a, b in zip(model.gate.parameters(), other.gate.parameters(), strict=True))


def test_replay_scorer_improves_omitted_positive_and_respects_holdout_mask():
    table = _mock_table(5, 4)
    torch.manual_seed(11)
    by_text = {}
    for idx, text in enumerate(("omitted_row", "bg_row")):
        by_text[text] = AlignedInputs(
            torch.tensor([[0, 1, 2, 3]]),
            torch.randn(1, 4, 768),
            torch.randn(1, 4, 60),
            torch.randn(1, 4, 768),
            torch.tensor([[idx, idx + 1, -1, -1]], dtype=torch.int32),
        )
    table.prepare = lambda texts, pool=None: AlignedInputs.join([by_text[t] for t in texts])

    # r2 is an omitted gold positive (outside shortlist ["r0", "r1"]), r3 is masked (m=0).
    ranking = [dict(s="omitted_row", c=["r0", "r1", "r2", "r3"], y=[0., 0., 1., 1.],
                    m=[1, 1, 1, 0], shortlist=["r0", "r1"])]
    ranking_flipped_held = [dict(s="omitted_row", c=["r0", "r1", "r2", "r3"], y=[0., 0., 1., 0.],
                                 m=[1, 1, 1, 0], shortlist=["r0", "r1"])]
    background = [dict(s="bg_row", c=["r0", "r1"], y=[1., 0.], m=[1, 1])]

    torch.manual_seed(20)
    base = InteractionScorer(table)
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    with torch.no_grad():
        before = base(table.slots, by_text["omitted_row"])[0]
        before_margin = (before[2] - before[0]).item()

    tuned = replay_scorer(base, table, ranking, background, epochs=4, lr=1e-3, batch_size=2, margin=1.0, seed=7)
    assert not tuned.training and tuned.projected_slots is not None
    with torch.no_grad():
        after = tuned(None, by_text["omitted_row"])[0]
        after_margin = (after[2] - after[0]).item()
    assert after_margin > before_margin

    # Changing the label of an m=0 held-out candidate must produce bit-identical weights.
    other = InteractionScorer(table)
    other.load_state_dict(base_state)
    replay_scorer(other, table, ranking_flipped_held, background, epochs=4, lr=1e-3, batch_size=2, margin=1.0, seed=7)
    for a, b in zip(tuned.model.parameters(), other.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_fit_reviewer_calibration_recovers_platt_parameters_and_respects_masks():
    torch.manual_seed(42)
    z = torch.linspace(-4., 4., 2000)
    true_a, true_b = 1.6, -0.5
    probs = torch.sigmoid(true_a * z + true_b)
    y = torch.bernoulli(probs)
    # Append poisoned masked-out rows that must be ignored.
    z_all = torch.cat([z, torch.full((500,), 10.0)])
    y_all = torch.cat([y, torch.zeros(500)])
    m_all = torch.cat([torch.ones(2000, dtype=torch.int32), torch.zeros(500, dtype=torch.int32)])
    cal = fit_reviewer_calibration(z_all, y_all, masks=m_all)
    assert abs(cal["a"] - true_a) < 0.25
    assert abs(cal["b"] - true_b) < 0.20

    shifted = fit_reviewer_calibration(z, y, threshold=0.3)
    assert shifted["a"] == cal["a"] and shifted["b"] > cal["b"]
    with pytest.raises(ValueError, match="no active"):
        fit_reviewer_calibration([1.0], [1.0], masks=[0])
