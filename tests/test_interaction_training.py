import torch

from ror_set_point.inference.interaction import Inputs
from ror_set_point.training.interaction import reserve_for_gate, set_loss, train_scorer


def test_masked_secondary_links_do_not_compete_with_other_positives():
    z = torch.tensor([[0., -1., 1., 3., 5.], [-1.] * 5], requires_grad=True)
    target = torch.tensor([[1., 1., 0., -1., 0.], [0.] * 5])
    valid = torch.tensor([[True] * 4 + [False], [True] * 5])
    loss = set_loss(z, target, valid)
    loss.backward()
    assert (z.grad[0, :2] < 0).all() and z.grad[0, 2] > 0
    assert not z.grad[0, 3:].any()
    assert (z.grad[1] > 0).all()


def test_gate_never_influences_scorer_normalization_or_parameters():
    assert reserve_for_gate("Ｘ-University") == reserve_for_gate("X university")
    torch.manual_seed(6)
    vectors = torch.randn(5, 4, 768)
    ix = torch.tensor([[0, 1, 2, -1], [2, 3, 4, 0], [2, 0, 3, -1], [1, 3, 4, 2]])
    query = torch.randn(4, 4, 768)
    features = torch.randn(4, 4, 48)
    targets = (ix == 0).float()
    reserve = torch.tensor([False, False, True, True])

    def fit():
        batch = Inputs(ix, query, features)
        model = train_scorer(vectors, [(batch, targets, targets, reserve)] * 2)
        p, risk = model.score(vectors, batch)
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
