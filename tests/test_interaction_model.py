import pytest
import torch
import torch.nn.functional as F

from ror_set_point.inference.interaction_alignment import TokenAlignment
from ror_set_point.inference.interaction_model import InteractionModel


def inputs(count):
    q = F.normalize(torch.randn(3, 4, 768), dim=-1)
    r = F.normalize(torch.randn(3, count, 4, 768), dim=-1)
    f = torch.randn(3, count, 60)
    mask = torch.arange(count)[None, :] < torch.tensor([count, count // 2, 0])[:, None]
    q[1, 2:] = 0
    r[1, :, 1:] = 0
    return q, r, f, mask


@pytest.mark.parametrize("count", [0, 1, 42])
@torch.no_grad()
def test_interaction_equivariant_and_finite(count):
    torch.manual_seed(1)
    model = InteractionModel().eval()
    assert isinstance(model.alignment, TokenAlignment)
    q, r, f, mask = inputs(count)
    z = model(q, r, f, mask)
    assert z.shape == mask.shape
    assert torch.isfinite(z).all()
    assert (z[~mask] < -100).all()
    order = torch.randperm(count)
    reordered = model(q, r[:, order], f[:, order], mask[:, order])
    torch.testing.assert_close(reordered, z[:, order], atol=2e-6, rtol=1e-5)


def test_interaction_padding_cannot_affect_matches_or_gradients():
    torch.manual_seed(2)
    model = InteractionModel()
    q, r, f, mask = inputs(6)
    q[2] = r[~mask] = f[~mask] = float("nan")
    with torch.no_grad():
        alone = model(q[1:2], r[1:2, :3], f[1:2, :3], mask[1:2, :3])
    z = model(q.requires_grad_(), r.requires_grad_(), f.requires_grad_(), mask)
    torch.testing.assert_close(z[1:2, :3], alone)
    loss = F.binary_cross_entropy_with_logits(z[mask], torch.ones_like(z[mask]))
    loss.backward()
    core_params = [p for name, p in model.named_parameters() if not name.startswith("alignment.")]
    for x in [q, r, f, *core_params]:
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert (r.grad[~mask] == 0).all() and (f.grad[~mask] == 0).all()


def test_interaction_bfloat16_autocast_and_multilabel():
    model = InteractionModel()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(1)
    q, r, f, mask = inputs(4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        z = model(q.bfloat16(), r.bfloat16(), f, mask)
    assert z.dtype == torch.float32
    assert torch.equal(z > 0, mask)
    z.sum().backward()
    assert torch.isfinite(model.head.weight.grad).all()


@torch.no_grad()
def test_interaction_model_handles_empty_batch():
    model = InteractionModel().eval()
    z = model(torch.empty(0, 4, 768), torch.empty(0, 5, 4, 768), torch.empty(0, 5, 60), torch.empty(0, 5, dtype=torch.bool))
    assert z.shape == (0, 5) and z.dtype == torch.float32
