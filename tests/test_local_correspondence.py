"""Numerical checks for local next-frame correspondence supervision."""

import pytest
import torch
from torch.nn import functional as F

from foresight.training.losses import local_correspondence_loss


def _reference_loss(prediction, target, history, grid_size, temperature):
    height, width = grid_size
    terms = []
    for index in range(height * width):
        row, col = divmod(index, width)
        # Enumerate only real neighbors, retaining independent batch and time axes.
        positions = [r * width + c for r in range(max(0, row - 1), min(height, row + 2))
                     for c in range(max(0, col - 1), min(width, col + 2))]
        keys = history.detach()[:, :, positions]
        teacher = F.cosine_similarity(target.detach()[:, :, index, None], keys, dim=-1)
        student = F.cosine_similarity(prediction[:, :, index, None], keys, dim=-1)
        log_p = F.log_softmax(teacher / temperature, dim=-1)
        log_q = F.log_softmax(student / temperature, dim=-1)
        terms.append((log_p.exp() * (log_p - log_q)).sum(-1))
    return torch.stack(terms).mean()


def test_local_correspondence_matches_forward_kl_and_prediction_gradient():
    torch.manual_seed(317)
    grid = (3, 5)
    prediction, target, history = [torch.randn(2, 4, 15, 7, requires_grad=True) for _ in range(3)]
    expected = _reference_loss(prediction, target, history, grid, 0.37)
    expected_grad, = torch.autograd.grad(expected, prediction)
    loss = local_correspondence_loss(prediction, target, history, grid, temperature=0.37)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(prediction.grad, expected_grad, atol=1e-7, rtol=1e-4)
    assert target.grad is None and history.grad is None


@pytest.mark.parametrize("grid", [(1, 1), (2, 3)])
def test_local_correspondence_zero_for_exact_prediction_or_single_candidate(grid):
    torch.manual_seed(319)
    target = torch.randn(1, 2, grid[0] * grid[1], 8)
    prediction = torch.randn_like(target) if grid == (1, 1) else target.clone()
    prediction.requires_grad_()
    loss = local_correspondence_loss(prediction, target, torch.randn_like(target), grid)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction), atol=1e-6, rtol=0)


def test_local_correspondence_handles_zero_vectors_in_mixed_precision():
    torch.manual_seed(331)
    history = torch.randn(1, 2, 6, 8, dtype=torch.bfloat16)
    history[:, :, 0] = 0
    target = torch.randn_like(history)
    target[:, :, 1] = 0
    prediction = torch.zeros_like(history, requires_grad=True)
    loss = local_correspondence_loss(prediction, target, history, (2, 3))
    expected = _reference_loss(prediction.float(), target.float(), history.float(), (2, 3), 0.1)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
