import pytest
import torch

from stock_ranking.losses.spearman import MaskedSoftSpearmanLoss


def test_soft_spearman_distinguishes_order_handles_missing_values_and_detaches_targets():
    loss = MaskedSoftSpearmanLoss()
    target = torch.tensor([[[3.], [1.], [2.], [float("nan")]]], requires_grad=True)
    mask = torch.tensor([[True, True, True, False]])
    good = torch.tensor([[[3.], [1.], [2.], [float("nan")]]], requires_grad=True)
    bad = torch.tensor([[[-3.], [-1.], [-2.], [float("nan")]]], requires_grad=True)
    assert loss(good, target, mask).value.item() < .01
    result = loss(bad, target, mask)
    assert result.value.item() > 1.99
    result.value.backward()
    assert torch.isfinite(bad.grad).all() and bad.grad[0, -1] == 0
    assert target.grad is None


def test_soft_spearman_has_correct_gradients_with_ties_and_no_ticker_order_dependence():
    loss = MaskedSoftSpearmanLoss(.8)
    values = torch.tensor([[[.3], [-.7], [.1], [.6]]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[[2.], [1.], [2.], [3.]]], dtype=torch.float64)
    mask = torch.ones(1, 4, dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda p: loss(p, labels, mask).value, (values,))
    permutation = [3, 1, 0, 2]
    torch.testing.assert_close(loss(values, labels, mask).value,
        loss(values[:, permutation], labels[:, permutation], mask[:, permutation]).value)
    torch.testing.assert_close(loss(values, labels, mask).value, loss(values+100, labels, mask).value)


def test_constant_targets_are_skipped_but_constant_predictions_can_learn():
    loss = MaskedSoftSpearmanLoss()
    values = torch.zeros(1, 3, 1, requires_grad=True)
    mask = torch.ones(1, 3, dtype=torch.bool)
    skipped = loss(values, torch.ones_like(values), mask)
    assert skipped.queries_used == 0 and skipped.queries_skipped == 1
    skipped.value.backward()
    assert torch.equal(values.grad, torch.zeros_like(values))
    values.grad = None
    result = loss(values, torch.tensor([[[2.], [0.], [1.]]]), mask)
    result.value.backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0
    assert values.grad[0, 0] < 0 and values.grad[0, 1] > 0


@pytest.mark.parametrize("temperature", [0., -1., True, float("nan")])
def test_invalid_soft_rank_temperature_fails(temperature):
    with pytest.raises(ValueError):
        MaskedSoftSpearmanLoss(temperature)
