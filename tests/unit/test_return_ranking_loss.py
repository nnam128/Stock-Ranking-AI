import pytest
import torch

from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import ModelOutputs


def test_auxiliary_ranking_uses_return_labels_and_updates_the_same_return_output():
    mask = torch.tensor([[True, True, True, False]])
    scores = torch.zeros(1, 4, 1, requires_grad=True)
    returns = torch.tensor([[[3.], [2.], [1.], [float("nan")]]])
    # Deliberately opposite q relevance must not determine return-ranking gradients.
    q = torch.tensor([[[0.], [1.], [2.], [float("nan")]]])
    targets = MultitaskTargets(returns, returns, q, mask, mask, mask)
    objective = MultitaskLoss(LossConfig(10, return_weight=0., log_volatility_weight=0.,
        ranking_weight=0., return_ranking_weight=.3, return_ranking_top_k=1))
    result = objective(ModelOutputs(scores, None, None, mask), targets)
    assert result.return_ranking_loss.queries_used == 1
    assert result.total.item() == pytest.approx(.3*torch.log(torch.tensor(2.)).item())
    result.total.backward()
    assert scores.grad[0, 0, 0] < 0
    assert scores.grad[0, 2, 0] > 0
    assert scores.grad[0, 3, 0] == 0
    changed = MultitaskTargets(returns, returns, q*float("nan"), mask, mask, mask)
    other = objective(ModelOutputs(scores.detach(), None, None, mask), changed)
    torch.testing.assert_close(other.total, result.total.detach())


def test_return_ranking_ties_skip_and_valid_nonfinite_labels_fail():
    mask = torch.ones(1, 3, dtype=torch.bool)
    scores = torch.zeros(1, 3, 1, requires_grad=True)
    labels = torch.ones_like(scores)
    objective = MultitaskLoss(LossConfig(10, return_weight=0., log_volatility_weight=0.,
        ranking_weight=0., return_ranking_weight=1.))
    targets = MultitaskTargets(labels, labels, labels, mask, mask, mask)
    result = objective(ModelOutputs(scores, None, None, mask), targets)
    assert result.return_ranking_loss.queries_used == 0
    result.total.backward()
    assert torch.count_nonzero(scores.grad) == 0
    labels[0, 0] = float("nan")
    with pytest.raises(ValueError, match="returns must be finite"):
        objective(ModelOutputs(scores, None, None, mask), targets)


@pytest.mark.parametrize("options", [{"return_ranking_weight": -1}, {"return_ranking_weight": True},
                                     {"return_ranking_top_k": 0}])
def test_auxiliary_loss_settings_are_validated(options):
    with pytest.raises(ValueError):
        LossConfig(10, **options)
