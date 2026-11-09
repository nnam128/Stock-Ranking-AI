from dataclasses import replace

import pytest
import torch

from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import ModelConfig, ModelInputs, ModelOutputs, MultitaskRankingModel


@pytest.fixture
def outputs():
    generator = torch.Generator().manual_seed(71)
    return ModelOutputs(
        *(torch.randn(2, 3, 1, generator=generator, requires_grad=True) for _ in range(3)),
        valid_mask=torch.tensor([[True, True, False], [True, True, True]]),
    )


@pytest.fixture
def targets():
    return MultitaskTargets(
        standardized_return=torch.tensor([[[0.0], [float("nan")], [float("nan")]],
                                           [[0.1], [0.2], [0.3]]]),
        standardized_log_volatility=torch.tensor([[[float("nan")], [0.0], [float("nan")]],
                                                  [[float("nan")], [0.1], [0.2]]]),
        relevance=torch.tensor([[[1.0], [0.0], [float("nan")]], [[0.0], [1.0], [2.0]]]),
        return_mask=torch.tensor([[True, False, True], [True, True, True]]),
        log_volatility_mask=torch.tensor([[False, True, False], [False, True, True]]),
        ranking_mask=torch.tensor([[True, True, False], [True, True, True]]),
    )


def test_composite_weights_match_components_and_masks_are_task_specific(outputs, targets):
    config = LossConfig(top_k=2)
    result = MultitaskLoss(config)(outputs, targets)
    torch.testing.assert_close(
        result.total,
        0.2 * result.return_loss.value + 0.2 * result.log_volatility_loss.value + result.ranking_loss.value,
    )
    result.total.backward()
    for field, mask in (
        ("standardized_return", targets.return_mask),
        ("standardized_log_volatility", targets.log_volatility_mask),
        ("ltr_score", targets.ranking_mask),
    ):
        predictions = getattr(outputs, field)
        effective = mask & outputs.valid_mask
        assert torch.isfinite(predictions.grad).all()
        assert predictions.grad[~effective].eq(0).all()
        assert predictions.grad[effective].abs().sum() > 0
    # A missing return target does not remove the same ticker's ranking label.
    assert outputs.ltr_score.grad[0, 1].abs().sum() > 0
    assert torch.equal(outputs.valid_mask, torch.tensor([[True, True, False], [True, True, True]]))


def test_all_missing_labels_report_zero_and_can_backward(outputs, targets):
    mask = torch.zeros_like(outputs.valid_mask)
    missing = replace(targets, return_mask=mask, log_volatility_mask=mask, ranking_mask=mask)
    result = MultitaskLoss(LossConfig(top_k=2))(outputs, missing)
    assert result.total.item() == 0
    for task in (result.return_loss, result.log_volatility_loss, result.ranking_loss):
        assert (task.queries_used, task.queries_skipped) == (0, 2)
    result.total.backward()
    for predictions in (outputs.standardized_return, outputs.standardized_log_volatility, outputs.ltr_score):
        assert predictions.grad.eq(0).all()


@pytest.mark.parametrize("regression_enabled", [False, True])
def test_real_objective_can_update_model_with_or_without_regression_tasks(regression_enabled):
    torch.manual_seed(73)
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_hidden_sizes=((4,), (4,), (4,)), dropout=0,
    ))
    mask = torch.ones(1, 3, dtype=torch.bool)
    inputs = ModelInputs(torch.randn(1, 3, 4, 2), torch.randn(1, 3, 3), mask)
    return_mask = torch.tensor([[True, False, True]]) if regression_enabled else torch.zeros_like(mask)
    volatility_mask = torch.tensor([[False, True, True]]) if regression_enabled else torch.zeros_like(mask)
    labels = MultitaskTargets(
        torch.tensor([[[0.2], [float("nan")], [-0.3]]]),
        torch.tensor([[[float("nan")], [0.1], [0.4]]]),
        torch.tensor([[[0.0], [2.0], [1.0]]]), return_mask, volatility_mask, mask,
    )
    weight = 0.2 if regression_enabled else 0
    objective = MultitaskLoss(LossConfig(top_k=2, return_weight=weight, log_volatility_weight=weight))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    result = objective(model(inputs), labels)
    result.total.backward()
    for head in (model.return_head, model.log_volatility_head):
        if regression_enabled:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
        else:
            assert all(parameter.grad is None for parameter in head.parameters())
    for module in (model.temporal_encoder, model.cross_sectional_encoder, model.fusion, model.ranking_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0
    optimizer.step()
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all(), name
        if not regression_enabled and name.startswith(("heads.return.", "heads.log_volatility.")):
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    assert not torch.equal(model.ranking_head.output.weight, before["heads.ranking.output.weight"])


@pytest.mark.parametrize("field,value", [
    ("return_mask", torch.ones(2, 3)),
    ("ranking_mask", torch.ones(2, 3, 1, dtype=torch.bool)),
    ("standardized_return", torch.zeros(2, 3)),
    ("relevance", torch.empty(2, 3, 1, device="meta")),
])
def test_composite_rejects_misaligned_target_contract(outputs, targets, field, value):
    with pytest.raises(ValueError):
        MultitaskLoss(LossConfig(top_k=2))(outputs, replace(targets, **{field: value}))
