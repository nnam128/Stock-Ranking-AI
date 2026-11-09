from dataclasses import replace

import pytest
import torch

from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel


OUTPUT_HEADS = {
    "standardized_return": "return_head",
    "standardized_log_volatility": "log_volatility_head",
    "ltr_score": "ranking_head",
}


@pytest.fixture
def config():
    return ModelConfig(
        temporal_features=3,
        snapshot_features=5,
        temporal_hidden_size=10,
        cross_hidden_size=12,
        attention_heads=3,
        feedforward_size=20,
        fusion_hidden_size=14,
        head_hidden_sizes=((7,), (7,), (7,)),
        dropout=0,
    )


@pytest.fixture
def model(config):
    torch.manual_seed(31)
    return MultitaskRankingModel(config)


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(41)
    return ModelInputs(
        temporal=torch.randn(2, 4, 6, 3, generator=generator),
        snapshot=torch.randn(2, 4, 5, generator=generator),
        valid_mask=torch.tensor([[True, False, True, False], [False, True, True, True]]),
    )


def test_forward_returns_three_predictions_without_targets(model, inputs):
    outputs = model(inputs)
    outputs.validate()
    assert torch.equal(outputs.valid_mask, inputs.valid_mask)
    for field in OUTPUT_HEADS:
        values = getattr(outputs, field)
        assert values.shape == (2, 4, 1)
        assert values[~inputs.valid_mask].eq(0).all()


def test_full_model_preserves_ticker_permutation_in_inference(model, inputs):
    model.eval()
    permutations = torch.tensor([[2, 3, 0, 1], [3, 0, 1, 2]])
    batch = torch.arange(2)[:, None]
    permuted = ModelInputs(
        inputs.temporal[batch, permutations],
        inputs.snapshot[batch, permutations],
        inputs.valid_mask[batch, permutations],
    )
    with torch.inference_mode():
        expected = model(inputs)
        actual = model(permuted)
    for field in OUTPUT_HEADS:
        torch.testing.assert_close(
            getattr(actual, field), getattr(expected, field)[batch, permutations],
            rtol=1e-5, atol=1e-6,
        )
    assert torch.equal(actual.valid_mask, permuted.valid_mask)


def test_nonfinite_padding_does_not_change_predictions_or_inputs(model, inputs):
    model.eval()
    temporal = inputs.temporal.clone()
    snapshot = inputs.snapshot.clone()
    temporal[~inputs.valid_mask] = float("nan")
    snapshot[~inputs.valid_mask] = float("inf")
    padded = replace(inputs, temporal=temporal, snapshot=snapshot)
    with torch.inference_mode():
        expected = model(inputs)
        actual = model(padded)
    for field in OUTPUT_HEADS:
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
    assert torch.isnan(temporal[~inputs.valid_mask]).all()
    assert torch.isinf(snapshot[~inputs.valid_mask]).all()


@pytest.mark.parametrize("field,active_head", list(OUTPUT_HEADS.items()))
def test_each_task_reaches_shared_backbone_and_only_its_own_head(
    model, inputs, field, active_head
):
    outputs = model(inputs)
    predictions = getattr(outputs, field)[inputs.valid_mask]
    target = torch.linspace(-1, 1, predictions.numel()).reshape_as(predictions)
    (predictions - target).square().mean().backward()
    for name in ("temporal_encoder", "cross_sectional_encoder", "fusion", active_head):
        parameters = list(getattr(model, name).parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        assert sum(p.grad.abs().sum() for p in parameters) > 0, name
    for name in set(OUTPUT_HEADS.values()) - {active_head}:
        assert all(p.grad is None for p in getattr(model, name).parameters())


def test_weighted_task_losses_support_one_optimizer_step_with_nonfinite_padding(model, inputs):
    temporal = inputs.temporal.clone()
    snapshot = inputs.snapshot.clone()
    temporal[~inputs.valid_mask] = float("nan")
    snapshot[~inputs.valid_mask] = float("inf")
    temporal.requires_grad_()
    snapshot.requires_grad_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    outputs = model(replace(inputs, temporal=temporal, snapshot=snapshot))
    # Synthetic scalar objectives check autograd; these are not production losses.
    loss = sum(
        weight * (getattr(outputs, field)[inputs.valid_mask] - 1).square().mean()
        for field, weight in zip(OUTPUT_HEADS, (0.2, 0.2, 1.0))
    )
    loss.backward()
    for values in (temporal, snapshot):
        assert torch.isfinite(values.grad).all()
        assert values.grad[~inputs.valid_mask].eq(0).all()
        assert values.grad[inputs.valid_mask].abs().sum() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    optimizer.step()
    for component in (
        "temporal_encoder", "cross_sectional_encoder", "fusion", "heads.return", "heads.log_volatility", "heads.ranking"
    ):
        assert any(
            not torch.equal(parameter, before[name])
            for name, parameter in model.named_parameters()
            if name.startswith(component + ".")
        ), component


def test_changing_one_head_does_not_change_other_predictions(model, inputs):
    model.eval()
    with torch.inference_mode():
        expected = model(inputs)
        model.return_head.output.bias.add_(5)
        actual = model(inputs)
    torch.testing.assert_close(
        actual.standardized_return[inputs.valid_mask],
        expected.standardized_return[inputs.valid_mask] + 5,
    )
    torch.testing.assert_close(actual.standardized_log_volatility, expected.standardized_log_volatility)
    torch.testing.assert_close(actual.ltr_score, expected.ltr_score)


@pytest.mark.parametrize("invalid_field", ["empty_query", "temporal", "snapshot"])
def test_model_rejects_invalid_input_at_boundary(model, inputs, invalid_field):
    if invalid_field == "empty_query":
        inputs.valid_mask[0] = False
        message = "at least one valid ticker"
    else:
        getattr(inputs, invalid_field)[0, 0] = float("nan")
        message = "finite at valid ticker"
    with pytest.raises(ValueError, match=message):
        model(inputs)


def test_default_architecture_supports_variable_batch_ticker_and_lookback_sizes():
    model = MultitaskRankingModel(ModelConfig(temporal_features=3, snapshot_features=5)).eval()
    with torch.inference_mode():
        for batch_size, tickers, lookback in ((1, 1, 1), (1, 3, 20), (2, 5, 7)):
            inputs = ModelInputs(
                torch.randn(batch_size, tickers, lookback, 3),
                torch.randn(batch_size, tickers, 5),
                torch.ones(batch_size, tickers, dtype=torch.bool),
            )
            outputs = model(inputs)
            outputs.validate()
            assert outputs.ltr_score.shape == (batch_size, tickers, 1)
