from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import nn

from stock_ranking.models import (
    BaseCrossSectionalEncoder,
    BaseFusion,
    BasePredictionHead,
    BaseRankingModel,
    BaseTemporalEncoder,
    ModelConfig,
    ModelInputs,
    ModelOutputs,
)


@pytest.fixture
def config():
    return ModelConfig(temporal_features=3, snapshot_features=5)


@pytest.fixture
def inputs():
    return ModelInputs(
        temporal=torch.randn(2, 4, 6, 3),
        snapshot=torch.randn(2, 4, 5),
        valid_mask=torch.tensor([[True, True, False, False], [True, True, True, True]]),
    )


def test_inputs_require_no_targets_and_allow_variable_query_size(config, inputs):
    inputs.validate(config)
    ModelInputs(
        temporal=torch.randn(1, 1, 20, 3),
        snapshot=torch.randn(1, 1, 5),
        valid_mask=torch.ones(1, 1, dtype=torch.bool),
    ).validate(config)


def test_nonfinite_padding_is_allowed_without_mutation(config, inputs):
    inputs.temporal[~inputs.valid_mask] = float("nan")
    inputs.snapshot[~inputs.valid_mask] = float("inf")
    inputs.validate(config)
    assert torch.isnan(inputs.temporal[~inputs.valid_mask]).all()
    assert torch.isinf(inputs.snapshot[~inputs.valid_mask]).all()


@pytest.mark.parametrize("field", ["temporal", "snapshot"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_valid_features_are_rejected(config, inputs, field, value):
    getattr(inputs, field)[0, 0] = value
    with pytest.raises(ValueError, match="finite at valid ticker"):
        inputs.validate(config)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("temporal", torch.zeros(2, 6, 4, 3), "temporal must have shape"),
        ("temporal", torch.zeros(2, 4, 0, 3), "temporal must have shape"),
        ("temporal", torch.zeros(2, 4, 6, 2), "temporal must have shape"),
        ("snapshot", torch.zeros(2, 4, 4), "snapshot must have shape"),
        ("valid_mask", torch.ones(2, 4), "valid_mask must be boolean"),
        ("valid_mask", torch.ones(2, 4, 1, dtype=torch.bool), "valid_mask must be boolean"),
        ("valid_mask", torch.zeros(2, 4, dtype=torch.bool), "at least one valid ticker"),
        ("valid_mask", torch.ones(0, 4, dtype=torch.bool), "nonempty"),
        ("valid_mask", torch.ones(2, 0, dtype=torch.bool), "nonempty"),
        ("snapshot", torch.zeros(2, 4, 5, dtype=torch.int64), "floating point"),
        ("snapshot", torch.zeros(2, 4, 5, dtype=torch.float64), "same dtype"),
        ("snapshot", torch.empty(2, 4, 5, device="meta"), "same device"),
    ],
)
def test_invalid_input_contract_is_rejected(config, inputs, field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(inputs, **{field: value}).validate(config)


def test_one_empty_query_is_rejected_even_with_valid_neighbors(config, inputs):
    inputs.valid_mask[1] = False
    with pytest.raises(ValueError, match="at least one valid ticker"):
        inputs.validate(config)


@pytest.mark.parametrize(
    "changes",
    [
        {"temporal_features": 0},
        {"snapshot_features": -1},
        {"temporal_num_layers": True},
        {"head_hidden_sizes": ((32.5,), (32,), (32,))},
        {"attention_heads": 3},
        {"dropout": -0.1},
        {"dropout": 1},
        {"dropout": float("nan")},
        {"dropout": float("inf")},
        {"dropout": True},
        {"dropout": "0.1"},
    ],
)
def test_invalid_architecture_settings_are_rejected(config, changes):
    with pytest.raises(ValueError):
        replace(config, **changes)


def test_architecture_config_is_immutable(config):
    with pytest.raises(FrozenInstanceError):
        config.temporal_features = 99


@pytest.fixture
def outputs(inputs):
    return ModelOutputs(
        standardized_return=torch.randn(2, 4, 1),
        standardized_log_volatility=torch.randn(2, 4, 1),
        ltr_score=torch.randn(2, 4, 1),
        valid_mask=inputs.valid_mask,
    )


def test_output_values_are_unconstrained_and_padding_has_no_meaning(outputs):
    outputs.standardized_log_volatility.fill_(-2)
    outputs.ltr_score.fill_(-10)
    outputs.standardized_return[~outputs.valid_mask] = float("nan")
    outputs.validate()


@pytest.mark.parametrize(
    "field", ["standardized_return", "standardized_log_volatility", "ltr_score"]
)
def test_every_head_preserves_one_value_per_ticker(outputs, field):
    with pytest.raises(ValueError, match="must have shape"):
        replace(outputs, **{field: torch.zeros(2, 1)}).validate()
    getattr(outputs, field)[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite at valid ticker"):
        outputs.validate()


def test_head_outputs_share_dtype(outputs):
    with pytest.raises(ValueError, match="same dtype"):
        replace(outputs, ltr_score=outputs.ltr_score.double()).validate()


@pytest.mark.parametrize(
    "base",
    [
        BaseTemporalEncoder,
        BaseCrossSectionalEncoder,
        BaseFusion,
        BasePredictionHead,
        BaseRankingModel,
    ],
)
def test_base_components_require_implementation(base):
    with pytest.raises(TypeError, match="abstract"):
        base()


def test_concrete_extension_registers_pytorch_parameters_and_gradients():
    class LinearHead(BasePredictionHead):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(8, 1)

        def forward(self, embedding, valid_mask):
            return self.projection(embedding).masked_fill(~valid_mask[..., None], 0)

    head = LinearHead()
    embedding = torch.randn(1, 3, 8, requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    prediction = head(embedding, mask)
    prediction.sum().backward()
    assert prediction.shape == (1, 3, 1)
    assert prediction[~mask].eq(0).all()
    assert set(head.state_dict()) == {"projection.weight", "projection.bias"}
    assert all(parameter.grad is not None for parameter in head.parameters())
    assert torch.isfinite(embedding.grad).all()
    assert embedding.grad[~mask].eq(0).all()
