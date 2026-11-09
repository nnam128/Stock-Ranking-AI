from dataclasses import replace

import pytest
import torch

from stock_ranking.models import ModelConfig, ModelInputs, ModelOutputs, MultitaskRankingModel


@pytest.fixture
def config():
    return ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=10, head_hidden_sizes=[[12, 6], [5], []], dropout=0,
    )


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(233)
    mask = torch.tensor([[True, True, False, True]])
    temporal = torch.randn(1, 4, 5, 2, generator=generator)
    snapshot = torch.randn(1, 4, 3, generator=generator)
    temporal[~mask] = float("nan")
    snapshot[~mask] = float("inf")
    return ModelInputs(temporal, snapshot, mask)


def test_each_row_controls_its_own_head_depth_and_width(config, inputs):
    model = MultitaskRankingModel(config)
    assert [layer.out_features for layer in model.return_head.hidden_layers] == [12, 6]
    assert [layer.out_features for layer in model.log_volatility_head.hidden_layers] == [5]
    assert len(model.ranking_head.hidden_layers) == 0
    assert model.return_head.output.in_features == 6
    assert model.log_volatility_head.output.in_features == 5
    assert model.ranking_head.output.in_features == 10
    outputs = model(inputs)
    outputs.validate()
    loss = sum((values[inputs.valid_mask] - 1).square().mean() for values in outputs.predictions.values())
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for values in outputs.predictions.values():
        assert values[~inputs.valid_mask].eq(0).all()


def test_equal_head_architectures_still_have_independent_parameters(config):
    model = MultitaskRankingModel(replace(config, head_hidden_sizes=[[8], [8], [8]]))
    parameter_sets = [{id(p) for p in head.parameters()} for head in model.heads.values()]
    assert all(parameter_sets[i].isdisjoint(parameter_sets[j])
               for i in range(3) for j in range(i + 1, 3))
    assert not any(name.startswith("return_head.") for name in model.state_dict())


def test_extra_named_head_is_registered_and_can_train_with_custom_objective(config, inputs):
    config = replace(config, head_names=(*config.head_names, "drawdown"),
                     head_hidden_sizes=(*config.head_hidden_sizes, (7, 3)))
    model = MultitaskRankingModel(config)
    outputs = model(inputs)
    outputs.validate()
    assert set(outputs.predictions) == {"return", "log_volatility", "ranking", "drawdown"}
    assert outputs.auxiliary_outputs["drawdown"].shape == (1, 4, 1)
    outputs.predictions["drawdown"][inputs.valid_mask].square().mean().backward()
    for module in (model.temporal_encoder, model.cross_sectional_encoder, model.fusion, model.heads["drawdown"]):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert all(p.grad is None for p in model.return_head.parameters())
    assert any(name.startswith("heads.drawdown.") for name in model.state_dict())


def test_reordering_named_rows_does_not_change_head_identity(config, inputs):
    model = MultitaskRankingModel(config).eval()
    order = (2, 0, 1)
    reordered = MultitaskRankingModel(replace(
        config, head_names=tuple(config.head_names[i] for i in order),
        head_hidden_sizes=tuple(config.head_hidden_sizes[i] for i in order),
    )).eval()
    reordered.load_state_dict(model.state_dict())
    with torch.inference_mode():
        expected = model(inputs)
        actual = reordered(inputs)
    for name, values in expected.predictions.items():
        torch.testing.assert_close(actual.predictions[name], values)


def test_mutating_source_array_cannot_change_frozen_config(config):
    rows = [[8, 4], [6], []]
    cfg = replace(config, head_names=["return", "log_volatility", "ranking"], head_hidden_sizes=rows)
    rows[0].append(999)
    assert cfg.head_hidden_sizes == ((8, 4), (6,), ())
    assert cfg.head_names == ("return", "log_volatility", "ranking")


@pytest.mark.parametrize("changes", [
    {"head_hidden_sizes": [[8], [4]]}, {"head_hidden_sizes": [8, 4, 2]},
    {"head_hidden_sizes": [[0], [4], []]}, {"head_hidden_sizes": [[True], [], []]},
    {"head_hidden_sizes": [[8.5], [], []]}, {"head_hidden_sizes": None},
    {"head_names": []}, {"head_names": ["return", "return", "ranking"]},
    {"head_names": ["return", "bad.name", "ranking"]},
])
def test_invalid_head_matrices_or_names_are_rejected(config, changes):
    with pytest.raises(ValueError):
        replace(config, **changes)


def test_reserved_module_names_are_rejected(config):
    with pytest.raises(ValueError, match="ModuleDict"):
        MultitaskRankingModel(replace(config, head_names=("return", "training", "ranking")))


def test_output_contract_rejects_no_heads_or_shadowed_names():
    mask = torch.ones(1, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one"):
        ModelOutputs(None, None, None, mask).validate()
    with pytest.raises(ValueError, match="shadow"):
        ModelOutputs(None, None, None, mask, {"return": torch.zeros(1, 2, 1)}).validate()
