from dataclasses import replace

import pytest
import torch

from stock_ranking.models import (
    CrossSectionalTransformerEncoder,
    ModelConfig,
    ModelInputs,
    TemporalGRUEncoder,
)


@pytest.fixture
def config():
    return ModelConfig(
        temporal_features=3,
        snapshot_features=5,
        temporal_hidden_size=10,
        cross_hidden_size=12,
        attention_heads=3,
        feedforward_size=20,
    )


@pytest.fixture
def inputs(config):
    generator = torch.Generator().manual_seed(17)
    inputs = ModelInputs(
        temporal=torch.randn(2, 4, 6, 3, generator=generator),
        snapshot=torch.randn(2, 4, 5, generator=generator),
        valid_mask=torch.tensor([[True, False, True, False], [False, True, True, True]]),
    )
    inputs.validate(config)
    return inputs


@pytest.fixture(params=["temporal", "snapshot"])
def branch(request, config):
    torch.manual_seed(29)
    if request.param == "temporal":
        return TemporalGRUEncoder(config), "temporal"
    return CrossSectionalTransformerEncoder(config), "snapshot"


def test_output_shape_uses_config_and_masks_invalid_tickers(branch, inputs):
    encoder, field = branch
    encoder.eval()
    output = encoder(getattr(inputs, field), inputs.valid_mask)
    assert output.shape == (2, 4, encoder.output_dim)
    assert encoder.output_dim == (10 if field == "temporal" else 12)
    assert torch.isfinite(output).all()
    assert output[~inputs.valid_mask].eq(0).all()


def test_ticker_permutation_only_permutes_embeddings(branch, inputs):
    encoder, field = branch
    encoder.eval()
    values = getattr(inputs, field)
    # Each query can reorder tickers independently, including interleaved padding.
    permutations = torch.tensor([[2, 3, 1, 0], [1, 0, 3, 2]])
    batch = torch.arange(2)[:, None]
    expected = encoder(values, inputs.valid_mask)[batch, permutations]
    actual = encoder(values[batch, permutations], inputs.valid_mask[batch, permutations])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_padding_values_cannot_change_valid_embeddings(branch, inputs):
    encoder, field = branch
    encoder.eval()
    values = getattr(inputs, field)
    expected = encoder(values, inputs.valid_mask)
    for invalid_value in (float("nan"), float("inf"), float("-inf"), 1e20):
        padded = values.masked_fill(
            (~inputs.valid_mask).reshape(2, 4, *([1] * (values.ndim - 2))),
            invalid_value,
        )
        actual = encoder(padded, inputs.valid_mask)
        torch.testing.assert_close(actual, expected)


def test_removing_padding_or_other_queries_preserves_valid_embeddings(branch, inputs):
    encoder, field = branch
    encoder.eval()
    values = getattr(inputs, field)
    batched = encoder(values, inputs.valid_mask)
    for query in range(2):
        mask = inputs.valid_mask[query]
        compact = values[query, mask].unsqueeze(0)
        compact_mask = torch.ones(1, int(mask.sum()), dtype=torch.bool)
        isolated = encoder(compact, compact_mask)
        torch.testing.assert_close(
            batched[query, mask], isolated[0], rtol=1e-5, atol=1e-6
        )


def test_appending_padding_preserves_valid_embeddings(branch, inputs):
    encoder, field = branch
    encoder.eval()
    values = getattr(inputs, field)
    padding = torch.full((2, 3, *values.shape[2:]), float("nan"))
    extended = torch.cat((values, padding), dim=1)
    mask = torch.cat((inputs.valid_mask, torch.zeros(2, 3, dtype=torch.bool)), dim=1)
    actual = encoder(extended, mask)
    torch.testing.assert_close(
        actual[:, :4], encoder(values, inputs.valid_mask), rtol=1e-5, atol=1e-6
    )
    assert actual[:, 4:].eq(0).all()


def test_backward_is_finite_with_nonfinite_padding(branch, inputs):
    encoder, field = branch
    encoder.train()
    values = getattr(inputs, field).clone()
    values[~inputs.valid_mask] = float("nan")
    values.requires_grad_()
    output = encoder(values, inputs.valid_mask)
    weights = torch.randn(output.shape, generator=torch.Generator().manual_seed(7))
    (output * weights).sum().backward()
    assert torch.isfinite(output).all()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()
    assert values.grad[~inputs.valid_mask].eq(0).all()
    assert values.grad[inputs.valid_mask].abs().sum() > 0
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_single_ticker_and_short_history_are_supported(branch, inputs):
    encoder, field = branch
    encoder.eval()
    values = getattr(inputs, field)[:1, :1]
    if field == "temporal":
        values = values[:, :, :1]
    output = encoder(values, torch.ones(1, 1, dtype=torch.bool))
    assert output.shape == (1, 1, encoder.output_dim)
    assert torch.isfinite(output).all()


def test_encoders_support_noncontiguous_input_and_float64(branch, inputs):
    encoder, field = branch
    encoder.double().eval()
    values = getattr(inputs, field).transpose(0, 1).contiguous().transpose(0, 1).double()
    assert not values.is_contiguous()
    output = encoder(values, inputs.valid_mask)
    assert output.dtype == torch.float64
    assert torch.isfinite(output).all()


def test_gru_keeps_each_tickers_history_independent(config, inputs):
    encoder = TemporalGRUEncoder(config).eval()
    expected = encoder(inputs.temporal, inputs.valid_mask)
    changed = inputs.temporal.clone()
    changed[0, 0] += 10
    actual = encoder(changed, inputs.valid_mask)
    torch.testing.assert_close(actual[0, 2:], expected[0, 2:])
    torch.testing.assert_close(actual[1], expected[1])
    assert not torch.allclose(actual[0, 0], expected[0, 0])


def test_gru_uses_history_before_the_latest_timestep(config, inputs):
    torch.manual_seed(11)
    encoder = TemporalGRUEncoder(config).eval()
    expected = encoder(inputs.temporal, inputs.valid_mask)
    changed = inputs.temporal.clone()
    changed[:, :, :-1] += 3
    actual = encoder(changed, inputs.valid_mask)
    assert not torch.allclose(actual[inputs.valid_mask], expected[inputs.valid_mask])


def test_transformer_uses_other_valid_tickers_as_context(config, inputs):
    torch.manual_seed(11)
    encoder = CrossSectionalTransformerEncoder(config).eval()
    expected = encoder(inputs.snapshot, inputs.valid_mask)
    changed = inputs.snapshot.clone()
    changed[0, 0] += 10
    actual = encoder(changed, inputs.valid_mask)
    assert not torch.allclose(actual[0, 2], expected[0, 2])
    torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.parametrize("encoder_class", [TemporalGRUEncoder, CrossSectionalTransformerEncoder])
def test_stacked_encoders_have_gradients_through_all_layers(config, inputs, encoder_class):
    config = replace(config, temporal_num_layers=2, cross_num_layers=2, dropout=0)
    encoder = encoder_class(config)
    values = inputs.temporal if encoder_class is TemporalGRUEncoder else inputs.snapshot
    output = encoder(values, inputs.valid_mask)
    weights = torch.randn(output.shape, generator=torch.Generator().manual_seed(13))
    (output * weights).sum().backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("encoder_class", [TemporalGRUEncoder, CrossSectionalTransformerEncoder])
def test_default_architecture_inference_handles_padding_and_permutation(inputs, encoder_class):
    config = ModelConfig(temporal_features=3, snapshot_features=5)
    encoder = encoder_class(config).eval()
    values = (inputs.temporal if encoder_class is TemporalGRUEncoder else inputs.snapshot).clone()
    values[~inputs.valid_mask] = float("nan")
    permutation = torch.tensor([2, 0, 3, 1])
    with torch.inference_mode():
        expected = encoder(values, inputs.valid_mask)
        actual = encoder(values[:, permutation], inputs.valid_mask[:, permutation])
        assert expected.shape == (2, 4, 64)
        assert torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected[:, permutation], rtol=1e-5, atol=1e-6)
        compact = encoder(values[:1, [0, 2]], torch.ones(1, 2, dtype=torch.bool))
        torch.testing.assert_close(compact, expected[:1, [0, 2]], rtol=1e-5, atol=1e-6)
