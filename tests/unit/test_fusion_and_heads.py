import pytest
import torch

from stock_ranking.models import ConcatFusion, ModelConfig, ScalarPredictionHead


@pytest.fixture
def config():
    return ModelConfig(
        temporal_features=3,
        snapshot_features=5,
        temporal_hidden_size=10,
        cross_hidden_size=12,
        attention_heads=3,
        fusion_hidden_size=14,
        head_hidden_sizes=((7,), (7,), (7,)),
        dropout=0,
    )


def test_fusion_masks_nonfinite_padding_and_backpropagates_both_branches(config):
    torch.manual_seed(21)
    fusion = ConcatFusion(config)
    mask = torch.tensor([[True, False, True]])
    temporal = torch.randn(1, 3, 10)
    snapshot = torch.randn(1, 3, 12)
    temporal[~mask] = float("nan")
    snapshot[~mask] = float("inf")
    temporal.requires_grad_()
    snapshot.requires_grad_()
    output = fusion(temporal, snapshot, mask)
    assert output.shape == (1, 3, 14)
    assert fusion.output_dim == 14
    assert torch.isfinite(output).all()
    assert output[~mask].eq(0).all()
    output.square().sum().backward()
    for branch in (temporal, snapshot):
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()
        assert branch.grad[~mask].eq(0).all()
        assert branch.grad[mask].abs().sum() > 0
    for parameter in fusion.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_fusion_normalizes_branches_separately(config):
    fusion = ConcatFusion(config).eval()
    temporal = torch.randn(1, 3, 10)
    snapshot = torch.randn(1, 3, 12)
    mask = torch.ones(1, 3, dtype=torch.bool)
    expected = fusion(temporal, snapshot, mask)
    # Independent offsets on the two branches disappear before concatenation.
    actual = fusion(temporal + 8, snapshot - 5, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_head_masks_nonfinite_padding_and_preserves_gradients(config):
    head = ScalarPredictionHead(config)
    mask = torch.tensor([[True, False, True]])
    embedding = torch.randn(1, 3, 14)
    embedding[~mask] = float("nan")
    embedding.requires_grad_()
    output = head(embedding, mask)
    assert output.shape == (1, 3, 1)
    assert torch.isfinite(output).all()
    assert output[~mask].eq(0).all()
    output.sum().backward()
    assert torch.isfinite(embedding.grad).all()
    assert embedding.grad[~mask].eq(0).all()
    assert embedding.grad[mask].abs().sum() > 0


@pytest.mark.parametrize("bias", [-3.0, 4.0])
def test_head_final_output_is_unconstrained(config, bias):
    head = ScalarPredictionHead(config)
    with torch.no_grad():
        head.output.weight.zero_()
        head.output.bias.fill_(bias)
    mask = torch.tensor([[True, False, True]])
    output = head(torch.randn(1, 3, 14), mask)
    torch.testing.assert_close(output[mask], torch.full((2, 1), bias))
    assert output[~mask].eq(0).all()
