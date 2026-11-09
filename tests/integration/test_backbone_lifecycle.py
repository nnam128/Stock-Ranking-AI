from dataclasses import replace

import pytest
import torch

from stock_ranking.models import (
    ModelConfig,
    ModelInputs,
    MultitaskRankingModel,
)


OUTPUT_FIELDS = ("standardized_return", "standardized_log_volatility", "ltr_score")


@pytest.fixture
def config():
    return ModelConfig(
        temporal_features=3,
        snapshot_features=4,
        temporal_hidden_size=8,
        cross_hidden_size=8,
        attention_heads=2,
        feedforward_size=16,
        fusion_hidden_size=12,
        head_hidden_sizes=((8,), (8,), (8,)),
        dropout=0.1,
    )


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(53)
    temporal = torch.randn(2, 4, 5, 3, generator=generator)
    snapshot = torch.randn(2, 4, 4, generator=generator)
    mask = torch.tensor([[True, False, True, True], [False, True, True, True]])
    temporal[~mask] = float("nan")
    snapshot[~mask] = float("inf")
    return ModelInputs(temporal, snapshot, mask)


def test_full_model_predictions_are_independent_of_batch_neighbors_and_padding(inputs):
    # Exercise the default architecture in inference mode with interleaved padding.
    model = MultitaskRankingModel(
        ModelConfig(temporal_features=3, snapshot_features=4)
    ).eval()
    with torch.inference_mode():
        expected = model(inputs)
        for query in range(2):
            mask = inputs.valid_mask[query]
            compact = ModelInputs(
                inputs.temporal[query, mask].unsqueeze(0),
                inputs.snapshot[query, mask].unsqueeze(0),
                torch.ones(1, int(mask.sum()), dtype=torch.bool),
            )
            actual = model(compact)
            for field in OUTPUT_FIELDS:
                torch.testing.assert_close(
                    getattr(actual, field)[0], getattr(expected, field)[query, mask],
                    rtol=1e-5, atol=1e-6,
                )


def test_backbone_can_overfit_small_synthetic_multitask_batch(config, inputs, record_property):
    # This checks learning capacity only; scalar MSE here is not the proposal's LTR loss.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        model = MultitaskRankingModel(replace(config, dropout=0))
        mask = inputs.valid_mask
        targets = (
            (0.5 * inputs.temporal[:, :, -1, 0] + 0.25 * inputs.snapshot[:, :, 0])[mask].unsqueeze(-1),
            (0.2 * inputs.temporal[:, :, :, 1].mean(-1) - 0.3 * inputs.snapshot[:, :, 1])[mask].unsqueeze(-1),
            (0.4 * inputs.snapshot[:, :, 2] + 0.2 * inputs.temporal[:, :, -1, 2])[mask].unsqueeze(-1),
        )

        def task_losses():
            outputs = model(inputs)
            return torch.stack([
                (getattr(outputs, field)[mask] - target).square().mean()
                for field, target in zip(OUTPUT_FIELDS, targets)
            ])

        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
        initial = task_losses().detach()
        for _ in range(160):
            optimizer.zero_grad(set_to_none=True)
            loss = task_losses().sum()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
        final = task_losses().detach()
        record_property("initial_task_mse", initial.tolist())
        record_property("final_task_mse", final.tolist())
        assert (final < initial * 0.03).all(), (initial, final)
        assert (final < 0.005).all(), final
