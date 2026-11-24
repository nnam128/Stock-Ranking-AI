"""Self-supervision must update encoders without relying on future task labels."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from stock_ranking.data.dataset import RankingDataset
from stock_ranking.losses import LossConfig, MultitaskLoss
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import Trainer, TrainingConfig
from stock_ranking.training.pretraining import MaskedReconstruction, PretrainingConfig, pretrain_encoders


def small_model(branch_mode="parallel"):
    return MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        temporal_num_layers=2, cross_hidden_size=8, cross_num_layers=2,
        attention_heads=2, feedforward_size=16, fusion_hidden_size=8, dropout=0.,
    ), branch_mode=branch_mode)


def dataset():
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2020-01-02", periods=24)
    shape = (len(days), 3)
    missing = np.full(shape, np.nan)
    return RankingDataset(
        temporal=rng.normal(size=(*shape, 2)).astype(np.float32),
        snapshot=rng.normal(size=(*shape, 3)).astype(np.float32),
        input_mask=np.ones(shape, dtype=bool), returns=missing.copy(),
        log_volatility=missing.copy(), relevance=missing.copy(),
        return_mask=np.zeros(shape, dtype=bool), volatility_mask=np.zeros(shape, dtype=bool),
        ranking_mask=np.zeros(shape, dtype=bool), dates=days, tickers=("A", "B", "C"),
        positions=np.arange(3, len(days)), lookback=4, label_end_dates=days, risk_free_return=0.,
    )


def test_pretraining_changes_both_encoders_preserves_heads_and_ignores_task_labels():
    torch.manual_seed(11)
    first = small_model()
    second = deepcopy(first)
    before = deepcopy(first.state_dict())
    inputs = dataset()
    config = PretrainingConfig(max_epochs=2, patience=2)
    torch.manual_seed(19)
    report = pretrain_encoders(first, inputs, config, seed=3, batch_size=8)
    # Replace every future target with different garbage; SSL must be identical.
    inputs.returns.fill(np.inf)
    inputs.log_volatility.fill(-999.)
    inputs.relevance.fill(1e6)
    torch.manual_seed(19)
    again = pretrain_encoders(second, inputs, config, seed=3, batch_size=8)
    assert report["both_encoders_changed"]
    assert report["future_targets_used"] is False
    assert report["encoder_hashes_after"] == again["encoder_hashes_after"]
    assert report["train_last_date"] < report["internal_validation_first_date"]
    assert report["internal_validation_last_date"] == inputs.signal_dates[-1].date().isoformat()
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
        if name.startswith(("fusion.", "heads.")):
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert all(p.grad is None for p in first.parameters())


def test_reconstruction_ignores_nonfinite_padded_values():
    model = MaskedReconstruction(small_model())
    mask = torch.tensor([[True, False, True]])
    temporal = torch.randn(1, 3, 4, 2)
    snapshot = torch.randn(1, 3, 3)
    temporal[:, 1] = float("nan")
    snapshot[:, 1] = float("inf")
    values = model(ModelInputs(temporal, snapshot, mask), .3, torch.Generator().manual_seed(9))
    loss = values[0]/values[1]+values[2]/values[3]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_finetuning_uses_distinct_encoder_and_head_learning_rates():
    model = small_model()
    trainer = Trainer(model, MultitaskLoss(LossConfig(top_k=1)),
                      TrainingConfig(learning_rate=3e-4, encoder_learning_rate=3e-5))
    groups = trainer.optimizer.param_groups
    assert [g["lr"] for g in groups] == [3e-5, 3e-4]
    encoders = {id(p) for m in (model.temporal_encoder, model.cross_sectional_encoder) for p in m.parameters()}
    assert {id(p) for p in groups[0]["params"]} == encoders
    remaining = {id(p) for p in groups[1]["params"]}
    assert not remaining & encoders
    assert remaining | encoders == {id(p) for p in model.parameters()}


@pytest.mark.parametrize("kwargs", [
    {"max_epochs": 0}, {"patience": True}, {"learning_rate": 0},
    {"mask_ratio": 0}, {"mask_ratio": 1}, {"validation_fraction": 1},
    {"weight_decay": -1}, {"max_grad_norm": float("inf")},
])
def test_invalid_pretraining_policy_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PretrainingConfig(**kwargs)


@pytest.mark.parametrize("rate", [0, -1, True, float("nan")])
def test_invalid_encoder_learning_rate_is_rejected(rate):
    with pytest.raises(ValueError):
        TrainingConfig(encoder_learning_rate=rate)


@pytest.mark.parametrize("branch", ["gru", "transformer"])
def test_pretraining_only_optimizes_the_enabled_branch(branch):
    report = pretrain_encoders(small_model(branch), dataset(), PretrainingConfig(max_epochs=1),
                              seed=3, batch_size=8)
    assert report["enabled_encoders"] == [branch]
    assert report["all_enabled_encoders_changed"]
    assert len(report["encoder_hashes_after"]) == 1
