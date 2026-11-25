from dataclasses import replace

import pytest
import torch

from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.losses.regression import MaskedHuberLoss
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import Trainer, TrainingBatch, TrainingConfig


@pytest.mark.parametrize("mode", ["ema", "swa"])
def test_averaging_matches_the_trained_parameter_trajectory(mode):
    torch.manual_seed(42)
    model = MultitaskRankingModel(ModelConfig(temporal_features=2, snapshot_features=3,
        temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_names=("return",), head_hidden_sizes=((4,),), dropout=0.))
    mask = torch.ones(1, 3, dtype=torch.bool)
    inputs = ModelInputs(torch.randn(1, 3, 3, 2), torch.randn(1, 3, 3), mask)
    labels = torch.tensor([[[2.], [0.], [-1.]]])
    batch = TrainingBatch(inputs, MultitaskTargets(labels, labels, labels, mask, mask, mask))
    objective = MultitaskLoss(LossConfig(10, return_weight=1., log_volatility_weight=0., ranking_weight=0.))
    trainer = Trainer(model, objective, TrainingConfig(max_epochs=3, averaging=mode,
        averaging_start_epoch=1, ema_decay=.5))
    trainer.train_epoch([batch], epoch=1)
    first = {name: value.detach().clone() for name, value in model.state_dict().items()}
    trainer.train_epoch([batch], epoch=2)
    assert int(trainer.averaged_model.n_averaged) == 2
    for name, value in trainer.validation_model.state_dict().items():
        torch.testing.assert_close(value, (first[name]+model.state_dict()[name])/2)
    assert trainer.validation_model is not trainer.model


def test_tail_huber_emphasizes_high_observed_return_and_excludes_missing_labels():
    predictions = torch.zeros(1, 4, 1, requires_grad=True)
    targets = torch.tensor([[[2.], [0.], [-2.], [float("nan")]]])
    mask = torch.tensor([[True, True, True, False]])
    objective = MaskedHuberLoss(tail_weight=2., tail_top_k=1)
    result = objective(predictions, targets, mask)
    assert result.value.item() == pytest.approx(1.125)
    result.value.backward()
    assert predictions.grad.flatten().tolist() == pytest.approx([-.5, 0., .25, 0.])
    tied = torch.tensor([[[2.], [2.], [-2.], [float("nan")]]])
    predictions.grad = None
    value = objective(predictions, tied, mask).value
    value.backward()
    assert predictions.grad[0, 0] == predictions.grad[0, 1]


@pytest.mark.parametrize("options", [{"averaging": "bad"}, {"averaging": "ema", "ema_decay": 1.},
    {"averaging": "swa", "max_epochs": 2, "averaging_start_epoch": 3}])
def test_invalid_averaging_settings_fail(options):
    with pytest.raises(ValueError):
        TrainingConfig(**options)
