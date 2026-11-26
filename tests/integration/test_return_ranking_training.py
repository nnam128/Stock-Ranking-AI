import pytest
import torch

from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import Trainer, TrainingBatch, TrainingConfig


def test_auxiliary_return_ranking_updates_both_encoders_and_is_reported_separately():
    torch.manual_seed(42)
    model = MultitaskRankingModel(ModelConfig(temporal_features=2, snapshot_features=3,
        temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_names=("return",), head_hidden_sizes=((4,),), dropout=0.))
    mask = torch.ones(1, 3, dtype=torch.bool)
    inputs = ModelInputs(torch.randn(1, 3, 3, 2), torch.randn(1, 3, 3), mask)
    returns = torch.tensor([[[2.], [0.], [-1.]]])
    targets = MultitaskTargets(returns, returns, torch.zeros_like(returns), mask, mask, mask)
    loss = MultitaskLoss(LossConfig(10, return_weight=1., log_volatility_weight=0.,
        ranking_weight=0., return_ranking_weight=.1, return_ranking_top_k=2))
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    trainer = Trainer(model, loss, TrainingConfig(encoder_learning_rate=3e-5))
    report = trainer.train_epoch([TrainingBatch(inputs, targets)])
    assert report.return_ranking_loss.queries_used == 1
    assert report.return_ranking_loss.mean > 0
    assert report.total_loss == pytest.approx(report.return_loss.mean+.1*report.return_ranking_loss.mean)
    assert list(model.heads) == ["return"]
    for prefix in ("temporal_encoder.", "cross_sectional_encoder."):
        assert any(not torch.equal(value, before[name]) for name, value in model.named_parameters()
                   if name.startswith(prefix))


def test_soft_spearman_updates_both_encoders_and_preserves_huber_reporting():
    torch.manual_seed(7)
    model = MultitaskRankingModel(ModelConfig(temporal_features=2, snapshot_features=3,
        temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_names=("return",), head_hidden_sizes=((4,),), dropout=0.))
    mask = torch.ones(1, 4, dtype=torch.bool)
    inputs = ModelInputs(torch.randn(1, 4, 3, 2), torch.randn(1, 4, 3), mask)
    returns = torch.tensor([[[2.], [0.], [-1.], [1.]]])
    targets = MultitaskTargets(returns, returns, -returns, mask, mask, mask)
    loss = MultitaskLoss(LossConfig(10, return_weight=1., log_volatility_weight=0.,
        ranking_weight=0., return_tail_weight=2., return_spearman_weight=.05))
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    report = Trainer(model, loss, TrainingConfig()).train_epoch([TrainingBatch(inputs, targets)])
    assert report.return_spearman_loss.queries_used == 1
    assert report.total_loss == pytest.approx(report.return_loss.mean+.05*report.return_spearman_loss.mean)
    for prefix in ("temporal_encoder.", "cross_sectional_encoder."):
        assert any(not torch.equal(value, before[name]) for name, value in model.named_parameters() if name.startswith(prefix))
