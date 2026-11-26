from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn

from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import BaseRankingModel, ModelConfig, ModelInputs, ModelOutputs, MultitaskRankingModel
from stock_ranking.training import (
    BaseBatchSource, BaseValidator, Trainer, TrainingBatch, TrainingConfig, ValidationResult,
)


class ListSource(BaseBatchSource):
    def __init__(self, batches):
        self.batches = tuple(batches)
        self.epochs = []

    def iter_batches(self, epoch):
        self.epochs.append(epoch)
        return iter(self.batches)


class ScriptedValidator(BaseValidator):
    """Control scores to check selection logic; not an implementation of NDCG."""

    def __init__(self, scores, top_k=2):
        self.scores = iter(scores)
        self.top_k = top_k
        self.snapshots = []

    def evaluate(self, model):
        assert not model.training
        assert not torch.is_grad_enabled()
        self.snapshots.append(deepcopy(model.state_dict()))
        return ValidationResult(next(self.scores), queries_used=1, top_k=self.top_k)


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(79)
    mask = torch.tensor([[True, False, True, True]])
    temporal = torch.randn(1, 4, 4, 2, generator=generator)
    snapshot = torch.randn(1, 4, 3, generator=generator)
    temporal[~mask] = float("nan")
    snapshot[~mask] = float("inf")
    labels = torch.tensor([[[0.3], [float("nan")], [-0.2], [0.1]]])
    return TrainingBatch(
        ModelInputs(temporal, snapshot, mask),
        MultitaskTargets(labels, labels.clone(),
                         torch.tensor([[[2.0], [float("nan")], [0.0], [1.0]]]),
                         mask.clone(), mask.clone(), mask.clone()),
    )


@pytest.fixture
def trainer():
    torch.manual_seed(83)
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_hidden_sizes=((4,), (4,), (4,)), dropout=0,
    ))
    return Trainer(model, MultitaskLoss(LossConfig(top_k=2)), TrainingConfig(
        max_epochs=8, patience=2, learning_rate=1e-3, max_grad_norm=0.001,
    ))


def missing_labels(batch):
    mask = torch.zeros_like(batch.inputs.valid_mask)
    return replace(batch, targets=replace(
        batch.targets, return_mask=mask, log_volatility_mask=mask, ranking_mask=mask,
    ))


def test_real_epoch_updates_model_and_clips_global_gradient(trainer, batch):
    before = deepcopy(trainer.model.state_dict())
    report = trainer.train_epoch([batch])
    assert report.optimizer_steps == report.batches_seen == 1
    assert report.skipped_batches == 0
    assert report.max_pre_clip_grad_norm > trainer.config.max_grad_norm
    norm = torch.sqrt(sum(p.grad.square().sum() for p in trainer.model.parameters() if p.grad is not None))
    assert norm <= trainer.config.max_grad_norm * 1.001
    assert any(not torch.equal(tensor, before[name]) for name, tensor in trainer.model.state_dict().items())
    assert report.return_loss.queries_used == report.ranking_loss.queries_used == 1
    assert report.total_loss > 0


@pytest.mark.parametrize("permanent", [False, True])
def test_encoder_freezing_preserves_weights_dropout_mode_and_adam_state(trainer, batch, permanent):
    trainer.config = replace(trainer.config, encoder_warmup_epochs=0 if permanent else 2,
                             freeze_encoders=permanent)
    encoders = (trainer.model.temporal_encoder, trainer.model.cross_sectional_encoder)
    before = [deepcopy(module.state_dict()) for module in encoders]
    heads_before = deepcopy(trainer.model.heads.state_dict())
    trainer.train_epoch([batch], epoch=1)
    for module, expected in zip(encoders, before):
        assert not module.training
        assert all(not parameter.requires_grad and parameter not in trainer.optimizer.state for parameter in module.parameters())
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert any(not torch.equal(value, heads_before[name]) for name, value in trainer.model.heads.state_dict().items())
    trainer.train_epoch([batch], epoch=3)
    for module, expected in zip(encoders, before):
        changed = any(not torch.equal(value, expected[name]) for name, value in module.state_dict().items())
        assert changed == (not permanent)
        assert module.training == (not permanent)
        if not permanent:
            assert all(trainer.optimizer.state[parameter]["step"].item() == 1 for parameter in module.parameters())


def test_early_stopping_waits_for_warmup_and_resets_at_unfreeze(trainer, batch):
    trainer.config = replace(trainer.config, max_epochs=6, encoder_warmup_epochs=3)
    source = ListSource([batch])
    result = trainer.fit(source, ScriptedValidator([.8, .7, .6, .65, .64, .63]))
    assert source.epochs == [1, 2, 3, 4, 5, 6]
    assert result.best_epoch == 1
    assert not result.stopped_early


def test_epoch_callback_includes_best_and_early_stopping_epochs(trainer, batch):
    records = []
    result = trainer.fit(ListSource([batch]), ScriptedValidator([.5, .6, .55, .54]),
                         on_epoch_end=records.append)
    assert tuple(records) == result.history
    assert [r.improved for r in records] == [True, True, False, False]
    assert result.best_epoch == 2
    assert result.stopped_early


def test_rank_ic_selects_checkpoint_by_ic_even_when_negative_and_ndcg_disagrees(trainer, batch):
    class ICValidator(BaseValidator):
        def __init__(self):
            self.values = iter([(.6, -.3), (.2, -.1), (.9, -.2)])

        def evaluate(self, model):
            ndcg, ic = next(self.values)
            return ValidationResult(ndcg, 1, 2, rank_ic=ic, rank_ic_queries=1, selection_metric="rank_ic")

    trainer.config = replace(trainer.config, max_epochs=3)
    result = trainer.fit(ListSource([batch]), ICValidator())
    assert result.best_epoch == 2
    assert result.best_score == result.best_rank_ic == -.1
    assert result.best_ndcg == .2
    assert result.selection_metric == "rank_ic"


def test_initial_checkpoint_survives_worse_finetuning_and_restores_optimizer(trainer, batch):
    before = deepcopy(trainer.model.state_dict())
    source = ListSource([batch])
    result = trainer.fit(source, ScriptedValidator([.7, .6, .5]),
                         initial_validation=ValidationResult(.8, 1, 2))
    assert result.best_epoch == 0
    assert result.best_ndcg == .8
    assert result.stopped_early
    assert source.epochs == [1, 2, 3]
    assert not any(record.improved for record in result.history)
    assert not trainer.optimizer.state
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert not trainer.model.training
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_finetuned_checkpoint_can_replace_epoch_zero(trainer, batch):
    validator = ScriptedValidator([.6, .5, .4])
    result = trainer.fit(ListSource([batch]), validator, initial_validation=ValidationResult(.3, 1, 2))
    assert result.best_epoch == 1
    assert result.best_ndcg == .6
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, validator.snapshots[0][name], rtol=0, atol=0)
    assert all(state["step"].item() == 1 for state in trainer.optimizer.state.values())


def test_initial_baseline_does_not_stop_an_improving_finetune_too_early(trainer, batch):
    trainer.config = replace(trainer.config, max_epochs=4)
    result = trainer.fit(ListSource([batch]), ScriptedValidator([.4, .5, .6, .9]),
                         initial_validation=ValidationResult(.8, 1, 2))
    assert result.best_epoch == 4
    assert result.best_ndcg == .9
    assert [record.improved for record in result.history] == [False, False, False, True]
    assert not result.stopped_early


def test_initial_rank_ic_and_validation_policy_are_respected(trainer, batch):
    class ICValidator(BaseValidator):
        def evaluate(self, model):
            return ValidationResult(.9, 1, 2, rank_ic=-.2, rank_ic_queries=1, selection_metric="rank_ic")

    initial = ValidationResult(.4, 1, 2, rank_ic=-.1, rank_ic_queries=1, selection_metric="rank_ic")
    result = trainer.fit(ListSource([batch]), ICValidator(), initial_validation=initial)
    assert result.best_epoch == 0
    assert result.best_rank_ic == -.1
    assert result.best_ndcg == .4
    with pytest.raises(ValueError, match="selection metric"):
        trainer.fit(ListSource([batch]), ScriptedValidator([.8]), initial_validation=initial)
    with pytest.raises(ValueError, match="top_k"):
        trainer.fit(ListSource([batch]), ScriptedValidator([.8]),
                    initial_validation=ValidationResult(.4, 1, 3))


def test_missing_batch_never_applies_adamw_decay_or_advances_optimizer_state(trainer, batch):
    trainer.train_epoch([batch])
    before = deepcopy(trainer.model.state_dict())
    steps = [state["step"].item() for state in trainer.optimizer.state.values()]
    report = trainer.train_epoch([missing_labels(batch)])
    assert (report.batches_seen, report.optimizer_steps, report.skipped_batches) == (1, 0, 1)
    assert report.return_loss.mean is None
    assert report.total_loss == 0
    assert [state["step"].item() for state in trainer.optimizer.state.values()] == steps
    for name, tensor in trainer.model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_ranking_only_query_with_equal_relevance_is_skipped(trainer, batch):
    trainer.objective = MultitaskLoss(LossConfig(top_k=2, return_weight=0, log_volatility_weight=0))
    batch = replace(batch, targets=replace(batch.targets, relevance=torch.ones(1, 4, 1)))
    report = trainer.train_epoch([batch])
    assert report.skipped_batches == 1
    assert report.optimizer_steps == 0
    assert report.ranking_loss.queries_skipped == 1
    assert not trainer.optimizer.state


def test_epoch_report_weights_task_means_by_queries_instead_of_batches():
    class FixedSnapshotModel(BaseRankingModel):
        def __init__(self):
            super().__init__()
            self.parameter = nn.Parameter(torch.tensor(0.0))

        def forward(self, inputs):
            values = inputs.snapshot + self.parameter * 0
            return ModelOutputs(values, values, values, inputs.valid_mask)

    def make_batch(targets):
        labels = torch.tensor(targets).reshape(-1, 1, 1)
        mask = torch.ones(labels.shape[:2], dtype=torch.bool)
        return TrainingBatch(
            ModelInputs(torch.zeros(len(targets), 1, 1, 1), torch.zeros_like(labels), mask),
            MultitaskTargets(labels, labels, torch.zeros_like(labels), mask, mask, mask),
        )

    objective = MultitaskLoss(LossConfig(top_k=1, return_weight=1, log_volatility_weight=0, ranking_weight=0))
    trainer = Trainer(FixedSnapshotModel(), objective, TrainingConfig(weight_decay=0))
    report = trainer.train_epoch([make_batch([2.0]), make_batch([0.0, 0.0, 0.0])])
    # One query has Huber=1.5 and three have Huber=0: mean 1.5/4.
    assert report.return_loss.mean == pytest.approx(0.375)
    assert report.total_loss == pytest.approx(0.375)
    assert report.return_loss.queries_used == 4
    assert report.log_volatility_loss.mean is None


def test_nonfinite_gradient_cancels_step_before_any_parameter_update(trainer, batch):
    before = deepcopy(trainer.model.state_dict())
    parameter = next(trainer.model.parameters())
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            trainer.train_epoch([batch])
    finally:
        hook.remove()
    assert not trainer.optimizer.state
    for name, tensor in trainer.model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def test_nonfinite_loss_cancels_step(trainer, batch):
    class InvalidObjective(MultitaskLoss):
        def forward(self, outputs, targets):
            result = super().forward(outputs, targets)
            return replace(result, total=result.total * float("inf"))

    trainer.objective = InvalidObjective(LossConfig(top_k=2))
    before = deepcopy(trainer.model.state_dict())
    with pytest.raises(FloatingPointError, match="training loss is not finite"):
        trainer.train_epoch([batch])
    assert not trainer.optimizer.state
    for name, tensor in trainer.model.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def test_fit_stops_by_validation_score_and_restores_best_model_and_optimizer(trainer, batch):
    source = ListSource([batch])
    validator = ScriptedValidator([0.2, 0.5, 0.49, 0.48])
    train_modes = []
    hook = trainer.model.register_forward_pre_hook(lambda model, args: train_modes.append(model.training))
    try:
        result = trainer.fit(source, validator)
    finally:
        hook.remove()
    assert result.best_epoch == 2
    assert result.best_ndcg == 0.5
    assert result.stopped_early
    assert source.epochs == [1, 2, 3, 4]
    assert train_modes == [True] * 4
    assert [record.improved for record in result.history] == [True, True, False, False]
    assert not trainer.model.training
    for name, tensor in trainer.model.state_dict().items():
        torch.testing.assert_close(tensor, validator.snapshots[1][name], rtol=0, atol=0)
    assert any(not torch.equal(tensor, validator.snapshots[-1][name])
               for name, tensor in trainer.model.state_dict().items())
    assert all(state["step"].item() == 2 for state in trainer.optimizer.state.values())
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_min_delta_does_not_reset_patience_for_tiny_improvements(trainer, batch):
    trainer.config = replace(trainer.config, min_delta=0.01)
    result = trainer.fit(ListSource([batch]), ScriptedValidator([0.5, 0.505, 0.509]))
    assert result.best_epoch == 3
    assert result.best_ndcg == .509
    assert len(result.history) == 3
    assert result.stopped_early


def test_fit_reaches_epoch_limit_when_validation_keeps_improving(trainer, batch):
    trainer.config = replace(trainer.config, max_epochs=3)
    result = trainer.fit(ListSource([batch]), ScriptedValidator([0.1, 0.2, 0.3]))
    assert result.best_epoch == 3
    assert len(result.history) == 3
    assert not result.stopped_early


def test_empty_source_or_epoch_without_usable_labels_fails_explicitly(trainer, batch):
    validator = ScriptedValidator([0.5])
    with pytest.raises(ValueError, match="no batches"):
        trainer.fit(ListSource([]), validator)
    with pytest.raises(ValueError, match="no usable labels"):
        trainer.fit(ListSource([missing_labels(batch)]), validator)
    assert not validator.snapshots


def test_validation_k_must_match_loss_k(trainer, batch):
    with pytest.raises(ValueError, match="validation top_k must match"):
        trainer.fit(ListSource([batch]), ScriptedValidator([0.5], top_k=3))


def test_training_batch_to_preserves_dtypes_and_source_objects(batch):
    batch = replace(batch, inputs=replace(batch.inputs, temporal=batch.inputs.temporal.double()))
    moved = batch.to(torch.device("cpu"))
    assert moved is not batch
    assert moved.inputs is not batch.inputs
    assert moved.targets is not batch.targets
    assert moved.inputs.temporal.dtype == torch.float64
    assert moved.inputs.valid_mask.dtype == torch.bool
    assert moved.targets.ranking_mask.dtype == torch.bool
    assert moved.targets.relevance.dtype == batch.targets.relevance.dtype
