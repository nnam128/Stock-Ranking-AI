from dataclasses import replace
import math

import pytest
import torch
from torch import nn

from stock_ranking.inference import InferenceConfig, PredictionPostprocessor, QueryMetadata, TargetTransforms
from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import BaseRankingModel, ModelConfig, ModelInputs, ModelOutputs, MultitaskRankingModel
from stock_ranking.training import (
    BaseBatchSource, BaseValidationSource, FinalRankingValidator, RankingValidationBatch,
    Trainer, TrainingBatch, TrainingConfig,
)


class ValidationSource(BaseValidationSource):
    def __init__(self, batches):
        self.batches = tuple(batches)
        self.calls = 0

    def iter_batches(self):
        self.calls += 1
        return iter(self.batches)


class SnapshotModel(BaseRankingModel):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0))
        self.masks_seen = []

    def forward(self, inputs):
        assert not torch.is_grad_enabled()
        self.masks_seen.append(inputs.valid_mask.clone())
        return ModelOutputs(
            inputs.snapshot[..., 0:1], inputs.snapshot[..., 1:2],
            inputs.snapshot[..., 2:3], inputs.valid_mask,
        )


@pytest.fixture
def batch():
    return RankingValidationBatch(
        inputs=ModelInputs(torch.zeros(1, 3, 4, 2),
                           torch.tensor([[[3.0, 0.0, 2.0], [1.0, 0.0, 1.0], [2.0, 0.0, 3.0]]]),
                           torch.ones(1, 3, dtype=torch.bool)),
        relevance=torch.tensor([[[2.0], [0.0], [1.0]]]),
        ranking_mask=torch.ones(1, 3, dtype=torch.bool),
        metadata=(QueryMetadata("2026-01-01", ("A", "B", "C"), 0),),
    )


@pytest.fixture
def processor():
    return PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 2, 0.1, 0.4))


def test_validator_uses_shared_final_ranking_and_query_weighted_mean(batch, processor):
    perfect = replace(batch, metadata=(QueryMetadata("2026-01-02", ("A", "B", "C"), 0),),
                      inputs=replace(batch.inputs, snapshot=torch.tensor(
        [[[3.0, 0.0, 3.0], [1.0, 0.0, 1.0], [2.0, 0.0, 2.0]]]
    )))
    zero_ideal = replace(batch, relevance=torch.zeros(1, 3, 1))
    multi = RankingValidationBatch(
        ModelInputs(torch.cat((perfect.inputs.temporal, zero_ideal.inputs.temporal)),
                    torch.cat((perfect.inputs.snapshot, zero_ideal.inputs.snapshot)),
                    torch.cat((perfect.inputs.valid_mask, zero_ideal.inputs.valid_mask))),
        torch.cat((perfect.relevance, zero_ideal.relevance)),
        torch.cat((perfect.ranking_mask, zero_ideal.ranking_mask)),
        perfect.metadata + (QueryMetadata("2026-01-03", ("A", "B", "C"), 0),),
    )
    source = ValidationSource([batch, multi])
    validator = FinalRankingValidator(source, processor)
    model = SnapshotModel().eval()
    result = validator.evaluate(model)
    discount = 1 / math.log2(3)
    first = (1 + 2 * discount) / (2 + discount)  # Final order C,A,B.
    assert result.final_ndcg == pytest.approx((first + 1) / 2)
    assert result.queries_used == 2
    assert result.top_k == 2
    assert validator.evaluate(model) == result
    assert source.calls == 2
    assert not model.training


def test_missing_future_labels_do_not_change_context_or_recompute_fusion():
    # Full ranks put C,A,B,D; removing unlabelled C,D before fusion would put B,A.
    inputs = ModelInputs(
        torch.zeros(1, 4, 2, 2),
        torch.tensor([[[4.0, 0.0, 2.0], [1.0, 0.0, 4.0],
                       [3.0, 0.0, 3.0], [2.0, 0.0, 1.0]]]),
        torch.ones(1, 4, dtype=torch.bool),
    )
    batch = RankingValidationBatch(
        inputs, torch.tensor([[[1.0], [0.0], [float("nan")], [float("nan")]]]),
        torch.tensor([[True, True, False, False]]),
        (QueryMetadata("2026-01-01", ("A", "B", "C", "D"), 0),),
    )
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 1, 0.1))
    model = SnapshotModel().eval()
    result = FinalRankingValidator(ValidationSource([batch]), processor).evaluate(model)
    assert result.final_ndcg == 1
    assert model.masks_seen[0].all()
    assert inputs.valid_mask.all()


def test_candidate_pool_is_shared_by_inference_and_validation(batch, processor):
    snapshot = torch.cat((batch.inputs.snapshot, torch.tensor([[[100.0, 0.0, 100.0]]])), dim=1)
    extended = RankingValidationBatch(
        ModelInputs(torch.zeros(1, 4, 4, 2), snapshot, torch.ones(1, 4, dtype=torch.bool)),
        torch.cat((batch.relevance, torch.full((1, 1, 1), float("nan"))), dim=1),
        torch.tensor([[True, True, True, False]]),
        (QueryMetadata("2026-01-01", ("A", "B", "C", "CTX"), 0),),
        candidate_mask=torch.tensor([[True, True, True, False]]),
    )
    model = SnapshotModel().eval()
    result = FinalRankingValidator(ValidationSource([extended]), processor).evaluate(model)
    expected = FinalRankingValidator(ValidationSource([batch]), processor).evaluate(model)
    assert result == expected
    assert model.masks_seen[0].all()


def test_validation_fails_when_no_usable_metric_queries_exist(batch, processor):
    for batches in ([], [replace(batch, relevance=torch.zeros_like(batch.relevance))],
                    [replace(batch, ranking_mask=torch.zeros_like(batch.ranking_mask))]):
        with pytest.raises(ValueError, match="no usable queries"):
            FinalRankingValidator(ValidationSource(batches), processor).evaluate(SnapshotModel().eval())


def test_validator_rejects_train_mode_and_wrong_label_shape(batch, processor):
    validator = FinalRankingValidator(ValidationSource([batch]), processor)
    with pytest.raises(ValueError, match="model.eval"):
        validator.evaluate(SnapshotModel())
    invalid = replace(batch, relevance=torch.zeros(1, 3))
    with pytest.raises(ValueError, match="relevance must have shape"):
        FinalRankingValidator(ValidationSource([invalid]), processor).evaluate(SnapshotModel().eval())


def test_validator_rejects_duplicate_dates_instead_of_counting_fragments_as_queries(batch, processor):
    with pytest.raises(ValueError, match="each signal_date exactly once"):
        FinalRankingValidator(ValidationSource([batch, batch]), processor).evaluate(SnapshotModel().eval())


def test_real_trainer_can_select_and_restore_model_with_concrete_validator(batch, processor):
    class TrainSource(BaseBatchSource):
        def iter_batches(self, epoch):
            mask = batch.inputs.valid_mask
            labels = MultitaskTargets(torch.zeros(1, 3, 1), torch.zeros(1, 3, 1),
                                      batch.relevance, mask, mask, batch.ranking_mask)
            return [TrainingBatch(batch.inputs, labels)]

    torch.manual_seed(89)
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_hidden_sizes=((4,), (4,), (4,)), dropout=0,
    ))
    trainer = Trainer(model, MultitaskLoss(LossConfig(top_k=2)),
                      TrainingConfig(max_epochs=2, patience=1))
    source = ValidationSource([batch])
    validator = FinalRankingValidator(source, processor)
    result = trainer.fit(TrainSource(), validator)
    assert 0 <= result.best_ndcg <= 1
    assert all(record.validation.queries_used == 1 for record in result.history)
    assert source.calls == len(result.history)
    assert validator.evaluate(trainer.model).final_ndcg == pytest.approx(result.best_ndcg)


def test_return_selection_uses_separate_target_and_cutoff_without_relabeling_q(batch):
    # Return model sorts A,C,B. q says A best; realized returns say B best.
    returns = torch.tensor([[[0.], [2.], [1.]]])
    expanded = replace(batch, standardized_return=returns, return_mask=batch.ranking_mask)
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 2, .1), ranking_mode="return")
    model = SnapshotModel().eval()
    original = FinalRankingValidator(ValidationSource([expanded]), processor).evaluate(model)
    result = FinalRankingValidator(ValidationSource([expanded]), processor,
        selection_target="return", selection_top_k=1).evaluate(model)
    assert result.final_ndcg == original.final_ndcg == 1.
    assert result.top_k == 2
    assert result.selection_top_k == 1 and result.selection_target == "return"
    assert result.score == result.selection_ndcg == 0.
    assert result.rank_ic == original.rank_ic
    assert model.masks_seen[-1].all()
