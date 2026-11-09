import pytest
import torch

from stock_ranking.inference import (
    FeatureSchema, InferenceConfig, InferenceManifest, PredictionPostprocessor, Predictor,
    QueryMetadata, TargetTransforms,
)
from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import (
    BaseValidationSource, FinalRankingValidator, RankingValidationBatch,
    Trainer, TrainingBatch, TrainingConfig, load_checkpoint, save_checkpoint,
)


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(239)
    return ModelInputs(torch.randn(1, 3, 5, 2, generator=generator),
                       torch.randn(1, 3, 3, generator=generator), torch.ones(1, 3, dtype=torch.bool))


@pytest.mark.parametrize("names,rows,weights,w", [
    (("ranking",), [[8, 4]], (0, 0, 1), 0),
    (("return", "log_volatility"), [[8], [6, 3]], (0.2, 0.2, 0), 1),
    (("return", "ranking"), [[], [8, 4]], (0.2, 0, 1), 0),
    (("log_volatility", "ranking"), [[4], [8]], (0, 0.2, 1), 0),
])
def test_removed_heads_train_validate_and_roundtrip_without_dummy_predictions(
    tmp_path, inputs, names, rows, weights, w
):
    torch.manual_seed(241)
    config = ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=10, head_names=names, head_hidden_sizes=rows, dropout=0,
    )
    model = MultitaskRankingModel(config)
    loss_config = LossConfig(top_k=1, return_weight=weights[0],
                             log_volatility_weight=weights[1], ranking_weight=weights[2])
    mask = inputs.valid_mask
    targets = MultitaskTargets(torch.zeros(1, 3, 1), torch.zeros(1, 3, 1),
                               torch.tensor([[[2.0], [0.0], [1.0]]]), mask, mask, mask)
    trainer = Trainer(model, MultitaskLoss(loss_config), TrainingConfig())
    report = trainer.train_epoch([TrainingBatch(inputs, targets)])
    assert report.optimizer_steps == 1
    assert set(model.heads) == set(names)
    for name in {"return", "log_volatility", "ranking"} - set(names):
        assert not any(key.startswith(f"heads.{name}.") for key in model.state_dict())
    outputs = model(inputs)
    assert set(outputs.predictions) == set(names)
    assert (outputs.standardized_return is None) == ("return" not in names)
    assert (outputs.standardized_log_volatility is None) == ("log_volatility" not in names)
    assert (outputs.ltr_score is None) == ("ranking" not in names)

    metadata = (QueryMetadata("2026-01-01", ("A", "B", "C"), 0),)
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 1, 0.1, w))
    schema = FeatureSchema(("t1", "t2"), ("c1", "c2", "c3"), 5)
    predictor = Predictor(model, processor, InferenceManifest("test", "toy", "fold-1", 5, schema))
    expected = predictor.predict(inputs, metadata, feature_schema=schema)
    assert expected[0].status == "ok"
    for item in expected[0].items:
        if "return" not in names:
            assert item.predicted_return_log_h is None
        if "log_volatility" not in names:
            assert item.predicted_volatility_h is None
        if "ranking" not in names:
            assert item.ltr_score is item.rank_ltr is None
        if not {"return", "log_volatility"}.issubset(names):
            assert item.risk_adjusted_score is item.rank_q is None
    path = tmp_path / "ablation.pt"
    save_checkpoint(model, path, target_transforms=processor.transforms,
                    inference_config=processor.config, manifest=predictor.manifest)
    restored = load_checkpoint(path)
    assert restored.model.config == config
    assert restored.predict(inputs, metadata, feature_schema=schema) == expected

    class Source(BaseValidationSource):
        def iter_batches(self):
            return [RankingValidationBatch(inputs, targets.relevance, mask, metadata)]

    result = FinalRankingValidator(Source(), restored.postprocessor).evaluate(restored.model)
    assert result.queries_used == 1
    assert 0 <= result.final_ndcg <= 1


def test_absent_heads_require_disabled_loss_and_compatible_inference_policy(inputs):
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, head_names=("ranking",), head_hidden_sizes=[[8]],
    ))
    mask = inputs.valid_mask
    targets = MultitaskTargets(torch.zeros(1, 3, 1), torch.zeros(1, 3, 1),
                               torch.tensor([[[2.0], [0.0], [1.0]]]), mask, mask, mask)
    outputs = model(inputs)
    with pytest.raises(ValueError, match="absent task heads"):
        MultitaskLoss(LossConfig(top_k=1))(outputs, targets)
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 1, 0.1, 0.5))
    with pytest.raises(ValueError, match="fusion_weight"):
        processor.process(outputs, [QueryMetadata("2026-01-01", ("A", "B", "C"), 0)])


def test_extra_head_depth_and_parameters_survive_checkpoint(tmp_path, inputs):
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3,
        head_names=("return", "log_volatility", "ranking", "drawdown"),
        head_hidden_sizes=[[8, 4], [4], [], [16, 8, 4]], dropout=0,
    )).eval()
    with torch.inference_mode():
        expected = model(inputs)
    path = tmp_path / "extra.pt"
    schema = FeatureSchema(("t1", "t2"), ("c1", "c2", "c3"), 5)
    save_checkpoint(model, path, target_transforms=TargetTransforms(0, 1, 0, 1),
                    inference_config=InferenceConfig(5, 1, 0.1),
                    manifest=InferenceManifest("test", "toy", "fold-1", 5, schema))
    restored = load_checkpoint(path).model
    with torch.inference_mode():
        actual = restored(inputs)
    assert set(actual.predictions) == set(expected.predictions)
    for name, values in expected.predictions.items():
        torch.testing.assert_close(actual.predictions[name], values, rtol=0, atol=0)


def test_q_only_ties_use_ticker_when_ranking_head_is_absent():
    from stock_ranking.models import ModelOutputs

    outputs = ModelOutputs(torch.zeros(1, 3, 1), torch.zeros(1, 3, 1), None,
                           torch.ones(1, 3, dtype=torch.bool))
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 1, 0.1, 1))
    ranking, = processor.process(outputs, [QueryMetadata("2026-01-01", ("C", "A", "B"), 0)])
    assert [item.ticker for item in ranking.items] == ["A", "B", "C"]
    assert all(item.ltr_score is None for item in ranking.items)
