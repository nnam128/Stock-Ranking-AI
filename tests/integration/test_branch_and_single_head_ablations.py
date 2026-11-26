"""Physical branch/head removal, direct ranking policies and checkpoint reuse."""

from dataclasses import replace

import pytest
import torch

from stock_ranking.inference import (FeatureSchema, InferenceConfig, InferenceManifest,
                                    PredictionPostprocessor, QueryMetadata, TargetTransforms)
from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import ModelConfig, ModelInputs, ModelOutputs, MultitaskRankingModel
from stock_ranking.training import Trainer, TrainingBatch, TrainingConfig, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("branch", ["parallel", "gru", "transformer"])
@pytest.mark.parametrize("head", ["all", "return", "volatility", "ltr"])
def test_every_branch_and_head_combination_trains_and_restores(tmp_path, branch, head):
    names = {"all": ("return", "log_volatility", "ranking"), "return": ("return",),
             "volatility": ("log_volatility",), "ltr": ("ranking",)}[head]
    config = ModelConfig(temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
                         cross_hidden_size=8, attention_heads=2, feedforward_size=16,
                         fusion_hidden_size=8, head_names=names, head_hidden_sizes=[[4]]*len(names), dropout=0.)
    model = MultitaskRankingModel(config, branch_mode=branch)
    mask = torch.tensor([[True, True, True, False]])
    inputs = ModelInputs(torch.randn(1, 4, 5, 2), torch.randn(1, 4, 3), mask)
    labels = torch.zeros(1, 4, 1)
    targets = MultitaskTargets(labels, labels, torch.tensor([[[2.], [0.], [1.], [float("nan")]]]), mask, mask, mask)
    objective = MultitaskLoss(LossConfig(top_k=1, return_weight=float("return" in names),
                                        log_volatility_weight=float("log_volatility" in names),
                                        ranking_weight=float("ranking" in names)))
    trainer = Trainer(model, objective, TrainingConfig(encoder_learning_rate=3e-5))
    assert trainer.train_epoch([TrainingBatch(inputs, targets)]).optimizer_steps == 1
    assert (model.temporal_encoder is None) == (branch == "transformer")
    assert (model.cross_sectional_encoder is None) == (branch == "gru")
    model.eval()
    with torch.inference_mode():
        expected = model(inputs)
        changed = (replace(inputs, snapshot=inputs.snapshot+100) if branch == "gru"
                   else replace(inputs, temporal=inputs.temporal+100))
        if branch != "parallel":
            for name, value in model(changed).predictions.items():
                torch.testing.assert_close(value, expected.predictions[name], rtol=0, atol=0)
    mode = "fusion" if head == "all" else head
    transforms = TargetTransforms(0., 1., 0., 1.)
    policy = InferenceConfig(5, 1, .1)
    schema = FeatureSchema(("t1", "t2"), ("c1", "c2", "c3"), 5)
    metadata = (QueryMetadata("2023-01-03", ("A", "B", "C", None), 0.),)
    processor = PredictionPostprocessor(transforms, policy, ranking_mode=mode)
    ranked = processor.process(expected, metadata)
    path = tmp_path / "ablation.pt"
    save_checkpoint(model, path, target_transforms=transforms, inference_config=policy,
                    manifest=InferenceManifest("test", "toy", "fold", 5, schema), ranking_mode=mode)
    restored = load_checkpoint(path)
    assert restored.model.branch_mode == branch
    assert restored.postprocessor.ranking_mode == mode
    assert restored.predict(inputs, metadata, feature_schema=schema) == ranked
    for item in ranked[0].items:
        assert (item.predicted_return_log_h is None) == ("return" not in names)
        assert (item.predicted_volatility_h is None) == ("log_volatility" not in names)
        assert (item.ltr_score is None) == ("ranking" not in names)
        if head in ("return", "volatility"):
            assert item.risk_adjusted_score is item.rank_q is item.rank_ltr is None


@pytest.mark.parametrize("mode,expected", [("return", ["C", "A", "B"]),
                                           ("volatility", ["A", "B", "C"])])
def test_single_head_direction_and_ticker_ties(mode, expected):
    values = torch.tensor([[[2.], [1.], [1.]]])
    outputs = ModelOutputs(values if mode == "return" else None,
                           values if mode == "volatility" else None,
                           None, torch.ones(1, 3, dtype=torch.bool))
    processor = PredictionPostprocessor(TargetTransforms(0., 1., 0., 1.),
                                        InferenceConfig(5, 1, .1), ranking_mode=mode)
    ranking, = processor.process(outputs, [QueryMetadata("2023-01-03", ("C", "B", "A"), 0.)])
    assert [item.ticker for item in ranking.items] == expected
