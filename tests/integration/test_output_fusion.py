from dataclasses import replace

import pytest
import torch

from stock_ranking.inference import (FeatureSchema, InferenceConfig, InferenceManifest,
    OutputFusionPredictor, PredictionPostprocessor, Predictor, QueryMetadata, TargetTransforms)
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import load_predictor, save_checkpoint, save_output_fusion


def components():
    torch.manual_seed(42)
    config = ModelConfig(temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16, fusion_hidden_size=8, dropout=0.)
    temporal = MultitaskRankingModel(replace(config, head_names=("return", "log_volatility"),
        head_hidden_sizes=((4,), (4,))), branch_mode="gru")
    ranking = MultitaskRankingModel(replace(config, head_names=("ranking",),
        head_hidden_sizes=((4,),)), branch_mode="transformer")
    schema = FeatureSchema(("t1", "t2"), ("c1", "c2", "c3"), 3)
    manifest = InferenceManifest("test", "toy", "fold-0", 2, schema)
    transforms = TargetTransforms(.01, .1, -2., .5)
    policy = InferenceConfig(2, 1, .02)
    pair = (Predictor(temporal.eval(), PredictionPostprocessor(transforms, replace(policy, fusion_weight=1.)), manifest),
            Predictor(ranking.eval(), PredictionPostprocessor(transforms, policy, ranking_mode="ltr"), manifest))
    inputs = ModelInputs(torch.randn(1, 4, 3, 2), torch.randn(1, 4, 3),
                         torch.tensor([[True, True, True, False]]))
    metadata = (QueryMetadata("2023-01-03", ("A", "B", "C", None), 0.),)
    return pair, inputs, metadata


def test_outputs_and_gradients_cannot_cross_between_specialized_networks():
    pair, inputs, _ = components()
    predictor = OutputFusionPredictor(*pair)
    model = predictor.model
    initial = model(inputs)
    changed_temporal = model(replace(inputs, temporal=inputs.temporal+3))
    changed_cross = model(replace(inputs, snapshot=inputs.snapshot+3))
    torch.testing.assert_close(initial.ltr_score, changed_temporal.ltr_score, rtol=0, atol=0)
    for name in ("standardized_return", "standardized_log_volatility"):
        torch.testing.assert_close(getattr(initial, name), getattr(changed_cross, name), rtol=0, atol=0)
    assert not torch.equal(initial.standardized_return, changed_temporal.standardized_return)
    assert not torch.equal(initial.ltr_score, changed_cross.ltr_score)
    initial.standardized_return.sum().backward()
    assert any(p.grad is not None for p in model.temporal_model.parameters())
    assert all(p.grad is None for p in model.ranking_model.parameters())
    model.zero_grad(set_to_none=True)
    model(inputs).ltr_score.sum().backward()
    assert all(p.grad is None for p in model.temporal_model.parameters())
    assert any(p.grad is not None for p in model.ranking_model.parameters())


@pytest.mark.parametrize("alpha,component", [(0., 1), (1., 0)])
def test_fusion_endpoints_reproduce_independent_model_rankings(alpha, component):
    pair, inputs, metadata = components()
    fused = OutputFusionPredictor(*pair, fusion_weight=alpha)
    schema = pair[0].manifest.feature_schema
    actual, = fused.predict(inputs, metadata, feature_schema=schema)
    expected, = pair[component].predict(inputs, metadata, feature_schema=schema)
    assert [i.ticker for i in actual.items] == [i.ticker for i in expected.items]


def test_output_fusion_reference_reloads_weights_and_rejects_tampering(tmp_path):
    pair, inputs, metadata = components()
    paths = []
    for role, predictor in zip(("temporal", "ranking"), pair):
        path = tmp_path / role / "best.pt"
        (path.parent / "data").mkdir(parents=True)
        save_checkpoint(predictor.model, path, target_transforms=predictor.postprocessor.transforms,
            inference_config=predictor.postprocessor.config, manifest=predictor.manifest,
            ranking_mode=predictor.postprocessor.ranking_mode)
        for artifact in ("input_transforms.json", "splits.json"):
            (path.parent / "data" / artifact).write_text('{"same_train":"2020-2022"}')
        paths.append(path)
    reference = tmp_path / "fusion.json"
    save_output_fusion(*paths, reference, fusion_weight=.75)
    restored = load_predictor(reference)
    expected = OutputFusionPredictor(*pair, fusion_weight=.75)
    schema = pair[0].manifest.feature_schema
    assert restored.predict(inputs, metadata, feature_schema=schema) == expected.predict(inputs, metadata, feature_schema=schema)
    assert set(restored.checkpoint_paths) == {"temporal", "ranking"}
    (paths[1].parent / "data/input_transforms.json").write_text('{"different_train":true}')
    with pytest.raises(ValueError, match="preprocessing/date artifacts differ"):
        load_predictor(reference)
    with paths[0].open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="hash changed"):
        load_predictor(reference)


@pytest.mark.parametrize("mismatch", ["transforms", "feature_order", "fold"])
def test_mismatched_transforms_and_feature_order_are_rejected(mismatch):
    pair, _, _ = components()
    ranking = pair[1]
    if mismatch == "transforms":
        ranking.postprocessor.transforms = replace(ranking.postprocessor.transforms, return_mean=.02)
    elif mismatch == "feature_order":
        ranking.manifest = replace(ranking.manifest, feature_schema=replace(ranking.manifest.feature_schema,
                                                                          temporal_features=("t2", "t1")))
    else:
        ranking.manifest = replace(ranking.manifest, fold_id="different-fold")
    with pytest.raises(ValueError, match="matching feature schema"):
        OutputFusionPredictor(*pair)
