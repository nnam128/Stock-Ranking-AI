from dataclasses import replace
import math

import pytest
import torch

from stock_ranking.inference import (
    FeatureSchema, InferenceConfig, InferenceManifest, PredictionPostprocessor, Predictor,
    QueryMetadata, TargetTransforms,
)
from stock_ranking.losses import LossConfig, MultitaskLoss, MultitaskTargets
from stock_ranking.models import (
    ModelConfig, ModelInputs, MultitaskRankingModel,
)

from stock_ranking.training import load_checkpoint, save_checkpoint


def save_selected_model(predictor, path):
    save_checkpoint(
        predictor.model, path, target_transforms=predictor.postprocessor.transforms,
        inference_config=predictor.postprocessor.config, manifest=predictor.manifest,
    )


@pytest.fixture
def schema():
    return FeatureSchema(("t_one", "t_two"), ("c_one", "c_two", "context"), lookback=6)


@pytest.fixture
def predictor(schema):
    torch.manual_seed(97)
    model = MultitaskRankingModel(ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=8, head_hidden_sizes=((4,), (4,), (4,)), dropout=0.2,
    ))
    processor = PredictionPostprocessor(
        TargetTransforms(0.05, 0.3, math.log(0.2), 0.7),
        InferenceConfig(horizon=5, top_k=2, volatility_floor=0.25, fusion_weight=0.35),
    )
    manifest = InferenceManifest("model-test-v1", "data-test-v2", "fold-1", 5, schema)
    return Predictor(model, processor, manifest)


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(101)
    mask = torch.tensor([[True, False, True, True, True], [True, True, True, True, False]])
    temporal = torch.randn(2, 5, 6, 2, generator=generator)
    snapshot = torch.randn(2, 5, 3, generator=generator)
    temporal[~mask] = float("nan")
    snapshot[~mask] = float("inf")
    return ModelInputs(temporal, snapshot, mask)


@pytest.fixture
def metadata():
    return (
        QueryMetadata("2026-01-01", ("A", None, "B", "C", "CTX"), 0.001),
        QueryMetadata("2026-01-02", ("D", "C", "B", "A", None), 0.002),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_restores_trained_predictions_and_fold_artifacts(
    tmp_path, predictor, inputs, metadata, schema, dtype
):
    predictor.model.to(dtype=dtype)
    inputs = replace(inputs, temporal=inputs.temporal.to(dtype), snapshot=inputs.snapshot.to(dtype))
    mask = inputs.valid_mask
    labels = MultitaskTargets(
        torch.zeros(2, 5, 1, dtype=dtype), torch.zeros(2, 5, 1, dtype=dtype),
        torch.tensor([[[2], [0], [0], [1], [3]], [[3], [2], [1], [0], [0]]]),
        mask, mask, mask,
    )
    optimizer = torch.optim.AdamW(predictor.model.parameters(), lr=1e-3)
    MultitaskLoss(LossConfig(top_k=2))(predictor.model(inputs), labels).total.backward()
    optimizer.step()
    candidates = torch.tensor([[True, False, True, True, False], [True, True, True, True, False]])
    expected = predictor.predict(inputs, metadata, feature_schema=schema, candidate_mask=candidates)
    predictor.model.train()
    path = tmp_path / "inference.pt"
    save_selected_model(predictor, path)
    assert predictor.model.training  # Saving preserves caller mode.
    payload = torch.load(path, weights_only=True)
    assert payload["manifest"]["feature_schema"]["temporal_features"] == schema.temporal_features
    assert isinstance(payload["target_transforms"], dict)
    restored = load_checkpoint(path, map_location=torch.device("cpu"))
    assert not any(module.training for module in restored.model.modules())
    assert next(restored.model.parameters()).dtype == dtype
    assert restored.model.config == predictor.model.config
    assert restored.postprocessor.config == predictor.postprocessor.config
    assert restored.postprocessor.transforms == predictor.postprocessor.transforms
    assert restored.manifest == predictor.manifest
    actual = restored.predict(inputs, metadata, feature_schema=schema, candidate_mask=candidates)
    # Dataclass equality covers all physical predictions, ranks, ticker order and Top-K.
    assert actual == expected
    assert all(query.status == "ok" for query in actual)
    assert [item.ticker for item in actual[0].items].count("CTX") == 0
    assert inputs.valid_mask[0, 4]  # Context remains valid, independent of candidate selection.


def test_predictor_matches_explicit_model_and_postprocessor_path(predictor, inputs, metadata, schema):
    predictor.model.eval()
    with torch.inference_mode():
        expected = predictor.postprocessor.process(predictor.model(inputs), metadata)
    predictor.model.train()
    modes = []
    hook = predictor.model.register_forward_pre_hook(
        lambda model, args: modes.append((model.training, torch.is_grad_enabled()))
    )
    try:
        actual = predictor.predict(inputs, metadata, feature_schema=schema)
    finally:
        hook.remove()
    assert actual == expected
    assert modes == [(False, False)]
    assert not predictor.model.training


def test_same_feature_counts_with_different_order_are_rejected(predictor, inputs, metadata, schema):
    reordered = replace(schema, temporal_features=tuple(reversed(schema.temporal_features)))
    with pytest.raises(ValueError, match="feature order and lookback"):
        predictor.predict(inputs, metadata, feature_schema=reordered)


def test_wrong_history_length_and_dtype_are_rejected(predictor, inputs, metadata, schema):
    with pytest.raises(ValueError, match="history length"):
        predictor.predict(replace(inputs, temporal=inputs.temporal[:, :, :-1]), metadata, feature_schema=schema)
    with pytest.raises(ValueError, match="feature dtype"):
        predictor.predict(replace(inputs, temporal=inputs.temporal.double()), metadata, feature_schema=schema)


@pytest.mark.parametrize("mismatch", ["horizon", "features"])
def test_predictor_rejects_inconsistent_training_manifest(predictor, schema, mismatch):
    manifest = predictor.manifest
    if mismatch == "horizon":
        manifest = replace(manifest, horizon=10)
    else:
        manifest = replace(manifest, feature_schema=replace(schema, snapshot_features=("one",)))
    with pytest.raises(ValueError):
        Predictor(predictor.model, predictor.postprocessor, manifest)


@pytest.mark.parametrize("mutation", [
    "missing_transforms", "missing_fusion_weight", "missing_model_setting", "extra_config_setting",
    "invalid_scale", "different_horizon", "different_feature_count", "missing_weight", "extra_weight",
])
def test_loader_rejects_incomplete_or_inconsistent_artifacts(tmp_path, predictor, mutation):
    path = tmp_path / "corrupted.pt"
    save_selected_model(predictor, path)
    payload = torch.load(path, weights_only=True)
    if mutation == "missing_transforms":
        del payload["target_transforms"]
    elif mutation == "missing_fusion_weight":
        del payload["inference_config"]["fusion_weight"]
    elif mutation == "missing_model_setting":
        del payload["model_config"]["dropout"]
    elif mutation == "extra_config_setting":
        payload["inference_config"]["unknown"] = 1
    elif mutation == "invalid_scale":
        payload["target_transforms"]["return_scale"] = 0
    elif mutation == "different_horizon":
        payload["inference_config"]["horizon"] = 10
    elif mutation == "different_feature_count":
        payload["manifest"]["feature_schema"]["snapshot_features"] = ("one",)
    elif mutation == "missing_weight":
        del payload["state_dict"]["heads.return.output.weight"]
    else:
        payload["state_dict"]["unknown.weight"] = torch.zeros(1)
    torch.save(payload, path)
    with pytest.raises((ValueError, RuntimeError)):
        load_checkpoint(path)


@pytest.mark.parametrize("version", [2, 99, True, "1"])
def test_loader_rejects_unknown_or_invalid_versions(tmp_path, predictor, version):
    path = tmp_path / "invalid.pt"
    save_selected_model(predictor, path)
    payload = torch.load(path, weights_only=True)
    payload["format_version"] = version
    torch.save(payload, path)
    with pytest.raises(ValueError, match="unsupported checkpoint"):
        load_checkpoint(path)


@pytest.mark.parametrize("payload", [[], {}, {"format_version": 1},
    {"format_version": 1, "config": {}, "state_dict": {}}])
def test_loader_requires_the_single_complete_checkpoint_format(tmp_path, payload):
    path = tmp_path / "incomplete.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="missing or unexpected fields"):
        load_checkpoint(path)


@pytest.mark.parametrize("kwargs", [
    {"lookback": 0}, {"lookback": True}, {"temporal_features": ()},
    {"temporal_features": ("x", "x")}, {"snapshot_features": ("",)},
])
def test_invalid_feature_schema_is_rejected(schema, kwargs):
    with pytest.raises(ValueError):
        replace(schema, **kwargs)
