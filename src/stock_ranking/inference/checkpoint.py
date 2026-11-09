"""Versioned model-plus-artifacts checkpoints for prepared-input inference."""

from dataclasses import asdict, fields
from pathlib import Path

import torch

from stock_ranking.models import ModelConfig, MultitaskRankingModel

from .contracts import FeatureSchema, InferenceConfig, InferenceManifest, TargetTransforms
from .predictor import PredictionPostprocessor, Predictor


_CHECKPOINT_TYPE = "stock_ranking_inference"
_FORMAT_VERSION = 1


def _require_fields(value: object, name: str, schema: type) -> dict:
    expected = {field.name for field in fields(schema)}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"checkpoint {name} must contain exactly {sorted(expected)}")
    return dict(value)


def save_inference_checkpoint(predictor: Predictor, path: str | Path) -> None:
    """Save one snapshot of weights, config, fitted transforms and manifest.

    Does not change model mode/device. Parent directory must exist. This stores
    prepared-input inference artifacts, not feature preprocessing or optimizer state.
    """
    predictor.validate()
    torch.save({
        "checkpoint_type": _CHECKPOINT_TYPE,
        "format_version": _FORMAT_VERSION,
        "model_config": asdict(predictor.model.config),
        "state_dict": predictor.model.state_dict(),
        "target_transforms": asdict(predictor.postprocessor.transforms),
        "inference_config": asdict(predictor.postprocessor.config),
        "manifest": asdict(predictor.manifest),
    }, path)


def load_inference_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu",
) -> Predictor:
    """Restore an eval-mode predictor, preserving saved weight dtype and all policy fields."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    required = {
        "checkpoint_type", "format_version", "model_config", "state_dict",
        "target_transforms", "inference_config", "manifest",
    }
    if not isinstance(payload, dict) or payload.get("checkpoint_type") != _CHECKPOINT_TYPE:
        raise ValueError("not a stock ranking inference checkpoint")
    if set(payload) != required:
        raise ValueError("inference checkpoint has missing or unexpected fields")
    version = payload["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ValueError(f"unsupported inference checkpoint format_version: {version!r}")
    config = ModelConfig(**_require_fields(payload["model_config"], "model_config", ModelConfig))
    transforms = TargetTransforms(**_require_fields(payload["target_transforms"], "target_transforms", TargetTransforms))
    inference_config = InferenceConfig(**_require_fields(payload["inference_config"], "inference_config", InferenceConfig))
    manifest_fields = _require_fields(payload["manifest"], "manifest", InferenceManifest)
    manifest_fields["feature_schema"] = FeatureSchema(**_require_fields(
        manifest_fields["feature_schema"], "feature_schema", FeatureSchema,
    ))
    manifest = InferenceManifest(**manifest_fields)
    model = MultitaskRankingModel(config)
    model.load_state_dict(payload["state_dict"], strict=True, assign=True)
    return Predictor(model.eval(), PredictionPostprocessor(transforms, inference_config), manifest)
