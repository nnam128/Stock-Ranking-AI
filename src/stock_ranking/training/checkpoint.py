"""One checkpoint format for a selected model and its prediction artifacts."""

from dataclasses import asdict, fields
from pathlib import Path

import torch

from stock_ranking.inference import (
    FeatureSchema, InferenceConfig, InferenceManifest, PredictionPostprocessor,
    Predictor, TargetTransforms,
)
from stock_ranking.models import ModelConfig, MultitaskRankingModel


_FORMAT_VERSION = 1


def _require_fields(value: object, name: str, schema: type) -> dict:
    expected = {field.name for field in fields(schema)}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"checkpoint {name} must contain exactly {sorted(expected)}")
    return dict(value)


def save_checkpoint(
    model: MultitaskRankingModel, path: str | Path, *,
    target_transforms: TargetTransforms, inference_config: InferenceConfig,
    manifest: InferenceManifest, ranking_mode: str = "fusion",
) -> None:
    """Save the model selected after training and everything needed for prepared-input prediction.

    Call after fit() has restored the best model. Parent directory must exist.
    Saving preserves model mode/device. Optimizer, RNG and data-source state are
    not included, so this does not provide exact training resumption.
    """
    # Constructor checks agreement between model dimensions, policy and manifest.
    Predictor(model, PredictionPostprocessor(target_transforms, inference_config, ranking_mode=ranking_mode), manifest)
    payload = {
        "format_version": _FORMAT_VERSION,
        "model_config": asdict(model.config),
        "state_dict": model.state_dict(),
        "target_transforms": asdict(target_transforms),
        "inference_config": asdict(inference_config),
        "manifest": asdict(manifest),
    }
    # Optional policy fields extend the single format; existing checkpoints keep
    # their exact schema and load as the original parallel/fusion architecture.
    if model.branch_mode != "parallel":
        payload["branch_mode"] = model.branch_mode
    if ranking_mode != "fusion":
        payload["ranking_mode"] = ranking_mode
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu",
) -> Predictor:
    """Restore a predictor in eval mode, preserving saved weight dtype and prediction policy."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    required = {
        "format_version", "model_config", "state_dict",
        "target_transforms", "inference_config", "manifest",
    }
    optional = {"branch_mode", "ranking_mode"}
    if not isinstance(payload, dict) or not required <= set(payload) or set(payload)-required-optional:
        raise ValueError("checkpoint has missing or unexpected fields")
    version = payload["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format_version: {version!r}")
    config = ModelConfig(**_require_fields(payload["model_config"], "model_config", ModelConfig))
    transforms = TargetTransforms(**_require_fields(payload["target_transforms"], "target_transforms", TargetTransforms))
    inference_config = InferenceConfig(**_require_fields(payload["inference_config"], "inference_config", InferenceConfig))
    manifest_fields = _require_fields(payload["manifest"], "manifest", InferenceManifest)
    manifest_fields["feature_schema"] = FeatureSchema(**_require_fields(
        manifest_fields["feature_schema"], "feature_schema", FeatureSchema,
    ))
    manifest = InferenceManifest(**manifest_fields)
    if not isinstance(payload["state_dict"], dict):
        raise ValueError("checkpoint state_dict must be a dictionary")
    model = MultitaskRankingModel(config, branch_mode=payload.get("branch_mode", "parallel"))
    model.load_state_dict(payload["state_dict"], strict=True, assign=True)
    return Predictor(model.eval(), PredictionPostprocessor(transforms, inference_config,
                                                           ranking_mode=payload.get("ranking_mode", "fusion")), manifest)
