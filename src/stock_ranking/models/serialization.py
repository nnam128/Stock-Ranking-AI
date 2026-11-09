"""Portable model-only checkpoints, independent of data and training artifacts."""

from dataclasses import asdict
from pathlib import Path

import torch

from .config import ModelConfig
from .multitask import MultitaskRankingModel


_FORMAT_VERSION = 1


def save_model_checkpoint(model: MultitaskRankingModel, path: str | Path) -> None:
    """Save architecture config and state_dict without changing model mode/device.

    The parent directory must exist. Optimizer state, RNG state, feature manifests
    and fitted target transforms are outside this model-only checkpoint format.
    """
    torch.save(
        {
            "format_version": _FORMAT_VERSION,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_model_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> MultitaskRankingModel:
    """Rebuild a model in eval mode, preserving saved parameter dtypes.

    Loading defaults to CPU regardless of the original device. Call train() and
    create an optimizer after loading to start a new training run; this does not
    resume the optimizer or restore preprocessing needed for financial predictions.
    """
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    required = {"format_version", "config", "state_dict"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("checkpoint must contain format_version, config and state_dict")
    version = checkpoint["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ValueError(f"unsupported model checkpoint format_version: {version!r}")
    if not isinstance(checkpoint["config"], dict):
        raise ValueError("checkpoint config must be a dictionary")
    model = MultitaskRankingModel(ModelConfig(**checkpoint["config"]))
    # assign preserves checkpoint dtype/device; strict rejects incompatible weights.
    model.load_state_dict(checkpoint["state_dict"], strict=True, assign=True)
    return model.eval()
