"""Portable model-only checkpoints, independent of data and training artifacts."""

from collections import OrderedDict
from dataclasses import asdict, fields
from pathlib import Path

import torch

from .config import ModelConfig
from .multitask import MultitaskRankingModel


_FORMAT_VERSION = 2
_SUPPORTED_VERSIONS = (1, 2)


def _restore_model(config: dict, state_dict: dict, *, format_version: int) -> MultitaskRankingModel:
    """Validate config and migrate the original three-single-hidden-head format."""
    if not isinstance(state_dict, dict):
        raise ValueError("checkpoint state_dict must be a dictionary")
    expected = {field.name for field in fields(ModelConfig)}
    if format_version == 1:
        legacy_fields = (expected - {"head_names", "head_hidden_sizes"}) | {"head_hidden_size"}
        if not isinstance(config, dict) or set(config) != legacy_fields:
            raise ValueError("legacy model config has missing or unexpected fields")
        config = dict(config)
        width = config.pop("head_hidden_size")
        config["head_names"] = ("return", "log_volatility", "ranking")
        config["head_hidden_sizes"] = ((width,), (width,), (width,))

        def migrate_key(key: str) -> str:
            for old, new in (("return_head", "heads.return"),
                             ("log_volatility_head", "heads.log_volatility"),
                             ("ranking_head", "heads.ranking")):
                if key == old or key.startswith(old + "."):
                    key = new + key[len(old):]
                    if key == new + ".hidden" or key.startswith(new + ".hidden."):
                        key = new + ".hidden_layers.0" + key[len(new + ".hidden"):]
                    return key
            return key

        migrated = OrderedDict()
        for key, value in state_dict.items():
            new_key = migrate_key(key)
            if new_key in migrated:
                raise ValueError("duplicate weight after checkpoint migration")
            migrated[new_key] = value
        if hasattr(state_dict, "_metadata"):
            migrated._metadata = {migrate_key(key): value for key, value in state_dict._metadata.items()}
        state_dict = migrated
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError("model config has missing or unexpected fields")
    model = MultitaskRankingModel(ModelConfig(**config))
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.eval()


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
    if type(version) is not int or version not in _SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported model checkpoint format_version: {version!r}")
    if not isinstance(checkpoint["config"], dict):
        raise ValueError("checkpoint config must be a dictionary")
    return _restore_model(checkpoint["config"], checkpoint["state_dict"], format_version=version)
