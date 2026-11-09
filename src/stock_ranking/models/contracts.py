"""Tensor boundary between feature/query preparation and the neural model."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import ModelConfig


def _validate_mask(mask: Tensor) -> None:
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean with shape [B, N]")
    if any(size == 0 for size in mask.shape):
        raise ValueError("batch and ticker dimensions must be nonempty")
    if not mask.any(dim=1).all().item():
        raise ValueError("each query must contain at least one valid ticker")


def _validate_values(name: str, values: Tensor, mask: Tensor) -> None:
    if not values.is_floating_point():
        raise ValueError(f"{name} must be floating point")
    if values.device != mask.device:
        raise ValueError(f"{name} and valid_mask must be on the same device")
    if not torch.isfinite(values[mask]).all().item():
        raise ValueError(f"{name} must be finite at valid ticker positions")


@dataclass(frozen=True)
class ModelInputs:
    """Prepared queries with identical ticker order on both branches.

    temporal: [B, N, L, F_time], oldest to newest, complete fixed-length history.
    snapshot: [B, N, F_cross], including optional broadcast query context.
    valid_mask: [B, N], True for input-valid tickers, False for padding/exclusion.

    Each batch item represents one signal date. Targets and their task-specific
    masks are intentionally separate. Metadata (dates, ticker IDs, feature order)
    belongs to the caller; the model cannot verify semantic alignment from values.
    """

    temporal: Tensor
    snapshot: Tensor
    valid_mask: Tensor

    def validate(self, config: ModelConfig) -> None:
        """Check at the pipeline boundary, before forward; does not mutate tensors.

        Padded values may be nonfinite. Concrete encoders must replace them before
        computation, exclude invalid attention keys and mask invalid outputs.
        Valid history must already be imputed/filtered by the feature pipeline.
        """
        _validate_mask(self.valid_mask)
        batch_size, tickers = self.valid_mask.shape
        if (
            self.temporal.ndim != 4
            or self.temporal.shape[:2] != (batch_size, tickers)
            or self.temporal.shape[2] == 0
            or self.temporal.shape[3] != config.temporal_features
        ):
            raise ValueError("temporal must have shape [B, N, L>0, temporal_features]")
        if self.snapshot.shape != (batch_size, tickers, config.snapshot_features):
            raise ValueError("snapshot must have shape [B, N, snapshot_features]")
        for name in ("temporal", "snapshot"):
            _validate_values(name, getattr(self, name), self.valid_mask)
        if self.temporal.dtype != self.snapshot.dtype:
            raise ValueError("temporal and snapshot must have the same dtype")


@dataclass(frozen=True)
class ModelOutputs:
    """Three unconstrained head outputs, each [B, N, 1], plus input validity.

    Regression outputs are in the standardized training target space. Recover
    return and log-volatility with fold-specific inverse transforms, then exp
    log-volatility outside the model. LTR scores have no sigmoid or rank sorting.
    Values at False mask positions have no prediction meaning and must be excluded.
    """

    standardized_return: Tensor
    standardized_log_volatility: Tensor
    ltr_score: Tensor
    valid_mask: Tensor

    def validate(self) -> None:
        _validate_mask(self.valid_mask)
        expected = (*self.valid_mask.shape, 1)
        values = (
            ("standardized_return", self.standardized_return),
            ("standardized_log_volatility", self.standardized_log_volatility),
            ("ltr_score", self.ltr_score),
        )
        for name, tensor in values:
            if tensor.shape != expected:
                raise ValueError(f"{name} must have shape [B, N, 1]")
            _validate_values(name, tensor, self.valid_mask)
        if len({tensor.dtype for _, tensor in values}) != 1:
            raise ValueError("all head outputs must have the same dtype")
