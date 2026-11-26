"""Training labels and loss reports, separate from inference inputs."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from stock_ranking.models.contracts import ModelOutputs


def _validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")


def _validate_scalar(name: str, value: float, *, allow_zero: bool = True) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} is outside its allowed range")


@dataclass(frozen=True)
class LossConfig:
    top_k: int
    return_weight: float = 0.2
    log_volatility_weight: float = 0.2
    ranking_weight: float = 1.0
    huber_delta: float = 1.0
    return_ranking_weight: float = 0.0
    return_ranking_top_k: int = 5
    return_tail_weight: float = 1.0
    return_tail_top_k: int = 5
    return_spearman_weight: float = 0.0
    return_spearman_temperature: float = 1.0

    def __post_init__(self) -> None:
        _validate_top_k(self.top_k)
        _validate_top_k(self.return_ranking_top_k)
        _validate_top_k(self.return_tail_top_k)
        _validate_scalar("return_tail_weight", self.return_tail_weight, allow_zero=False)
        for name in ("return_weight", "log_volatility_weight", "ranking_weight", "return_ranking_weight", "return_spearman_weight"):
            _validate_scalar(name, getattr(self, name))
        _validate_scalar("huber_delta", self.huber_delta, allow_zero=False)
        _validate_scalar("return_spearman_temperature", self.return_spearman_temperature, allow_zero=False)
        if not any((self.return_weight, self.log_volatility_weight, self.ranking_weight, self.return_ranking_weight, self.return_spearman_weight)):
            raise ValueError("at least one task weight must be positive")


@dataclass(frozen=True)
class MultitaskTargets:
    """Labels [B,N,1] and independent boolean masks [B,N].

    Regression labels are already standardized with train-fold statistics.
    Relevance is a nonnegative integer-valued label derived from realized q.
    Missing labels may contain NaN/Inf where the corresponding mask is False.
    Model input validity is intersected with each task mask at loss evaluation.
    """

    standardized_return: Tensor
    standardized_log_volatility: Tensor
    relevance: Tensor
    return_mask: Tensor
    log_volatility_mask: Tensor
    ranking_mask: Tensor

    def validate(self, outputs: ModelOutputs) -> None:
        for name in ("return_mask", "log_volatility_mask", "ranking_mask"):
            mask = getattr(self, name)
            if mask.dtype != torch.bool or mask.shape != outputs.valid_mask.shape:
                raise ValueError(f"{name} must be boolean with shape [B, N]")
            if mask.device != outputs.valid_mask.device:
                raise ValueError(f"{name} must share the output device")
        for name in ("standardized_return", "standardized_log_volatility", "relevance"):
            target = getattr(self, name)
            if target.shape != (*outputs.valid_mask.shape, 1):
                raise ValueError(f"{name} must have shape [B, N, 1]")
            if target.device != outputs.valid_mask.device:
                raise ValueError(f"{name} must share the output device")


@dataclass(frozen=True)
class TaskLoss:
    value: Tensor
    queries_used: int
    queries_skipped: int


@dataclass(frozen=True)
class MultitaskLossResult:
    total: Tensor
    return_loss: TaskLoss
    log_volatility_loss: TaskLoss
    ranking_loss: TaskLoss
    return_ranking_loss: TaskLoss | None = None
    return_spearman_loss: TaskLoss | None = None


def _validate_task_inputs(predictions: Tensor, targets: Tensor, mask: Tensor) -> None:
    if predictions.ndim != 3 or predictions.shape[-1] != 1 or targets.shape != predictions.shape:
        raise ValueError("predictions and targets must have shape [B, N, 1]")
    if any(size == 0 for size in predictions.shape[:2]):
        raise ValueError("batch and ticker dimensions must be nonempty")
    if mask.dtype != torch.bool or mask.shape != predictions.shape[:2]:
        raise ValueError("mask must be boolean with shape [B, N]")
    if predictions.device != targets.device or predictions.device != mask.device:
        raise ValueError("predictions, targets and mask must share a device")
    if not predictions.is_floating_point():
        raise ValueError("predictions must be floating point")
    if not torch.isfinite(predictions[mask]).all().item() or not torch.isfinite(targets[mask]).all().item():
        raise ValueError("labelled predictions and targets must be finite")


def _zero_loss(predictions: Tensor) -> Tensor:
    # Empty selection keeps an autograd path without reading possibly NaN values.
    return predictions.reshape(-1)[:0].sum()
