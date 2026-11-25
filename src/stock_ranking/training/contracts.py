"""Training boundaries for future data preparation and final-ranking validation."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, fields
import math

import torch

from stock_ranking.losses import MultitaskTargets
from stock_ranking.models import BaseRankingModel, ModelInputs


def _positive_integer(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _finite_number(name: str, value: float, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} is outside its allowed range")


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 50
    patience: int = 8
    min_delta: float = 0.0
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    encoder_learning_rate: float | None = None
    encoder_warmup_epochs: int = 0
    freeze_encoders: bool = False
    averaging: str = "none"
    averaging_start_epoch: int = 5
    ema_decay: float = .99

    def __post_init__(self) -> None:
        _positive_integer("max_epochs", self.max_epochs)
        _positive_integer("patience", self.patience)
        for name in ("min_delta", "weight_decay"):
            _finite_number(name, getattr(self, name))
        for name in ("learning_rate", "max_grad_norm"):
            _finite_number(name, getattr(self, name), positive=True)
        if self.encoder_learning_rate is not None:
            _finite_number("encoder_learning_rate", self.encoder_learning_rate, positive=True)
        if type(self.encoder_warmup_epochs) is not int or not 0 <= self.encoder_warmup_epochs <= self.max_epochs:
            raise ValueError("encoder_warmup_epochs must be an integer between zero and max_epochs")
        if type(self.freeze_encoders) is not bool:
            raise ValueError("freeze_encoders must be boolean")
        if self.freeze_encoders and self.encoder_warmup_epochs:
            raise ValueError("Choose permanent freezing or encoder warmup")
        if self.averaging not in ("none", "ema", "swa"):
            raise ValueError("averaging must be none, ema or swa")
        _positive_integer("averaging_start_epoch", self.averaging_start_epoch)
        _finite_number("ema_decay", self.ema_decay, positive=True)
        if self.ema_decay >= 1:
            raise ValueError("ema_decay must be below one")
        if self.averaging != "none" and self.averaging_start_epoch > self.max_epochs:
            raise ValueError("Averaging must start within the training budget")


@dataclass(frozen=True)
class TrainingBatch:
    inputs: ModelInputs
    targets: MultitaskTargets

    def to(self, device: str | torch.device) -> "TrainingBatch":
        """Move feature, label and mask tensors together, preserving dtype."""
        return TrainingBatch(
            ModelInputs(**{
                field.name: getattr(self.inputs, field.name).to(device)
                for field in fields(ModelInputs)
            }),
            MultitaskTargets(**{
                field.name: getattr(self.targets, field.name).to(device)
                for field in fields(MultitaskTargets)
            }),
        )


class BaseBatchSource(ABC):
    @abstractmethod
    def iter_batches(self, epoch: int) -> Iterable[TrainingBatch]:
        """Return a fresh iterable for this 1-based epoch, without mixing queries.

        Source implementations own splits, ticker alignment and preprocessing.
        Each query is a complete signal date, even when multiple queries are batched.
        """


@dataclass(frozen=True)
class ValidationResult:
    final_ndcg: float
    queries_used: int
    top_k: int
    rank_ic: float | None = None
    rank_ic_queries: int = 0
    selection_metric: str = "ndcg"
    selection_ndcg: float | None = None
    selection_target: str = "q"
    selection_top_k: int | None = None

    def __post_init__(self) -> None:
        _finite_number("final_ndcg", self.final_ndcg)
        if self.final_ndcg > 1:
            raise ValueError("final_ndcg must be in [0, 1]")
        _positive_integer("queries_used", self.queries_used)
        _positive_integer("top_k", self.top_k)
        if self.selection_metric not in ("ndcg", "rank_ic"):
            raise ValueError("selection_metric must be ndcg or rank_ic")
        if self.rank_ic is not None:
            if isinstance(self.rank_ic, bool) or not math.isfinite(self.rank_ic) or not -1 <= self.rank_ic <= 1:
                raise ValueError("rank_ic must be finite and in [-1, 1]")
        if self.selection_metric == "rank_ic" and self.rank_ic is None:
            raise ValueError("Rank IC selection requires a defined rank_ic")
        if self.selection_target not in ("q", "return"):
            raise ValueError("selection_target must be q or return")
        if self.selection_top_k is not None:
            _positive_integer("selection_top_k", self.selection_top_k)
        if self.selection_ndcg is not None:
            _finite_number("selection_ndcg", self.selection_ndcg)
            if self.selection_ndcg > 1:
                raise ValueError("selection_ndcg must be in [0, 1]")
        if self.selection_target == "return" and (self.selection_ndcg is None or self.selection_metric != "ndcg"):
            raise ValueError("Return selection requires a separate NDCG score")

    @property
    def score(self):
        if self.selection_metric == "ndcg" and self.selection_ndcg is not None:
            return self.selection_ndcg
        return self.final_ndcg if self.selection_metric == "ndcg" else self.rank_ic


class BaseValidator(ABC):
    @abstractmethod
    def evaluate(self, model: BaseRankingModel) -> ValidationResult:
        """Evaluate held-out validation queries using the final ranking policy.

        Apply train-fold inverse transforms, risk-adjusted scoring and rank fusion
        exactly as inference, then average linear-gain NDCG@K across usable queries.
        The trainer supplies eval mode and inference_mode; never fit on validation
        or evaluate the test split here. Data and transforms belong to the validator.
        """


@dataclass(frozen=True)
class TaskLossSummary:
    mean: float | None
    queries_used: int
    queries_skipped: int


@dataclass(frozen=True)
class EpochMetrics:
    batches_seen: int
    optimizer_steps: int
    skipped_batches: int
    return_loss: TaskLossSummary
    log_volatility_loss: TaskLossSummary
    ranking_loss: TaskLossSummary
    total_loss: float
    max_pre_clip_grad_norm: float
    return_ranking_loss: TaskLossSummary | None = None
    return_spearman_loss: TaskLossSummary | None = None


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    training: EpochMetrics
    validation: ValidationResult
    improved: bool
    evaluation_weights: str = "raw"
    averaging_updates: int = 0


@dataclass(frozen=True)
class FitResult:
    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_ndcg: float
    stopped_early: bool
    best_rank_ic: float | None = None
    selection_metric: str = "ndcg"
    selection_score: float | None = None
    selection_target: str = "q"
    selection_top_k: int | None = None

    @property
    def best_score(self):
        if self.selection_score is not None:
            return self.selection_score
        return self.best_ndcg if self.selection_metric == "ndcg" else self.best_rank_ic
