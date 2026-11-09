"""Training loop and extension points for batch preparation and validation."""

from .contracts import (
    BaseBatchSource,
    BaseValidator,
    EpochMetrics,
    EpochRecord,
    FitResult,
    TaskLossSummary,
    TrainingBatch,
    TrainingConfig,
    ValidationResult,
)
from .trainer import Trainer
from .validation import BaseValidationSource, FinalRankingValidator, RankingValidationBatch

__all__ = [
    "BaseBatchSource",
    "BaseValidator",
    "BaseValidationSource",
    "EpochMetrics",
    "EpochRecord",
    "FitResult",
    "FinalRankingValidator",
    "RankingValidationBatch",
    "TaskLossSummary",
    "Trainer",
    "TrainingBatch",
    "TrainingConfig",
    "ValidationResult",
]
