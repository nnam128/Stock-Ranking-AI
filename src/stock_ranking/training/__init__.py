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

__all__ = [
    "BaseBatchSource",
    "BaseValidator",
    "EpochMetrics",
    "EpochRecord",
    "FitResult",
    "TaskLossSummary",
    "Trainer",
    "TrainingBatch",
    "TrainingConfig",
    "ValidationResult",
]
