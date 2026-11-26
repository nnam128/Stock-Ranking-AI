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
from .checkpoint import load_checkpoint, save_checkpoint, load_predictor, save_output_fusion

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
    "load_checkpoint",
    "save_checkpoint",
    "load_predictor",
    "save_output_fusion",
]
