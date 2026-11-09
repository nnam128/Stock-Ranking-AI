"""Prediction recovery, risk-adjusted scoring and deterministic rank fusion."""

from .contracts import InferenceConfig, QueryMetadata, QueryRanking, RankedPrediction, TargetTransforms
from .predictor import PredictionPostprocessor
from .rank_fusion import FusedRanks, average_descending_ranks, fuse_ranks
from .scoring import recover_and_score

__all__ = [
    "FusedRanks", "InferenceConfig", "PredictionPostprocessor", "QueryMetadata", "QueryRanking",
    "RankedPrediction", "TargetTransforms", "average_descending_ranks", "fuse_ranks", "recover_and_score",
]
