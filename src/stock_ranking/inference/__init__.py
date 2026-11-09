"""Prediction recovery, risk-adjusted scoring and deterministic rank fusion."""

from .contracts import (
    FeatureSchema, InferenceConfig, InferenceManifest, QueryMetadata,
    QueryRanking, RankedPrediction, TargetTransforms,
)
from .predictor import PredictionPostprocessor, Predictor
from .checkpoint import load_inference_checkpoint, save_inference_checkpoint
from .rank_fusion import FusedRanks, average_descending_ranks, fuse_ranks
from .scoring import recover_and_score

__all__ = [
    "FeatureSchema", "FusedRanks", "InferenceConfig", "InferenceManifest",
    "PredictionPostprocessor", "Predictor", "QueryMetadata", "QueryRanking",
    "RankedPrediction", "TargetTransforms", "average_descending_ranks", "fuse_ranks", "recover_and_score",
    "load_inference_checkpoint", "save_inference_checkpoint",
]
