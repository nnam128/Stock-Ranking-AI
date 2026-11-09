"""Public components for the stock-ranking neural architecture."""

from .base import (
    BaseCrossSectionalEncoder,
    BaseFusion,
    BasePredictionHead,
    BaseRankingModel,
    BaseTemporalEncoder,
)
from .config import ModelConfig
from .contracts import ModelInputs, ModelOutputs
from .cross_sectional import CrossSectionalTransformerEncoder
from .fusion import ConcatFusion
from .heads import ScalarPredictionHead
from .multitask import MultitaskRankingModel
from .serialization import load_model_checkpoint, save_model_checkpoint
from .temporal import TemporalGRUEncoder

__all__ = [
    "BaseCrossSectionalEncoder",
    "BaseFusion",
    "BasePredictionHead",
    "BaseRankingModel",
    "BaseTemporalEncoder",
    "ConcatFusion",
    "CrossSectionalTransformerEncoder",
    "ModelConfig",
    "ModelInputs",
    "ModelOutputs",
    "MultitaskRankingModel",
    "ScalarPredictionHead",
    "TemporalGRUEncoder",
    "load_model_checkpoint",
    "save_model_checkpoint",
]
