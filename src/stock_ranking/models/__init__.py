"""Public contracts and encoders for the stock-ranking neural architecture."""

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
from .temporal import TemporalGRUEncoder

__all__ = [
    "BaseCrossSectionalEncoder",
    "BaseFusion",
    "BasePredictionHead",
    "BaseRankingModel",
    "BaseTemporalEncoder",
    "CrossSectionalTransformerEncoder",
    "ModelConfig",
    "ModelInputs",
    "ModelOutputs",
    "TemporalGRUEncoder",
]
