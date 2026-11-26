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
from .output_fusion import OutputFusionModel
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
    "OutputFusionModel",
    "ScalarPredictionHead",
    "TemporalGRUEncoder",
]
