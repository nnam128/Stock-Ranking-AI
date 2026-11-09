"""Parallel GRU/Transformer stock ranker with three independent task heads."""

from .base import BaseRankingModel
from .config import ModelConfig
from .contracts import ModelInputs, ModelOutputs
from .cross_sectional import CrossSectionalTransformerEncoder
from .fusion import ConcatFusion
from .heads import ScalarPredictionHead
from .temporal import TemporalGRUEncoder


class MultitaskRankingModel(BaseRankingModel):
    """End-to-end neural forward, preserving one output per input ticker.

    Batch validation runs once at this boundary; component forwards assume valid
    input. No targets, task losses or ranking postprocessing are required here.
    The two branches read their inputs independently before ticker-wise fusion.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.temporal_encoder = TemporalGRUEncoder(config)
        self.cross_sectional_encoder = CrossSectionalTransformerEncoder(config)
        self.fusion = ConcatFusion(config)
        self.return_head = ScalarPredictionHead(config)
        self.log_volatility_head = ScalarPredictionHead(config)
        self.ranking_head = ScalarPredictionHead(config)

    def forward(self, inputs: ModelInputs) -> ModelOutputs:
        inputs.validate(self.config)
        mask = inputs.valid_mask
        temporal = self.temporal_encoder(inputs.temporal, mask)
        cross_sectional = self.cross_sectional_encoder(inputs.snapshot, mask)
        embedding = self.fusion(temporal, cross_sectional, mask)
        return ModelOutputs(
            standardized_return=self.return_head(embedding, mask),
            standardized_log_volatility=self.log_volatility_head(embedding, mask),
            ltr_score=self.ranking_head(embedding, mask),
            valid_mask=mask,
        )
