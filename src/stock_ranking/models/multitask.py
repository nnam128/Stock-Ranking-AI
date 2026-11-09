"""Parallel GRU/Transformer stock ranker with configurable named scalar heads."""

from torch import nn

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
        reserved = set(dir(nn.ModuleDict)) | {"training"}
        if reserved & set(config.head_names):
            raise ValueError("head names must not shadow ModuleDict attributes")
        self.heads = nn.ModuleDict({
            name: ScalarPredictionHead(config, name) for name in config.head_names
        })

    @property
    def return_head(self) -> ScalarPredictionHead | None:
        return self.heads["return"] if "return" in self.heads else None

    @property
    def log_volatility_head(self) -> ScalarPredictionHead | None:
        return self.heads["log_volatility"] if "log_volatility" in self.heads else None

    @property
    def ranking_head(self) -> ScalarPredictionHead | None:
        return self.heads["ranking"] if "ranking" in self.heads else None

    def forward(self, inputs: ModelInputs) -> ModelOutputs:
        inputs.validate(self.config)
        mask = inputs.valid_mask
        temporal = self.temporal_encoder(inputs.temporal, mask)
        cross_sectional = self.cross_sectional_encoder(inputs.snapshot, mask)
        embedding = self.fusion(temporal, cross_sectional, mask)
        predictions = {name: head(embedding, mask) for name, head in self.heads.items()}
        return ModelOutputs(
            standardized_return=predictions.get("return"),
            standardized_log_volatility=predictions.get("log_volatility"),
            ltr_score=predictions.get("ranking"),
            valid_mask=mask,
            auxiliary_outputs={name: value for name, value in predictions.items()
                               if name not in ("return", "log_volatility", "ranking")},
        )
