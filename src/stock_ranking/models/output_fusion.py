"""Route predictions from independently trained temporal and cross-sectional models."""

from dataclasses import replace

from .base import BaseRankingModel
from .contracts import ModelInputs, ModelOutputs


class OutputFusionModel(BaseRankingModel):
    """Two independent networks: GRU -> return/risk; Transformer -> LTR.

    No embeddings or trainable parameters are shared across the two networks.
    This inference composition keeps the original trained component checkpoints.
    Rank fusion is applied outside this module by PredictionPostprocessor.
    """

    def __init__(self, temporal_model, ranking_model):
        super().__init__()
        if temporal_model.branch_mode != "gru" or set(temporal_model.heads) != {"return", "log_volatility"}:
            raise ValueError("Temporal component must be GRU with exactly return and log_volatility heads")
        if ranking_model.branch_mode != "transformer" or set(ranking_model.heads) != {"ranking"}:
            raise ValueError("Ranking component must be Transformer with exactly the ranking head")
        if ((temporal_model.config.temporal_features, temporal_model.config.snapshot_features)
                != (ranking_model.config.temporal_features, ranking_model.config.snapshot_features)):
            raise ValueError("Component feature dimensions must match")
        self.temporal_model, self.ranking_model = temporal_model, ranking_model
        names = ("return", "log_volatility", "ranking")
        rows = dict(zip(temporal_model.config.head_names, temporal_model.config.head_hidden_sizes))
        rows.update(zip(ranking_model.config.head_names, ranking_model.config.head_hidden_sizes))
        self.config = replace(temporal_model.config, head_names=names,
                              head_hidden_sizes=tuple(rows[name] for name in names),
                              cross_hidden_size=ranking_model.config.cross_hidden_size,
                              cross_num_layers=ranking_model.config.cross_num_layers,
                              attention_heads=ranking_model.config.attention_heads,
                              feedforward_size=ranking_model.config.feedforward_size)
        self.branch_mode = "output_fusion"

    @property
    def heads(self):
        return {**self.temporal_model.heads, **self.ranking_model.heads}

    def forward(self, inputs: ModelInputs) -> ModelOutputs:
        temporal = self.temporal_model(inputs)
        cross = self.ranking_model(inputs)
        return ModelOutputs(temporal.standardized_return, temporal.standardized_log_volatility,
                            cross.ltr_score, inputs.valid_mask)
