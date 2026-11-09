"""Fuse parallel encoder outputs at matching ticker positions."""

import torch
from torch import Tensor, nn

from .base import BaseFusion
from .config import ModelConfig


class ConcatFusion(BaseFusion):
    """Separate branch LayerNorm, concatenation, then Linear + GELU + dropout."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.temporal_norm = nn.LayerNorm(config.temporal_hidden_size)
        self.cross_sectional_norm = nn.LayerNorm(config.cross_hidden_size)
        self.projection = nn.Linear(
            config.temporal_hidden_size + config.cross_hidden_size,
            config.fusion_hidden_size,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    @property
    def output_dim(self) -> int:
        return self.projection.out_features

    def forward(
        self, temporal: Tensor, cross_sectional: Tensor, valid_mask: Tensor
    ) -> Tensor:
        padding_mask = ~valid_mask[..., None]
        temporal = self.temporal_norm(temporal.masked_fill(padding_mask, 0))
        cross_sectional = self.cross_sectional_norm(
            cross_sectional.masked_fill(padding_mask, 0)
        )
        embedding = torch.cat((temporal, cross_sectional), dim=-1)
        embedding = self.dropout(self.activation(self.projection(embedding)))
        return embedding.masked_fill(padding_mask, 0)
