"""Transformer over ticker snapshots within each independent signal-date query."""

from torch import Tensor, nn

from .base import BaseCrossSectionalEncoder
from .config import ModelConfig


class CrossSectionalTransformerEncoder(BaseCrossSectionalEncoder):
    """Project ticker attributes, then exchange context without positional encoding.

    Inputs must satisfy ModelInputs.validate before forward, including at least
    one valid ticker per query. Blocks use GELU and post-residual LayerNorm.
    They are constructed independently so stacked blocks have independent initial
    weights. Query context, if used, is already included in snapshot columns.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.projection = nn.Linear(config.snapshot_features, config.cross_hidden_size)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=config.cross_hidden_size,
                nhead=config.attention_heads,
                dim_feedforward=config.feedforward_size,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(config.cross_num_layers)
        )

    @property
    def output_dim(self) -> int:
        return self.projection.out_features

    def forward(self, snapshot: Tensor, valid_mask: Tensor) -> Tensor:
        snapshot = snapshot.masked_fill(~valid_mask[..., None], 0)
        embedding = self.projection(snapshot)
        # PyTorch uses True for ignored keys; our contract uses True for validity.
        padding_mask = ~valid_mask
        for layer in self.layers:
            embedding = layer(embedding, src_key_padding_mask=padding_mask)
        return embedding.masked_fill(padding_mask[..., None], 0)
