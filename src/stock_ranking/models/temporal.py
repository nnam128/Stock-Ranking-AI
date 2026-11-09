"""Temporal encoder sharing one GRU across all tickers and query dates."""

from torch import Tensor, nn

from .base import BaseTemporalEncoder
from .config import ModelConfig


class TemporalGRUEncoder(BaseTemporalEncoder):
    """Read each ticker's history from oldest to newest.

    Inputs must satisfy ModelInputs.validate before forward. All valid tickers
    have a complete lookback; timestep padding is not supported. Dropout applies
    between GRU layers when stacked, and to the final embedding even for one layer.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=config.temporal_features,
            hidden_size=config.temporal_hidden_size,
            num_layers=config.temporal_num_layers,
            batch_first=True,
            dropout=config.dropout if config.temporal_num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)

    @property
    def output_dim(self) -> int:
        return self.gru.hidden_size

    def forward(self, temporal: Tensor, valid_mask: Tensor) -> Tensor:
        batch_size, tickers, lookback, features = temporal.shape
        # Replace invalid values before recurrence: NaN * 0 would remain NaN.
        history = temporal.masked_fill(~valid_mask[..., None, None], 0)
        history = history.reshape(batch_size * tickers, lookback, features)
        _, hidden = self.gru(history)
        embedding = hidden[-1].reshape(batch_size, tickers, self.output_dim)
        embedding = self.dropout(embedding)
        return embedding.masked_fill(~valid_mask[..., None], 0)
