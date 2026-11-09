"""Per-ticker scalar head shared as an architecture, not as task parameters."""

from torch import Tensor, nn

from .base import BasePredictionHead
from .config import ModelConfig


class ScalarPredictionHead(BasePredictionHead):
    """Linear + GELU + dropout + Linear, with an unconstrained scalar output.

    Construct one instance per task. Return and log-volatility remain in the
    standardized target space; LTR scores remain continuous and unsorted.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden = nn.Linear(config.fusion_hidden_size, config.head_hidden_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.head_hidden_size, 1)

    def forward(self, embedding: Tensor, valid_mask: Tensor) -> Tensor:
        padding_mask = ~valid_mask[..., None]
        embedding = embedding.masked_fill(padding_mask, 0)
        hidden = self.dropout(self.activation(self.hidden(embedding)))
        return self.output(hidden).masked_fill(padding_mask, 0)
