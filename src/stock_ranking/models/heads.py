"""Per-ticker scalar head shared as an architecture, not as task parameters."""

from torch import Tensor, nn

from .base import BasePredictionHead
from .config import ModelConfig


class ScalarPredictionHead(BasePredictionHead):
    """Configurable hidden layers followed by an unconstrained scalar output.

    Construct one instance per task. Return and log-volatility remain in the
    standardized target space; LTR scores remain continuous and unsorted.
    """

    def __init__(self, config: ModelConfig, head_name: str = "return") -> None:
        super().__init__()
        if head_name not in config.head_names:
            raise ValueError(f"head {head_name!r} is not configured")
        widths = config.head_hidden_sizes[config.head_names.index(head_name)]
        self.hidden_layers = nn.ModuleList()
        input_dim = config.fusion_hidden_size
        for width in widths:
            self.hidden_layers.append(nn.Linear(input_dim, width))
            input_dim = width
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(input_dim, 1)

    def forward(self, embedding: Tensor, valid_mask: Tensor) -> Tensor:
        padding_mask = ~valid_mask[..., None]
        embedding = embedding.masked_fill(padding_mask, 0)
        for layer in self.hidden_layers:
            embedding = self.dropout(self.activation(layer(embedding)))
        return self.output(embedding).masked_fill(padding_mask, 0)
