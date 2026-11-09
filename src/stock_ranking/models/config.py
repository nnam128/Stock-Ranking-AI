"""Architecture settings, independent of feature definitions and training policy."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    """Starting dimensions from proposal v6; feature counts come from a manifest.

    Snapshot features include any broadcast query context. Lookback, horizon,
    universe size, loss weights and rank-fusion weight are not model dimensions.
    """

    temporal_features: int
    snapshot_features: int
    temporal_hidden_size: int = 64
    temporal_num_layers: int = 1
    cross_hidden_size: int = 64
    attention_heads: int = 4
    cross_num_layers: int = 1
    feedforward_size: int = 128
    fusion_hidden_size: int = 64
    head_hidden_size: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name == "dropout":
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.cross_hidden_size % self.attention_heads:
            raise ValueError("cross_hidden_size must be divisible by attention_heads")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be finite and in [0, 1)")
