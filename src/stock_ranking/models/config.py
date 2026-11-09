"""Architecture settings, independent of feature definitions and training policy."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    """Starting dimensions from proposal v6; feature counts come from a manifest.

    Snapshot features include any broadcast query context. Lookback, horizon,
    universe size, loss weights and rank-fusion weight are not model dimensions.
    Each head_hidden_sizes row lists hidden widths for the matching head_names
    entry. An empty row means a direct linear scalar head, not a removed head.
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
    head_names: tuple[str, ...] = ("return", "log_volatility", "ranking")
    head_hidden_sizes: tuple[tuple[int, ...], ...] = ((32,), (32,), (32,))
    dropout: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in ("dropout", "head_names", "head_hidden_sizes"):
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.head_names, (tuple, list)) or not self.head_names:
            raise ValueError("head_names must be a nonempty sequence")
        names = tuple(self.head_names)
        if any(not isinstance(name, str) or not name.isidentifier() or name.startswith("_") for name in names):
            raise ValueError("head_names must be public Python identifiers")
        if len(set(names)) != len(names):
            raise ValueError("head_names must be unique")
        if not isinstance(self.head_hidden_sizes, (tuple, list)) or len(self.head_hidden_sizes) != len(names):
            raise ValueError("head_hidden_sizes must have one row per head name")
        rows = []
        for row in self.head_hidden_sizes:
            if not isinstance(row, (tuple, list)):
                raise ValueError("each head_hidden_sizes row must be a sequence")
            if any(type(width) is not int or width <= 0 for width in row):
                raise ValueError("head hidden widths must be positive integers")
            rows.append(tuple(row))
        object.__setattr__(self, "head_names", names)
        object.__setattr__(self, "head_hidden_sizes", tuple(rows))
        if self.cross_hidden_size % self.attention_heads:
            raise ValueError("cross_hidden_size must be divisible by attention_heads")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("dropout must be finite and in [0, 1)")
