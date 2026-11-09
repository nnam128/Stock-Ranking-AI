"""Frozen fold artifacts, inference policy and ticker-aligned prediction records."""

from dataclasses import dataclass
import math
from typing import Literal


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")


@dataclass(frozen=True)
class TargetTransforms:
    """Affine standardization statistics already fitted on this fold's train set."""

    return_mean: float
    return_scale: float
    log_volatility_mean: float
    log_volatility_scale: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            _finite(name, value)
        if self.return_scale <= 0 or self.log_volatility_scale <= 0:
            raise ValueError("target transform scales must be positive")


@dataclass(frozen=True)
class InferenceConfig:
    horizon: int
    top_k: int
    volatility_floor: float
    fusion_weight: float = 0.5

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon < 2:
            raise ValueError("horizon must be an integer >= 2")
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        _finite("volatility_floor", self.volatility_floor)
        if self.volatility_floor <= 0:
            raise ValueError("volatility_floor must be positive")
        _finite("fusion_weight", self.fusion_weight)
        if not 0 <= self.fusion_weight <= 1:
            raise ValueError("fusion_weight must be in [0, 1]")


@dataclass(frozen=True)
class QueryMetadata:
    signal_date: str
    tickers: tuple[str | None, ...]
    risk_free_return: float

    def __post_init__(self) -> None:
        if not isinstance(self.signal_date, str) or not self.signal_date.strip():
            raise ValueError("signal_date must be a nonempty string")
        _finite("risk_free_return", self.risk_free_return)


@dataclass(frozen=True)
class RankedPrediction:
    ticker: str
    predicted_return_log_h: float
    predicted_log_volatility_h: float
    predicted_volatility_h: float
    ltr_score: float
    risk_adjusted_score: float
    rank_q: float
    rank_ltr: float
    fused_rank_cost: float
    final_rank: int
    volatility_floor_applied: bool


@dataclass(frozen=True)
class QueryRanking:
    signal_date: str
    horizon: int
    top_k: int
    eligible_count: int
    status: Literal["ok", "insufficient_candidates"]
    items: tuple[RankedPrediction, ...]

    @property
    def top_k_items(self) -> tuple[RankedPrediction, ...]:
        return self.items[:self.top_k] if self.status == "ok" else ()
