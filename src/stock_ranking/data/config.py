"""Explicit universe, ordered feature selection and chronological split policy."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import pandas as pd

from stock_ranking.features import ALL_FEATURE_IDS, make_feature_schema


US_TICKERS = tuple(sorted((
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA", "AVGO", "COST",
    "NFLX", "AMD", "INTC", "QCOM", "ADBE", "CSCO", "PEP", "AMGN", "SBUX", "ISRG",
)))
US_47_FEATURES = tuple(name for name in ALL_FEATURE_IDS if name != "U60")


@dataclass(frozen=True)
class DateSplit:
    name: str
    start: str
    end: str

    def __post_init__(self):
        start, end = pd.Timestamp(self.start), pd.Timestamp(self.end)
        if not isinstance(self.name, str) or not self.name.strip() or pd.isna(start) or pd.isna(end) or start > end:
            raise ValueError("Split needs a name and ordered finite dates")
        if start.tz is not None or end.tz is not None:
            raise ValueError("Split dates must be timezone-naive")
        if start != start.normalize() or end != end.normalize():
            raise ValueError("Split boundaries must be whole dates")


@dataclass(frozen=True)
class RankingDataConfig:
    market: str = "US"
    tickers: tuple[str, ...] = US_TICKERS
    feature_ids: tuple[str, ...] = US_47_FEATURES
    lookback: int = 60
    horizon: int = 5
    min_input_stocks: int = 20
    min_labelled_stocks: int = 20
    top_k: int = 10
    batch_size: int = 32
    seed: int = 42
    epsilon: float = 1e-8
    volatility_floor_quantile: float = .05
    risk_free_return: float = 0.
    fusion_weight: float = .5
    splits: tuple[DateSplit, ...] = field(default_factory=lambda: (
        DateSplit("train", "2020-01-01", "2022-12-31"),
        DateSplit("validation", "2023-01-01", "2023-12-31"),
        DateSplit("test", "2024-01-01", "2025-12-31"),
        DateSplit("reserve", "2026-01-01", "2026-08-31"),
    ))

    def __post_init__(self):
        object.__setattr__(self, "tickers", tuple(sorted(self.tickers)))
        object.__setattr__(self, "feature_ids", tuple(self.feature_ids))
        object.__setattr__(self, "splits", tuple(self.splits))
        if not self.market or not self.tickers or len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Market and a unique nonempty ticker universe are required")
        if any(not isinstance(t, str) or not t.strip() for t in self.tickers):
            raise ValueError("Ticker names must be nonempty strings")
        for name in ("lookback", "horizon", "min_input_stocks", "min_labelled_stocks", "top_k", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.horizon < 2 or type(self.seed) is not int or self.seed < 0:
            raise ValueError("Horizon must be >= 2 and seed a nonnegative integer")
        if not self.top_k < self.min_labelled_stocks <= len(self.tickers):
            raise ValueError("Require top_k < min_labelled_stocks <= universe size for NDCG")
        if not self.top_k < self.min_input_stocks <= len(self.tickers):
            raise ValueError("Require top_k < min_input_stocks <= universe size")
        if isinstance(self.epsilon, bool) or not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        if not 0 <= self.volatility_floor_quantile <= 1 or not 0 <= self.fusion_weight <= 1:
            raise ValueError("Quantile and fusion weight must lie in [0, 1]")
        if not math.isfinite(self.risk_free_return):
            raise ValueError("Risk-free return must be finite and in horizon log-return units")
        names = [s.name for s in self.splits]
        if len(names) != len(set(names)) or not names or names[0] != "train":
            raise ValueError("Unique chronological splits must begin with train")
        for left, right in zip(self.splits, self.splits[1:]):
            if pd.Timestamp(left.end) >= pd.Timestamp(right.start):
                raise ValueError("Splits must be chronological and nonoverlapping")
        schema = make_feature_schema(self.lookback, feature_ids=self.feature_ids)
        object.__setattr__(self, "feature_ids", schema.temporal_features+schema.snapshot_features)

    @classmethod
    def from_json(cls, path: str | Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        # Paths are resolved by load_ranking_data; they are not statistical policy.
        values = payload.get("dataset", payload)
        values = dict(values)
        if "splits" in values:
            values["splits"] = tuple(DateSplit(**s) for s in values["splits"])
        return cls(**values)
