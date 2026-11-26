"""Explicit execution and capital assumptions for research portfolio backtests."""

from dataclasses import dataclass
import math

import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.
    top_k: int = 10
    holding_period: int = 20
    rebalance_every: int = 20
    commission_bps: float = 5.
    slippage_bps: float = 5.
    annual_risk_free_rate: float = 0.
    sessions_per_year: int = 252
    terminal_policy: str = "liquidate"
    rank_buffer: int | None = None
    weighting: str = "equal"
    risk_lookback: int = 60
    max_position_weight: float = 1.0
    covariance_shrinkage: float = 0.5
    rank_weight_decay: float = .75

    def __post_init__(self):
        for name in ("top_k", "holding_period", "rebalance_every", "sessions_per_year"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("initial_cash", "commission_bps", "slippage_bps", "annual_risk_free_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and numeric")
        if self.initial_cash <= 0 or self.commission_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Capital must be positive and costs nonnegative")
        c, s = self.commission_bps/10_000, self.slippage_bps/10_000
        if c+s+c*s >= 1:
            raise ValueError("Combined execution cost must be below 100%")
        if self.annual_risk_free_rate <= -1:
            raise ValueError("annual_risk_free_rate must be greater than -1")
        if self.terminal_policy not in ("liquidate", "complete_horizon"):
            raise ValueError("terminal_policy must be liquidate or complete_horizon")
        if self.rank_buffer is not None and (type(self.rank_buffer) is not int or self.rank_buffer < self.top_k):
            raise ValueError("rank_buffer must be an integer >= top_k")
        if self.weighting not in ("equal", "inverse_volatility", "minimum_variance", "rank"):
            raise ValueError("Unknown portfolio weighting")
        if type(self.risk_lookback) is not int or self.risk_lookback < 2:
            raise ValueError("risk_lookback must be an integer >= 2")
        for name in ("max_position_weight", "covariance_shrinkage", "rank_weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and numeric")
        if not 0 < self.max_position_weight <= 1 or not 0 <= self.covariance_shrinkage <= 1:
            raise ValueError("Weight cap must be in (0,1] and shrinkage in [0,1]")
        if self.weighting != "equal" and self.max_position_weight*self.top_k < 1-1e-12:
            raise ValueError("Position cap cannot fund a fully invested Top-K portfolio")
        if not 0 < self.rank_weight_decay <= 1:
            raise ValueError("rank_weight_decay must be in (0,1]")


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    cohorts: pd.DataFrame
    events: pd.DataFrame
    metrics: dict
