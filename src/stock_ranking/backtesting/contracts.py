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


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    cohorts: pd.DataFrame
    events: pd.DataFrame
    metrics: dict
