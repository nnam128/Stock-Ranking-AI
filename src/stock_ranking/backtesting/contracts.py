"""Configuration and auditable outputs for the US long-only backtest."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import pandas as pd


def session_date(value) -> pd.Timestamp:
    """Accept calendar dates, never silently convert intraday/timezone values."""
    date = pd.Timestamp(value)
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError("session dates must be nonmissing, timezone-naive calendar dates")
    return date


def session_calendar(sessions) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex([session_date(value) for value in sessions])
    if dates.empty or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("US sessions must be nonempty, unique and increasing")
    return dates


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    top_k: int = 10
    min_candidates: int = 20
    horizon_sessions: int = 5
    commission_rate: float = 0.001
    slippage_rate: float = 0.0005
    start_date: str = "2024-01-01"
    end_date: str = "2025-12-31"
    sessions_per_year: int = 252
    risk_free_annual: float = 0.0
    momentum_sessions: int = 20

    def __post_init__(self) -> None:
        for name in ("top_k", "min_candidates", "horizon_sessions",
                     "sessions_per_year", "momentum_sessions"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.horizon_sessions < 2 or self.min_candidates <= self.top_k:
            raise ValueError("horizon_sessions must be >= 2 and min_candidates must exceed top_k")
        for name in ("initial_cash", "commission_rate", "slippage_rate", "risk_free_annual"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if not 0 <= self.commission_rate < 1 or not 0 <= self.slippage_rate < 1:
            raise ValueError("commission_rate and slippage_rate must be in [0, 1)")
        if self.risk_free_annual <= -1:
            raise ValueError("risk_free_annual must exceed -1")
        start, end = session_date(self.start_date), session_date(self.end_date)
        if start > end:
            raise ValueError("start_date must not follow end_date")
        object.__setattr__(self, "start_date", str(start.date()))
        object.__setattr__(self, "end_date", str(end.date()))


@dataclass(frozen=True)
class BacktestResult:
    config: BacktestConfig
    strategy: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    events: pd.DataFrame
    metrics: dict[str, float | int | None]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("daily", "trades", "positions", "events"):
            getattr(self, name).to_csv(directory / f"{name}.csv", index=False)
        summary = {
            "strategy": self.strategy, "market": "US", "config": asdict(self.config),
            "actual_start": str(self.daily.iloc[0].date_id.date()),
            "actual_end": str(self.daily.iloc[-1].date_id.date()),
            "metrics": self.metrics,
        }
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
