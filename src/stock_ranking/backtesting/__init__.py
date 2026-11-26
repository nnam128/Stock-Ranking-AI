"""Self-financing research backtests on input-only prediction signals."""

from .contracts import BacktestConfig, BacktestResult
from .engine import run_backtest

__all__ = ["BacktestConfig", "BacktestResult", "run_backtest"]
