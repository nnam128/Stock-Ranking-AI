"""Adapt local benchmark CSVs to the feature engine's explicit market inputs."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd


def load_market_benchmark_prices(
    raw_market_dir: str | Path, benchmarks: Mapping[str, str],
) -> pd.DataFrame:
    """Read one configured benchmark per market without filling missing sessions.

    CSV Date values identify local trading dates: preserve their displayed date
    rather than converting exchange-midnight timestamps to another timezone.
    Duplicate dates and invalid adjusted prices require source correction.
    """
    parts = []
    for market, ticker in benchmarks.items():
        if not market or not ticker:
            raise ValueError("Benchmark markets and tickers must be nonempty")
        path = Path(raw_market_dir) / f"{ticker}.csv"
        frame = pd.read_csv(path)
        missing = {"Date", "Adj Close"} - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing benchmark columns {sorted(missing)}")
        dates = pd.to_datetime(frame["Date"].astype("string").str[:10], errors="raise")
        prices = pd.to_numeric(frame["Adj Close"], errors="raise")
        if dates.isna().any() or dates.duplicated().any():
            raise ValueError(f"{path}: benchmark dates must be nonmissing and unique")
        if frame.empty or not (np.isfinite(prices) & prices.gt(0)).all():
            raise ValueError(f"{path}: adjusted benchmark prices must be finite and positive")
        parts.append(pd.DataFrame({
            "market": market, "date_id": dates, "adj_close": prices,
            "benchmark_ticker": ticker,
        }))
    if not parts:
        raise ValueError("Configure at least one market benchmark")
    return pd.concat(parts, ignore_index=True).sort_values(["market", "date_id"]).reset_index(drop=True)
