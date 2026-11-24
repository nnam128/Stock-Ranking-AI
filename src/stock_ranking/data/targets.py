"""Open-to-open labels with explicit execution dates, missing paths and dense ranks."""

import numpy as np
import pandas as pd


KEYS = ["date_id", "ticker_id"]


def adjusted_open_prices(prices, sessions, tickers):
    """Shared adjusted-open total-return proxy for labels and portfolio valuation."""
    sessions = pd.DatetimeIndex(sessions)
    if (sessions.empty or sessions.has_duplicates or sessions.isna().any()
            or sessions.tz is not None or not sessions.is_monotonic_increasing):
        raise ValueError("Target calendar must be unique, increasing and timezone-naive")
    tickers = tuple(tickers)
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Tickers must be nonempty and unique")
    required = {*KEYS, "open", "close", "adj_close"}
    if required - set(prices.columns):
        raise ValueError(f"Missing target price columns: {sorted(required-set(prices.columns))}")
    prices = prices.copy()
    prices["date_id"] = pd.to_datetime(prices.date_id, errors="raise")
    if prices.date_id.dt.tz is not None or prices[KEYS].isna().any().any():
        raise ValueError("Target keys must be nonmissing and timezone-naive")
    if not prices.date_id.isin(sessions).all():
        raise ValueError("Target dates are outside the supplied calendar")
    if prices.duplicated(KEYS).any():
        raise ValueError("Target prices must be unique per date/ticker")
    grid = pd.MultiIndex.from_product([sessions, tickers], names=KEYS)
    panel = prices.set_index(KEYS).reindex(grid)
    valid = np.isfinite(panel[["open", "close", "adj_close"]]).all(axis=1)
    valid &= panel[["open", "close", "adj_close"]].gt(0).all(axis=1)
    for flag, expected in (("observed_row", True), ("price_valid", True), ("adj_close_valid", True), ("volume_valid", True),
                           ("duplicate_conflict", False), ("missing_session", False)):
        if flag in panel:
            valid &= panel[flag].astype("boolean").fillna(not expected).eq(expected)
    if "volume" in panel:
        valid &= np.isfinite(panel.volume) & panel.volume.gt(0)
    adjusted_open = (panel.open * panel.adj_close / panel.close).where(valid).unstack("ticker_id")
    return adjusted_open.reindex(index=sessions, columns=tickers)


def forward_targets(prices, sessions, tickers, *, horizon=5, epsilon=1e-8):
    sessions = pd.DatetimeIndex(sessions)
    tickers = tuple(tickers)
    if type(horizon) is not int or horizon < 2:
        raise ValueError("horizon must be an integer >= 2")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    adjusted_open = adjusted_open_prices(prices, sessions, tickers)
    grid = pd.MultiIndex.from_product([sessions, tickers], names=KEYS)
    steps = np.log(adjusted_open).diff()
    windows = steps.rolling(horizon, min_periods=horizon)
    returns = windows.sum().shift(-(horizon+1))
    volatility = windows.std(ddof=1).shift(-(horizon+1)) * np.sqrt(horizon)
    # Rolling algorithms can leave signed numerical zero; zero realized risk is valid.
    volatility = volatility.clip(lower=0)
    log_volatility = np.log(volatility.clip(lower=epsilon))
    dates = pd.Series(sessions, index=sessions)
    result = pd.DataFrame(index=grid)
    for name, frame in (("return_log_h", returns), ("volatility_h", volatility),
                         ("log_volatility_h", log_volatility)):
        result[name] = frame.reindex(columns=tickers).to_numpy().reshape(-1)
    result["entry_date"] = dates.shift(-1).reindex(grid.get_level_values("date_id")).to_numpy()
    result["label_end_date"] = dates.shift(-(horizon+1)).reindex(grid.get_level_values("date_id")).to_numpy()
    return result.reset_index()


def dense_relevance(scores, mask):
    """Higher q gets a larger integer gain; equal q gets equal dense rank."""
    return scores.where(mask).rank(axis=1, method="dense", ascending=True) - 1
