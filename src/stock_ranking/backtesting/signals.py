"""Adapt existing inference rankings to a portable, US-scoped CSV contract."""

import math
from numbers import Real

import pandas as pd

from stock_ranking.inference.contracts import QueryRanking

from .contracts import BacktestConfig, session_date


SIGNAL_COLUMNS = ["market", "signal_date", "ticker_id", "final_rank", "horizon",
                  "top_k", "eligible_count", "status"]


def rankings_to_frame(rankings) -> pd.DataFrame:
    rows = []
    for query in rankings:
        if not isinstance(query, QueryRanking):
            raise TypeError("rankings must contain QueryRanking objects")
        base = {"market": "US", "signal_date": query.signal_date, "horizon": query.horizon,
                "top_k": query.top_k, "eligible_count": query.eligible_count, "status": query.status}
        if query.status == "ok":
            rows.extend(base | {"ticker_id": item.ticker, "final_rank": item.final_rank}
                        for item in query.items)
        else:
            rows.append(base | {"ticker_id": None, "final_rank": None})
    return pd.DataFrame(rows, columns=SIGNAL_COLUMNS)


def prepare_signals(rankings, config: BacktestConfig, calendar):
    frame = rankings.copy() if isinstance(rankings, pd.DataFrame) else rankings_to_frame(rankings)
    if frame.empty or set(SIGNAL_COLUMNS) - set(frame.columns):
        raise ValueError("nonempty rankings with the full SIGNAL_COLUMNS contract are required")
    if set(frame.market) != {"US"}:
        raise ValueError("backtesting accepts only US rankings")
    frame["signal_date"] = frame.signal_date.map(session_date)
    if not frame.signal_date.isin(calendar).all():
        raise ValueError("ranking dates must belong to the supplied US calendar")
    result = {}
    for date, group in frame.groupby("signal_date", sort=True):
        for name in ("horizon", "top_k", "eligible_count", "status"):
            if group[name].nunique(dropna=False) != 1 or group[name].isna().any():
                raise ValueError(f"conflicting or missing query metadata: {name}")
        first = group.iloc[0]
        for name in ("horizon", "top_k", "eligible_count"):
            value = first[name]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0 or value != int(value)):
                raise ValueError(f"{name} must be a nonnegative integer")
        if first.horizon != config.horizon_sessions or first.top_k != config.top_k:
            raise ValueError("ranking horizon/top_k must match the backtest configuration")
        if first.status == "insufficient_candidates":
            if len(group) != 1 or group.ticker_id.notna().any() or group.final_rank.notna().any():
                raise ValueError("insufficient queries must have one empty ticker/rank row")
            result[date] = ((), "insufficient_candidates")
            continue
        if first.status != "ok" or len(group) != first.eligible_count:
            raise ValueError("ok queries must contain the complete eligible ranking")
        if group.ticker_id.map(lambda x: not isinstance(x, str) or not x.strip()).any() or group.ticker_id.duplicated().any():
            raise ValueError("query tickers must be unique, nonempty strings")
        ranks = pd.to_numeric(group.final_rank, errors="raise")
        if group.final_rank.map(lambda x: isinstance(x, bool)).any() or sorted(ranks.tolist()) != list(range(1, len(group) + 1)):
            raise ValueError("final_rank must be a unique consecutive order starting at 1")
        ordered = tuple(group.assign(final_rank=ranks).sort_values("final_rank").ticker_id)
        result[date] = (ordered, "ok" if len(ordered) >= config.min_candidates else "insufficient_candidates")
    return result
