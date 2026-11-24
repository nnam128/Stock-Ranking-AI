"""Equal-weight return ensembles after each member's frozen inverse transform."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .rank_fusion import average_descending_ranks


def average_return_scores(members: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not members or not members[0]:
        raise ValueError("Return ensemble needs members and tickers")
    tickers = set(members[0])
    if any(not isinstance(ticker, str) or not ticker.strip() for ticker in tickers):
        raise ValueError("Ensemble ticker names must be nonempty strings")
    if any(set(member) != tickers for member in members):
        raise ValueError("Return ensemble members must have identical ticker sets")
    if any(not math.isfinite(value) for member in members for value in member.values()):
        raise ValueError("Ensemble predicted returns must be finite")
    return {ticker: math.fsum(member[ticker] for member in members)/len(members) for ticker in sorted(tickers)}


@dataclass(frozen=True)
class ReturnSignalConfig:
    """Fixed inference rules; no parameters are estimated from future returns."""

    method: str = "single"
    members: tuple[str, ...] = ("seed42",)
    momentum_lookback: int = 60
    model_weight: float = .75
    trend_filter: bool = False

    def __post_init__(self):
        if self.method not in ("single", "mean", "rank_mean", "momentum", "momentum_blend"):
            raise ValueError("Unknown return signal method")
        if not isinstance(self.members, (tuple, list)):
            raise ValueError("members must be a sequence")
        members = tuple(self.members)
        if (len(set(members)) != len(members)
                or any(not isinstance(name, str) or not name.isidentifier() for name in members)):
            raise ValueError("Member names must be unique identifiers")
        if self.method in ("single", "momentum_blend") and len(members) != 1:
            raise ValueError("This signal method requires exactly one model")
        if self.method in ("mean", "rank_mean") and len(members) < 2:
            raise ValueError("An ensemble requires at least two models")
        if type(self.momentum_lookback) is not int or self.momentum_lookback < 1:
            raise ValueError("momentum_lookback must be positive")
        if (isinstance(self.model_weight, bool) or not isinstance(self.model_weight, (int, float))
                or not math.isfinite(self.model_weight) or not 0 <= self.model_weight <= 1):
            raise ValueError("model_weight must be in [0,1]")
        object.__setattr__(self, "members", members)
        if type(self.trend_filter) is not bool:
            raise ValueError("trend_filter must be boolean")


def _return_frame(frame):
    required = {"signal_date", "ticker", "predicted_return_log_h"}
    if required-set(frame.columns) or frame.empty:
        raise ValueError("Supply nonempty dated/ticker-aligned return predictions")
    selected = frame[list(sorted(required))].copy()
    dates = pd.DatetimeIndex(pd.to_datetime(selected.signal_date, errors="raise"))
    if dates.tz is not None or dates.isna().any() or not dates.equals(dates.normalize()):
        raise ValueError("Signal dates must be timezone-naive session dates")
    selected["signal_date"] = dates.strftime("%Y-%m-%d")
    if (selected.ticker.map(lambda t: not isinstance(t, str) or not t.strip()).any()
            or selected.duplicated(["signal_date", "ticker"]).any()
            or not np.isfinite(selected.predicted_return_log_h.to_numpy(dtype=float)).all()):
        raise ValueError("Prediction keys must be unique and model returns finite")
    return selected.set_index(["signal_date", "ticker"]).sort_index()


def build_return_signals(frames, config: ReturnSignalConfig, *, price_history=None):
    """Combine saved or freshly inferred predictions; output scores are not return forecasts.

    Momentum uses log(adjusted_open[t]/adjusted_open[t-L]) with a complete past
    L-session path. Missing historical data fails explicitly, never uses a later
    quote or drops candidates based on future label availability.
    """
    if not frames or set(config.members)-set(frames):
        raise ValueError("Required model members are missing")
    reference_name = config.members[0] if config.members else next(iter(frames))
    reference = _return_frame(frames[reference_name])
    aligned = {}
    for name in config.members:
        member = _return_frame(frames[name])
        if not member.index.equals(reference.index):
            raise ValueError("Model predictions must have identical dates and ticker keys")
        aligned[name] = member.predicted_return_log_h
    table = reference.reset_index()[["signal_date", "ticker"]]
    for name, values in aligned.items():
        table[f"predicted_return_{name}"] = values.to_numpy(dtype=float)
    momentum = None
    if config.method in ("momentum", "momentum_blend") or config.trend_filter:
        if price_history is None:
            raise ValueError("Momentum requires historical adjusted prices")
        history = price_history.copy().astype(float)
        if (not isinstance(history.index, pd.DatetimeIndex) or history.index.tz is not None
                or history.index.has_duplicates or history.index.isna().any()
                or not history.index.is_monotonic_increasing or history.columns.has_duplicates
                or not history.index.equals(history.index.normalize())
                or set(table.ticker)-set(history.columns)):
            raise ValueError("Momentum history must have unique ordered sessions and ticker columns")
        values = history.to_numpy()
        if np.isinf(values).any() or (np.isfinite(values) & (values <= 0)).any():
            raise ValueError("Historical prices must be positive or explicitly missing")
        length = config.momentum_lookback
        momentum = np.log(history/history.shift(length))
        momentum = momentum.where(history.rolling(length+1).count().eq(length+1))
        starts = pd.Series(history.index, index=history.index).shift(length)
    result = []
    for date, group in table.groupby("signal_date", sort=True):
        group = group.sort_values("ticker").copy()
        predictions = [group[f"predicted_return_{name}"].to_numpy() for name in config.members]
        model_return = (np.array([math.fsum(items)/len(items) for items in zip(*predictions)])
                        if predictions else np.full(len(group), np.nan))
        model_cost = (-model_return if config.method != "rank_mean" else
                      np.mean([average_descending_ranks(items) for items in predictions], axis=0))
        group["model_predicted_return_log_h"] = model_return
        group["momentum_log_return"] = np.nan
        group["momentum_start_date"] = None
        group["trade_allowed"] = True
        if momentum is not None:
            timestamp = pd.Timestamp(date)
            if timestamp not in momentum.index:
                raise ValueError(f"Momentum history does not include signal date: {date}")
            past = momentum.loc[timestamp, group.ticker].to_numpy()
            if not np.isfinite(past).all():
                raise ValueError(f"Momentum history is incomplete at signal date: {date}")
            group["momentum_log_return"] = past
            group["momentum_start_date"] = starts.loc[timestamp].date().isoformat()
            if config.method == "momentum":
                model_cost = -past
            elif config.method == "momentum_blend":
                model_cost = (config.model_weight*np.array(average_descending_ranks(model_return))
                              +(1-config.model_weight)*np.array(average_descending_ranks(past)))
            if config.trend_filter:
                group["trade_allowed"] = bool(np.median(past) > 0.)
        group["strategy_score"] = -model_cost
        group["information_date"] = date
        group = group.sort_values(["strategy_score", "ticker"], ascending=[False, True])
        group["final_rank"] = np.arange(1, len(group)+1)
        result.append(group)
    return pd.concat(result, ignore_index=True)
