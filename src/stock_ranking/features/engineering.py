"""Causal calculations for all 48 IDs in the repository's feature document."""

from dataclasses import asdict
import json
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .contracts import (
    ALL_FEATURE_IDS, EXTERNAL_FEATURES, FEATURE_NAMES, SCALED_FEATURES,
    ExternalFeatureData, FeatureConfig,
)


KEYS = ["market", "ticker_id", "date_id"]
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _dates(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.replace(r"(?:Z|[+-]\d{2}:?\d{2})$", "", regex=True)
    result = pd.to_datetime(text, format="mixed", errors="raise").dt.normalize()
    if result.isna().any():
        raise ValueError("date columns must not contain missing values")
    return result


def _require(data: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = set(columns) - set(data.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def _ratio(numerator, denominator, epsilon: float):
    return numerator.div(denominator.where(denominator.abs() > epsilon)).replace([np.inf, -np.inf], np.nan)


def _smooth(values: pd.Series, window: int, method: str) -> pd.Series:
    if method == "sma":
        return values.rolling(window, min_periods=window).mean()
    # Wilder: seed with an SMA, and restart the warm-up after a missing session.
    result = np.full(len(values), np.nan)
    seed = []
    previous = np.nan
    for position, value in enumerate(values.to_numpy(dtype=float)):
        if not np.isfinite(value):
            seed, previous = [], np.nan
        elif np.isfinite(previous):
            previous = ((window - 1) * previous + value) / window
            result[position] = previous
        else:
            seed.append(value)
            if len(seed) == window:
                previous = float(np.mean(seed))
                result[position] = previous
    return pd.Series(result, index=values.index)


def _prepare_panel(data, sessions):
    if isinstance(data, Mapping):
        data = pd.concat([frame.assign(market=market) for market, frame in data.items()], ignore_index=True)
    # Recompute IDs if a previously exported feature table is supplied as history.
    frame = data.drop(columns=[key for key in ALL_FEATURE_IDS if key in data.columns]).copy()
    _require(frame, KEYS + PRICE_COLUMNS, "panel")
    frame["date_id"] = _dates(frame["date_id"])
    for column in ("market", "ticker_id"):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{column} must contain nonempty identifiers")
        frame[column] = frame[column].astype(str)
    if frame.duplicated(KEYS).any():
        raise ValueError("panel must have unique (market, ticker_id, date_id); run cleaning first")
    for column in PRICE_COLUMNS + ["share_outstanding"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float) if column in frame else np.nan
        frame[column] = frame[column].replace([np.inf, -np.inf], np.nan)
    calendars, parts = {}, []
    for market, market_data in frame.groupby("market", sort=True):
        calendar = pd.DatetimeIndex(sessions[market] if sessions is not None else market_data.date_id.unique())
        if calendar.tz is not None:
            calendar = calendar.tz_localize(None)
        calendar = calendar.normalize().drop_duplicates().sort_values()
        if calendar.empty or calendar.isna().any():
            raise ValueError(f"Invalid session calendar for {market}")
        if not market_data.date_id.isin(calendar).all():
            raise ValueError(f"Panel contains dates outside the supplied {market} calendar")
        calendars[market] = calendar
        for ticker, stock in market_data.groupby("ticker_id", sort=True):
            index = calendar[(calendar >= stock.date_id.min()) & (calendar <= stock.date_id.max())]
            aligned = stock.set_index("date_id").reindex(index).rename_axis("date_id").reset_index()
            aligned["market"], aligned["ticker_id"] = market, ticker
            if "observed_row" in aligned:
                aligned["observed_row"] = aligned.observed_row.astype("boolean").fillna(False)
            parts.append(aligned)
    if not parts:
        raise ValueError("panel must contain observations")
    return pd.concat(parts, ignore_index=True).sort_values(KEYS).reset_index(drop=True), calendars


def _stock_features(stock: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    d = stock.copy()
    eps = config.epsilon
    a = d.adj_close.where(d.adj_close.gt(0))
    raw_close = d.close.where(d.close.gt(0))
    volume = d.volume.where(d.volume.ge(0))
    price_ok = (
        d[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & d.high.ge(d.low) & d.high.ge(d.open) & d.high.ge(d.close)
        & d.low.le(d.open) & d.low.le(d.close)
    )
    if "price_valid" in d:
        price_ok &= d.price_valid.astype("boolean").fillna(False)
    raw_close = raw_close.where(price_ok)
    if "adj_close_valid" in d:
        a = a.where(d.adj_close_valid.astype("boolean").fillna(False))
    if "volume_valid" in d:
        volume = volume.where(d.volume_valid.astype("boolean").fillna(False))
    factor = _ratio(a, raw_close, eps) if config.technical_price_basis == "adjusted" else 1.0
    p = raw_close * factor
    high, low = d.high.where(price_ok) * factor, d.low.where(price_ok) * factor
    ma5, ma20 = p.rolling(5).mean(), p.rolling(20).mean()
    r = np.log(a / a.shift(1))
    d["T01"], d["T02"], d["T03"] = r, np.log(a / a.shift(5)), np.log(a / a.shift(20))
    d["T04"] = r.rolling(20).std(ddof=config.ddof)
    dv = raw_close * volume
    d["T05"] = np.log1p(dv)
    d["T06"] = _ratio(volume, volume.rolling(20).mean(), eps)
    d["T07"] = _ratio(p, ma20, eps) - 1
    d["T08"] = _ratio(d.high - d.low, raw_close, eps)
    d["T09"] = _ratio(raw_close - d.open, d.open.where(d.open.gt(0)), eps)
    d["T10"] = p.rolling(20).apply(lambda x: np.max(1 - x / np.maximum.accumulate(x)), raw=True)
    d["_downvol"] = np.sqrt(r.clip(upper=0).pow(2).rolling(20).mean())
    tr = pd.concat([high - low, (high - p.shift(1)).abs(), (low - p.shift(1)).abs()], axis=1).max(axis=1, skipna=False)
    d["_atr"] = _ratio(_smooth(tr, 14, config.atr_method), p, eps)
    d["_vol_ratio"] = _ratio(r.rolling(5).std(ddof=config.ddof), d.T04, eps) - 1
    d["_dv"] = dv
    d["_volume_trend"] = _ratio(volume.rolling(5).mean(), volume.rolling(20).mean(), eps) - 1
    d["_dv_trend"] = _ratio(dv.rolling(5).mean(), dv.rolling(20).mean(), eps) - 1
    # Unknown/no-trade observations do not count as zero returns.
    zero_return = r.abs().le(config.zero_return_threshold).astype(float).where(r.notna() & volume.gt(0))
    d["_zero_return"] = zero_return.rolling(20).mean()
    d["_ma_ratio"] = _ratio(ma5, ma20, eps) - 1
    x = np.arange(config.slope_window, dtype=float)
    centered = x - x.mean()
    slope = np.log(p).rolling(config.slope_window).apply(lambda y: np.dot(centered, y) / np.dot(centered, centered), raw=True)
    d["_slope"] = slope / (d.T04 + eps)
    change = p.diff()
    gain = _smooth(change.clip(lower=0), 14, config.rsi_method)
    loss = _smooth(-change.clip(upper=0), 14, config.rsi_method)
    rsi = 100 - 100 / (1 + _ratio(gain, loss, eps))
    rsi = rsi.mask(loss.eq(0) & gain.gt(0), 100).mask(gain.eq(0) & loss.gt(0), 0)
    d["_rsi"] = rsi.mask(gain.eq(0) & loss.eq(0), 50)
    sd = p.rolling(20).std(ddof=config.ddof)
    d["_bollinger"] = _ratio(p - (ma20 - 2 * sd), 4 * sd, eps)
    bottom, top = low.rolling(20).min(), high.rolling(20).max()
    d["_range_position"] = _ratio(p - bottom, top - bottom, eps)
    d["_above_ma"] = p.gt(ma20).astype(float).where(p.notna() & ma20.notna())
    d["_log_cap"] = np.log((raw_close * d.share_outstanding.where(d.share_outstanding.gt(0))))
    d["_stock_u06"] = np.log(a / a.shift(config.u06_horizon))
    d["_stock_u07"] = np.log(a / a.shift(config.u07_horizon))
    return d


def _benchmark_returns(source, groups, calendars, horizon):
    _require(source, groups + ["date_id", "adj_close"], "benchmark prices")
    data = source.copy()
    data["date_id"] = _dates(data.date_id)
    if data.duplicated(groups + ["date_id"]).any():
        raise ValueError("benchmark prices contain duplicate dates")
    parts = []
    for key, group in data.groupby(groups, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        if key[0] not in calendars:
            continue
        p = pd.to_numeric(group.set_index("date_id").adj_close, errors="raise").reindex(calendars[key[0]])
        p = p.where(np.isfinite(p) & p.gt(0))
        part = pd.DataFrame({"date_id": p.index, "_r1": np.log(p / p.shift(1)),
                             "_r5": np.log(p / p.shift(5)), "_rh": np.log(p / p.shift(horizon))}).reset_index(drop=True)
        for name, value in zip(groups, key):
            part[name] = value
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=groups + ["date_id", "_r1", "_r5", "_rh"])


def _pit_join(left, source, columns):
    _require(source, ["market", "ticker_id", "available_date"] + columns, "point-in-time source")
    right = source[["market", "ticker_id", "available_date"] + columns].copy()
    right["available_date"] = _dates(right.available_date)
    if right.duplicated(["market", "ticker_id", "available_date"]).any():
        raise ValueError("point-in-time source has conflicting availability keys")
    base = left[KEYS].assign(_row=np.arange(len(left)))
    joined = pd.merge_asof(
        base.sort_values("date_id"), right.sort_values("available_date"),
        left_on="date_id", right_on="available_date", by=["market", "ticker_id"], direction="backward",
    ).sort_values("_row")
    return joined[columns].reset_index(drop=True)


def compute_features(data, *, config=None, external=None, sessions=None) -> pd.DataFrame:
    """Calculate every ID; C01/02/03/05 are populated by FeatureScaler afterwards.

    Input is a unique, cleaned/aligned panel or a market->panel mapping. Explicit
    sessions are strongly preferred; otherwise the input date union is the grid.
    No price/shares filling, duplicate resolution or future target calculation.
    """
    config = config or FeatureConfig()
    external = external or ExternalFeatureData()
    panel, calendars = _prepare_panel(data, sessions)
    if external.financials is not None and "shares_outstanding" in external.financials:
        known_shares = _pit_join(panel, external.financials, ["shares_outstanding"])["shares_outstanding"]
        known_shares = pd.to_numeric(known_shares, errors="raise")
        usable_shares = np.isfinite(known_shares) & known_shares.gt(0)
        # Preserve the raw last-record decision in the audit. SEC shares have an
        # explicit information date and a split basis compatible with stored Close.
        panel["share_outstanding_raw"] = panel["share_outstanding"]
        panel["shares_from_sec"] = usable_shares.to_numpy()
        panel["share_outstanding"] = known_shares.where(usable_shares, panel["share_outstanding"])
    original_columns = list(panel.columns)
    work = pd.concat([_stock_features(stock.reset_index(drop=True), config)
                      for _, stock in panel.groupby(["market", "ticker_id"], sort=True)], ignore_index=True)
    work["_eligible"] = (
        work[["open", "high", "low", "close", "adj_close"]].gt(0).all(axis=1)
        & work.high.ge(work.low) & work.high.ge(work.open) & work.high.ge(work.close)
        & work.low.le(work.open) & work.low.le(work.close) & work.volume.ge(0)
    )
    for flag, expected in (
        ("observed_row", True), ("duplicate_conflict", False), ("missing_session", False),
        ("price_valid", True), ("adj_close_valid", True), ("volume_valid", True),
        ("query_eligible", True),
    ):
        if flag in work:
            work["_eligible"] &= work[flag].astype("boolean").fillna(not expected).eq(expected)
    for feature in ALL_FEATURE_IDS:
        if feature not in work:
            work[feature] = np.nan

    if external.market_prices is not None:
        benchmark = _benchmark_returns(external.market_prices, ["market"], calendars, config.u06_horizon)
        work = work.merge(benchmark, on=["market", "date_id"], how="left", validate="many_to_one")
        work["C10"] = work.T02 - work._r5
        work["U06"] = work._stock_u06 - work._rh
        for _, stock in work.groupby(["market", "ticker_id"], sort=False):
            y, x = stock.T01, stock._r1
            paired = x.notna() & y.notna()
            x, y = x.where(paired), y.where(paired)
            mx, my = x.rolling(config.residual_window).mean(), y.rolling(config.residual_window).mean()
            beta = _ratio((x * y).rolling(config.residual_window).mean() - mx * my,
                          x.pow(2).rolling(config.residual_window).mean() - mx.pow(2), config.epsilon)
            alpha = my - beta * mx
            h = config.residual_horizon
            work.loc[stock.index, "U38"] = (
                y.rolling(h).sum() - h * alpha.shift(h) - beta.shift(h) * x.rolling(h).sum()
            )
    if external.sector_prices is not None and external.sector_membership is not None:
        work["sector_id"] = _pit_join(work, external.sector_membership, ["sector_id"])["sector_id"]
        benchmark = _benchmark_returns(external.sector_prices, ["market", "sector_id"], calendars, config.u07_horizon)
        sector = work[["market", "sector_id", "date_id"]].merge(
            benchmark, on=["market", "sector_id", "date_id"], how="left", validate="many_to_one"
        )
        work["U07"] = work._stock_u07 - sector._rh
    work["_earnings_yield"], work["_roe"] = np.nan, np.nan
    if external.financials is not None:
        financial = _pit_join(work, external.financials, ["eps_ttm", "net_income_ttm", "equity_current", "equity_previous"])
        financial = financial.apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
        work["_earnings_yield"] = _ratio(financial.eps_ttm, work.close.where(work.close.gt(0)), config.epsilon)
        equity = (financial.equity_current + financial.equity_previous) / 2
        equity = equity.where(financial.equity_current.gt(0) & financial.equity_previous.gt(0))
        work["_roe"] = _ratio(financial.net_income_ttm, equity.where(equity.gt(0)), config.epsilon)

    group_keys = [work.market, work.date_id]
    relative = {
        "C04": "T02", "C06": "T04", "C07": "T05", "C08": "T06", "C09": "T07",
        "U02": "T02", "U03": "T03", "U11": "_downvol", "U12": "T10", "U13": "_atr",
        "U15": "_vol_ratio", "U20": "_volume_trend", "U21": "_dv_trend", "U24": "_zero_return",
        "U26": "_ma_ratio", "U27": "_slope", "U28": "_rsi", "U30": "_bollinger",
        "U31": "_range_position", "U57": "_log_cap", "U59": "_earnings_yield", "U60": "_roe",
    }
    for target, source in relative.items():
        values = work[source].where(work._eligible)
        work[target] = values - values.groupby(group_keys).transform("median")
    values = work.T01.where(work._eligible)
    grouped = values.groupby(group_keys)
    work["G01"] = grouped.transform(lambda x: x.std(ddof=config.ddof))
    work["G02"] = values.gt(0).astype(float).where(values.notna()).groupby(group_keys).transform("mean")
    work["U41"] = grouped.transform("mean")
    work["U44"] = grouped.transform(lambda x: x.quantile(0.75) - x.quantile(0.25))
    work["U42"] = work[f"T{2 if config.u42_horizon == 5 else 3:02d}"].where(work._eligible).groupby(group_keys).transform("median")
    work["U46"] = work._above_ma.where(work._eligible).groupby(group_keys).transform("mean")
    work["U47"] = work.T04.where(work._eligible).groupby(group_keys).transform("median")
    dv = work._dv.where(work._eligible)
    work["U18"] = _ratio(dv, dv.groupby(group_keys).transform(lambda x: x.sum(min_count=1)), config.epsilon)
    work.loc[~work._eligible, list(ALL_FEATURE_IDS)] = np.nan
    work[list(ALL_FEATURE_IDS)] = work[list(ALL_FEATURE_IDS)].replace([np.inf, -np.inf], np.nan)
    return work[original_columns + list(ALL_FEATURE_IDS)].sort_values(KEYS).reset_index(drop=True)


class FeatureScaler:
    """Only C01/02/03/05; explicit train bounds, frozen market-specific statistics."""

    def __init__(self, config: FeatureConfig | None = None):
        self.config = config or FeatureConfig()
        self.statistics = {}
        self.train_start = self.train_end = None

    def fit(self, features: pd.DataFrame, train_start, train_end):
        start, end = pd.Timestamp(train_start), pd.Timestamp(train_end)
        if start > end:
            raise ValueError("train_start must not be after train_end")
        train = features.loc[features.date_id.between(start, end)]
        if train.empty:
            raise ValueError("No rows inside the training interval")
        self.statistics = {}
        groups = train.groupby("market") if self.config.scale_by_market else [("__all__", train)]
        for market, group in groups:
            stats = {}
            for target, source in SCALED_FEATURES.items():
                values = group[source].replace([np.inf, -np.inf], np.nan).dropna()
                if values.empty or len(values) <= self.config.ddof:
                    raise ValueError(f"No usable training values for {market}/{source}")
                stats[target] = {"mean": float(values.mean()), "std": float(values.std(ddof=self.config.ddof))}
            self.statistics[str(market)] = stats
        self.train_start, self.train_end = str(start.date()), str(end.date())
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        if not self.statistics:
            raise ValueError("Fit the scaler on training dates before transform")
        result = features.copy()
        for market, index in result.groupby("market").groups.items():
            key = str(market) if self.config.scale_by_market else "__all__"
            if key not in self.statistics:
                raise ValueError(f"No training statistics for market {market}")
            for target, source in SCALED_FEATURES.items():
                stats = self.statistics[key][target]
                result.loc[index, target] = (result.loc[index, source] - stats["mean"]) / (stats["std"] + self.config.epsilon)
        return result

    def save(self, path) -> None:
        if not self.statistics:
            raise ValueError("Cannot save an unfitted scaler")
        Path(path).write_text(json.dumps({"config": asdict(self.config), "train_start": self.train_start,
                                        "train_end": self.train_end, "statistics": self.statistics}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls(FeatureConfig(**state["config"]))
        scaler.statistics = state["statistics"]
        scaler.train_start, scaler.train_end = state["train_start"], state["train_end"]
        return scaler


def feature_coverage(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for market, group in features.groupby("market", sort=True):
        for feature in ALL_FEATURE_IDS:
            available = int(np.isfinite(group[feature].to_numpy(dtype=float)).sum())
            rows.append({"market": market, "feature_id": feature, "name": FEATURE_NAMES[feature],
                         "branch": "temporal" if feature.startswith("T") else "snapshot",
                         "valid_rows": available, "total_rows": len(group),
                         "coverage_pct": round(100 * available / len(group), 2),
                         "external_source": EXTERNAL_FEATURES.get(feature, "shares" if feature == "U57" else "")})
    return pd.DataFrame(rows)
