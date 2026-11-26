"""Metrics from actual daily portfolio NAV, never overlapping label returns."""

import math

import numpy as np
import pandas as pd
from dataclasses import replace


def portfolio_metrics(daily, trades, config):
    returns = daily.nav.pct_change().iloc[1:].to_numpy()
    periods = len(returns)
    ending = float(daily.nav.iloc[-1])
    total = ending/config.initial_cash-1
    annual_volatility = sharpe = cagr = None
    if periods:
        cagr = float((ending/config.initial_cash)**(config.sessions_per_year/periods)-1)
    if periods > 1:
        std = float(np.std(returns, ddof=1))
        annual_volatility = std*math.sqrt(config.sessions_per_year)
        if std > 0:
            rf = math.expm1(math.log1p(config.annual_risk_free_rate)/config.sessions_per_year)
            sharpe = float((returns.mean()-rf)/std*math.sqrt(config.sessions_per_year))
    return {
        "initial_cash": config.initial_cash, "ending_nav": ending, "total_return": total,
        "cagr": cagr, "annualized_volatility": annual_volatility, "annualized_sharpe": sharpe,
        "max_drawdown": float((1-daily.nav/daily.nav.cummax()).max()),
        "total_commission": float(daily.commission.sum()), "total_slippage": float(daily.slippage.sum()),
        "total_cost": float(daily.commission.sum()+daily.slippage.sum()),
        "total_two_sided_turnover": float(daily.turnover.sum()),
        "annualized_two_sided_turnover": float(daily.turnover.sum()*config.sessions_per_year/periods) if periods else None,
        "average_exposure": float(daily.exposure.mean()), "filled_orders": len(trades),
        "sessions": len(daily), "return_observations": periods,
    }


def annual_metrics(result, config):
    """Attribute one continuous NAV path to years without resetting holdings.

    The previous year's closing NAV is the next year's capital base and high
    watermark at inception. This includes the first session's return and costs.
    No terminal liquidation or new execution is introduced at year boundaries.
    """
    daily = result.daily.copy()
    daily["date"] = pd.to_datetime(daily.date)
    trades = result.trades.copy()
    trades["date"] = pd.to_datetime(trades.date)
    rows = []
    for year in sorted(daily.date.dt.year.unique()):
        positions = np.flatnonzero(daily.date.dt.year.eq(year))
        period = daily.iloc[positions].copy()
        base = config.initial_cash
        if positions[0]:
            previous = daily.iloc[[positions[0]-1]].copy()
            base = float(previous.nav.iloc[0])
            previous.loc[:, ["commission", "slippage", "turnover"]] = 0.
            window = pd.concat([previous, period], ignore_index=True)
        else:
            window = period
        orders = trades.loc[trades.date.dt.year.eq(year)]
        metrics = portfolio_metrics(window, orders, replace(config, initial_cash=base))
        metrics.update(sessions=len(period), average_exposure=float(period.exposure.mean()))
        rows.append({"year": int(year), "start": period.date.iloc[0].date().isoformat(),
                     "end": period.date.iloc[-1].date().isoformat(), **metrics})
    return pd.DataFrame(rows)
