"""Metrics from actual daily portfolio NAV, never overlapping label returns."""

import math

import numpy as np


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
