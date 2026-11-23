"""Net portfolio performance from daily NAV, including the initial cash anchor."""

import math

import numpy as np
import pandas as pd


def portfolio_metrics(
    daily: pd.DataFrame, initial_cash: float, *, sessions_per_year: int = 252,
    risk_free_annual: float = 0.0,
) -> dict[str, float | int | None]:
    """Turnover is two-sided reference notional / pre-trade open NAV.

    Thus investing all cash has turnover near 1 and completely replacing a
    portfolio has turnover near 2. CAGR uses observed US valuation sessions;
    Sharpe uses sample daily-return volatility and an annual risk-free rate.
    """
    if type(sessions_per_year) is not int or sessions_per_year <= 0:
        raise ValueError("sessions_per_year must be a positive integer")
    if (isinstance(initial_cash, bool) or not math.isfinite(initial_cash)
            or initial_cash <= 0 or not math.isfinite(risk_free_annual) or risk_free_annual <= -1):
        raise ValueError("initial_cash and risk_free_annual are invalid")
    required = {"nav", "commission", "slippage_cost", "turnover", "stale_positions"}
    if daily.empty or required - set(daily.columns):
        raise ValueError("daily NAV and accounting columns are required")
    values = daily[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (daily.nav <= 0).any():
        raise ValueError("portfolio values must be finite and NAV must be positive")
    if (daily[["commission", "slippage_cost", "turnover", "stale_positions"]] < 0).any().any():
        raise ValueError("costs, turnover and stale-position counts must be nonnegative")
    nav = daily.nav.to_numpy(dtype=float)
    anchored = np.r_[initial_cash, nav]
    returns = anchored[1:] / anchored[:-1] - 1
    sigma = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    rf_daily = math.expm1(math.log1p(risk_free_annual) / sessions_per_year)
    sharpe = float((returns.mean() - rf_daily) / sigma * math.sqrt(sessions_per_year)) if sigma > 1e-15 else None
    return {
        "sessions": len(nav), "initial_nav": float(initial_cash), "final_nav": float(nav[-1]),
        "total_return": float(nav[-1] / initial_cash - 1),
        "cagr": float(math.expm1(math.log(nav[-1] / initial_cash) * sessions_per_year / len(nav))),
        "annualized_volatility": sigma * math.sqrt(sessions_per_year), "sharpe": sharpe,
        "max_drawdown": float(np.max(1 - anchored / np.maximum.accumulate(anchored))),
        "total_turnover": float(daily.turnover.sum()),
        "annualized_turnover": float(daily.turnover.sum() * sessions_per_year / len(nav)),
        "total_commission": float(daily.commission.sum()),
        "total_slippage_cost": float(daily.slippage_cost.sum()),
        "total_costs": float(daily.commission.sum() + daily.slippage_cost.sum()),
        "stale_valuation_sessions": int((daily.stale_positions > 0).sum()),
    }
