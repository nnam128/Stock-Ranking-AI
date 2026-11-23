import math

import numpy as np
import pandas as pd
import pytest

from stock_ranking.evaluation import portfolio_metrics


def daily(values):
    return pd.DataFrame({"nav": values, "commission": 0.0, "slippage_cost": 0.0,
                         "turnover": 0.0, "stale_positions": 0})


def test_drawdown_includes_initial_capital_and_first_day_loss():
    result = portfolio_metrics(daily([90, 110, 88, 100]), 100, sessions_per_year=4)
    assert result["max_drawdown"] == pytest.approx(0.2)
    assert result["total_return"] == result["cagr"] == 0
    first_loss = portfolio_metrics(daily([80]), 100)
    assert first_loss["max_drawdown"] == pytest.approx(0.2)
    assert first_loss["sharpe"] is None


def test_returns_are_nav_ratios_and_risk_free_rate_is_annual():
    table = daily([110, 99, 108.9])
    table["commission"] = [1, 2, 3]
    table["slippage_cost"] = [0.5, 1, 1.5]
    table["turnover"] = [1, 2, 0]
    table["stale_positions"] = [0, 1, 2]
    result = portfolio_metrics(table, 100, sessions_per_year=3, risk_free_annual=0.03)
    returns = np.array([0.1, -0.1, 0.1])
    assert result["cagr"] == pytest.approx(0.089)
    assert result["annualized_volatility"] == pytest.approx(returns.std(ddof=1) * math.sqrt(3))
    assert result["sharpe"] == pytest.approx((returns.mean() - ((1.03)**(1/3)-1)) / returns.std(ddof=1) * math.sqrt(3))
    assert result["total_costs"] == 9
    assert result["total_turnover"] == result["annualized_turnover"] == 3
    assert result["stale_valuation_sessions"] == 2


def test_flat_cash_has_zero_returns_and_undefined_sharpe():
    result = portfolio_metrics(daily([100, 100, 100]), 100)
    assert result["sharpe"] is None
    assert result["max_drawdown"] == result["total_return"] == result["annualized_volatility"] == 0


@pytest.mark.parametrize("values", [[0], [-1], [float("nan")], [float("inf")]])
def test_invalid_nav_is_rejected(values):
    with pytest.raises(ValueError):
        portfolio_metrics(daily(values), 100)
