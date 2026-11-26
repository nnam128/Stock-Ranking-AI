from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.metrics import annual_metrics


def test_annual_attribution_includes_first_session_loss_and_excludes_previous_year_costs():
    daily = pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-12-31", "2025-01-02"]),
        "nav": [100., 90., 99., 108.9, 98.01], "commission": [9., 1., 2., 3., 4.],
        "slippage": [8., .1, .2, .3, .4], "turnover": [0., .1, .2, .3, .4], "exposure": [0., 1., 1., 1., .5]})
    trades = pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02", "2025-01-02"])})
    table = annual_metrics(SimpleNamespace(daily=daily, trades=trades), BacktestConfig(initial_cash=100.)).set_index("year")
    assert table.loc[2024, "initial_cash"] == 100.
    assert table.loc[2024, "total_return"] == pytest.approx(.089)
    assert table.loc[2025, "total_return"] == pytest.approx(-.1)
    assert table.loc[2024, "max_drawdown"] == pytest.approx(.1)
    assert table.loc[2025, "max_drawdown"] == pytest.approx(.1)
    assert table.loc[2024, "total_commission"] == 6.
    assert table.loc[2024, "total_slippage"] == pytest.approx(.6)
    assert table.loc[2024, "sessions"] == table.loc[2024, "return_observations"] == 3
    assert table.loc[2024, "filled_orders"] == 1
    assert table.loc[2024, "average_exposure"] == 1.
    assert np.prod(1+table.total_return)-1 == pytest.approx(98.01/100-1)


def test_yearly_statistics_preserve_cross_year_cohort_and_reconcile_full_run():
    dates = pd.to_datetime(["2023-12-27", "2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
    prices = pd.DataFrame({"A": [100., 101., 105., 99., 107., 110., 109., 115.]}, index=dates)
    cfg = BacktestConfig(initial_cash=1000., top_k=1, holding_period=4, rebalance_every=4)
    result = run_backtest(prices, {date: ["A"] for date in dates}, cfg)
    cohort = result.cohorts.iloc[0]
    assert cohort.entry_date.year == 2023 and cohort.exit_date.year == 2024
    original = result.daily.copy()
    table = annual_metrics(result, cfg)
    assert np.prod(1+table.total_return)-1 == pytest.approx(result.metrics["total_return"])
    assert table.total_cost.sum() == pytest.approx(result.metrics["total_cost"])
    assert table.filled_orders.sum() == len(result.trades)
    assert table.iloc[1].initial_cash == result.daily.loc[result.daily.date.eq("2023-12-29"), "nav"].iloc[0]
    pd.testing.assert_frame_equal(result.daily, original)
