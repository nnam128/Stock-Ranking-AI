from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.metrics import portfolio_metrics
from stock_ranking.data import adjusted_open_prices, forward_targets


def panel(values):
    return pd.DataFrame(values, index=pd.bdate_range("2023-01-03", periods=len(next(iter(values.values())))))


def config():
    return BacktestConfig(initial_cash=1000., top_k=1, holding_period=1, rebalance_every=1,
                          commission_bps=0., slippage_bps=0.)


def test_next_open_execution_and_real_nav_compound_instead_of_summing_labels():
    prices = panel({"A": [1., 100., 110., 121.], "B": [1., 100., 90., 81.]})
    signals = {date: ["A", "B"] for date in prices.index}
    result = run_backtest(prices, signals, config())
    assert result.trades.iloc[0].date == prices.index[1]
    assert result.trades.iloc[0].mid_price == 100.
    assert result.trades.iloc[0].shares == pytest.approx(10.)
    assert result.daily.nav.tolist() == pytest.approx([1000., 1000., 1100., 1210.])
    assert result.metrics["total_return"] == pytest.approx(.21)
    assert len(result.trades) == 2  # Retained shares are netted across cohort rolls.


def test_fees_slippage_and_cash_flows_reconcile_to_analytic_round_trip():
    prices = panel({"A": [100., 100., 100.]})
    cfg = replace(config(), commission_bps=100., slippage_bps=200.)
    result = run_backtest(prices, {prices.index[0]: ["A"]}, cfg)
    expected = 1000*(1-.02)*(1-.01)/((1+.02)*(1+.01))
    assert result.daily.nav.iloc[-1] == pytest.approx(expected)
    assert result.metrics["total_cost"] == pytest.approx(1000-expected)
    assert result.trades.fill_price.tolist() == [102., 98.]
    assert result.daily.cash.min() >= 0
    assert result.daily.nav.iloc[-1] == pytest.approx(1000+result.trades.cash_flow.sum())


def test_unchanged_equal_weight_holdings_do_not_pay_repeated_round_trip_costs():
    prices = panel({"A": [100.]*8})
    cfg = replace(config(), commission_bps=10., slippage_bps=10.)
    result = run_backtest(prices, {date: ["A"] for date in prices.index}, cfg)
    assert len(result.trades) == 2
    assert result.metrics["total_return"] == pytest.approx((.999*.999)/(1.001*1.001)-1)


def test_overlapping_cohorts_share_capital_without_leverage_or_future_price_selection():
    prices = panel({"A": [100.]*12})
    signals = {date: ["A"] for date in prices.index}
    cfg = replace(config(), holding_period=4)
    result = run_backtest(prices, signals, cfg)
    assert result.daily.active_cohorts.max() == 4
    assert result.daily.exposure.max() <= 1.+1e-12
    assert result.daily.cash.min() >= 0
    assert result.daily.nav.tolist() == pytest.approx([1000.]*12)
    assert result.cohorts.terminal_exit.any()
    changed = prices.copy()
    changed.iloc[-1, 0] = 500.
    future = run_backtest(changed, signals, cfg)
    pd.testing.assert_frame_equal(result.daily.iloc[:-1], future.daily.iloc[:-1])
    pd.testing.assert_frame_equal(result.trades.loc[result.trades.date < prices.index[-1]],
                                  future.trades.loc[future.trades.date < prices.index[-1]])


def test_missing_entry_does_not_promote_a_lower_ranked_stock_using_future_availability():
    prices = panel({"A": [100., np.nan, 110., 120.], "B": [100., 100., 110., 120.]})
    result = run_backtest(prices, {prices.index[0]: ["A", "B"]}, config())
    assert result.trades.empty
    assert result.daily.nav.eq(1000.).all()
    assert "unfilled_entry_missing_price" in set(result.events.reason)


def test_overlapping_cohorts_reconcile_nav_and_orders_with_moving_prices_and_costs():
    rng = np.random.default_rng(42)
    prices = panel({ticker: 100*np.exp(np.cumsum(rng.normal(0, .03, 60))) for ticker in "ABC"})
    signals = {date: list(rng.permutation(list("ABC"))) for date in prices.index}
    cfg = replace(config(), top_k=2, holding_period=7, rebalance_every=2,
                  commission_bps=5., slippage_bps=10.)
    result = run_backtest(prices, signals, cfg)
    assert result.daily.active_cohorts.max() == 4
    assert result.daily.cash.min() >= 0
    assert result.daily.exposure.max() <= 1+1e-12
    assert result.daily.nav.iloc[-1] == pytest.approx(cfg.initial_cash+result.trades.cash_flow.sum())
    assert result.daily.market_value.iloc[-1] == 0
    market = result.positions.groupby("date").market_value.sum().reindex(prices.index, fill_value=0)
    np.testing.assert_allclose(result.daily.nav, result.daily.cash+market.to_numpy())


def test_missing_held_price_fails_instead_of_filling_from_a_future_quote():
    prices = panel({"A": [100., 100., np.nan, 110.]})
    with pytest.raises(ValueError, match="held stock.*missing price"):
        run_backtest(prices, {prices.index[0]: ["A"]}, replace(config(), holding_period=2))


def test_complete_horizon_policy_skips_partial_final_positions():
    prices = panel({"A": [100.]*5})
    result = run_backtest(prices, {prices.index[0]: ["A"]},
                          replace(config(), holding_period=4, terminal_policy="complete_horizon"))
    assert result.trades.empty
    assert "incomplete_holding_horizon" in set(result.events.reason)


def test_metrics_use_daily_nav_drawdown_and_defined_variance():
    daily = pd.DataFrame({"nav": [1000., 1100., 990., 1089.], "commission": 0., "slippage": 0.,
                          "turnover": 0., "exposure": 1.})
    metric = portfolio_metrics(daily, pd.DataFrame(), config())
    assert metric["max_drawdown"] == pytest.approx(.1)
    assert metric["annualized_sharpe"] == pytest.approx(np.sqrt(252)*np.mean([.1, -.1, .1])/np.std([.1, -.1, .1], ddof=1))
    daily["nav"] = 1000.
    assert portfolio_metrics(daily, pd.DataFrame(), config())["annualized_sharpe"] is None


def test_adjusted_open_proxy_matches_labels_and_has_no_artificial_split_profit():
    dates = pd.bdate_range("2023-01-03", periods=4)
    raw = pd.DataFrame({"date_id": dates, "ticker_id": "A", "open": [100., 100., 50., 50.],
                        "close": [100., 100., 50., 50.], "adj_close": [50.]*4})
    prices = adjusted_open_prices(raw, dates, ("A",))
    assert prices.A.tolist() == [50.]*4
    labels = forward_targets(raw, dates, ("A",), horizon=2)
    assert labels.return_log_h.iloc[0] == pytest.approx(0.)
    result = run_backtest(prices, {date: ["A"] for date in dates}, config())
    assert result.metrics["total_return"] == pytest.approx(0.)


@pytest.mark.parametrize("options", [{"top_k": True}, {"holding_period": 0}, {"rebalance_every": -1},
                                     {"commission_bps": -1}, {"slippage_bps": float("nan")},
                                     {"initial_cash": 0}, {"terminal_policy": "unknown"}])
def test_invalid_backtest_settings_fail(options):
    with pytest.raises(ValueError):
        BacktestConfig(**options)
