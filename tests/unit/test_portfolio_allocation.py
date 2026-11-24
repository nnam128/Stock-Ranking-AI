from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.allocation import allocation_weights, select_tickers


def test_buffer_retains_only_previously_held_names_inside_the_exit_band():
    assert select_tickers(["C", "A", "B", "D"], {"A", "B"}, 2, 3) == ("A", "B")
    assert select_tickers(["C", "D", "A", "B"], {"A", "B"}, 2, 3) == ("A", "C")
    dates = pd.bdate_range("2023-01-03", periods=5)
    prices = pd.DataFrame(100., index=dates, columns=list("ABC"))
    signals = {dates[0]: ["A", "B", "C"], dates[1]: ["C", "A", "B"], dates[2]: ["C", "A", "B"]}
    cfg = BacktestConfig(initial_cash=1000., top_k=2, holding_period=1, rebalance_every=1)
    base = run_backtest(prices, signals, cfg)
    buffered = run_backtest(prices, signals, replace(cfg, rank_buffer=3))
    assert len(buffered.trades) < len(base.trades)
    assert buffered.metrics["total_cost"] < base.metrics["total_cost"]
    assert buffered.metrics["ending_nav"] > base.metrics["ending_nav"]


def histories():
    rng = np.random.default_rng(42)
    innovations = rng.normal(size=(100, 3))
    returns = innovations*np.array([.005, .015, .025])
    return pd.DataFrame(100*np.cumprod(1+returns, axis=0),
                        index=pd.bdate_range("2022-09-01", periods=100), columns=list("ABC"))


@pytest.mark.parametrize("policy", ["inverse_volatility", "minimum_variance"])
def test_risk_allocations_are_long_only_capped_and_use_full_history(policy):
    prices = histories()
    cfg = BacktestConfig(top_k=3, weighting=policy, risk_lookback=60, max_position_weight=.5)
    weights, applied, observations = allocation_weights(prices, tuple("ABC"), cfg)
    w = np.array(list(weights.values()))
    assert applied == policy and observations == 60
    assert w.sum() == pytest.approx(1.)
    assert w.min() >= 0 and w.max() <= .5+1e-12
    if policy == "minimum_variance":
        covariance = prices.tail(61).pct_change(fill_method=None).iloc[1:].cov().to_numpy()
        covariance = .5*covariance+.5*np.diag(np.diag(covariance))
        equal = np.ones(3)/3
        assert w@covariance@w <= equal@covariance@equal+1e-12
    fallback, reason, observations = allocation_weights(prices.iloc[:10], tuple("ABC"), cfg)
    assert reason == "equal_fallback_insufficient_history"
    assert list(fallback.values()) == pytest.approx([1/3]*3)


def test_future_price_changes_do_not_change_past_risk_weights_or_trades():
    prices = histories()
    signals = {date: list("ABC") for date in prices.index[60:]}
    cfg = BacktestConfig(top_k=3, holding_period=5, rebalance_every=5,
        weighting="minimum_variance", risk_lookback=40, max_position_weight=.5)
    base = run_backtest(prices, signals, cfg)
    changed = prices.copy()
    changed.iloc[85:, 0] *= 2
    future = run_backtest(changed, signals, cfg)
    boundary = prices.index[85]
    pd.testing.assert_frame_equal(base.daily.loc[base.daily.date < boundary], future.daily.loc[future.daily.date < boundary])
    pd.testing.assert_frame_equal(base.trades.loc[base.trades.date < boundary], future.trades.loc[future.trades.date < boundary])
    for _, cohort in base.cohorts.iterrows():
        assert cohort.risk_asof < cohort.entry_date
        assert cohort.risk_observations == 40
        assert sum(json.loads(cohort.target_weights).values()) == pytest.approx(1.)


def test_rank_weighting_is_capped_and_does_not_require_or_read_price_history():
    cfg = BacktestConfig(top_k=5, weighting="rank", max_position_weight=.3, rank_weight_decay=.75)
    weights, policy, observations = allocation_weights(None, tuple("ABCDE"), cfg)
    values = list(weights.values())
    assert policy == "rank" and observations == 0
    assert sum(values) == pytest.approx(1.) and max(values) <= .3
    assert all(left >= right for left, right in zip(values[:-1], values[1:]))
    equal, _, _ = allocation_weights(None, tuple("ABCDE"), replace(cfg, rank_weight_decay=1.))
    assert list(equal.values()) == pytest.approx([.2]*5)


def test_rank_weights_follow_signal_rank_after_buffer_retention():
    dates = pd.bdate_range("2023-01-03", periods=5)
    prices = pd.DataFrame(100., index=dates, columns=list("ABCD"))
    signals = {dates[0]: list("ABCD"), dates[1]: list("CDAB"), dates[2]: list("CDAB")}
    cfg = BacktestConfig(top_k=2, holding_period=1, rebalance_every=1, rank_buffer=3,
                         weighting="rank", rank_weight_decay=.5, max_position_weight=.75)
    result = run_backtest(prices, signals, cfg)
    second = json.loads(result.cohorts.iloc[1].target_weights)
    assert set(second) == {"A", "C"}
    assert second["C"] > second["A"]  # Retained rank-3 A must not receive more than new rank-1 C.


@pytest.mark.parametrize("options", [{"rank_buffer": 4}, {"weighting": "unknown"},
    {"risk_lookback": 1}, {"covariance_shrinkage": 2},
    {"rank_weight_decay": 0}, {"rank_weight_decay": True},
    {"weighting": "inverse_volatility", "max_position_weight": .1}])
def test_invalid_policies_fail(options):
    with pytest.raises(ValueError):
        BacktestConfig(top_k=5, **options)
