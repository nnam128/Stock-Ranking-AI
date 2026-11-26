from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.random_baseline import random_orders, simulate_rank_paths, path_metrics


@pytest.mark.parametrize("anchor", [0, 5, 10])
@pytest.mark.parametrize("cost_bps", [0., 5., 75.])
def test_random_batch_matches_reference_cashflows_netting_and_terminal_liquidation(anchor, cost_bps):
    rng = np.random.default_rng(21)
    prices = pd.DataFrame(100*np.exp(rng.normal(0, .04, (77, 8)).cumsum(axis=0)),
                          index=pd.bdate_range("2024-01-02", periods=77), columns=list("ABCDEFGH"))
    cfg = BacktestConfig(top_k=5, weighting="rank", rank_weight_decay=.5, max_position_weight=.35,
                         holding_period=20, rebalance_every=20, commission_bps=cost_bps, slippage_bps=cost_bps)
    orders = random_orders(3, 4, 8, 7, 2024)
    # Include repeated rankings so retained holdings have to be netted correctly.
    orders[0, 1:] = orders[0, :1]
    result = simulate_rank_paths(prices, orders, cfg, anchor)
    metrics = path_metrics(result, cfg)
    for trial in range(3):
        signals = {prices.index[i-1]: prices.columns[orders[trial, slot]].tolist()
                   for slot, i in enumerate(range(anchor+1, len(prices)-1, 20))}
        reference = run_backtest(prices, signals, cfg)
        np.testing.assert_allclose(result["nav"][trial], reference.daily.nav, rtol=1e-12, atol=1e-7)
        for key in metrics:
            assert metrics[key][trial] == pytest.approx(reference.metrics[key], abs=1e-7, rel=1e-10)


def test_random_streams_are_uniform_permutations_and_stable_when_path_count_changes():
    small = random_orders(5, 4, 20, 20261125, 2024)
    large = random_orders(8, 4, 20, 20261125, 2024)
    np.testing.assert_array_equal(small, large[:5])
    np.testing.assert_array_equal(np.sort(small, axis=2), np.broadcast_to(np.arange(20), small.shape))
    assert not np.array_equal(small[0], small[1])


def test_restricted_batch_rejects_unsupported_policy_and_missing_prices():
    prices = pd.DataFrame(100., index=pd.bdate_range("2024-01-02", periods=30), columns=list("ABC"))
    cfg = BacktestConfig(top_k=2, weighting="rank", holding_period=20, rebalance_every=20)
    orders = random_orders(2, 2, 3, 1, 2024)
    with pytest.raises(ValueError, match="H=R"):
        simulate_rank_paths(prices, orders, replace(cfg, rebalance_every=10))
    prices.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="complete positive"):
        simulate_rank_paths(prices, orders, cfg)
