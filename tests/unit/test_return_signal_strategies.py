from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_ranking.inference.ensemble import ReturnSignalConfig, build_return_signals
from stock_ranking.backtesting import BacktestConfig, run_backtest


def examples():
    dates = pd.bdate_range("2021-10-01", periods=90)
    history = pd.DataFrame(100*np.exp(np.arange(90)[:, None]*np.array([.01, .002, -.003])),
                           index=dates, columns=list("ABC"))
    first = pd.DataFrame([{"signal_date": date.date().isoformat(), "ticker": ticker,
                           "predicted_return_log_h": value}
        for date in dates[65:67] for ticker, value in zip("ABC", [.1, .2, .3])])
    second = first.copy()
    second["predicted_return_log_h"] = [.3, .2, .1]*2
    return {"seed7": first, "seed42": second.iloc[::-1]}, history


@pytest.mark.parametrize("method", ["mean", "rank_mean"])
def test_ensemble_aligns_date_and_ticker_keys_and_has_deterministic_ties(method):
    frames, _ = examples()
    result = build_return_signals(frames, ReturnSignalConfig(method=method, members=("seed7", "seed42")))
    assert result.ticker.tolist() == list("ABC")*2
    assert result.final_rank.tolist() == [1, 2, 3]*2
    assert result.model_predicted_return_log_h.tolist() == pytest.approx([.2]*6)
    bad = {**frames, "seed42": frames["seed42"].iloc[:-1]}
    with pytest.raises(ValueError, match="identical dates"):
        build_return_signals(bad, ReturnSignalConfig(method=method, members=("seed7", "seed42")))


@pytest.mark.parametrize("weight,expected", [(0., list("ABC")), (1., list("CBA"))])
def test_model_momentum_endpoints_use_only_the_intended_ranking(weight, expected):
    frames, history = examples()
    cfg = ReturnSignalConfig(method="momentum_blend", members=("seed7",), model_weight=weight)
    result = build_return_signals(frames, cfg, price_history=history)
    assert result.ticker.tolist() == expected*2
    assert (pd.to_datetime(result.momentum_start_date) < pd.to_datetime(result.information_date)).all()
    values = result.set_index("ticker").loc["A", "momentum_log_return"]
    assert values.tolist() == pytest.approx([.6, .6])


def test_future_predictions_or_prices_cannot_change_a_past_signal():
    frames, history = examples()
    cfg = ReturnSignalConfig(method="momentum_blend", members=("seed7",))
    before = {name: frame.copy() for name, frame in frames.items()}
    initial = build_return_signals(frames, cfg, price_history=history)
    changed = {name: frame.copy() for name, frame in frames.items()}
    boundary = history.index[66]
    changed["seed7"].loc[changed["seed7"].signal_date.ge(str(boundary.date())), "predicted_return_log_h"] *= -1000
    later_history = history.copy()
    later_history.loc[boundary:, "A"] *= 20
    future = build_return_signals(changed, cfg, price_history=later_history)
    pd.testing.assert_frame_equal(initial.loc[initial.signal_date.lt(str(boundary.date()))],
                                  future.loc[future.signal_date.lt(str(boundary.date()))])
    for name in frames:
        pd.testing.assert_frame_equal(frames[name], before[name])


def test_momentum_control_does_not_use_model_values_and_missing_history_fails():
    frames, history = examples()
    cfg = ReturnSignalConfig(method="momentum", members=())
    result = build_return_signals(frames, cfg, price_history=history)
    assert result.ticker.tolist() == list("ABC")*2
    assert result.model_predicted_return_log_h.isna().all()
    with pytest.raises(ValueError, match="incomplete"):
        build_return_signals(frames, cfg, price_history=history.iloc[60:])
    duplicate = {**frames, "seed7": pd.concat([frames["seed7"], frames["seed7"].iloc[:1]])}
    with pytest.raises(ValueError, match="unique"):
        build_return_signals(duplicate, replace(cfg, method="single", members=("seed7",)))


def test_market_trend_filter_changes_permission_without_changing_model_order():
    frames, history = examples()
    cfg = ReturnSignalConfig(method="single", members=("seed42",), trend_filter=True)
    initial = build_return_signals(frames, cfg, price_history=history)
    declining = 10000/history
    blocked = build_return_signals(frames, cfg, price_history=declining)
    assert initial.trade_allowed.all() and not blocked.trade_allowed.any()
    assert initial.ticker.tolist() == blocked.ticker.tolist()
    assert initial.strategy_score.tolist() == blocked.strategy_score.tolist()


def test_blocked_initial_signal_does_not_move_the_rebalance_calendar():
    path = Path(__file__).resolve().parents[2] / "scripts/search_top5_strategies.py"
    spec = importlib.util.spec_from_file_location("search_top5_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dates = pd.bdate_range("2023-01-03", periods=6)
    frame = pd.DataFrame({"signal_date": dates[:-1].strftime("%Y-%m-%d"), "ticker": "A",
                          "final_rank": 1, "trade_allowed": [False, True, True, True, True]})
    signals = module.rankings_from_frame(frame)
    assert dates[0] in signals and signals[dates[0]] == []
    prices = pd.DataFrame({"A": [100.]*6}, index=dates)
    result = run_backtest(prices, signals, BacktestConfig(top_k=1, holding_period=2, rebalance_every=2))
    assert result.trades.iloc[0].date == dates[3]


@pytest.mark.parametrize("options", [{"method": "unknown"}, {"method": "mean"}, {"momentum_lookback": 0},
                                     {"model_weight": float("nan")}, {"model_weight": True}])
def test_invalid_signal_configs_fail(options):
    with pytest.raises(ValueError):
        ReturnSignalConfig(**options)
