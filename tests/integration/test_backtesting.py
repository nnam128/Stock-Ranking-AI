from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, BacktestEngine, rankings_to_frame, run_benchmark
from stock_ranking.inference import QueryRanking, RankedPrediction


def query(date, names=("A", "B", "C"), *, status="ok"):
    items = tuple(RankedPrediction(name, None, None, None, None, None, None, None,
                                  float(rank), rank, None) for rank, name in enumerate(names, 1))
    return QueryRanking(str(date.date()), 5, 2, len(names), status, items if status == "ok" else ())


@pytest.fixture
def market():
    # Explicit synthetic sessions, with 21 historical sessions and 11 valuation dates.
    dates = pd.bdate_range("2024-01-02", periods=33)
    prices = pd.DataFrame([{"market": "US", "date_id": date, "ticker_id": ticker,
                            "adj_open": 100.0, "adj_close": 100.0}
                           for date in dates for ticker in ("A", "B", "C")])
    config = BacktestConfig(initial_cash=1000, top_k=2, min_candidates=3,
                            start_date=str(dates[21].date()), end_date=str(dates[31].date()),
                            commission_rate=0, slippage_rate=0)
    rankings = (query(dates[20]), query(dates[25]))
    return dates, prices, config, rankings


def test_five_session_timing_fractional_weights_and_no_reopening_unchanged_book(market):
    dates, prices, config, rankings = market
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert len(result.daily) == 11
    assert result.trades.date_id.tolist() == [dates[21], dates[21], dates[31], dates[31]]
    assert result.trades.side.tolist() == ["buy", "buy", "sell", "sell"]
    assert result.trades.quantity.tolist() == pytest.approx([5, 5, 5, 5])
    assert result.trades.iloc[0].signal_date == dates[20]
    assert result.metrics["total_return"] == 0
    assert result.metrics["ending_position_count"] == 0
    assert result.metrics["total_turnover"] == pytest.approx(2)
    np.testing.assert_allclose(result.daily.nav, result.daily.cash + result.daily.holdings_value)
    assert result.positions.query("date_id == @dates[21]").weight.tolist() == pytest.approx([0.5, 0.5])


def test_commission_slippage_and_terminal_liquidation_match_hand_calculation(market):
    dates, prices, config, rankings = market
    config = replace(config, commission_rate=0.001, slippage_rate=0.0005)
    result = BacktestEngine(config).run(rankings, prices, dates)
    expected_after_buy = 1000 / ((1 + 0.0005) * (1 + 0.001))
    expected_final = expected_after_buy * (1 - 0.0005) * (1 - 0.001)
    assert result.daily.iloc[0].nav == pytest.approx(expected_after_buy)
    assert result.daily.iloc[-1].nav == pytest.approx(expected_final)
    assert result.metrics["total_costs"] == pytest.approx(1000 - expected_final)
    assert (result.daily.cash >= 0).all()
    assert len(result.trades) == 4
    np.testing.assert_allclose(result.trades.commission, result.trades.notional * 0.001)
    np.testing.assert_allclose(result.trades.slippage_cost, result.trades.reference_notional * 0.0005)


def test_rebalance_only_trades_weight_drift_instead_of_selling_and_rebuying_all(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "A") & (prices.date_id >= dates[26]), ["adj_open", "adj_close"]] = 200
    result = BacktestEngine(config).run(rankings, prices, dates)
    trades = result.trades[result.trades.date_id == dates[26]]
    assert trades.ticker_id.tolist() == ["A", "B"]
    assert trades.side.tolist() == ["sell", "buy"]
    assert trades.quantity.tolist() == pytest.approx([1.25, 2.5])
    assert result.daily.iloc[-1].nav == pytest.approx(1500)


def test_missing_buy_open_keeps_cash_without_selecting_rank_three(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "A") & (prices.date_id == dates[21]), "adj_open"] = np.nan
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert result.daily.iloc[0].cash == pytest.approx(500)
    assert result.trades[result.trades.date_id == dates[21]].ticker_id.tolist() == ["B"]
    assert "C" not in set(result.trades.ticker_id)
    assert not result.trades[(result.trades.ticker_id == "A") & (result.trades.date_id < dates[26])].shape[0]
    assert "unfilled_buy" in set(result.events.kind)


def test_unavailable_sell_reserves_capital_and_is_retried_without_leverage(market):
    dates, prices, config, rankings = market
    rankings = (rankings[0], query(dates[25], ("A", "C", "B")))
    prices.loc[(prices.ticker_id == "B") & (prices.date_id == dates[26]), "adj_open"] = np.nan
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert (result.daily.cash >= 0).all()
    assert result.daily[result.daily.date_id == dates[26]].iloc[0].holdings_value == pytest.approx(1000)
    deferred = result.trades[result.trades.reason == "deferred_exit"]
    assert deferred.ticker_id.tolist() == ["B"] and deferred.date_id.tolist() == [dates[27]]
    assert result.daily[result.daily.date_id == dates[27]].iloc[0].cash == pytest.approx(500)
    assert result.daily.iloc[-1].nav == pytest.approx(1000)


def test_stale_marks_are_flagged_and_daily_drawdown_is_measured(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "A") & (prices.date_id == dates[23]), "adj_close"] = 50
    prices.loc[(prices.ticker_id == "A") & (prices.date_id == dates[24]), ["adj_open", "adj_close"]] = np.nan
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert result.metrics["max_drawdown"] == pytest.approx(0.25)
    assert result.daily[result.daily.date_id == dates[24]].iloc[0].nav == pytest.approx(750)
    assert result.metrics["stale_valuation_sessions"] == 1
    assert result.positions[(result.positions.date_id == dates[24]) & (result.positions.ticker_id == "A")].iloc[0].stale


def test_terminal_missing_open_does_not_fabricate_a_sale_or_zero_value(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "A") & (prices.date_id == dates[31]), "adj_open"] = np.nan
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert result.metrics["ending_position_count"] == 1
    assert result.daily.iloc[-1].cash == result.daily.iloc[-1].holdings_value == pytest.approx(500)
    assert result.daily.iloc[-1].nav == pytest.approx(1000)


def test_future_prices_do_not_change_selection_and_missing_future_history_is_not_screened(market):
    dates, prices, config, rankings = market
    reference = BacktestEngine(config).run(rankings, prices, dates)
    prices.loc[(prices.ticker_id == "A") & (prices.date_id > dates[21]), ["adj_open", "adj_close"]] = np.nan
    prices.loc[(prices.ticker_id == "C") & (prices.date_id > dates[21]), ["adj_open", "adj_close"]] = 100000
    changed = BacktestEngine(config).run(rankings, prices, dates)
    pd.testing.assert_frame_equal(reference.trades.iloc[:2].reset_index(drop=True), changed.trades.iloc[:2].reset_index(drop=True))
    assert changed.metrics["ending_position_count"] == 1
    assert changed.metrics["stale_valuation_sessions"] > 0


def test_missing_scheduled_signal_exits_to_cash_and_incomplete_tail_is_not_opened(market):
    dates, prices, config, rankings = market
    config = replace(config, end_date=str(dates[32].date()))
    result = BacktestEngine(config).run(rankings[:1], prices, dates)
    sells = result.trades[result.trades.side == "sell"]
    assert sells.date_id.tolist() == [dates[26], dates[26]]
    assert result.daily.iloc[-1].cash == pytest.approx(1000)
    assert result.daily.iloc[-1].position_count == 0
    assert "missing_signal" in set(result.events.kind)


def test_explicit_insufficient_query_produces_cash_without_trading(market):
    dates, prices, config, rankings = market
    result = BacktestEngine(config).run((query(dates[20], status="insufficient_candidates"),), prices, dates)
    assert result.trades.empty
    assert result.metrics["total_return"] == 0
    assert "insufficient_candidates" in set(result.events.kind)


def test_three_strategies_share_calendar_costs_and_candidate_universe(market):
    dates, prices, config, rankings = market
    results = run_benchmark(iter(rankings), prices, iter(dates), config)
    assert set(results) == {"ranking", "momentum", "equal_weight"}
    assert set(results["equal_weight"].trades.ticker_id) == {"A", "B", "C"}
    for result in results.values():
        assert result.metrics["total_return"] == 0
        assert result.daily.date_id.tolist() == dates[21:32].tolist()


def test_momentum_uses_only_history_and_rejects_missing_history_instead_of_changing_universe(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "C") & (prices.date_id == dates[0]), "adj_close"] = np.nan
    # The first momentum window starts at date 0; no candidate may silently disappear.
    with pytest.raises(ValueError, match="momentum history incomplete"):
        BacktestEngine(config).run(rankings, prices, dates, strategy="momentum")


def test_raw_prices_can_be_converted_to_consistent_adjusted_open(market):
    dates, prices, config, rankings = market
    reference = BacktestEngine(config).run(rankings, prices, dates)
    prices = prices.drop(columns="adj_open").assign(open=200.0, close=200.0)
    result = BacktestEngine(config).run(rankings, prices, dates)
    pd.testing.assert_frame_equal(reference.daily, result.daily)


def test_missing_whole_session_is_not_removed_from_holding_period(market):
    dates, prices, config, rankings = market
    prices = prices[prices.date_id != dates[23]]
    result = BacktestEngine(config).run(rankings, prices, dates)
    missing_day = result.daily[result.daily.date_id == dates[23]].iloc[0]
    assert missing_day.stale_positions == 2
    assert result.daily.date_id.tolist() == dates[21:32].tolist()
    assert result.trades[result.trades.side == "sell"].date_id.tolist() == [dates[31], dates[31]]


def test_momentum_selection_does_not_read_the_execution_day_or_later_closes(market):
    dates, prices, config, rankings = market
    prices.loc[(prices.ticker_id == "C") & (prices.date_id <= dates[20]), "adj_close"] = np.linspace(50, 100, 21)
    reference = BacktestEngine(config).run(rankings, prices, dates, strategy="momentum")
    assert set(reference.trades.iloc[:2].ticker_id) == {"A", "C"}
    prices.loc[(prices.ticker_id == "B") & (prices.date_id >= dates[21]), "adj_close"] = 100000
    changed = BacktestEngine(config).run(rankings, prices, dates, strategy="momentum")
    pd.testing.assert_frame_equal(reference.trades.iloc[:2], changed.trades.iloc[:2])


def test_real_inference_postprocessor_feeds_default_top_ten_backtest():
    import torch
    from stock_ranking.inference import InferenceConfig, PredictionPostprocessor, QueryMetadata, TargetTransforms
    from stock_ranking.models import ModelOutputs

    dates = pd.bdate_range("2024-01-02", periods=8)
    tickers = tuple(f"US{i:02d}" for i in range(20))
    scores = torch.arange(20, dtype=torch.float32).reshape(1, 20, 1)
    outputs = ModelOutputs(None, None, scores, torch.ones(1, 20, dtype=torch.bool))
    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 10, 0.01, 0))
    rankings = processor.process(outputs, (QueryMetadata(str(dates[0].date()), tickers, 0),))
    prices = pd.DataFrame([{"market": "US", "date_id": date, "ticker_id": ticker,
                            "adj_open": 100, "adj_close": 100} for date in dates for ticker in tickers])
    config = BacktestConfig(start_date=str(dates[1].date()), end_date=str(dates[6].date()),
                            commission_rate=0, slippage_rate=0)
    result = BacktestEngine(config).run(rankings, prices, dates)
    assert set(result.trades[result.trades.side == "buy"].ticker_id) == set(tickers[10:])
    assert len(result.trades) == 20
    assert result.positions[result.positions.date_id == dates[1]].weight.tolist() == pytest.approx([0.1] * 10)
    assert result.metrics["final_nav"] == pytest.approx(100000)


@pytest.mark.parametrize("fault", ["vn", "duplicate_prices", "duplicate_rank", "horizon", "partial_ranking", "timezone"])
def test_incompatible_inputs_fail_instead_of_silently_changing_the_experiment(market, fault):
    dates, prices, config, rankings = market
    frame = rankings_to_frame(rankings)
    if fault == "vn":
        prices.loc[0, "market"] = "VN"
    elif fault == "duplicate_prices":
        prices = pd.concat([prices, prices.iloc[:1]], ignore_index=True)
    elif fault == "duplicate_rank":
        frame.loc[0, "final_rank"] = 2
    elif fault == "horizon":
        frame["horizon"] = 10
    elif fault == "partial_ranking":
        frame = frame.drop(index=0)
    elif fault == "timezone":
        dates = dates.tz_localize("UTC")
    with pytest.raises(ValueError):
        BacktestEngine(config).run(frame, prices, dates)


def test_cli_exports_auditable_results_and_same_rankings_as_python_api(market, tmp_path):
    dates, prices, config, rankings = market
    rankings_to_frame(rankings).to_csv(tmp_path / "rankings.csv", index=False)
    prices.to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame({"date_id": dates}).to_csv(tmp_path / "sessions.csv", index=False)
    (tmp_path / "config.json").write_text(json.dumps(asdict(config)), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    completed = subprocess.run([
        sys.executable, str(repo / "src/run_backtest.py"), "--rankings", str(tmp_path / "rankings.csv"),
        "--prices", str(tmp_path / "prices.csv"), "--sessions", str(tmp_path / "sessions.csv"),
        "--config", str(tmp_path / "config.json"), "--output-dir", str(tmp_path / "output"),
    ], cwd=repo, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert set(pd.read_csv(tmp_path / "output/comparison.csv").strategy) == {"ranking", "momentum", "equal_weight"}
    for strategy in ("ranking", "momentum", "equal_weight"):
        for name in ("daily.csv", "positions.csv", "trades.csv", "events.csv", "summary.json"):
            assert (tmp_path / "output" / strategy / name).is_file()
        summary = json.loads((tmp_path / "output" / strategy / "summary.json").read_text(encoding="utf-8"))
        assert summary["metrics"]["total_return"] == 0
        assert summary["metrics"]["sharpe"] is None
    assert (tmp_path / "output/signal_splits.csv").is_file()
