"""Check raw CSV ingestion, benchmark formulas and their historical cutoffs."""

import numpy as np
import pandas as pd
import pytest

from stock_ranking.features import (
    ExternalFeatureData, FeatureConfig, compute_features, load_market_benchmark_prices,
)


def test_loader_preserves_local_dates_and_does_not_fill_gaps(tmp_path):
    pd.DataFrame({
        "Date": ["2022-01-05 00:00:00+07:00", "2022-01-03 00:00:00+07:00"],
        "Adj Close": [102., 100.],
    }).to_csv(tmp_path / "SPY.csv", index=False)
    result = load_market_benchmark_prices(tmp_path, {"US": "SPY"})
    assert result.date_id.tolist() == [pd.Timestamp("2022-01-03"), pd.Timestamp("2022-01-05")]
    assert result.adj_close.tolist() == [100., 102.]
    assert result.market.eq("US").all() and result.benchmark_ticker.eq("SPY").all()


@pytest.mark.parametrize("dates,prices", [
    (["2022-01-03", "2022-01-03"], [100., 101.]),
    (["2022-01-03", "2022-01-04"], [100., 0.]),
    (["2022-01-03", "2022-01-04"], [100., np.inf]),
])
def test_loader_rejects_ambiguous_or_invalid_sources(tmp_path, dates, prices):
    pd.DataFrame({"Date": dates, "Adj Close": prices}).to_csv(tmp_path / "SPY.csv", index=False)
    with pytest.raises(ValueError):
        load_market_benchmark_prices(tmp_path, {"US": "SPY"})


def sample_data():
    dates = pd.bdate_range("2022-01-03", periods=130)
    market_returns = .002 * np.sin(np.arange(len(dates))) + .0003
    stock_returns = .0001 + 1.5 * market_returns
    market_price = 100 * np.exp(np.cumsum(market_returns))
    stock_price = 100 * np.exp(np.cumsum(stock_returns))
    panel = pd.DataFrame({
        "market": "US", "ticker_id": "A", "date_id": dates,
        "open": stock_price, "high": stock_price * 1.01,
        "low": stock_price * .99, "close": stock_price,
        "adj_close": stock_price, "volume": 1000.,
    })
    benchmark = pd.DataFrame({"market": "US", "date_id": dates, "adj_close": market_price})
    return panel, benchmark, dates


def test_excess_returns_and_residual_momentum_match_known_relationship():
    panel, benchmark, dates = sample_data()
    result = compute_features(panel, sessions={"US": dates},
                              external=ExternalFeatureData(market_prices=benchmark))
    expected = np.log(panel.adj_close / panel.adj_close.shift(5)) - np.log(
        benchmark.adj_close / benchmark.adj_close.shift(5))
    np.testing.assert_allclose(result.C10, expected, equal_nan=True, atol=1e-12)
    np.testing.assert_allclose(result.U06, expected, equal_nan=True, atol=1e-12)
    # The first 60 paired returns end at position 60; the scoring window starts later.
    assert result.U38.iloc[:80].isna().all()
    assert result.U38.iloc[80:].notna().all()
    np.testing.assert_allclose(result.U38.iloc[80:], 0., atol=1e-10)


def test_future_benchmark_changes_cannot_change_earlier_features():
    panel, benchmark, dates = sample_data()
    first = compute_features(panel, sessions={"US": dates},
                             external=ExternalFeatureData(market_prices=benchmark))
    changed = benchmark.copy()
    changed.loc[100:, "adj_close"] *= np.linspace(1.1, 2., len(changed) - 100)
    second = compute_features(panel, sessions={"US": dates},
                              external=ExternalFeatureData(market_prices=changed))
    np.testing.assert_allclose(first.loc[:99, ["C10", "U06", "U38"]],
                               second.loc[:99, ["C10", "U06", "U38"]], equal_nan=True)


def test_missing_benchmark_session_is_not_compressed_or_filled():
    panel, benchmark, dates = sample_data()
    benchmark = benchmark.drop(index=90)
    result = compute_features(panel, sessions={"US": dates},
                              external=ExternalFeatureData(market_prices=benchmark))
    assert pd.isna(result.loc[90, "C10"]) and pd.isna(result.loc[95, "C10"])
    assert pd.isna(result.loc[90, "U38"]) and pd.isna(result.loc[110, "U38"])
    assert np.isfinite(result.loc[91, "C10"])


def test_c10_stays_five_sessions_when_u06_horizon_changes():
    panel, benchmark, dates = sample_data()
    result = compute_features(panel, config=FeatureConfig(u06_horizon=10),
                              sessions={"US": dates},
                              external=ExternalFeatureData(market_prices=benchmark))
    expected = np.log(panel.adj_close / panel.adj_close.shift(10)) - np.log(
        benchmark.adj_close / benchmark.adj_close.shift(10))
    np.testing.assert_allclose(result.U06, expected, equal_nan=True, atol=1e-12)
    assert result.C10.iloc[5:10].notna().all() and result.U06.iloc[:10].isna().all()
