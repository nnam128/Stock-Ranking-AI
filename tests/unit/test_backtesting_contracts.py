from dataclasses import replace

import pandas as pd
import pytest

from stock_ranking.backtesting import BacktestConfig, TimeSplit, make_split_manifest
from stock_ranking.backtesting.contracts import session_calendar


@pytest.mark.parametrize("change", [
    {"initial_cash": 0}, {"initial_cash": float("nan")}, {"top_k": True},
    {"top_k": 20}, {"min_candidates": 1}, {"horizon_sessions": 1},
    {"commission_rate": -0.1}, {"slippage_rate": 1}, {"sessions_per_year": 0},
    {"risk_free_annual": -1}, {"momentum_sessions": 0},
    {"start_date": "2025-01-01", "end_date": "2024-01-01"},
    {"start_date": "2024-01-01T12:00:00"}, {"start_date": "2024-01-01Z"},
])
def test_backtest_config_rejects_invalid_settings(change):
    with pytest.raises(ValueError):
        replace(BacktestConfig(), **change)


@pytest.mark.parametrize("dates", [[], ["2024-01-02", "2024-01-02"],
                                   ["2024-01-03", "2024-01-02"], [pd.NaT],
                                   ["2024-01-02T00:00:00+07:00"]])
def test_calendar_cannot_compress_or_ambiguously_reorder_dates(dates):
    with pytest.raises(ValueError):
        session_calendar(dates)


def test_split_purge_uses_t_plus_h_plus_one_and_preserves_lookback_dates():
    calendar = pd.bdate_range("2022-12-12", "2023-01-20")
    signals = pd.to_datetime(["2022-12-20", "2022-12-23", "2023-01-03"])
    result = make_split_manifest(signals, calendar).set_index("signal_date")
    good = result.loc[pd.Timestamp("2022-12-20")]
    assert good.entry_date == pd.Timestamp("2022-12-21")
    assert good.label_end_date == calendar[calendar.get_loc("2022-12-20") + 6]
    assert good.split == "train" and not good.purged
    bad = result.loc[pd.Timestamp("2022-12-23")]
    assert bad.split == "train" and bad.purged and bad.reason == "label_crosses_split_end"
    assert result.loc[pd.Timestamp("2023-01-03"), "split"] == "validation"
    assert not result.loc[pd.Timestamp("2023-01-03"), "purged"]


def test_missing_future_calendar_is_purged_and_overlapping_splits_are_rejected():
    calendar = pd.bdate_range("2024-01-02", periods=8)
    result = make_split_manifest([calendar[-1]], calendar)
    assert result.iloc[0].purged and result.iloc[0].reason == "incomplete_calendar"
    with pytest.raises(ValueError, match="non-overlapping"):
        make_split_manifest([calendar[0]], calendar, splits=(
            TimeSplit("a", "2024-01-01", "2024-01-04"), TimeSplit("b", "2024-01-04", "2024-02-01"),
        ))
