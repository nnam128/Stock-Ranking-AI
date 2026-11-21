"""Regression checks for the cleaning policy actually executed in notebook 01."""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_ranking.features import compute_features


@pytest.fixture
def clean_market():
    notebook = Path(__file__).resolve().parents[2] / "notebooks/eda/01_data_preparation.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(cell["source"]) for cell in cells
                  if cell["cell_type"] == "code"
                  and "def clean_align_market(" in "".join(cell["source"]))
    namespace = {
        "pd": pd, "np": np,
        "OHLCV_COLS": ["open", "high", "low", "close", "adj_close", "volume"],
        "NUMERIC_COLS": ["open", "high", "low", "close", "adj_close", "volume", "share_outstanding"],
    }
    exec(compile(ast.parse(source), str(notebook), "exec"), namespace)
    return namespace["clean_align_market"]


def row(day="2022-01-03", **changes):
    return {
        "date_id": pd.Timestamp(day), "ticker_id": "A", "market": "US",
        "open": 100., "high": 102., "low": 99., "close": 101.,
        "adj_close": 101., "volume": 1_000., "share_outstanding": 100.,
        **changes,
    }


def test_shares_conflict_preserves_prices_and_actual_last_record(clean_market):
    # Removing exact duplicates with keep='first' would wrongly choose 200 here.
    data = pd.DataFrame([row(), row(share_outstanding=200.), row()])
    panel, audit, _ = clean_market(data, "US", pd.DatetimeIndex(["2022-01-03"]), "test")
    result = panel.iloc[0]
    assert len(panel) == 1
    assert result.share_outstanding == 100.
    assert result.close == 101. and result.volume == 1_000.
    assert result.observed_row and result.price_valid and not result.duplicate_conflict
    assert result.shares_conflict and result.shares_resolution == "last_raw_record"
    assert audit["Exact Duplicates Removed"] == 1
    assert audit["Shares Conflicts Resolved"] == 1


def test_ohlcv_conflict_remains_excluded(clean_market):
    data = pd.DataFrame([row(), row(close=100.5, share_outstanding=200.)])
    panel, audit, _ = clean_market(data, "US", pd.DatetimeIndex(["2022-01-03"]), "test")
    result = panel.iloc[0]
    assert result.duplicate_conflict and not result.observed_row
    assert pd.isna(result.close) and pd.isna(result.share_outstanding)
    assert result.shares_resolution == "unresolved_price_conflict"
    assert audit["Shares Conflicts Resolved"] == 0
    assert audit["Conflicting OHLCV Ticker-Dates"] == 1


def test_missing_shares_and_sessions_are_not_filled(clean_market):
    data = pd.DataFrame([row(share_outstanding=np.nan), row("2022-01-05", share_outstanding=200.)])
    dates = pd.bdate_range("2022-01-03", periods=3)
    panel, _, _ = clean_market(data, "US", dates, "test")
    assert pd.isna(panel.iloc[0].share_outstanding)
    assert panel.iloc[0].price_valid and not panel.iloc[0].shares_conflict
    assert panel.iloc[1].missing_session and pd.isna(panel.iloc[1].close)


def test_vn_zero_volume_policy_still_applies(clean_market):
    data = pd.DataFrame([row(volume=0), row(volume=0, share_outstanding=200.)])
    panel, _, _ = clean_market(data, "VN", pd.DatetimeIndex(["2022-01-03"]), "test")
    result = panel.iloc[0]
    assert result.share_outstanding == 200. and result.shares_conflict
    assert result.source_zero_volume and result.zero_volume_set_missing
    assert pd.isna(result.close) and pd.isna(result.volume)


def test_resolved_shares_do_not_break_rolling_features(clean_market):
    dates = pd.bdate_range("2022-01-03", periods=30)
    data = pd.DataFrame([row(day, open=100+i, high=102+i, low=99+i,
                             close=101+i, adj_close=101+i)
                         for i, day in enumerate(dates)])
    conflict = data.iloc[[20]].assign(share_outstanding=200.)
    data = pd.concat([data.iloc[:21], conflict, data.iloc[21:]], ignore_index=True)
    panel, _, _ = clean_market(data, "US", dates, "test")
    features = compute_features(panel, sessions={"US": dates})
    assert features.loc[20:, "T04"].notna().all()
    assert features.loc[20:, "T07"].notna().all()
    assert features.loc[20:, "U57"].notna().all()
    assert features.loc[20, "share_outstanding"] == 200.
