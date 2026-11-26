"""Availability, fiscal-period matching, and split units for SEC-derived inputs."""

from copy import deepcopy

import numpy as np
import pandas as pd

from stock_ranking.features import ExternalFeatureData, compute_features
from stock_ranking.features.fundamentals import build_company_financials, extract_class_shares_from_xbrl


def payload():
    def flow(start, end, val, filed):
        return {"start": start, "end": end, "val": val, "filed": filed,
                "accn": filed, "form": "10-K" if end.endswith("12-31") else "10-Q"}
    def instant(end, val, filed):
        return {"end": end, "val": val, "filed": filed, "accn": filed, "form": "10-Q"}
    periods = [
        ("2018-01-01", "2018-12-31", 100., "2019-02-01"),
        ("2018-01-01", "2018-03-31", 20., "2018-04-20"),
        ("2019-01-01", "2019-03-31", 30., "2019-04-20"),
        ("2019-01-01", "2019-12-31", 120., "2020-02-01"),
        ("2020-01-01", "2020-03-31", 40., "2020-04-20"),
    ]
    return {"facts": {
        "us-gaap": {
            "NetIncomeLoss": {"units": {"USD": [flow(*p) for p in periods]}},
            "EarningsPerShareDiluted": {"units": {"USD/shares": [
                flow(s, e, v/25, f) for s, e, v, f in periods]}},
            "StockholdersEquity": {"units": {"USD": [
                instant("2018-12-31", 400., "2019-02-01"),
                instant("2019-03-31", 420., "2019-04-20"),
                instant("2019-12-31", 500., "2020-02-01"),
                instant("2020-03-31", 600., "2020-04-20"),
            ]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            instant("2019-01-20", 25., "2019-02-01"),
        ]}}},
    }}


def inputs(split=False):
    sessions = pd.bdate_range("2019-01-01", "2020-05-01")
    prices = pd.DataFrame({"Date": sessions.astype(str), "Stock Splits": 0.})
    if split:
        prices.loc[prices.Date.eq("2020-03-02"), "Stock Splits"] = 2.
    return prices, sessions


def test_ttm_bridge_equity_and_filing_availability():
    prices, sessions = inputs()
    result = build_company_financials(payload(), "A", prices, sessions)
    row = result.loc[result.filed_date.eq("2020-04-20")].iloc[0]
    assert row.available_date == "2020-04-21"
    assert row.net_income_ttm == 130.
    assert np.isclose(row.eps_ttm, 5.2)
    assert row.equity_current == 600. and row.equity_previous == 420.
    # Saturday filing first becomes usable on Monday.
    assert result.loc[result.filed_date.eq("2020-02-01"), "available_date"].iloc[0] == "2020-02-03"
    assert (pd.to_datetime(result.available_date) > pd.to_datetime(result.filed_date)).all()


def test_reported_ttm_income_does_not_require_an_identical_eps_duration():
    data = payload()
    data["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append({
        "start": "2019-04-01", "end": "2020-03-31", "val": 130.,
        "filed": "2020-04-20", "accn": "2020-04-20", "form": "10-Q",
    })
    prices, sessions = inputs()
    result = build_company_financials(data, "A", prices, sessions)
    latest = result.iloc[-1]
    assert latest.net_income_ttm == 130. and np.isclose(latest.eps_ttm, 5.2)


def test_gaap_shares_fallback_for_multiclass_issuer():
    data = payload()
    del data["facts"]["dei"]["EntityCommonStockSharesOutstanding"]
    data["facts"]["us-gaap"]["CommonStockSharesOutstanding"] = {"units": {"shares": [
        {"end": "2019-12-31", "val": 25., "filed": "2020-02-01", "accn": "annual", "form": "10-K"},
    ]}}
    prices, sessions = inputs()
    result = build_company_financials(data, "A", prices, sessions)
    assert result.loc[result.filed_date.eq("2020-02-01"), "shares_outstanding"].iloc[0] == 25.


def test_xbrl_class_shares_are_aggregated_without_double_counting():
    xml = b'''<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:dei="http://xbrl.sec.gov/dei/2020" xmlns:d="http://xbrl.org/2006/xbrldi">
    <context id="a"><entity><segment><d:explicitMember dimension="gaap:StatementClassOfStockAxis">ClassA</d:explicitMember></segment></entity><period><instant>2020-01-20</instant></period></context>
    <context id="b"><entity><segment><d:explicitMember dimension="gaap:StatementClassOfStockAxis">ClassB</d:explicitMember></segment></entity><period><instant>2020-01-20</instant></period></context>
    <dei:EntityCommonStockSharesOutstanding contextRef="a">100</dei:EntityCommonStockSharesOutstanding>
    <dei:EntityCommonStockSharesOutstanding contextRef="a">100</dei:EntityCommonStockSharesOutstanding>
    <dei:EntityCommonStockSharesOutstanding contextRef="b">20</dei:EntityCommonStockSharesOutstanding>
    </xbrl>'''
    result = extract_class_shares_from_xbrl(xml, filed="2020-02-01", accession="annual")
    assert result[0]["val"] == 120.
    assert extract_class_shares_from_xbrl(xml, filed="2020-01-01", accession="future") == []


def test_inline_xbrl_shares_use_scale_and_formatted_numbers():
    xml = b'''<html xmlns:x="http://www.xbrl.org/2003/instance" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">
    <x:context id="total"><x:period><x:instant>2020-01-20</x:instant></x:period></x:context>
    <ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="total" scale="3">1,200</ix:nonFraction>
    </html>'''
    result = extract_class_shares_from_xbrl(xml, filed="2020-02-01", accession="inline")
    assert result[0]["val"] == 1_200_000.


def test_future_filing_restatements_do_not_rewrite_past():
    prices, sessions = inputs()
    first = build_company_financials(payload(), "A", prices, sessions)
    changed = deepcopy(payload())
    facts = changed["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
    facts.append({**facts[0], "val": 99999., "filed": "2020-04-25", "accn": "restated"})
    second = build_company_financials(changed, "A", prices, sessions)
    pd.testing.assert_frame_equal(first.loc[first.available_date.lt("2020-04-25")].reset_index(drop=True),
                                  second.loc[second.available_date.lt("2020-04-25")].reset_index(drop=True))


def test_pershare_and_shares_use_same_split_basis_as_prices():
    prices, sessions = inputs(split=True)
    result = build_company_financials(payload(), "A", prices, sessions)
    row = result.loc[result.filed_date.eq("2020-02-01")].iloc[0]
    assert np.isclose(row.eps_ttm, 2.4)
    assert row.shares_outstanding == 50.


def test_financial_shares_are_joined_asof_and_raw_decision_is_preserved():
    dates = pd.bdate_range("2020-01-02", periods=5)
    panel = pd.DataFrame({
        "market": "US", "ticker_id": "A", "date_id": dates,
        "open": 100., "high": 101., "low": 99., "close": 100.,
        "adj_close": 100., "volume": 1000., "share_outstanding": np.nan,
    })
    financial = pd.DataFrame({
        "market": ["US"], "ticker_id": ["A"], "available_date": [dates[2]],
        "shares_outstanding": [50.], "eps_ttm": [2.], "net_income_ttm": [100.],
        "equity_current": [-5.], "equity_previous": [20.],
    })
    result = compute_features(panel, sessions={"US": dates}, external=ExternalFeatureData(financials=financial))
    assert result.U57.iloc[:2].isna().all()
    assert result.U57.iloc[2:].notna().all()
    assert result.share_outstanding_raw.isna().all()
    assert result.shares_from_sec.tolist() == [False, False, True, True, True]
    assert result.U59.iloc[2:].notna().all()
    assert result.U60.isna().all()  # Invalid book-equity denominator is not filled.


def test_sector_assignment_is_not_backfilled_before_availability():
    dates = pd.bdate_range("2020-01-02", periods=10)
    price = np.arange(100., 110.)
    panel = pd.DataFrame({"market": "US", "ticker_id": "A", "date_id": dates,
                          "open": price, "high": price+1, "low": price-1,
                          "close": price, "adj_close": price, "volume": 1000.})
    sector = pd.DataFrame({"market": "US", "sector_id": "XLK", "date_id": dates,
                           "adj_close": np.arange(50., 60.)})
    membership = pd.DataFrame({"market": ["US"], "ticker_id": ["A"],
                              "sector_id": ["XLK"], "available_date": [dates[7]]})
    result = compute_features(panel, sessions={"US": dates}, external=ExternalFeatureData(
        sector_prices=sector, sector_membership=membership))
    assert result.U07.iloc[:7].isna().all()
    assert result.U07.iloc[7:].notna().all()
