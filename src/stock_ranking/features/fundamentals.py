"""Build reproducible, filing-dated inputs from SEC Company Facts snapshots.

TTM flow values use FY + current YTD - comparable prior YTD. For diluted EPS,
this is a valuation approximation (weighted share counts can change), recorded
explicitly in the output. Each per-share fact is aligned to the split basis of
the stored Yahoo Close prices. No fact is used before its filed date.
"""

import numpy as np
import pandas as pd
from xml.etree import ElementTree


METRICS = {
    "income": ("us-gaap", ("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"), "USD"),
    "eps": ("us-gaap", ("EarningsPerShareDiluted", "EarningsPerShareBasic"), "USD/shares"),
    "equity": ("us-gaap", ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"), "USD"),
    "shares": ("dei", ("EntityCommonStockSharesOutstanding",), "shares"),
}


def extract_class_shares_from_xbrl(xml, *, filed, accession):
    """Aggregate disjoint share classes when SEC Company Facts omits DEI shares.

    Read the XBRL instance, not displayed/rounded financial-table strings. An
    entity-wide total takes precedence; differing values for the same context
    are not arbitrarily resolved.
    """
    tree = ElementTree.fromstring(xml)
    contexts = {}
    for context in tree.iter():
        if context.tag.rsplit("}", 1)[-1] != "context":
            continue
        instant, members = None, []
        for child in context.iter():
            name = child.tag.rsplit("}", 1)[-1]
            if name == "instant":
                instant = child.text
            if name == "explicitMember":
                members.append((child.attrib.get("dimension", ""), child.text))
        if instant:
            contexts[context.attrib["id"]] = (instant, tuple(sorted(members)))
    grouped = {}
    for fact in tree.iter():
        direct = fact.tag.rsplit("}", 1)[-1] == "EntityCommonStockSharesOutstanding"
        inline = fact.attrib.get("name", "").split(":")[-1] == "EntityCommonStockSharesOutstanding"
        if not (direct or inline):
            continue
        context = contexts.get(fact.attrib.get("contextRef"))
        if context is None or context[0] > filed:
            continue
        try:
            value = float("".join(fact.itertext()).replace(",", "").strip())
            if inline:
                value *= 10 ** int(fact.attrib.get("scale", "0"))
                if fact.attrib.get("sign") == "-":
                    value *= -1
        except (ValueError, TypeError):
            continue
        if np.isfinite(value) and value > 0:
            grouped.setdefault(context, set()).add(value)
    if not grouped:
        return []
    end = max(key[0] for key in grouped)
    entity = grouped.get((end, ()))
    if entity is not None:
        if len(entity) != 1:
            return []
        total = next(iter(entity))
    else:
        classes = {members: values for (day, members), values in grouped.items() if day == end}
        if any(len(values) != 1 or len(members) != 1
               or "ClassOfStockAxis" not in members[0][0] for members, values in classes.items()):
            return []
        total = sum(next(iter(values)) for values in classes.values())
    return [{"end": end, "val": total, "filed": filed, "accn": accession,
             "form": "10-Q", "aggregation": "entity total or sum of disjoint stock classes"}]


def extract_facts(payload: dict) -> pd.DataFrame:
    """Keep standard 10-K/Q facts with their original accession and filing date."""
    records = []
    for metric, (taxonomy, tags, unit) in METRICS.items():
        for priority, tag in enumerate(tags):
            values = payload.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])
            for value in values:
                if value.get("form") not in {"10-K", "10-Q", "10-K/A", "10-Q/A"}:
                    continue
                records.append({**value, "metric": metric, "tag": tag, "priority": priority})
    # Multi-class issuers such as Alphabet may omit an entity-level DEI count
    # from Company Facts but publish the total on their GAAP balance sheet.
    for value in payload.get("facts", {}).get("us-gaap", {}).get("CommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
        if value.get("form") in {"10-K", "10-Q", "10-K/A", "10-Q/A"}:
            records.append({**value, "metric": "shares", "tag": "CommonStockSharesOutstanding", "priority": 1})
    if not records:
        raise ValueError("No supported financial facts in SEC response")
    facts = pd.DataFrame(records)
    if "start" not in facts:
        facts["start"] = pd.NaT
    for name in ("start", "end", "filed"):
        facts[name] = pd.to_datetime(facts[name], errors="raise")
    facts["val"] = pd.to_numeric(facts["val"], errors="raise")
    facts["days"] = (facts.end - facts.start).dt.days + 1
    return facts.loc[np.isfinite(facts.val) & facts.end.le(facts.filed)].copy()


def _snapshot(facts, metric, filed):
    selected = facts.loc[facts.metric.eq(metric) & facts.filed.le(filed)].copy()
    if selected.empty:
        return selected
    # Prefer the canonical tag for a period. Among its known filings use the
    # latest accession. Ambiguous values within that same accession stay absent.
    keys = ["start", "end"]
    priority = selected.groupby(keys, dropna=False).priority.transform("min")
    selected = selected.loc[selected.priority.eq(priority)]
    selected = selected.sort_values(["filed", "accn"])
    latest = selected.drop_duplicates(keys, keep="last")
    candidates = selected.merge(latest[keys + ["filed", "accn"]], on=keys + ["filed", "accn"], how="inner")
    ambiguous = candidates.groupby(keys, dropna=False).val.transform("nunique").gt(1)
    if ambiguous.any():
        bad = pd.MultiIndex.from_frame(candidates.loc[ambiguous, keys])
        latest = latest.loc[~pd.MultiIndex.from_frame(latest[keys]).isin(bad)]
    return latest


def _ttm_legs(income):
    """Return FY alone, or a matched FY/YTD/prior-YTD bridge, all known as-of."""
    flow = income.loc[income.days.between(60, 400)].copy()
    if flow.empty:
        return []
    end = flow.end.max()
    current = flow.loc[flow.end.eq(end)].sort_values("days").iloc[-1]
    if current.days >= 330:
        return [(current, 1)]
    if current.days > 310:
        return []
    annuals = flow.loc[
        flow.days.between(330, 400)
        & (current.start - flow.end).dt.days.between(1, 4)
    ].sort_values("end")
    if annuals.empty:
        return []
    annual = annuals.iloc[-1]
    previous = flow.loc[
        flow.start.eq(annual.start)
        & (flow.days - current.days).abs().le(8)
        & (current.end - flow.end).dt.days.between(350, 380)
    ]
    if previous.empty:
        return []
    previous = previous.assign(distance=(previous.days-current.days).abs()).sort_values("distance").iloc[0]
    return [(annual, 1), (current, 1), (previous, -1)]


def _per_share_factor(splits, filed):
    # Yahoo historical Close is already split-adjusted even with auto_adjust=False.
    # Align a value published at `filed` to that stored price basis.
    return float(splits.loc[splits.date_id.gt(filed), "ratio"].prod())


def build_company_financials(payload, ticker, prices, sessions, *, start="2018-01-01"):
    """Produce one known-information update per available session for a ticker.

    Conservative availability is the first session strictly after the SEC filing
    date. Prior-year equity pairs with the latest fiscal-period equity for ROE.
    Nonpositive equity and missing facts are retained, not turned into fake ratios.
    """
    facts = extract_facts(payload)
    sessions = pd.DatetimeIndex(sessions).sort_values()
    prices = prices.copy()
    prices["date_id"] = pd.to_datetime(prices["Date"].astype(str).str[:10])
    splits = prices.loc[prices["Stock Splits"].gt(0), ["date_id", "Stock Splits"]].rename(columns={"Stock Splits": "ratio"})
    cutoff = prices.date_id.max()
    filed_dates = facts.loc[facts.filed.between(pd.Timestamp(start), cutoff), "filed"].drop_duplicates().sort_values()
    records = []
    for filed in filed_dates:
        position = sessions.searchsorted(filed, side="right")
        if position == len(sessions):
            continue
        income = _snapshot(facts, "income", filed)
        legs = _ttm_legs(income)
        if not legs:
            continue
        period_end = max(row.end for row, _ in legs)
        ni = float(sum(row.val * sign for row, sign in legs))
        eps_facts = _snapshot(facts, "eps", filed)
        # Amazon also tags actual trailing-12-month NI. EPS still uses its own
        # fiscal-year/YTD periods rather than demanding a matching TTM EPS tag.
        eps_legs = _ttm_legs(eps_facts)
        eps = 0. if eps_legs and max(value.end for value, _ in eps_legs) == period_end else np.nan
        eps_accessions = []
        for value, sign in eps_legs:
            eps += sign * value.val / _per_share_factor(splits, value.filed)
            eps_accessions.append(value.accn)
        equity = _snapshot(facts, "equity", filed)
        current = equity.loc[equity.end.eq(period_end)]
        previous = equity.loc[(period_end-equity.end).dt.days.between(350, 380)]
        eq_current = float(current.iloc[-1].val) if len(current) else np.nan
        eq_previous = float(previous.sort_values("end").iloc[-1].val) if len(previous) else np.nan
        share_facts = _snapshot(facts, "shares", filed).sort_values("end")
        share_value, share_end, share_accn = np.nan, None, None
        if len(share_facts):
            share = share_facts.iloc[-1]
            if share.val > 0:
                share_value = float(share.val * _per_share_factor(splits, share.filed))
                share_end, share_accn = share.end.date().isoformat(), share.accn
        records.append({
            "market": "US", "ticker_id": ticker,
            "available_date": sessions[position].date().isoformat(),
            "filed_date": filed.date().isoformat(), "period_end": period_end.date().isoformat(),
            "eps_ttm": eps, "net_income_ttm": ni,
            "equity_current": eq_current, "equity_previous": eq_previous,
            "shares_outstanding": share_value, "shares_as_of": share_end,
            "shares_accession": share_accn,
            "eps_method": "diluted_eps_fy_ytd_bridge_split_aligned",
            "income_accessions": "|".join(dict.fromkeys(row.accn for row, _ in legs)),
            "eps_accessions": "|".join(dict.fromkeys(eps_accessions)),
        })
    if not records:
        raise ValueError(f"{ticker}: no matched filing-dated TTM records")
    # Multiple filings on nontrading days can become available on the same session.
    return pd.DataFrame(records).sort_values("filed_date").drop_duplicates(
        ["market", "ticker_id", "available_date"], keep="last",
    ).reset_index(drop=True)
