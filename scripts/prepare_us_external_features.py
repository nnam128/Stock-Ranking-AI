"""Fetch/cache SEC facts and prepare dated external inputs for the 20 US stocks.

Run once with --download, then rerun offline to rebuild from the stored snapshots.
Optional --sector-zip imports only the five expected CSV basenames into a separate
raw folder; it does not replace the existing market or stock price histories.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stock_ranking.features import load_market_benchmark_prices
from stock_ranking.features.fundamentals import (
    build_company_financials, extract_class_shares_from_xbrl, extract_facts,
)


def supplement_multiclass_shares(payload, cik, cutoff, cache, headers, download, source_files):
    """Fetch original filing XBRL only if entity-level share facts are absent."""
    gaap = payload.get("facts", {}).get("us-gaap", {})
    dei = payload.get("facts", {}).get("dei", {})
    if "EntityCommonStockSharesOutstanding" in dei or "CommonStockSharesOutstanding" in gaap:
        return payload
    facts = extract_facts(payload)
    filings = facts.loc[facts.filed.between("2019-01-01", cutoff), ["filed", "accn"]].drop_duplicates()
    supplements = []
    for row in filings.sort_values("filed").itertuples(index=False):
        path = cache / f"{row.accn}-xbrl.zip"
        if not path.exists():
            if not download:
                continue
            url = f'https://www.sec.gov/Archives/edgar/data/{cik}/{row.accn.replace("-", "")}/{row.accn}-xbrl.zip'
            response = requests.get(url, headers=headers, timeout=40)
            if not response.ok:
                print(f'Could not supplement class shares: HTTP {response.status_code} at {url}', flush=True)
                break
            path.write_bytes(response.content)
            time.sleep(.25)
        source_files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        with ZipFile(io.BytesIO(path.read_bytes())) as archive:
            instances = [name for name in archive.namelist() if name.endswith((".xml", ".htm", ".html"))
                         and not name.endswith(("_cal.xml", "_def.xml", "_lab.xml", "_pre.xml"))
                         and Path(name).name not in {"FilingSummary.xml"}]
            for name in instances:
                if b"EntityCommonStockSharesOutstanding" not in archive.read(name):
                    continue
                values = extract_class_shares_from_xbrl(
                    archive.read(name), filed=row.filed.date().isoformat(), accession=row.accn,
                )
                if values:
                    supplements.extend(values)
                    print(f'Class shares from filing {row.accn}: {values[0]["val"]:,.0f}', flush=True)
                    break
    if supplements:
        payload = deepcopy(payload)
        payload["facts"].setdefault("dei", {})["EntityCommonStockSharesOutstanding"] = {"units": {"shares": supplements}}
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sector-zip", type=Path)
    args = parser.parse_args()
    config_path = ROOT / "configs/data/us_external_features.json"
    config = json.loads(config_path.read_text())
    cache = ROOT / "data/raw/sec_companyfacts"
    cache.mkdir(parents=True, exist_ok=True)
    output = ROOT / "data/external"
    output.mkdir(parents=True, exist_ok=True)
    source_files = {str(config_path.relative_to(ROOT)): hashlib.sha256(config_path.read_bytes()).hexdigest()}

    sector_dir = ROOT / "data/raw/sector_etfs"
    sector_tickers = sorted({info["sector_id"] for info in config["companies"].values()})
    if args.sector_zip:
        sector_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.sector_zip) as archive:
            entries = {Path(name).name: name for name in archive.namelist()
                       if "__MACOSX" not in name and Path(name).name in {f"{x}.csv" for x in sector_tickers}}
            for ticker in sector_tickers:
                name = f"{ticker}.csv"
                (sector_dir / name).write_bytes(archive.read(entries[name]))
        source_files["user_sector_archive"] = hashlib.sha256(args.sector_zip.read_bytes()).hexdigest()
    if not all((sector_dir / f"{ticker}.csv").exists() for ticker in sector_tickers):
        sector_dir = ROOT / "data/raw/market"
    sector = load_market_benchmark_prices(sector_dir, {x: x for x in sector_tickers})
    sector = sector.rename(columns={"market": "sector_id"}).assign(market="US")
    sector[["market", "sector_id", "date_id", "adj_close", "benchmark_ticker"]].to_csv(output / "sector_prices.csv", index=False)
    membership = pd.DataFrame([
        {"market": "US", "ticker_id": ticker, "sector_id": info["sector_id"],
         "available_date": config["sector_available_date"],
         "mapping_policy": config["sector_mapping_policy"],
         "source_url": config["sector_evidence"]["tesla_2019" if ticker == "TSLA" else "spdr_2019"]}
        for ticker, info in config["companies"].items()
    ])
    membership.to_csv(output / "sector_membership.csv", index=False)
    for ticker in sector_tickers:
        path = sector_dir / f"{ticker}.csv"
        source_files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

    headers = {"User-Agent": "P4CS academic stock-ranking research/0.1", "Accept-Encoding": "gzip, deflate"}
    downloaded = {}
    for cik in sorted({info["cik"] for info in config["companies"].values()}):
        path = cache / f"CIK{cik:010d}.json"
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        if not path.exists():
            if not args.download:
                raise FileNotFoundError(f"Missing {path}; run with --download to fetch SEC facts")
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()
            payload = response.json()
            if int(payload["cik"]) != cik:
                raise ValueError(f"SEC identity mismatch for {cik}")
            path.write_text(json.dumps(payload), encoding="utf-8")
            time.sleep(.25)
            print(f'Downloaded {cik}: {payload["entityName"]}', flush=True)
        downloaded[cik] = json.loads(path.read_text())
        source_files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

    sessions = pd.read_parquet(ROOT / "data/interim/US_cleaned.parquet", columns=["date_id"]).date_id.drop_duplicates().sort_values()
    tables = []
    supplemented = {}
    for ticker, info in config["companies"].items():
        price_path = ROOT / "data/raw/nasdaq" / f"{ticker}.csv"
        source_files[str(price_path.relative_to(ROOT))] = hashlib.sha256(price_path.read_bytes()).hexdigest()
        prices = pd.read_csv(price_path)
        cik = info["cik"]
        if cik not in supplemented:
            supplemented[cik] = supplement_multiclass_shares(
                downloaded[cik], cik, prices.Date.str[:10].max(), cache,
                headers, args.download, source_files,
            )
        table = build_company_financials(supplemented[cik], ticker, prices, sessions)
        table["cik"] = info["cik"]
        table["companyfacts_url"] = f'https://data.sec.gov/api/xbrl/companyfacts/CIK{info["cik"]:010d}.json'
        tables.append(table)
        print(f'{ticker}: {len(table)} filing updates; EPS {table.eps_ttm.notna().sum()}, equity {table.equity_previous.notna().sum()}, shares {table.shares_outstanding.notna().sum()}', flush=True)
    financials = pd.concat(tables, ignore_index=True).sort_values(["ticker_id", "available_date"])
    financials.to_csv(output / "financials.csv", index=False)
    manifest = {
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "financials_module_sha256": hashlib.sha256((ROOT / "src/stock_ranking/features/fundamentals.py").read_bytes()).hexdigest(),
        "research_market": "US", "tickers": list(config["companies"]),
        "availability_policy": config["availability_policy"],
        "sector_mapping_policy": config["sector_mapping_policy"],
        "sector_evidence": config["sector_evidence"],
        "eps_policy": "FY diluted EPS + current YTD diluted EPS - prior comparable YTD diluted EPS; split-aligned valuation approximation",
        "equity_policy": "latest fiscal period and comparable prior-year equity; nonpositive equity remains invalid for U60",
        "shares_policy": "SEC DEI shares, GAAP common-share totals when DEI is absent, or disjoint classes from original XBRL; aligned to stored Close split basis; no future filing backfill",
        "price_basis": "stored Yahoo Close; SEC per-share facts are divided and share counts multiplied by subsequent splits already embedded in this price basis",
        "source_sha256": source_files,
        "files": {name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                  for name in ("sector_prices.csv", "sector_membership.csv", "financials.csv")},
    }
    (output / "external_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved external inputs to {output}", flush=True)


if __name__ == "__main__":
    main()
