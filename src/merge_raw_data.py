"""Add share_outstanding to each price CSV by matching Date exactly.

Run: python src/merge_raw_data.py
Outputs mirror data/raw under data/processed.
No filling, deduplication, or conflict resolution is performed. Multiple shares
records for the same Date produce multiple corresponding price rows.
"""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHARES_SUFFIXES = ("_shares_outstanding", "_shares_outstading")


def merge_pair(price_file: Path, shares_file: Path) -> pd.DataFrame:
    prices = pd.read_csv(price_file)
    shares = pd.read_csv(shares_file, dtype={"Shares_Outstanding": "string"})
    shares = shares[["Date", "Shares_Outstanding"]].rename(
        columns={"Shares_Outstanding": "share_outstanding"}
    )
    # Keep missing matches blank and retain every matching shares record.
    return prices.merge(shares, on="Date", how="left", sort=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "data/processed"
    )
    args = parser.parse_args()
    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        parser.error("Output directory must be outside data/raw")

    price_files = sorted(
        file for file in raw_dir.rglob("*.csv")
        if not file.stem.endswith(SHARES_SUFFIXES)
    )
    if not price_files:
        parser.error(f"No price CSV files found in {raw_dir}")

    # Locate the shares file belonging to each ticker.
    pairs = []
    for price_file in price_files:
        matches = [
            candidate for suffix in SHARES_SUFFIXES
            if (candidate := price_file.with_name(f"{price_file.stem}{suffix}.csv")).is_file()
        ]
        if len(matches) != 1:
            parser.error(f"Expected one shares file for {price_file}; found {len(matches)}")
        pairs.append((price_file, matches[0]))

    total_rows = 0
    for price_file, shares_file in pairs:
        merged = merge_pair(price_file, shares_file)
        output_file = output_dir / price_file.relative_to(raw_dir)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_file, index=False)
        total_rows += len(merged)

    print(f"Saved {len(pairs)} CSV files ({total_rows:,} rows) to {output_dir}")
    print("Added only share_outstanding; no missing-value or conflict handling.")


if __name__ == "__main__":
    main()
