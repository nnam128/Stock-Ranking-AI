"""Run saved US rankings against a cleaned price panel and explicit calendar."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd

from .contracts import BacktestConfig
from .engine import BacktestEngine, run_benchmark
from .splits import DEFAULT_SPLITS, make_split_manifest


def _read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="US Top-K next-open backtest from saved out-of-sample rankings")
    parser.add_argument("--rankings", required=True, help="Full rankings CSV/Parquet; see rankings_to_frame")
    parser.add_argument("--prices", required=True, help="Cleaned US prices CSV/Parquet, including historical context")
    parser.add_argument("--sessions", required=True, help="Authoritative US calendar CSV/Parquet with date_id")
    parser.add_argument("--config", help="JSON object of BacktestConfig fields")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--strategy", choices=["all", "ranking", "momentum", "equal_weight"], default="all")
    parser.add_argument("--split", choices=["validation", "test"], help="Use the agreed 2023 validation or 2024-2025 test period")
    args = parser.parse_args(argv)
    try:
        config = BacktestConfig(**json.loads(Path(args.config).read_text(encoding="utf-8"))) if args.config else BacktestConfig()
        if args.split:
            split = next(split for split in DEFAULT_SPLITS if split.name == args.split)
            config = replace(config, start_date=split.start, end_date=split.end)
        rankings, prices, sessions = (_read_table(path) for path in (args.rankings, args.prices, args.sessions))
        if "date_id" not in sessions:
            raise ValueError("sessions table requires date_id")
        if "market" in sessions and set(sessions.market) != {"US"}:
            raise ValueError("sessions table must contain only US sessions")
        calendar = pd.DatetimeIndex(sessions.date_id)
        if args.strategy == "all":
            results = run_benchmark(rankings, prices, calendar, config)
        else:
            results = {args.strategy: BacktestEngine(config).run(rankings, prices, calendar, strategy=args.strategy)}
        output = Path(args.output_dir)
        for strategy, result in results.items():
            result.save(output / strategy)
        comparison = pd.DataFrame([{ "strategy": name, **result.metrics} for name, result in results.items()])
        comparison.to_csv(output / "comparison.csv", index=False)
        make_split_manifest(rankings.signal_date.unique(), calendar,
                            horizon_sessions=config.horizon_sessions).to_csv(output / "signal_splits.csv", index=False)
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError) as error:
        parser.exit(2, f"Backtest failed: {error}\n")
    print(comparison[["strategy", "total_return", "max_drawdown", "total_costs"]].to_string(index=False))
    print(f"Saved daily NAV, trades, positions, events and configuration to {output.resolve()}")
    return 0
