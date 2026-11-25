"""Replay both saved seeds directly from the input-ablation ZIP."""

import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from backtest_frozen_multiyear import ROOT, forecasts, load_frozen, rankings, sha256

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.data import adjusted_open_prices


def replay(output):
    torch.set_num_threads(1)
    manifest = json.loads((output / "manifest.json").read_text())
    archive = output / "selected_input_strategy.zip"
    if sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("Archive hash changed")
    history = pd.read_csv(output / "historical_comparison.csv")
    raw = pd.read_parquet(ROOT / "data/interim/US_cleaned.parquet")
    audits = []
    with tempfile.TemporaryDirectory(prefix="stock-input-replay-") as directory:
        extracted = Path(directory)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(extracted)
        strategy = json.loads((extracted / "strategy.json").read_text())
        for seed, member in ((7, "model"), (42, "sensitivity_seed42")):
            row = history.loc[history.candidate.eq(manifest["selected_candidate"])
                              & history.year.eq(2023) & history.seed.eq(seed)].iloc[0]
            checkpoint = extracted / f"models/{member}/best.pt"
            predictor, data = load_frozen(checkpoint, row.checkpoint_sha256,
                                         ROOT / "configs/data/us_47_h5.json", "2022-12-31")
            frame, _ = forecasts(predictor, data, ["test", "reserve"])
            dates = data.datasets["test"].dates
            dates = dates[(dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2026-08-31"))]
            if frame.signal_date.nunique() != len(dates):
                raise ValueError("Replay lost input-only queries")
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
            result = run_backtest(prices, rankings(frame), BacktestConfig(**strategy["portfolio"]))
            recorded = pd.read_csv(output / f"later/selected_seed{seed}/continuous_2024_2026_aug/daily.csv")
            error = float(np.max(np.abs(result.daily.nav-recorded.nav)))
            if error > 1e-5:
                raise ValueError("Extracted archive failed NAV replay")
            audits.append({"seed": seed, "checkpoint_sha256": sha256(checkpoint),
                           "input_only_queries": len(dates), "max_nav_error": error,
                           "metrics": result.metrics})
    audit = {"status": "verified", "from_extracted_zip": True, "cached_predictions_used": False,
             "archive_sha256": sha256(archive), "seeds": audits,
             "note": "Written beside the immutable ZIP after replay. Price/feature data remain in the repository."}
    (output / "zip_replay_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    replay(parser.parse_args().output.resolve())
