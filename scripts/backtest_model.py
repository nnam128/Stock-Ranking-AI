"""Backtest checkpoints or output-fusion JSON: --checkpoint LABEL=PATH (repeatable)."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stock_ranking.backtesting import BacktestConfig
from stock_ranking.backtesting.experiment import backtest_checkpoints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/backtest/us_top10_h20.json")
    parser.add_argument("--data-config", type=Path, default=ROOT / "configs/data/us_47_h5.json")
    parser.add_argument("--split", choices=("validation", "test", "reserve"), default="validation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    checkpoints = {}
    for item in args.checkpoint:
        if "=" not in item:
            parser.error("Use --checkpoint LABEL=PATH")
        label, path = item.split("=", 1)
        if label in checkpoints:
            parser.error(f"Duplicate checkpoint label: {label}")
        checkpoints[label] = Path(path)
    output = args.output or ROOT / "artifacts/backtests" / (
        args.split+"-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6])
    results = backtest_checkpoints(checkpoints, BacktestConfig(**json.loads(args.config.read_text())),
                                   data_config=args.data_config, output_dir=output, split=args.split)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for label, result in results.items():
        dates, nav = result.daily.date, result.daily.nav
        axes[0].plot(dates, nav/nav.iloc[0], label=label)
        axes[1].plot(dates, nav/nav.cummax()-1, label=label)
    axes[0].set(ylabel="Net NAV / initial capital", title=f"{args.split} · adjusted-open fills · costs included")
    axes[1].set(ylabel="Drawdown")
    axes[0].legend()
    fig.savefig(output / "equity_and_drawdown.png", dpi=200)
    fig.savefig(output / "equity_and_drawdown.pdf")
    plt.close(fig)
    print("Saved backtest artifacts to", output.resolve())
