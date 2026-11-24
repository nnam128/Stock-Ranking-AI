"""Evaluate each Top-5 improvement independently; optionally attach matched training runs."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.data import adjusted_open_prices


def policy_comparison(source, output, model_label=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["split"] != "validation" or manifest["test_evaluated"]:
        raise ValueError("This experiment is restricted to saved validation predictions")
    matches = [model for model in manifest["models"] if model_label is None or model["label"] == model_label]
    if not matches:
        raise ValueError(f"No model with label: {model_label}")
    model = matches[0]
    prediction_path = source / model["label"] / "predictions.csv"
    price_path = ROOT / model["data_source"]["prices_path"]["path"]
    expected_price_hash = model["data_source"]["prices_path"]["sha256"]
    price_hash = hashlib.sha256(price_path.read_bytes()).hexdigest()
    if price_hash != expected_price_hash:
        raise ValueError("Prices changed since the frozen baseline")
    policies = {"baseline_top5": "us_top5_h20.json", "buffer_top7": "us_top5_h20_buffer7.json",
                "inverse_volatility60": "us_top5_h20_invvol60.json", "minimum_variance60": "us_top5_h20_minvar60.json"}
    configs = {name: BacktestConfig(**json.loads((ROOT / "configs/backtest" / filename).read_text()))
               for name, filename in policies.items()}
    identity = {"prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                "price_sha256": price_hash, "configs": {name: asdict(cfg) for name, cfg in configs.items()}}
    if (output / "comparison.csv").is_file():
        saved = json.loads((output / "manifest.json").read_text())
        saved_identity = dict(saved["identity"])
        # Older cached policies omit newly added, inactive config options.
        saved_identity["configs"] = {name: asdict(BacktestConfig(**values))
                                     for name, values in saved_identity["configs"].items()}
        if saved_identity != identity:
            raise ValueError("Cached policy results do not match current predictions/configs")
        return pd.read_csv(output / "comparison.csv")
    output.mkdir(parents=True, exist_ok=False)
    predictions = pd.read_csv(prediction_path, float_precision="round_trip")
    tickers = sorted(predictions.ticker.unique())
    rankings = {}
    for date, group in predictions.groupby("signal_date", sort=True):
        if (len(group) != len(tickers) or set(group.ticker) != set(tickers)
                or sorted(group.final_rank) != list(range(1, len(tickers)+1))):
            raise ValueError("Predictions must contain a complete, unique ranked universe")
        rankings[date] = group.sort_values("final_rank").ticker.tolist()
    original = pd.read_csv(source / model["label"] / "daily.csv", parse_dates=["date"])
    dates = pd.DatetimeIndex(original.date)
    raw = pd.read_parquet(price_path)
    raw = raw.loc[raw.ticker_id.isin(tickers) & (raw.date_id <= dates[-1])]
    history_dates = pd.DatetimeIndex(sorted(raw.date_id.unique()))
    history = adjusted_open_prices(raw, history_dates, tickers)
    prices = history.reindex(dates)
    base = configs["baseline_top5"]
    configs["equal_weight_universe"] = replace(base, top_k=len(tickers))
    rows, results = [], {}
    for name, cfg in configs.items():
        signals = rankings if name != "equal_weight_universe" else {date: tickers for date in dates}
        result = run_backtest(prices, signals, cfg, risk_prices=history)
        gross = run_backtest(prices, signals, replace(cfg, commission_bps=0., slippage_bps=0.), risk_prices=history)
        if name == "baseline_top5":
            np.testing.assert_allclose(result.daily.nav, original.nav, rtol=0, atol=1e-6)
        destination = output / name
        destination.mkdir()
        for field in ("daily", "trades", "positions", "cohorts", "events"):
            getattr(result, field).to_csv(destination / f"{field}.csv", index=False)
        gross.daily.to_csv(destination / "daily_gross.csv", index=False)
        (destination / "metrics.json").write_text(json.dumps({"config": asdict(cfg), "net": result.metrics,
                                                             "gross": gross.metrics}, indent=2)+"\n")
        rows.append({"strategy": name, **result.metrics, "gross_return": gross.metrics["total_return"],
                     "return_cost_drag": gross.metrics["total_return"]-result.metrics["total_return"],
                     "risk_fallback_entries": int(result.cohorts.allocation_policy.str.contains("fallback").sum())})
        results[name] = result
    table = pd.DataFrame(rows)
    table["return_delta_vs_frozen"] = table.total_return-table.loc[table.strategy.eq("baseline_top5"), "total_return"].iloc[0]
    table.to_csv(output / "comparison.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({"identity": identity, "source": str(source),
        "split": "validation", "test_evaluated": False, "frozen_baseline_reproduced": True,
        "design": "One change at a time: buffer OR inverse-volatility OR minimum-variance; no retraining",
        "risk_asof": "Only adjusted-open observations through signal date; evaluation entry/future prices excluded",
        "scope": "Exploratory validation 2023; policies not selected on an untouched test set"}, indent=2)+"\n")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for name, result in results.items():
        nav = result.daily.nav
        axes[0].plot(result.daily.date, nav/nav.iloc[0], label=name)
        axes[1].plot(result.daily.date, nav/nav.cummax()-1)
    axes[0].set(ylabel="Net NAV / initial capital", title="Independent Top-5 policy changes · validation 2023")
    axes[1].set(ylabel="Drawdown")
    axes[0].legend(fontsize=8, ncol=2)
    fig.savefig(output / "equity_and_drawdown.png", dpi=200)
    fig.savefig(output / "equity_and_drawdown.pdf")
    plt.close(fig)
    print(table[["strategy", "total_return", "annualized_sharpe", "max_drawdown", "total_cost", "risk_fallback_entries"]].to_string(index=False))
    return table


def attach_training(group, backtest, output):
    group, backtest, output = Path(group).resolve(), Path(backtest).resolve(), Path(output).resolve()
    plan = json.loads((group / "improvement_plan.json").read_text())
    rows = []
    for job in plan["jobs"]:
        summary = json.loads((group / job["name"] / "summary.json").read_text())
        metrics = json.loads((backtest / job["name"] / "metrics.json").read_text())
        if summary["head_mode"] != "return" or summary["branch_mode"] != "parallel":
            raise ValueError("Training comparison must preserve the two-encoder return-only architecture")
        rows.append({"trial": job["name"], "candidate": job["candidate"], "seed": job["seed_override"],
                     "return_ranking_weight": job["loss_overrides"]["return_ranking_weight"],
                     "epoch": summary["best_finetuned_epoch"], "selection_ndcg10": summary["best_finetuned_ndcg"],
                     "checkpoint": str(group / job["name"] / "best_finetuned.pt"), **metrics["net"]})
    table = pd.DataFrame(rows)
    controls = table.loc[table.candidate.eq("return_control")].set_index("seed")
    table["return_delta_vs_matched_control"] = [row.total_return-controls.loc[row.seed, "total_return"] for row in table.itertuples()]
    table.to_csv(output / "training_comparison.csv", index=False)
    means = table.groupby("candidate")[["total_return", "annualized_sharpe", "max_drawdown", "return_delta_vs_matched_control"]].mean()
    means.to_csv(output / "training_seed_means.csv")
    (output / "training_manifest.json").write_text(json.dumps({"training_group": str(group), "backtest": str(backtest),
        "test_evaluated": False, "selection": "Same trained-epoch NDCG@10 selection; auxiliary return rank loss uses K=5",
        "comparison": "Each trained checkpoint backtested with original equal-weight Top-5, no buffer/risk weighting",
        "seed_means": "Means across separate seed runs, not performance of an ensemble portfolio"}, indent=2)+"\n")
    print(table[["trial", "epoch", "total_return", "annualized_sharpe", "max_drawdown", "return_delta_vs_matched_control"]].to_string(index=False))
    print(means.to_string())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/backtests/us47-selected-return-only-top5-validation-2023-20261124")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Choose a model label from a source containing multiple checkpoints")
    parser.add_argument("--training-group", type=Path)
    parser.add_argument("--training-backtest", type=Path)
    args = parser.parse_args()
    if bool(args.training_group) != bool(args.training_backtest):
        parser.error("Supply both --training-group and --training-backtest")
    policy_comparison(args.source, args.output, args.model)
    if args.training_group:
        attach_training(args.training_group, args.training_backtest, args.output)
