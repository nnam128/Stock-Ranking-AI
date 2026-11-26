"""Replay the original seed7 NDCG10≈0.6402 checkpoint without retraining."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess

from backtest_frozen_multiyear import ROOT, forecasts, load_frozen, rankings, retain, sha256, year_ranking_metrics

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig
from stock_ranking.backtesting.metrics import annual_metrics
from stock_ranking.data import adjusted_open_prices


def run(output):
    torch.set_num_threads(1)
    source = ROOT / "artifacts/selected/us47-return-only-top5-20261124"
    selection = json.loads((source / "selection_manifest.json").read_text())
    summary = json.loads((source / "summary.json").read_text())
    checkpoint = source / "best.pt"
    predictor, data = load_frozen(checkpoint, selection["checkpoint_sha256"],
        ROOT / "configs/data/us_47_h5.json", "2022-12-31")
    policies = {"original_equal_top5": BacktestConfig(**json.loads((source / "backtest_config.json").read_text()))}
    policies["rank_top5"] = replace(policies["original_equal_top5"], weighting="rank", rank_weight_decay=.5, max_position_weight=.35)
    policies["equal_universe20"] = replace(policies["original_equal_top5"], top_k=20)
    output.mkdir(parents=True, exist_ok=False)
    locked = {"checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": selection["checkpoint_sha256"],
        "seed": 7, "epoch": summary["best_finetuned_epoch"], "training_end": "2022-12-31",
        "original_validation_q_ndcg10": summary["best_finetuned_ndcg"],
        "policies": {name: asdict(cfg) for name, cfg in policies.items()},
        "new_training": False, "new_selection": False, "later_periods_already_inspected": True}
    (output / "locked_plan.json").write_text(json.dumps(locked, indent=2)+"\n")
    original_state = {name: value.clone() for name, value in predictor.model.state_dict().items()}
    frame, coverage = forecasts(predictor, data, ["validation", "test", "reserve"])
    frame.to_csv(output / "predictions.csv", index=False)
    coverage.to_csv(output / "signal_coverage.csv", index=False)
    raw = pd.read_parquet(ROOT / data.provenance["prices_path"]["path"])
    calendar = data.datasets["validation"].dates
    calendar = calendar[(calendar >= pd.Timestamp("2023-01-01")) & (calendar <= pd.Timestamp("2026-08-31"))]
    if set(frame.signal_date.unique()) != set(calendar.strftime("%Y-%m-%d")):
        raise ValueError("Forecast coverage depends on labels or has missing sessions")
    prices = adjusted_open_prices(raw.loc[raw.date_id.isin(calendar)], calendar, data.config.tickers)
    rows, audits = [], []
    for year in (2023, 2024, 2025, 2026):
        sub_prices = prices.loc[prices.index.year == year]
        sub_frame = frame.loc[pd.to_datetime(frame.signal_date).dt.year.eq(year)]
        daily_metrics, metrics = year_ranking_metrics(sub_frame, data.targets, year, sub_prices.index[-1])
        daily_metrics.to_csv(output / f"ranking_metrics_{year}.csv", index=False)
        for name, cfg in policies.items():
            signals = ({date: list(sub_prices.columns) for date in sub_prices.index}
                       if name == "equal_universe20" else rankings(sub_frame))
            result = retain(sub_prices, signals, cfg, output / "annual" / str(year) / name)
            rows.append({"period": str(year), "strategy": name,
                **(metrics if name != "equal_universe20" else {}), **result.metrics})
            if year == 2023 and name == "original_equal_top5":
                expected = selection["backtest"]["metrics"]["total_return"]
                if abs(result.metrics["total_return"]-expected) > 1e-10:
                    raise ValueError("The original +84.98% validation backtest did not reproduce")
                audits.append({"check": "original_2023_return_reproduced", "absolute_error": abs(result.metrics["total_return"]-expected)})
            print(f"{year} {name}: return={result.metrics['total_return']:+.6f}, Sharpe={result.metrics['annualized_sharpe']:.4f}, DD={result.metrics['max_drawdown']:.4f}", flush=True)
    sub_prices = prices.loc["2024-01-01":]
    sub_frame = frame.loc[frame.signal_date.ge("2024-01-01")]
    for name, cfg in policies.items():
        signals = ({date: list(sub_prices.columns) for date in sub_prices.index}
                   if name == "equal_universe20" else rankings(sub_frame))
        result = retain(sub_prices, signals, cfg, output / "continuous_2024_2026_aug" / name)
        attribution = annual_metrics(result, cfg)
        attribution.to_csv(output / "continuous_2024_2026_aug" / name / "annual_attribution.csv", index=False)
        linked_error = abs(float(np.prod(1+attribution.total_return)-1)-result.metrics["total_return"])
        if linked_error > 1e-10:
            raise ValueError("Continuous annual attribution does not reconcile")
        audits.append({"check": "continuous_annual_attribution", "strategy": name, "absolute_error": linked_error})
        rows.append({"period": "continuous_2024_2026_aug", "strategy": name, **result.metrics})
        print(f"Continuous {name}: return={result.metrics['total_return']:+.6f}, Sharpe={result.metrics['annualized_sharpe']:.4f}, DD={result.metrics['max_drawdown']:.4f}", flush=True)
    for name, value in predictor.model.state_dict().items():
        torch.testing.assert_close(value, original_state[name], atol=0, rtol=0)
    if sha256(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Original checkpoint changed")
    table = pd.DataFrame(rows)
    table.to_csv(output / "comparison.csv", index=False)
    compare_same_seed(output, table, summary["best_finetuned_ndcg"])
    (output / "audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    (output / "manifest.json").write_text(json.dumps({**locked,
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "data_source": data.provenance,
        "test_evaluated": True, "reserve_evaluated": True, "weights_unchanged": True,
        "forecast_queries": len(coverage), "runs": len(rows),
        "annual_policy": "Independent annual reset and terminal liquidation; continuous period is run separately without annual resets.",
        "metric_scope": "Original 0.6402 is validation2023 q NDCG10, not return NDCG5 or a mean across historical folds.",
        "scope": "2023 reused validation; later periods inspected previously. No new untouched-test claim. Fixed historical universe and adjusted-open proxy."}, indent=2)+"\n")
    return table


def compare_same_seed(output, original, original_ndcg):
    """Compare to already computed later runs, without training or new selection."""
    source = ROOT / "artifacts/analysis/us47-soft-spearman-20261125/later_comparison.csv"
    history_path = source.parent / "historical_comparison.csv"
    if not source.exists() or not history_path.exists():
        return
    period = "continuous_2024_2026_aug"
    base = original.loc[original.period.eq(period) & original.strategy.eq("rank_top5")].iloc[0]
    fields = ["total_return", "annualized_sharpe", "max_drawdown"]
    rows = [{"model": "original_huber_seed7", "validation2023_q_ndcg10": original_ndcg,
             **{name: base[name] for name in fields}}]
    later, history = pd.read_csv(source), pd.read_csv(history_path)
    for role in ("control", "selected"):
        row = later.loc[later.seed.eq(7) & later.role.eq(role) & later.period.eq(period)].iloc[0]
        diagnostic = history.loc[history.seed.eq(7) & history.year.eq(2023) & history.candidate.eq(row.candidate)].iloc[0]
        rows.append({"model": "tail2_seed7" if role == "control" else "tail2_soft_spearman_seed7",
            "validation2023_q_ndcg10": diagnostic.q_ndcg10, **{name: row[name] for name in fields}})
    pd.DataFrame(rows).to_csv(output / "same_seed7_rank_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())
