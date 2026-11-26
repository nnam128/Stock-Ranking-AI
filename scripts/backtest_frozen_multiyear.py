"""Evaluate a locked strategy across years, without training or model selection."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.experiment import _verify_preprocessing
from stock_ranking.backtesting.metrics import annual_metrics
from stock_ranking.data import adjusted_open_prices, load_ranking_data
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.training import load_checkpoint


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(checkpoint, expected_hash, data_config, training_end):
    if sha256(checkpoint) != expected_hash:
        raise ValueError("Locked checkpoint hash changed")
    predictor = load_checkpoint(checkpoint, map_location="cpu")
    artifacts = checkpoint.parent / "data"
    saved = json.loads((artifacts / "config.json").read_text())
    train = next(split for split in saved["splits"] if split["name"] == "train")
    if train["end"] != training_end:
        raise ValueError("Unexpected training window")
    dates = json.loads((artifacts / "splits.json").read_text())["train"]["signal_dates"]
    data = load_ranking_data(data_config, dataset_overrides=saved, signal_dates={"train": dates})
    _verify_preprocessing(data, predictor, artifacts)
    if data.input_transforms.fit_last_date > training_end:
        raise ValueError("Preprocessing fitted after the declared training period")
    if (predictor.model.branch_mode != "parallel" or list(predictor.model.heads) != ["return"]
            or predictor.postprocessor.ranking_mode != "return"):
        raise ValueError("The locked strategy needs both encoders and one return head")
    return predictor, data


def forecasts(predictor, data, splits):
    rows, coverage = [], []
    for split in splits:
        for batch in data.prediction_source(split).iter_batches():
            for query in predictor.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema):
                if query.status != "ok" or len(query.items) != len(data.config.tickers):
                    raise ValueError("Incomplete input-only prediction")
                rows.extend({"signal_date": query.signal_date, "split": split, **asdict(item)} for item in query.items)
                coverage.append({"signal_date": query.signal_date, "split": split, "status": query.status,
                                 "candidates": query.eligible_count})
    frame = pd.DataFrame(rows)
    if frame.duplicated(["signal_date", "ticker"]).any():
        raise ValueError("Overlapping prediction dates across splits")
    return frame, pd.DataFrame(coverage)


def rankings(frame):
    signals = {}
    for date, group in frame.groupby("signal_date", sort=True):
        if sorted(group.final_rank) != list(range(1, len(group)+1)):
            raise ValueError("Rank sequence is incomplete")
        signals[pd.Timestamp(date)] = group.sort_values("final_rank").ticker.tolist()
    return signals


def year_ranking_metrics(frame, targets, year, end):
    # Labels are used after all input-only forecasts have been frozen. Purge the
    # year's final horizon for comparable annual diagnostics, never for signals.
    labels = targets.loc[targets.date_id.dt.year.eq(year) & targets.ranking_mask
                         & targets.label_end_date.le(end)].copy()
    labels["signal_date"] = labels.date_id.dt.strftime("%Y-%m-%d")
    joined = frame.merge(labels, left_on=["signal_date", "ticker"],
                         right_on=["signal_date", "ticker_id"], validate="one_to_one", suffixes=("", "_label"))
    rows = []
    for date, group in joined.groupby("signal_date", sort=True):
        if len(group) != 20:
            raise ValueError("Ranking metrics require complete 20-stock labeled queries")
        order = group.sort_values("final_rank").ticker.tolist()
        labels_q = dict(zip(group.ticker, group.relevance.astype(float)))
        q, scores = dict(zip(group.ticker, group.q)), dict(zip(group.ticker, -group.fused_rank_cost))
        labels_return = (group.set_index("ticker").return_log_h.rank(method="dense")-1).to_dict()
        rows.append({"signal_date": date, "q_ndcg5": ndcg_at_k(order, labels_q, 5),
            "q_ndcg10": ndcg_at_k(order, labels_q, 10),
            "q_rank_ic": spearman_rank_ic(list(scores.values()), group.q.tolist()),
            "q_ic10": spearman_rank_ic_at_k(order, scores, q, 10),
            "return_ndcg5": ndcg_at_k(order, labels_return, 5),
            "return_rank_ic": spearman_rank_ic(list(scores.values()), group.return_log_h.tolist())})
    daily = pd.DataFrame(rows)
    return daily, {**daily.drop(columns="signal_date").mean().to_dict(), "label_queries": len(daily)}


def retain(prices, signals, config, destination):
    result = run_backtest(prices, signals, config)
    gross = run_backtest(prices, signals, replace(config, commission_bps=0., slippage_bps=0.))
    destination.mkdir(parents=True)
    for name in ("daily", "trades", "positions", "cohorts", "events"):
        getattr(result, name).to_csv(destination / f"{name}.csv", index=False)
    gross.daily.to_csv(destination / "daily_gross.csv", index=False)
    (destination / "metrics.json").write_text(json.dumps({"net": result.metrics, "gross": gross.metrics,
                                                          "config": asdict(config)}, indent=2)+"\n")
    return result


def run(plan_path, output):
    torch.set_num_threads(1)
    plan = json.loads(plan_path.read_text())
    strategy_path = ROOT / plan["strategy"]
    if sha256(strategy_path) != plan["strategy_sha256"] or plan["retraining"] or plan["checkpoint_reselection"] or plan["preprocessing_refit"]:
        raise ValueError("This evaluation requires the original frozen strategy and no adaptation")
    strategy = json.loads(strategy_path.read_text())
    if strategy["portfolio"] != plan["portfolio"] or strategy["signal"]["method"] != "single":
        raise ValueError("The portfolio or prediction rule changed")
    checkpoint = strategy_path.parent / strategy["members"]["model"]["checkpoint"]
    cfg = BacktestConfig(**plan["portfolio"])
    predictor, data = load_frozen(checkpoint, plan["checkpoint_sha256"], ROOT / plan["data_config"], plan["training_end"])
    initial_weights = {name: value.clone() for name, value in predictor.model.state_dict().items()}
    output.mkdir(parents=True, exist_ok=False)
    raw = pd.read_parquet(ROOT / data.provenance["prices_path"]["path"])
    frame, coverage = forecasts(predictor, data, plan["evaluation_splits"])
    inside = frame.signal_date.ge(plan["evaluation_start"]) & frame.signal_date.le(plan["evaluation_end"])
    frame = frame.loc[inside].reset_index(drop=True)
    frame.to_csv(output / "predictions.csv", index=False)
    coverage.to_csv(output / "signal_coverage.csv", index=False)
    expected = pd.DatetimeIndex(sorted(raw.loc[raw.date_id.between(plan["evaluation_start"], plan["evaluation_end"]), "date_id"].unique()))
    signals = rankings(frame)
    if set(signals) != set(expected):
        raise ValueError("Forecast calendar must cover all evaluation sessions independently of target availability")
    prices = adjusted_open_prices(raw.loc[raw.date_id.isin(expected)], expected, data.config.tickers)
    universe_cfg = replace(cfg, top_k=len(data.config.tickers), weighting="equal", max_position_weight=1., rank_buffer=None)
    annual, combined, attributed, audits = [], [], [], []

    def cases(period_prices, period_frame):
        universe = {date: list(period_prices.columns) for date in period_prices.index}
        return {"model": (rankings(period_frame), cfg),
                "equal_weight_universe": (universe, universe_cfg),
                "buy_hold_universe": (universe, replace(universe_cfg,
                    holding_period=len(period_prices)-2, rebalance_every=len(period_prices)))}

    def yearly(period_frame, period_prices, prepared, status, source_checkpoint, source_hash):
        year = period_prices.index[0].year
        metrics_daily, metrics = year_ranking_metrics(period_frame, prepared.targets, year, period_prices.index[-1])
        year_dir = output / "annual_standalone" / str(year)
        year_dir.mkdir(parents=True)
        period_frame.to_csv(year_dir / "predictions.csv", index=False)
        metrics_daily.to_csv(year_dir / "ranking_metrics_daily.csv", index=False)
        for label, (period_signals, policy) in cases(period_prices, period_frame).items():
            result = retain(period_prices, period_signals, policy, year_dir / label)
            annual.append({"year": year, "start": str(period_prices.index[0].date()), "end": str(period_prices.index[-1].date()),
                "strategy": label, "status": status, "checkpoint": str(source_checkpoint.relative_to(ROOT)) if label == "model" else None,
                "checkpoint_sha256": source_hash if label == "model" else None,
                **(metrics if label == "model" else {}), **result.metrics})
            print(f"Annual {year} {label}: return={result.metrics['total_return']:+.6f}, Sharpe={result.metrics['annualized_sharpe']}", flush=True)
        return annual[-3]["total_return"]

    for year in sorted(prices.index.year.unique()):
        selected_prices = prices.loc[prices.index.year == year]
        selected_frame = frame.loc[pd.to_datetime(frame.signal_date).dt.year.eq(year)]
        status = "reused_validation_selection" if year == 2023 else "holdout_test" if year < 2026 else "reserve_partial_year"
        value = yearly(selected_frame, selected_prices, data, status, checkpoint, plan["checkpoint_sha256"])
        if year == 2023:
            expected_return = next(row["total_return"] for row in strategy["results"] if row["year"] == 2023)
            if abs(value-expected_return) > 1e-10:
                raise ValueError("Frozen 2023 baseline did not reproduce")
            audits.append({"check": "2023_validation_return_reproduced", "absolute_error": abs(value-expected_return)})

    historical = plan["historical_2022"]
    old_cp = ROOT / historical["checkpoint"]
    old_predictor, old_data = load_frozen(old_cp, historical["checkpoint_sha256"], ROOT / historical["data_config"], historical["training_end"])
    old_frame, _ = forecasts(old_predictor, old_data, ["validation"])
    old_dates = pd.DatetimeIndex(sorted(raw.loc[raw.date_id.dt.year.eq(2022), "date_id"].unique()))
    old_prices = adjusted_open_prices(raw.loc[raw.date_id.isin(old_dates)], old_dates, old_data.config.tickers)
    value = yearly(old_frame, old_prices, old_data, historical["status"], old_cp, historical["checkpoint_sha256"])
    expected_old = next(row["total_return"] for row in strategy["results"] if row["year"] == 2022)
    if abs(value-expected_old) > 1e-10:
        raise ValueError("Historical 2022 reference did not reproduce")
    audits.append({"check": "2022_separate_checkpoint_return_reproduced", "absolute_error": abs(value-expected_old)})

    for period in plan["continuous_periods"]:
        selected_prices = prices.loc[period["start"]:period["end"]]
        selected_frame = frame.loc[frame.signal_date.between(period["start"], period["end"])]
        for label, (period_signals, policy) in cases(selected_prices, selected_frame).items():
            destination = output / "continuous" / period["name"] / label
            result = retain(selected_prices, period_signals, policy, destination)
            table = annual_metrics(result, policy)
            table.to_csv(destination / "annual_attribution.csv", index=False)
            attributed.extend(table.assign(period=period["name"], strategy=label).to_dict("records"))
            linked = float(np.prod(1+table.total_return)-1)
            if abs(linked-result.metrics["total_return"]) > 1e-10:
                raise ValueError("Continuous yearly NAV attribution does not reconcile")
            if not np.isclose(table.total_cost.sum(), result.metrics["total_cost"], atol=1e-9, rtol=0):
                raise ValueError("Yearly costs do not reconcile to the continuous portfolio")
            crosses = int(((result.cohorts.entry_date.dt.year != result.cohorts.exit_date.dt.year)).sum())
            combined.append({"period": period["name"], "start": str(selected_prices.index[0].date()),
                "end": str(selected_prices.index[-1].date()), "strategy": label,
                "cohorts_crossing_year_end": crosses, **result.metrics})
            audits.append({"check": "continuous_annual_reconciliation", "period": period["name"],
                "strategy": label, "absolute_error": abs(linked-result.metrics["total_return"]),
                "cohorts_crossing_year_end": crosses})
            print(f"Continuous {period['name']} {label}: return={result.metrics['total_return']:+.6f}, Sharpe={result.metrics['annualized_sharpe']}", flush=True)

    for name, value in predictor.model.state_dict().items():
        torch.testing.assert_close(value, initial_weights[name], rtol=0, atol=0)
    if sha256(checkpoint) != plan["checkpoint_sha256"] or sha256(strategy_path) != plan["strategy_sha256"]:
        raise ValueError("Frozen source artifacts changed during evaluation")
    table = pd.DataFrame(annual).sort_values(["year", "strategy"])
    table.to_csv(output / "annual_comparison.csv", index=False)
    pd.DataFrame(combined).to_csv(output / "continuous_comparison.csv", index=False)
    pd.DataFrame(attributed).to_csv(output / "continuous_annual_attribution.csv", index=False)
    (output / "audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    shutil.copy2(plan_path, output / "locked_plan.json")
    frozen = output / "frozen_setup"
    model_dir = frozen / "models/model"
    model_dir.mkdir(parents=True)
    shutil.copy2(checkpoint, model_dir / "best.pt")
    shutil.copytree(checkpoint.parent / "data", model_dir / "data", ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
    for name in ("experiment.json", "summary.json", "pretraining_summary.json"):
        shutil.copy2(checkpoint.parent / name, model_dir / name)
    shutil.copy2(strategy_path, frozen / "strategy.json")
    shutil.copy2(plan_path, frozen / "locked_plan.json")
    usage = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "test_evaluated": True,
        "reserve_evaluated": True, "test_period": ["2024-01-01", "2025-12-31"],
        "reserve_period": ["2026-01-01", plan["evaluation_end"]],
        "note": "These periods have now been inspected and are no longer untouched for subsequent adaptive searches. Historical test_evaluated=false fields describe their original training/selection runs."}
    (output / "data_usage.json").write_text(json.dumps(usage, indent=2)+"\n")
    (frozen / "evaluation_data_usage.json").write_text(json.dumps(usage, indent=2)+"\n")
    with zipfile.ZipFile(output / "frozen_setup.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(frozen.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(frozen))
    manifest = {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(__file__), "plan_sha256": sha256(plan_path), "checkpoint_sha256": plan["checkpoint_sha256"],
        "historical_2022_checkpoint_sha256": historical["checkpoint_sha256"],
        "preprocessing_artifact_sha256": {p.name: sha256(p) for p in sorted((checkpoint.parent / "data").glob("*.json"))},
        "frozen_setup_zip_sha256": sha256(output / "frozen_setup.zip"), "all_weights_unchanged": True,
        "new_training": False, "new_selection": False, "test_evaluated": True, "reserve_evaluated": True,
        "prediction_queries": len(coverage), "data_source": data.provenance,
        "evaluation_end": plan["evaluation_end"], "training_end": plan["training_end"],
        "annual_runs": len(annual), "continuous_runs": len(combined),
        "scope": "2023 was reused for selection; 2024-2025 and Jan-Aug2026 evaluated once with fixed checkpoint/policy. 2022 is a distinct retrospectively selected historical validation checkpoint. No claim of an independent 2022-to-2026 holdout chain.",
        "price_policy": "Adjusted-open proxy, fractional shares, no liquidity/market impact model; fixed historical 20-ticker universe.",
        "annual_policy": plan["annual_policy"], "continuous_policy": plan["continuous_policy"]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    plot(output)
    print(table.loc[table.strategy.eq("model"), ["year", "status", "total_return", "annualized_sharpe", "max_drawdown"]].to_string(index=False))
    return table


def plot(output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for label in ("model", "equal_weight_universe", "buy_hold_universe"):
        daily = pd.read_csv(output / "continuous/holdout_2024_2026_aug" / label / "daily.csv", parse_dates=["date"])
        axes[0].plot(daily.date, daily.nav/daily.nav.iloc[0], label=label)
        axes[1].plot(daily.date, daily.nav/daily.nav.cummax()-1)
    axes[0].set(ylabel="Net NAV / initial capital", title="Frozen tail2 checkpoint · Jan 2024–Aug 2026 · no annual reset")
    axes[1].set(ylabel="Drawdown")
    axes[0].legend()
    fig.savefig(output / "holdout_equity_and_drawdown.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/us47_tail2_frozen_multiyear.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.output.resolve())
