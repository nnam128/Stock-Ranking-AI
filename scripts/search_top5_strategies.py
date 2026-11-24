"""Fixed ensemble/momentum/cohort experiments and replayable strategy packages."""

import argparse
from dataclasses import asdict, replace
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

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.experiment import backtest_checkpoints
from stock_ranking.data import adjusted_open_prices
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.inference.ensemble import ReturnSignalConfig, build_return_signals


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rankings_from_frame(frame):
    return {pd.Timestamp(date): (group.sort_values("final_rank").ticker.tolist()
            if group.trade_allowed.all() else []) for date, group in frame.groupby("signal_date", sort=True)}


def forecast_metrics(frame, target_path):
    targets = pd.read_parquet(target_path)
    targets = targets.loc[targets.split.eq("validation") & targets.ranking_mask].copy()
    targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
    joined = frame.merge(targets[["signal_date", "ticker_id", "q", "relevance"]],
                         left_on=["signal_date", "ticker"], right_on=["signal_date", "ticker_id"], validate="one_to_one")
    metrics = []
    for _, group in joined.groupby("signal_date", sort=True):
        ordered = group.sort_values("final_rank").ticker.tolist()
        labels, truth = dict(zip(group.ticker, group.relevance)), dict(zip(group.ticker, group.q))
        scores = dict(zip(group.ticker, group.strategy_score))
        metrics.append({"ndcg_at_5": ndcg_at_k(ordered, labels, 5), "ndcg_at_10": ndcg_at_k(ordered, labels, 10),
            "rank_ic": spearman_rank_ic(group.strategy_score.tolist(), group.q.tolist()),
            "ic_at_10": spearman_rank_ic_at_k(ordered, scores, truth, 10)})
    result = pd.DataFrame(metrics).mean().to_dict()
    result["metric_queries"] = len(metrics)
    return result


def save_result(result, destination, cfg, *, full=True, gross=None):
    destination.mkdir(parents=True, exist_ok=False)
    fields = ("daily", "trades", "positions", "cohorts", "events") if full else ("daily",)
    for field in fields:
        getattr(result, field).to_csv(destination / f"{field}.csv", index=False)
    if gross is not None:
        gross.daily.to_csv(destination / "daily_gross.csv", index=False)
    (destination / "metrics.json").write_text(json.dumps({"config": asdict(cfg), "net": result.metrics,
        "gross": gross.metrics if gross is not None else None}, indent=2)+"\n")


def load_fold(fold):
    source = ROOT / fold["source_backtest"]
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["split"] != "validation" or manifest["test_evaluated"]:
        raise ValueError("Search is restricted to saved validation forecasts")
    by_label = {model["label"]: model for model in manifest["models"]}
    frames, member_paths, identities, reference_artifacts = {}, {}, {}, None
    for name, member in fold["members"].items():
        path = ROOT / member["checkpoint"]
        model = by_label[member["prediction_label"]]
        if sha(path) != model["checkpoint_sha256"]:
            raise ValueError("Forecast checkpoint hash changed")
        config = json.loads((path.parent / "data/config.json").read_text())
        train = next(partition for partition in config["splits"] if partition["name"] == "train")
        validation = next(partition for partition in config["splits"] if partition["name"] == "validation")
        if (pd.Timestamp(train["end"]) >= pd.Timestamp(validation["start"])
                or pd.Timestamp(validation["start"]).year != fold["year"]):
            raise ValueError("Fold does not respect the declared chronological train/evaluation dates")
        artifacts = [json.loads((path.parent / "data" / filename).read_text()) for filename in
                     ("feature_schema.json", "input_transforms.json", "target_transforms.json", "splits.json")]
        if reference_artifacts is not None and artifacts != reference_artifacts:
            raise ValueError("Ensemble members must share features, preprocessing and retained dates")
        reference_artifacts = artifacts
        prediction = source / member["prediction_label"] / "predictions.csv"
        frames[name] = pd.read_csv(prediction, float_precision="round_trip")
        member_paths[name] = path
        identities[name] = {"checkpoint": str(path), "sha256": sha(path), "predictions_sha256": sha(prediction),
                            "train_end": train["end"], "evaluation_start": validation["start"]}
    first = next(iter(fold["members"].values()))
    original = pd.read_csv(source / first["prediction_label"] / "daily.csv", parse_dates=["date"])
    dates = pd.DatetimeIndex(original.date)
    first_model = by_label[first["prediction_label"]]
    price_path = ROOT / first_model["data_source"]["prices_path"]["path"]
    if sha(price_path) != first_model["data_source"]["prices_path"]["sha256"]:
        raise ValueError("Prices changed since the recorded inference/backtest")
    raw = pd.read_parquet(price_path)
    tickers = sorted(next(iter(frames.values())).ticker.unique())
    raw = raw.loc[raw.ticker_id.isin(tickers) & (raw.date_id <= dates[-1])]
    history = adjusted_open_prices(raw, pd.DatetimeIndex(sorted(raw.date_id.unique())), tickers)
    prices = history.reindex(dates)
    reference = (ROOT / fold["reference_targets"] if fold.get("reference_targets")
                 else next(iter(member_paths.values())).parent / "data/targets.parquet")
    return source, frames, member_paths, identities, prices, history, reference


def search(config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    plan = json.loads(config_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    base = BacktestConfig(**json.loads((ROOT / plan["base_backtest_config"]).read_text()))
    rows, phase_rows, fold_inputs = [], [], {}
    for fold in plan["folds"]:
        year = fold["year"]
        source, frames, paths, identities, prices, history, targets = load_fold(fold)
        fold_inputs[year] = {"paths": paths, "identities": identities}
        dates = prices.index
        scores_cache, metrics_cache = {}, {}
        for job in plan["strategies"]:
            name = job["name"]
            cfg = replace(base, rebalance_every=job["rebalance_every"], **job.get("portfolio_overrides", {}))
            if job["signal"] is None:
                cfg = replace(cfg, top_k=len(prices.columns))
                rankings = {date: list(prices.columns) for date in dates}
                diagnostics = {}
                blocked = 0
            else:
                policy = ReturnSignalConfig(**job["signal"])
                key = json.dumps(asdict(policy), sort_keys=True)
                if key not in scores_cache:
                    scores_cache[key] = build_return_signals(frames, policy, price_history=history)
                    metrics_cache[key] = forecast_metrics(scores_cache[key], targets)
                frame = scores_cache[key]
                rankings = rankings_from_frame(frame)
                blocked = int(frame.groupby("signal_date").trade_allowed.first().eq(False).sum())
                diagnostics = metrics_cache[key]
            for offset in plan["phase_offsets"]:
                if offset and name not in plan["phase_strategies"]:
                    continue
                active_signals = {date: items for date, items in rankings.items() if date >= dates[offset]}
                result = run_backtest(prices, active_signals, cfg)
                max_names = int(result.positions.groupby("date").ticker.nunique().max()) if len(result.positions) else 0
                row = {"year": year, "strategy": name, "phase_offset": offset, "rebalance_every": cfg.rebalance_every,
                       "top_k_per_cohort": cfg.top_k, "max_concurrent_names": max_names,
                       "blocked_signal_queries": blocked, **result.metrics, **diagnostics}
                if offset == 0:
                    gross = run_backtest(prices, active_signals, replace(cfg, commission_bps=0., slippage_bps=0.))
                    row["gross_return"] = gross.metrics["total_return"]
                    destination = output / str(year) / name
                    save_result(result, destination, cfg, gross=gross)
                    if job["signal"] is not None:
                        frame.to_csv(destination / "signals.csv", index=False)
                    if name in ("model_seed7", "model_seed42"):
                        alias = name.removeprefix("model_")
                        original = pd.read_csv(source / fold["members"][alias]["prediction_label"] / "daily.csv")
                        np.testing.assert_allclose(result.daily.nav, original.nav, rtol=0, atol=1e-6)
                    (destination / "strategy.json").write_text(json.dumps({"signal": job["signal"], "portfolio": asdict(cfg),
                        "members": identities, "maximum_names": max_names,
                        "signal_score_is_predicted_return": policy.method in ("single", "mean") if job["signal"] else False}, indent=2)+"\n")
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
                    print(f"{year} {name}: return={row['total_return']:.4f} Sharpe={row['annualized_sharpe']} max_names={max_names}", flush=True)
                else:
                    save_result(result, output / "phase_checks" / str(year) / f"{name}_offset{offset}", cfg, full=False)
                phase_rows.append(row)
        (output / str(year) / "source_manifest.json").write_text(json.dumps({"source": str(source), "members": identities,
            "price_history_last_date": history.index[-1].date().isoformat(), "test_evaluated": False}, indent=2)+"\n")
    table, phases = pd.DataFrame(rows), pd.DataFrame(phase_rows)
    controls = table.loc[table.strategy.eq("model_seed42")].set_index("year")
    table["return_delta_vs_seed42"] = [row.total_return-controls.loc[row.year, "total_return"] for row in table.itertuples()]
    table.to_csv(output / "comparison.csv", index=False)
    phases.to_csv(output / "phase_checks.csv", index=False)
    phase_summary = phases.groupby(["year", "strategy"]).agg(return_min=("total_return", "min"),
        return_mean=("total_return", "mean"), return_max=("total_return", "max"), sharpe_mean=("annualized_sharpe", "mean"))
    phase_summary.to_csv(output / "phase_summary.csv")
    view = table.loc[~table.strategy.str.startswith("universe_")].pivot(index="strategy", columns="year", values="total_return")
    view["linked_two_fold_return"] = np.prod(1+view.to_numpy(), axis=1)-1
    view.to_csv(output / "two_fold_returns.csv")
    best_name = table.loc[table.year.eq(2023) & ~table.strategy.str.startswith("universe_")].sort_values("total_return", ascending=False).iloc[0].strategy
    best_job = next(job for job in plan["strategies"] if job["name"] == best_name)
    package = output / "candidate_strategy"
    package.mkdir()
    signal = ReturnSignalConfig(**best_job["signal"])
    roles = signal.members or ("seed42",)
    members = {}
    for role in roles:
        checkpoint = fold_inputs[2023]["paths"][role]
        destination = package / "models" / role
        destination.mkdir(parents=True)
        shutil.copy2(checkpoint, destination / "best.pt")
        shutil.copytree(checkpoint.parent / "data", destination / "data", ignore=shutil.ignore_patterns("*.parquet", "*.csv"))
        for filename in ("summary.json", "experiment.json"):
            shutil.copy2(checkpoint.parent / filename, destination / filename)
        members[role] = {"checkpoint": f"models/{role}/best.pt", "sha256": sha(destination / "best.pt")}
    portfolio = replace(base, rebalance_every=best_job["rebalance_every"], **best_job.get("portfolio_overrides", {}))
    payload = {"kind": "return_portfolio_strategy", "name": best_name, "signal": asdict(signal), "portfolio": asdict(portfolio),
               "members": members, "scope": "Highest 2023 validation return in this fixed search; inspect 2022 and phase checks; not a new holdout result",
               "results": table.loc[table.strategy.eq(best_name)].to_dict("records"), "test_evaluated": False}
    (package / "strategy.json").write_text(json.dumps(payload, indent=2)+"\n")
    for filename in ("comparison.csv", "phase_summary.csv", "two_fold_returns.csv"):
        shutil.copy2(output / filename, package / filename)
    with zipfile.ZipFile(output / "candidate_strategy.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in package.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(package))
    source_files = [ROOT / "src/stock_ranking/inference/ensemble.py", ROOT / "src/stock_ranking/backtesting/engine.py", Path(__file__)]
    report = {"plan_sha256": sha(config_path), "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in source_files},
              "main_runs": len(table), "phase_runs_including_main": len(phases), "best_2023_strategy": best_name,
              "best_strategy_results": payload["results"], "test_evaluated": False, "new_training": False,
              "candidate_zip_sha256": sha(output / "candidate_strategy.zip"),
              "scope": plan["selection_scope"], "all_previous_selected_checkpoints_preserved": True}
    (output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(view.sort_values("linked_two_fold_return", ascending=False).to_string())
    print(json.dumps(report, indent=2))
    return report


def replay(strategy_path, data_config, output, split="validation"):
    """Replay an exported rule with checkpoint inference, not cached future rankings."""
    strategy_path, output = Path(strategy_path).resolve(), Path(output).resolve()
    payload = json.loads(strategy_path.read_text())
    if payload["kind"] != "return_portfolio_strategy":
        raise ValueError("Expected a return portfolio strategy JSON")
    checkpoints = {}
    for role, member in payload["members"].items():
        path = strategy_path.parent / member["checkpoint"]
        if sha(path) != member["sha256"]:
            raise ValueError("Exported model checkpoint hash changed")
        checkpoints[role] = path
    output.mkdir(parents=True, exist_ok=False)
    cfg = BacktestConfig(**payload["portfolio"])
    backtest_checkpoints(checkpoints, cfg, data_config=data_config, output_dir=output / "members", split=split)
    frames = {role: pd.read_csv(output / "members" / role / "predictions.csv", float_precision="round_trip") for role in checkpoints}
    original = pd.read_csv(output / "members" / next(iter(checkpoints)) / "daily.csv", parse_dates=["date"])
    config = json.loads(Path(data_config).read_text())
    raw = pd.read_parquet(ROOT / config["prices_path"])
    dates = pd.DatetimeIndex(original.date)
    tickers = sorted(next(iter(frames.values())).ticker.unique())
    raw = raw.loc[raw.ticker_id.isin(tickers) & (raw.date_id <= dates[-1])]
    history = adjusted_open_prices(raw, pd.DatetimeIndex(sorted(raw.date_id.unique())), tickers)
    frame = build_return_signals(frames, ReturnSignalConfig(**payload["signal"]), price_history=history)
    rankings = rankings_from_frame(frame)
    result = run_backtest(history.reindex(dates), rankings, cfg)
    gross = run_backtest(history.reindex(dates), rankings, replace(cfg, commission_bps=0., slippage_bps=0.))
    save_result(result, output / "strategy", cfg, gross=gross)
    frame.to_csv(output / "strategy/signals.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({"strategy_sha256": sha(strategy_path), "split": split,
        "test_evaluated": split == "test", "metrics": result.metrics}, indent=2)+"\n")
    print(json.dumps(result.metrics, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments/us47_top5_signal_search.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--data-config", type=Path, default=ROOT / "configs/data/us_47_h5.json")
    parser.add_argument("--split", choices=("validation", "test", "reserve"), default="validation")
    args = parser.parse_args()
    if args.replay:
        replay(args.replay, args.data_config, args.output, args.split)
    else:
        search(args.config, args.output)
