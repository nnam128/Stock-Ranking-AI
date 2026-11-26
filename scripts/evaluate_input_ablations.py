"""Historical selection of optional input features, followed by fixed diagnostics."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from evaluate_training_adaptations import ROOT, predict, ranking_metrics, rankings, sha256
from backtest_frozen_multiyear import forecasts, load_frozen, retain, year_ranking_metrics
from evaluate_soft_spearman import phase_checks

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig
from stock_ranking.backtesting.metrics import annual_metrics
from stock_ranking.data import adjusted_open_prices
from stock_ranking.inference.ensemble import ReturnSignalConfig
from stock_ranking.training import load_checkpoint


def historical_ci(daily, output):
    """Paired circular block bootstrap, average seeds first, keep years separate."""
    rng, rows = np.random.default_rng(7), []
    for candidate in sorted(daily.candidate.unique()):
        simulations, actual = [], []
        for year in (2022, 2023):
            pivot = daily.loc[daily.year.eq(year)].groupby(["signal_date", "candidate"]).q_ndcg10.mean().unstack()
            delta = (pivot[candidate]-pivot.base47).to_numpy()
            if not np.isfinite(delta).all():
                raise ValueError("Historical confidence diagnostics need identical query dates")
            starts = rng.integers(len(delta), size=(2000, int(np.ceil(len(delta)/20))))
            indices = ((starts[..., None]+np.arange(20)) % len(delta)).reshape(2000, -1)[:, :len(delta)]
            simulations.append(delta[indices].mean(axis=1))
            actual.append(delta.mean())
        low, high = np.quantile(np.mean(simulations, axis=0), [.025, .975])
        rows.append({"candidate": candidate, "mean_q_ndcg10_delta": np.mean(actual),
                     "ci95_low": low, "ci95_high": high, "block_sessions": 20, "draws": 2000})
    pd.DataFrame(rows).to_csv(output / "historical_ndcg10_delta_ci.csv", index=False)


def evaluate(groups, output):
    torch.set_num_threads(1)
    jobs, plans = [], []
    for group in groups:
        plan = json.loads((group / "improvement_plan.json").read_text())
        plans.append(plan)
        for job in plan["jobs"]:
            if not (group / job["name"] / "summary.json").is_file():
                raise ValueError(f"Download incomplete: {job['name']}")
            jobs.append((group, plan["evaluation_year"], job))
    if len(jobs) != 16 or {year for _, year, _ in jobs} != {2022, 2023}:
        raise ValueError("Use the complete two-fold, two-seed feature grid")
    output.mkdir(parents=True, exist_ok=False)
    cfg = BacktestConfig(**plans[0]["portfolio_policy"])
    raw = pd.read_parquet(ROOT / "data/interim/US_cleaned.parquet")
    rows, daily_rows, audits, inventory, cache, trials = [], [], [], [], {}, {}
    for group, year, job in jobs:
        trial = group / job["name"]
        cp = trial / "best_finetuned.pt"
        trials[(job["candidate"], year, job["seed_override"])] = cp
        summary = json.loads((trial / "summary.json").read_text())
        key = (job["candidate"], year)
        if key not in cache:
            _, data = load_frozen(cp, sha256(cp), ROOT / job.get("data_config_override", "configs/data/us_47_h5.json"),
                                  "2021-12-31" if year == 2022 else "2022-12-31")
            dates = data.datasets["validation"].dates
            dates = dates[dates.year == year]
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
            cache[key] = data, prices
        data, prices = cache[key]
        frame = predict(cp, data)
        daily, metrics = ranking_metrics(frame, pd.read_parquet(trial / "data/targets.parquet"))
        if len(prices) != frame.signal_date.nunique():
            raise ValueError("Features changed the input-only backtest calendar")
        destination = output / "historical" / job["name"]
        destination.mkdir(parents=True)
        frame.to_csv(destination / "predictions.csv", index=False)
        daily.to_csv(destination / "ranking_metrics_daily.csv", index=False)
        daily_rows.extend(daily.assign(candidate=job["candidate"], seed=job["seed_override"], year=year).to_dict("records"))
        result = retain(prices, rankings(frame), cfg, destination / "portfolio")
        error = abs(metrics["q_ndcg10"]-summary["best_finetuned_ndcg"])
        if error > .001:
            raise ValueError("Downloaded checkpoint failed CPU/GPU NDCG replay")
        audits.append({"trial": job["name"], "cpu_gpu_ndcg10_error": error})
        for path in sorted(trial.glob("*.pt")):
            model = load_checkpoint(path).model
            if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
                raise ValueError("Nonfinite checkpoint weights")
            inventory.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                              "bytes": path.stat().st_size, "load_verified": True})
        if job["candidate"] == "base47":
            original = (ROOT / "artifacts/modal/us47-improve-custom-20261124T143643Z-c7bd4c" / f"return_control_seed{job['seed_override']}/best_finetuned.pt"
                if year == 2023 else ROOT / "artifacts/modal/us47-improve-timefold-20261124T092923Z-b2139b" / f"return_direct_fold2022_seed{job['seed_override']}/best_finetuned.pt")
            old, repeated = load_checkpoint(original).model.state_dict(), load_checkpoint(cp).model.state_dict()
            for name in old:
                torch.testing.assert_close(old[name], repeated[name], atol=0, rtol=0)
            audits.append({"trial": job["name"], "prior_baseline_bitwise_reproduced": True})
        else:
            initial = load_checkpoint(trial / "backbone_pretrained.pt").model.state_dict()
            expansion = json.loads((trial / "experiment.json").read_text())["input_expansion"]
            for matrix in expansion["expanded_parameters"]:
                assert torch.count_nonzero(initial[matrix["parameter"]][:, matrix["old_inputs"]:]) == 0
            original_initial = json.loads((group / f"base47_{year}_seed{job['seed_override']}" / "initial_validation.json").read_text())
            new_initial = json.loads((trial / "initial_validation.json").read_text())
            initial_error = abs(new_initial["validation"]["final_ndcg"]-original_initial["validation"]["final_ndcg"])
            if initial_error > .001:
                raise ValueError("Zero-column expansion changed initial ranking materially")
            audits.append({"trial": job["name"], "initial_ndcg_error": initial_error, "new_columns_zero_verified": True})
        rows.append({"trial": job["name"], "candidate": job["candidate"], "year": year, "seed": job["seed_override"],
            "feature_count": len(data.config.feature_ids), "temporal_features": len(data.feature_schema.temporal_features),
            "snapshot_features": len(data.feature_schema.snapshot_features), "parameters": summary["parameters"],
            "epoch": summary["best_finetuned_epoch"], "checkpoint": str(cp.relative_to(ROOT)), "checkpoint_sha256": sha256(cp),
            **metrics, **result.metrics})
        pd.DataFrame(rows).to_csv(output / "historical_comparison.csv", index=False)
        print(f"Historical {job['name']}: q NDCG10={metrics['q_ndcg10']:.5f}, return={result.metrics['total_return']:+.4f}", flush=True)
    history = pd.DataFrame(rows)
    metric_columns = ["q_ndcg10", "q_ndcg5", "q_rank_ic", "q_ic10", "return_ndcg5", "return_rank_ic", "total_return", "annualized_sharpe", "max_drawdown"]
    if not history.groupby("candidate").size().eq(4).all():
        raise ValueError("Incomplete replication")
    means = history.groupby(["candidate", "feature_count"], as_index=False)[metric_columns].mean()
    means = means.sort_values(["q_ndcg10", "feature_count"], ascending=[False, True])
    means.to_csv(output / "historical_protocol_means.csv", index=False)
    daily = pd.DataFrame(daily_rows)
    daily.to_csv(output / "historical_daily_metrics.csv", index=False)
    historical_ci(daily, output)
    winner = means.iloc[0].candidate
    selection = {"selected_at_utc": datetime.now(timezone.utc).isoformat(), "candidate": winner,
        "rule": plans[0]["protocol_selection"], "historical_means": means.to_dict("records"),
        "test_reserve_used_for_this_selection": False, "prior_test_reserve_inspection": True}
    (output / "protocol_selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    (output / "checkpoint_inventory.json").write_text(json.dumps(inventory, indent=2)+"\n")
    (output / "historical_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    print(f"LOCKED feature choice: {winner}; evaluating already inspected later periods", flush=True)
    later = []
    for seed in (7, 42):
        for role, candidate in (("control", "base47"), ("selected", winner)):
            cp = trials[(candidate, 2023, seed)]
            predictor, data = load_frozen(cp, sha256(cp), ROOT / "configs/data/us_47_h5.json", "2022-12-31")
            frame, coverage = forecasts(predictor, data, ["test", "reserve"])
            destination = output / "later" / f"{role}_seed{seed}"
            destination.mkdir(parents=True)
            frame.to_csv(destination / "predictions.csv", index=False)
            coverage.to_csv(destination / "signal_coverage.csv", index=False)
            dates = data.datasets["test"].dates
            dates = dates[(dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2026-08-31"))]
            if frame.signal_date.nunique() != len(dates):
                raise ValueError("Incomplete later inference coverage")
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
            for year in (2024, 2025, 2026):
                sub_prices = prices.loc[prices.index.year == year]
                sub_frame = frame.loc[pd.to_datetime(frame.signal_date).dt.year.eq(year)]
                daily, diagnostics = year_ranking_metrics(sub_frame, data.targets, year, sub_prices.index[-1])
                daily.to_csv(destination / f"ranking_metrics_{year}.csv", index=False)
                result = retain(sub_prices, rankings(sub_frame), cfg, destination / str(year))
                later.append({"role": role, "candidate": candidate, "seed": seed, "period": str(year), **diagnostics, **result.metrics})
            result = retain(prices, rankings(frame), cfg, destination / "continuous_2024_2026_aug")
            annual_metrics(result, cfg).to_csv(destination / "annual_attribution.csv", index=False)
            later.append({"role": role, "candidate": candidate, "seed": seed, "period": "continuous_2024_2026_aug", **result.metrics})
            if role == "control" and seed == 7:
                prior = ROOT / "artifacts/backtests/us47-original-ndcg64-multiyear-20261125/continuous_2024_2026_aug/rank_top5/daily.csv"
                np.testing.assert_allclose(result.daily.nav, pd.read_csv(prior).nav, atol=1e-6, rtol=0)
            print(f"Later {role} seed{seed}: return={result.metrics['total_return']:+.4f}, Sharpe={result.metrics['annualized_sharpe']:.4f}", flush=True)
    later = pd.DataFrame(later)
    later.to_csv(output / "later_comparison.csv", index=False)
    phase_checks(output, cfg)
    package = output / "selected_input_strategy"
    for role, seed in (("model", 7), ("sensitivity_seed42", 42)):
        cp = trials[(winner, 2023, seed)]
        destination = package / "models" / role
        destination.mkdir(parents=True)
        shutil.copy2(cp, destination / "best.pt")
        shutil.copytree(cp.parent / "data", destination / "data", ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
        for filename in ("experiment.json", "summary.json", "history.jsonl"):
            shutil.copy2(cp.parent / filename, destination / filename)
    strategy = {"kind": "return_portfolio_strategy", "name": f"input_ablation_{winner}", "status": "experimental",
        "signal": asdict(ReturnSignalConfig(members=("model",))), "portfolio": asdict(cfg),
        "members": {"model": {"checkpoint": "models/model/best.pt", "sha256": sha256(trials[(winner, 2023, 7)])}},
        "test_evaluated": True, "reserve_evaluated": True, "scope": "Historical mean q NDCG10 choice. Later periods were inspected previously. Original finalized strategy is unchanged."}
    (package / "strategy.json").write_text(json.dumps(strategy, indent=2)+"\n")
    for filename in ("protocol_selection.json", "historical_comparison.csv", "historical_protocol_means.csv", "later_comparison.csv", "historical_ndcg10_delta_ci.csv"):
        shutil.copy2(output / filename, package / filename)
    archive = output / "selected_input_strategy.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(package))
    final_config = ROOT / "configs/final/us47_ndcg64_top5_rank.json"
    finalized = json.loads(final_config.read_text())
    if sha256(ROOT / finalized["checkpoint"]["path"]) != finalized["checkpoint"]["sha256"]:
        raise ValueError("The original finalized checkpoint changed")
    manifest = {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "groups": [str(g.relative_to(ROOT)) for g in groups], "training_runs": len(jobs),
        "checkpoint_count": len(inventory), "historical_backtests": len(history), "later_backtests": len(later),
        "selected_candidate": winner, "selected_on_later_results": False, "primary_seed": 7, "sensitivity_seed": 42,
        "feature_policy": plans[0]["optional_input_policy"], "portfolio": asdict(cfg),
        "phase_offsets": plans[0]["phase_offsets"], "archive_sha256": sha256(archive),
        "original_final_config_sha256": sha256(final_config), "original_final_checkpoint_verified_unchanged": True,
        "scope": plans[0]["scope"], "test_evaluated": True, "reserve_evaluated": True}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    plot(output, winner)
    print(means.round(6).to_string(index=False))
    print(later.loc[later.seed.eq(7), ["role", "period", "total_return", "annualized_sharpe", "max_drawdown"]].to_string(index=False))
    return means, later


def plot(output, winner):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for role, label in (("control", "final base47"), ("selected", winner)):
        daily = pd.read_csv(output / "later" / f"{role}_seed7/continuous_2024_2026_aug/daily.csv", parse_dates=["date"])
        axes[0].plot(daily.date, daily.nav/daily.nav.iloc[0], label=label)
        axes[1].plot(daily.date, daily.nav/daily.nav.cummax()-1)
    axes[0].set(ylabel="Net NAV / initial capital", title="Input ablation · seed7 · Jan2024–Aug2026 · previously inspected period")
    axes[1].set(ylabel="Drawdown")
    axes[0].legend()
    fig.savefig(output / "later_equity_and_drawdown.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate([group.resolve() for group in args.groups], args.output.resolve())
