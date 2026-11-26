"""Select on historical ranking metrics, then re-evaluate the locked protocol."""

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

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig
from stock_ranking.backtesting.metrics import annual_metrics
from stock_ranking.data import adjusted_open_prices
from stock_ranking.inference.ensemble import ReturnSignalConfig
from stock_ranking.training import load_checkpoint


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
    if len(jobs) != 24 or {year for _, year, _ in jobs} != {2022, 2023}:
        raise ValueError("Use the complete predeclared 24-run historical grid")
    if plans[0]["protocol_selection"] != plans[1]["protocol_selection"]:
        raise ValueError("Historical selection rules differ")
    output.mkdir(parents=True, exist_ok=False)
    cfg = BacktestConfig(**plans[0]["portfolio_policy"])
    raw = pd.read_parquet(ROOT / "data/interim/US_cleaned.parquet")
    cache, rows, audits, inventory, trials = {}, [], [], [], {}
    for group, year, job in jobs:
        trial = group / job["name"]
        cp = trial / "best_finetuned.pt"  # Trained epochs only, never random-head epoch0.
        trials[(job["candidate"], year, job["seed_override"])] = cp
        summary = json.loads((trial / "summary.json").read_text())
        if year not in cache:
            _, prepared = load_frozen(cp, sha256(cp), ROOT / job.get("data_config_override", "configs/data/us_47_h5.json"),
                                      "2021-12-31" if year == 2022 else "2022-12-31")
            dates = prepared.datasets["validation"].dates
            dates = dates[dates.year == year]
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, prepared.config.tickers)
            cache[year] = (prepared, prices)
        data, prices = cache[year]
        frame = predict(cp, data)
        daily, metrics = ranking_metrics(frame, pd.read_parquet(trial / "data/targets.parquet"))
        if frame.signal_date.nunique() != len(prices):
            raise ValueError("Historical inference calendar was filtered by future labels")
        destination = output / "historical" / job["name"]
        destination.mkdir(parents=True)
        frame.to_csv(destination / "predictions.csv", index=False)
        daily.to_csv(destination / "ranking_metrics_daily.csv", index=False)
        portfolio = retain(prices, rankings(frame), cfg, destination / "portfolio")
        q_error = abs(metrics["q_ndcg10"]-summary["best_finetuned_ndcg"])
        selected_metric = "q_ndcg10" if job["selection_rule"] == "q10" else "return_ndcg5"
        selection_error = abs(metrics[selected_metric]-summary["best_finetuned_selection_score"])
        if max(q_error, selection_error) > .001:
            raise ValueError("Downloaded selected checkpoint failed CPU/GPU metric replay")
        audits.append({"trial": job["name"], "cpu_gpu_q_error": q_error,
                       "cpu_gpu_selection_error": selection_error, "selected_metric": selected_metric})
        for checkpoint in sorted(trial.glob("*.pt")):
            model = load_checkpoint(checkpoint).model
            if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
                raise ValueError("Checkpoint contains nonfinite weights")
            inventory.append({"path": str(checkpoint.relative_to(ROOT)), "bytes": checkpoint.stat().st_size,
                              "sha256": sha256(checkpoint), "load_verified": True})
        if job["candidate"] == "sp0_q10":
            old_group = "us47-improve-custom-20261125T013328Z-639867" if year == 2023 else "us47-improve-custom-20261125T013326Z-5b3ea9"
            old = ROOT / "artifacts/modal" / old_group / f"tail2_{year}_seed{job['seed_override']}" / "best_finetuned.pt"
            original, repeated = load_checkpoint(old).model.state_dict(), load_checkpoint(cp).model.state_dict()
            for name in original:
                torch.testing.assert_close(original[name], repeated[name], atol=0, rtol=0)
            audits.append({"trial": job["name"], "old_baseline_bitwise_reproduced": True,
                           "prior_checkpoint": str(old.relative_to(ROOT))})
        rows.append({"trial": job["name"], "candidate": job["candidate"], "year": year, "seed": job["seed_override"],
            "spearman_weight": job["loss_overrides"]["return_spearman_weight"], "selection_rule": job["selection_rule"],
            "epoch": summary["best_finetuned_epoch"], "epochs_completed": summary["epochs_completed"],
            "checkpoint": str(cp.relative_to(ROOT)), "checkpoint_sha256": sha256(cp),
            **metrics, **portfolio.metrics})
        pd.DataFrame(rows).to_csv(output / "historical_comparison.csv", index=False)
        print(f"Historical {job['name']}: return NDCG5={metrics['return_ndcg5']:.5f}, IC={metrics['return_rank_ic']:.5f}, return={portfolio.metrics['total_return']:+.4f}", flush=True)
    history = pd.DataFrame(rows)
    controls = history.loc[history.candidate.eq("sp0_q10")].set_index(["year", "seed"])
    history["return_delta_vs_control"] = [row.total_return-controls.loc[(row.year, row.seed), "total_return"] for row in history.itertuples()]
    history.to_csv(output / "historical_comparison.csv", index=False)
    counts = history.groupby("candidate").size()
    if not counts.eq(4).all():
        raise ValueError("Incomplete two-year/two-seed protocol replication")
    metrics = ["return_ndcg5", "return_rank_ic", "q_ndcg5", "q_ndcg10", "q_rank_ic", "q_ic10",
               "total_return", "annualized_sharpe", "max_drawdown", "return_delta_vs_control"]
    means = history.groupby(["candidate", "spearman_weight", "selection_rule"], as_index=False)[metrics].mean()
    means["rule_tie_break"] = means.selection_rule.map({"q10": 0, "ret5": 1})
    means = means.sort_values(["return_ndcg5", "spearman_weight", "rule_tie_break"], ascending=[False, True, True])
    means.to_csv(output / "historical_protocol_means.csv", index=False)
    winner = means.iloc[0].candidate
    selection = {"selected_at_utc": datetime.now(timezone.utc).isoformat(), "candidate": winner,
        "rule": plans[0]["protocol_selection"], "historical_means": means.to_dict("records"),
        "test_reserve_used_for_this_selection": False, "prior_test_reserve_inspection": True,
        "scope": "Historical exploratory selection only; later periods were already inspected in prior work."}
    # Persist the choice before any 2024+ portfolio metric is computed.
    (output / "protocol_selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    (output / "checkpoint_inventory.json").write_text(json.dumps(inventory, indent=2)+"\n")
    (output / "historical_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    print(f"LOCKED historical protocol: {winner}; now evaluating already inspected later periods", flush=True)
    later, attribution = [], []
    universe_cfg = replace(cfg, top_k=20, weighting="equal", max_position_weight=1.)
    for seed in (42, 7):
        for role, candidate in (("control", "sp0_q10"), ("selected", winner)):
            cp = trials[(candidate, 2023, seed)]
            predictor, data = load_frozen(cp, sha256(cp), ROOT / "configs/data/us_47_h5.json", "2022-12-31")
            weights = {name: value.clone() for name, value in predictor.model.state_dict().items()}
            frame, coverage = forecasts(predictor, data, ["test", "reserve"])
            destination = output / "later" / f"{role}_seed{seed}"
            destination.mkdir(parents=True)
            frame.to_csv(destination / "predictions.csv", index=False)
            coverage.to_csv(destination / "signal_coverage.csv", index=False)
            dates = data.datasets["test"].dates
            dates = dates[(dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2026-08-31"))]
            if frame.signal_date.nunique() != len(dates):
                raise ValueError("Later evaluation must include the complete input-only calendar")
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
            for year in (2024, 2025, 2026):
                sub_prices = prices.loc[prices.index.year == year]
                sub_frame = frame.loc[pd.to_datetime(frame.signal_date).dt.year.eq(year)]
                daily, diag = year_ranking_metrics(sub_frame, data.targets, year, sub_prices.index[-1])
                daily.to_csv(destination / f"ranking_metrics_{year}.csv", index=False)
                result = retain(sub_prices, rankings(sub_frame), cfg, destination / str(year))
                later.append({"role": role, "candidate": candidate, "seed": seed, "period": str(year),
                              "checkpoint": str(cp.relative_to(ROOT)), **diag, **result.metrics})
                if seed == 42 and role == "control":
                    benchmark = retain(sub_prices, {date: list(prices.columns) for date in sub_prices.index},
                                       universe_cfg, output / "later/universe" / str(year))
                    later.append({"role": "equal_universe", "candidate": "universe", "seed": 0, "period": str(year), **benchmark.metrics})
            result = retain(prices, rankings(frame), cfg, destination / "continuous_2024_2026_aug")
            annual = annual_metrics(result, cfg)
            annual.to_csv(destination / "continuous_annual_attribution.csv", index=False)
            attribution.extend(annual.assign(role=role, candidate=candidate, seed=seed).to_dict("records"))
            later.append({"role": role, "candidate": candidate, "seed": seed, "period": "continuous_2024_2026_aug",
                          "checkpoint": str(cp.relative_to(ROOT)), **result.metrics})
            if seed == 42 and role == "control":
                benchmark = retain(prices, {date: list(prices.columns) for date in dates}, universe_cfg,
                                   output / "later/universe/continuous_2024_2026_aug")
                later.append({"role": "equal_universe", "candidate": "universe", "seed": 0,
                              "period": "continuous_2024_2026_aug", **benchmark.metrics})
                old = ROOT / "artifacts/backtests/us47-tail2-frozen-multiyear-20261125/continuous/holdout_2024_2026_aug/model/daily.csv"
                np.testing.assert_allclose(result.daily.nav, pd.read_csv(old).nav, atol=1e-6, rtol=0)
            for name, value in predictor.model.state_dict().items():
                torch.testing.assert_close(value, weights[name], atol=0, rtol=0)
            print(f"Later {role} seed{seed}: return={result.metrics['total_return']:+.4f}, Sharpe={result.metrics['annualized_sharpe']:.4f}, DD={result.metrics['max_drawdown']:.4f}", flush=True)
    later = pd.DataFrame(later)
    later.to_csv(output / "later_comparison.csv", index=False)
    pd.DataFrame(attribution).to_csv(output / "later_continuous_annual_attribution.csv", index=False)
    phase_checks(output, cfg)
    package = output / "historically_selected_strategy"
    main_cp = trials[(winner, 2023, 42)]
    for role, seed in (("model", 42), ("sensitivity_seed7", 7)):
        cp = trials[(winner, 2023, seed)]
        target = package / "models" / role
        target.mkdir(parents=True)
        shutil.copy2(cp, target / "best.pt")
        shutil.copytree(cp.parent / "data", target / "data", ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
        for name in ("experiment.json", "summary.json", "history.jsonl"):
            shutil.copy2(cp.parent / name, target / name)
    strategy = {"kind": "return_portfolio_strategy", "name": winner,
        "signal": asdict(ReturnSignalConfig(members=("model",))), "portfolio": asdict(cfg),
        "members": {"model": {"checkpoint": "models/model/best.pt", "sha256": sha256(main_cp)}},
        "scope": "Selected by mean historical return NDCG5 across seeds7/42 and years2022/2023. Not selected by highest later or historical portfolio return.",
        "sensitivity_seed7": "Separate evaluation checkpoint, not an ensemble member",
        "test_evaluated": True, "reserve_evaluated": True, "post_inspection_reevaluation": True}
    (package / "strategy.json").write_text(json.dumps(strategy, indent=2)+"\n")
    for filename in ("protocol_selection.json", "historical_protocol_means.csv", "historical_comparison.csv", "later_comparison.csv"):
        shutil.copy2(output / filename, package / filename)
    with zipfile.ZipFile(output / "historically_selected_strategy.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package))
    manifest = {"source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "groups": [str(g.relative_to(ROOT)) for g in groups], "training_runs": len(jobs),
        "checkpoint_count": len(inventory), "historical_portfolio_runs": len(history), "later_portfolio_runs": len(later),
        "selected_candidate": winner, "selection_uses_later_results": False, "post_inspection_reevaluation": True,
        "phase_checks": "Post-hoc diagnostics at offsets0/5/10/15, never used to reselect protocol or offset",
        "test_evaluated": True, "reserve_evaluated": True, "primary_seed": 42, "sensitivity_seed": 7,
        "portfolio_config": asdict(cfg), "data_source": cache[2023][0].provenance,
        "archive_sha256": sha256(output / "historically_selected_strategy.zip"),
        "scope": "Historical folds were reused for development, and 2024-Aug2026 had been inspected previously. No new untouched-test claim; no automatic replacement of the original frozen setup."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    plot(output, means, winner)
    print(means.to_string(index=False))
    print(later.loc[later.seed.eq(42), ["role", "candidate", "period", "total_return", "annualized_sharpe", "max_drawdown"]].to_string(index=False))
    return means, later


def phase_checks(output, cfg):
    """Post-hoc calendar sensitivity only; the historical choice stays fixed."""
    raw = pd.read_parquet(ROOT / "data/interim/US_cleaned.parquet")
    dates = pd.DatetimeIndex(sorted(raw.loc[raw.date_id.between("2024-01-01", "2026-08-31"), "date_id"].unique()))
    rows = []
    for seed in (42, 7):
        for role in ("control", "selected"):
            source = output / "later" / f"{role}_seed{seed}"
            frame = pd.read_csv(source / "predictions.csv", float_precision="round_trip")
            tickers = sorted(frame.ticker.unique())
            prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, tickers)
            signals = rankings(frame)
            for offset in (0, 5, 10, 15):
                shifted = {date: order for date, order in signals.items() if pd.Timestamp(date) >= dates[offset]}
                result = retain(prices, shifted, cfg, output / "phase_checks" / f"{role}_seed{seed}_offset{offset}")
                if offset == 0:
                    original = pd.read_csv(source / "continuous_2024_2026_aug/daily.csv")
                    np.testing.assert_allclose(result.daily.nav, original.nav, atol=1e-6, rtol=0)
                rows.append({"role": role, "seed": seed, "offset": offset, **result.metrics})
    table = pd.DataFrame(rows)
    table.to_csv(output / "phase_checks.csv", index=False)
    table.groupby(["role", "seed"]).agg(mean_return=("total_return", "mean"), min_return=("total_return", "min"),
        max_return=("total_return", "max"), mean_sharpe=("annualized_sharpe", "mean")).to_csv(output / "phase_summary.csv")
    return table


def plot(output, means, winner):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for rule in ("q10", "ret5"):
        subset = means.loc[means.selection_rule.eq(rule)].sort_values("spearman_weight")
        axes[0].plot(subset.spearman_weight, subset.return_ndcg5, marker="o", label=rule)
        axes[1].plot(subset.spearman_weight, subset.return_rank_ic, marker="o", label=rule)
    axes[0].set(xlabel="Soft Spearman coefficient", ylabel="Return NDCG@5")
    axes[1].set(xlabel="Soft Spearman coefficient", ylabel="Return Spearman IC")
    axes[0].legend(title="Epoch selection")
    fig.suptitle("Historical 2022/2023 · equal mean across two seeds and two folds")
    fig.savefig(output / "historical_ranking_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for role, path in (("original tail2", "control_seed42"), (winner, "selected_seed42"), ("equal universe20", "universe")):
        daily = pd.read_csv(output / "later" / path / "continuous_2024_2026_aug/daily.csv", parse_dates=["date"])
        axes[0].plot(daily.date, daily.nav/daily.nav.iloc[0], label=role)
        axes[1].plot(daily.date, daily.nav/daily.nav.cummax()-1)
    axes[0].set(ylabel="Net NAV / initial capital", title="Previously inspected Jan2024–Aug2026 · seed42 · frozen historical choice")
    axes[1].set(ylabel="Drawdown")
    axes[0].legend()
    fig.savefig(output / "later_equity_and_drawdown.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate([path.resolve() for path in args.groups], args.output.resolve())
