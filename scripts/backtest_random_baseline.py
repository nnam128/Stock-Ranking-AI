"""Compare the frozen final strategy with matched random Top-5 portfolios."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import tempfile

from backtest_frozen_multiyear import ROOT, forecasts, load_frozen, rankings, retain, sha256

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.metrics import annual_metrics
from stock_ranking.backtesting.random_baseline import random_orders, simulate_rank_paths, path_metrics
from stock_ranking.data import adjusted_open_prices


def compare(metrics, model, period, offset):
    rows = []
    for name in ("total_return", "annualized_sharpe", "max_drawdown"):
        values, observed = metrics[name].to_numpy(), model[name]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite Monte Carlo metric")
        lower = name == "max_drawdown"
        better = int(np.sum(values <= observed) if lower else np.sum(values >= observed))
        fraction, n = better/len(values), len(values)
        # Wilson interval describes Monte Carlo sampling uncertainty only.
        z = 1.959963984540054
        center = (fraction+z*z/(2*n))/(1+z*z/n)
        width = z*np.sqrt(fraction*(1-fraction)/n+z*z/(4*n*n))/(1+z*z/n)
        rows.append({"period": period, "offset": offset, "metric": name, "model": observed,
                     "random_mean": values.mean(), "random_median": np.median(values),
                     "random_p025": np.quantile(values, .025), "random_p05": np.quantile(values, .05),
                     "random_p95": np.quantile(values, .95), "random_p975": np.quantile(values, .975),
                     "model_percentile_better": 100*(1-fraction),
                     "random_as_good_or_better_count": better, "paths": n,
                     "random_as_good_or_better_fraction": fraction,
                     "monte_carlo_tail_plus_one": (better+1)/(n+1),
                     "fraction_mc_ci95_low": center-width, "fraction_mc_ci95_high": center+width})
    return rows


def audit_paths(prices, orders, cfg, offset, batch, metrics, trial_ids, destination):
    rows = []
    for trial in trial_ids:
        signals = {prices.index[i-1]: prices.columns[orders[trial, slot]].tolist()
                   for slot, i in enumerate(range(offset+1, len(prices)-1, cfg.rebalance_every))}
        reference = run_backtest(prices, signals, cfg)
        error = float(np.max(np.abs(batch["nav"][trial]-reference.daily.nav)))
        if error > 1e-5:
            raise ValueError("Batched Monte Carlo failed reference-engine NAV replay")
        for key in metrics.columns:
            if key == "trial":
                continue
            np.testing.assert_allclose(metrics.iloc[trial][key], reference.metrics[key], rtol=1e-9, atol=1e-7)
        if trial in (0, 42):
            path = destination / f"reference_trial{trial}"
            path.mkdir()
            for name in ("daily", "trades", "positions", "cohorts", "events"):
                getattr(reference, name).to_csv(path / f"{name}.csv", index=False)
        rows.append({"trial": trial, "max_nav_error": error, "metrics_verified": True})
    return rows


def run(plan_path, output):
    torch.set_num_threads(1)
    plan = json.loads(plan_path.read_text())
    final_path = ROOT / plan["final_config"]
    final_hash = sha256(final_path)
    final = json.loads(final_path.read_text())
    if plan["retraining"] or plan["reselection"]:
        raise ValueError("This experiment must keep the final model frozen")
    cfg = BacktestConfig(**json.loads((ROOT / final["backtest_config"]).read_text()))
    checkpoint = ROOT / final["checkpoint"]["path"]
    predictor, data = load_frozen(checkpoint, final["checkpoint"]["sha256"],
                                 ROOT / final["data_sources"]["config_path"], "2022-12-31")
    output.mkdir(parents=True, exist_ok=False)
    locked = {**plan, "final_config_sha256": final_hash,
              "checkpoint_sha256": sha256(checkpoint), "portfolio": asdict(cfg)}
    (output / "locked_plan.json").write_text(json.dumps(locked, indent=2)+"\n")
    frame, coverage = forecasts(predictor, data, ["validation", "test", "reserve"])
    frame.to_csv(output / "model_predictions.csv", index=False)
    coverage.to_csv(output / "model_coverage.csv", index=False)
    raw = pd.read_parquet(ROOT / final["data_sources"]["prices_path"])
    dates = data.datasets["validation"].dates
    dates = dates[(dates >= pd.Timestamp("2023-01-01")) & (dates <= pd.Timestamp(plan["primary_period"][1]))]
    if set(frame.signal_date) != set(dates.strftime("%Y-%m-%d")):
        raise ValueError("Signals do not cover the full input-only calendar")
    prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
    prices.to_csv(output / "adjusted_open_prices.csv", index_label="date")
    cases = [("continuous_2024_2026_aug", 0, prices.loc[plan["primary_period"][0]:], 202400)]
    cases += [(str(year), 0, prices.loc[prices.index.year == year], year)
              for year in plan["independent_annual_diagnostics"]]
    cases += [("continuous_2024_2026_aug", offset, cases[0][2], 202400)
              for offset in plan["diagnostic_offsets"]]
    comparisons, benchmarks, audits, saved = [], [], [], []
    for period, offset, panel, stream_id in cases:
        destination = output / f"{period}_offset{offset}"
        destination.mkdir()
        current = frame.loc[frame.signal_date.isin(panel.index.strftime("%Y-%m-%d"))]
        signals = {date: order for date, order in rankings(current).items() if date >= panel.index[offset]}
        model = retain(panel, signals, cfg, destination / "model")
        annual_metrics(model, cfg).to_csv(destination / "model_continuous_annual_attribution.csv", index=False)
        if period == "continuous_2024_2026_aug" and offset == 0:
            prior = ROOT / final["recorded_result"]["source_dir"] / "continuous_2024_2026_aug/rank_top5/daily.csv"
            np.testing.assert_allclose(model.daily.nav, pd.read_csv(prior).nav, atol=1e-6, rtol=0)
            for name in ("total_return", "annualized_sharpe", "max_drawdown"):
                np.testing.assert_allclose(model.metrics[name], final["recorded_result"]["metrics"][name], atol=1e-12, rtol=0)
        entries = len(range(offset+1, len(panel)-1, cfg.rebalance_every))
        # All continuous offsets reuse the same trial-specific random sequence.
        slots = max(entries, len(range(1, len(panel)-1, cfg.rebalance_every)))
        orders = random_orders(plan["paths"], slots, len(panel.columns), plan["master_seed"], stream_id)
        batch = simulate_rank_paths(panel, orders, cfg, offset)
        metrics = pd.DataFrame(path_metrics(batch, cfg)).rename_axis("trial").reset_index()
        metrics.to_csv(destination / "random_metrics.csv", index=False)
        np.savez_compressed(destination / "random_paths.npz", nav=batch["nav"], orders=orders,
                            dates=panel.index.strftime("%Y-%m-%d").to_numpy(dtype=str),
                            tickers=np.array(panel.columns, dtype=str), entry_positions=np.arange(offset+1, len(panel)-1, cfg.rebalance_every))
        trial_ids = [trial for trial in plan["reference_audit_trials"] if trial < plan["paths"]]
        checked = audit_paths(panel, orders, cfg, offset, batch, metrics, trial_ids, destination)
        audits.extend({"period": period, "offset": offset, **item} for item in checked)
        # Also validate the model path in the batched implementation on real data.
        model_orders = np.array([[panel.columns.get_indexer(signals[panel.index[i-1]])
                                  for i in range(offset+1, len(panel)-1, cfg.rebalance_every)]])
        model_batch = simulate_rank_paths(panel, model_orders, cfg, offset)
        error = float(np.max(np.abs(model_batch["nav"][0]-model.daily.nav)))
        if error > 1e-5:
            raise ValueError("Model path failed batched/reference reconciliation")
        audits.append({"period": period, "offset": offset, "trial": "model", "max_nav_error": error})
        comparisons.extend(compare(metrics, model.metrics, period, offset))
        bands = pd.DataFrame({"date": panel.index,
                              **{f"p{q}": np.quantile(batch["nav"], q/100, axis=0) for q in (5, 25, 50, 75, 95)}})
        bands.to_csv(destination / "random_nav_bands.csv", index=False)
        for name, policy in (("equal_universe20", replace(cfg, top_k=len(panel.columns), weighting="equal", max_position_weight=1.)),
                             ("buy_hold_universe20", replace(cfg, top_k=len(panel.columns), weighting="equal", max_position_weight=1.,
                                                             rebalance_every=len(panel)+1, holding_period=len(panel)+1))):
            baseline = {date: list(panel.columns) for date in panel.index[offset:]}
            result = retain(panel, baseline, policy, destination / name)
            benchmarks.append({"period": period, "offset": offset, "strategy": name, **result.metrics})
        benchmarks.append({"period": period, "offset": offset, "strategy": "model", **model.metrics})
        pd.DataFrame(comparisons).to_csv(output / "comparison.csv", index=False)
        pd.DataFrame(benchmarks).to_csv(output / "benchmarks.csv", index=False)
        pd.DataFrame(audits).to_csv(output / "reference_engine_audit.csv", index=False)
        saved.append({"period": period, "offset": offset, "sessions": len(panel), "rebalances": entries,
                      "paths": len(metrics), "random_paths_sha256": sha256(destination / "random_paths.npz"),
                      "random_metrics_sha256": sha256(destination / "random_metrics.csv")})
        row = comparisons[-3]
        print(f"{period} offset{offset}: model={model.metrics['total_return']:+.4f}, random median={row['random_median']:+.4f}, "
              f"model percentile={row['model_percentile_better']:.2f}, random >= model={row['random_as_good_or_better_fraction']:.4f}", flush=True)
    if sha256(final_path) != final_hash or sha256(checkpoint) != final["checkpoint"]["sha256"]:
        raise ValueError("Final model changed during comparison")
    if (ROOT / "README.md").stat().st_size:
        raise ValueError("README must stay empty")
    manifest = {**locked, "status": "verified", "cases": saved, "reference_engine_audits": len(audits),
                "max_reference_nav_error": max(item["max_nav_error"] for item in audits),
                "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "script_sha256": sha256(Path(__file__)), "simulator_sha256": sha256(ROOT / "src/stock_ranking/backtesting/random_baseline.py"),
                "data_source": data.provenance, "prices_sha256": sha256(output / "adjusted_open_prices.csv"),
                "model_final_unchanged": True, "fresh_holdout": False,
                "tail_interpretation": "Conditional fraction of random paths as good or better on these prices. Wilson intervals measure Monte Carlo error only; no correction for prior model/portfolio search."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    plot(output, cfg)
    return pd.DataFrame(comparisons)


def plot(output, cfg):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source = output / "continuous_2024_2026_aug_offset0"
    metrics = pd.read_csv(source / "random_metrics.csv")
    model = json.loads((source / "model/metrics.json").read_text())["net"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, name, label in zip(axes, ("total_return", "annualized_sharpe", "max_drawdown"),
                                ("Total return", "Annualized Sharpe", "Max drawdown")):
        ax.hist(metrics[name], bins=55, color="#93b7d2", edgecolor="white")
        ax.axvline(model[name], color="#bf3b35", linewidth=2, label="Frozen model")
        ax.set(xlabel=label, ylabel="Random paths")
        ax.legend()
    fig.suptitle("10,000 matched random Top-5 portfolios · Jan2024–Aug2026 · net of costs")
    fig.savefig(output / "random_metric_distributions.png", dpi=160)
    plt.close(fig)
    band = pd.read_csv(source / "random_nav_bands.csv", parse_dates=["date"])
    observed = pd.read_csv(source / "model/daily.csv", parse_dates=["date"])
    universe = pd.read_csv(source / "equal_universe20/daily.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.fill_between(band.date, band.p5/cfg.initial_cash, band.p95/cfg.initial_cash, alpha=.25, color="#93b7d2", label="Random 5–95% pointwise band")
    ax.plot(band.date, band.p50/cfg.initial_cash, label="Random median", color="#426d8d")
    ax.plot(observed.date, observed.nav/cfg.initial_cash, label="Frozen model", color="#bf3b35")
    ax.plot(universe.date, universe.nav/cfg.initial_cash, label="Equal universe20", color="#555555")
    ax.set(ylabel="Net NAV / initial capital", title="Matched Top-5 random baseline · previously inspected period")
    ax.legend()
    fig.savefig(output / "random_equity_comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/experiments/us47_final_random_baseline.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.plan.resolve(), args.output.resolve())
