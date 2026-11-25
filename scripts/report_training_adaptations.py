"""Sensitivity checks and a replayable candidate package for training experiments."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from evaluate_training_adaptations import ROOT, rankings, sha256

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.data import adjusted_open_prices
from stock_ranking.inference.ensemble import ReturnSignalConfig
from stock_ranking.training import load_checkpoint


def report(output):
    table = pd.read_csv(output / "comparison.csv")
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["split"] != "validation" or manifest["test_evaluated"]:
        raise ValueError("Report only validation experiments")
    raw_path = ROOT / manifest["prices"]["path"]
    if sha256(raw_path) != manifest["prices"]["sha256"]:
        raise ValueError("Prices changed after checkpoint replay")
    raw, cache, phases, benchmarks, control_audits = pd.read_parquet(raw_path), {}, [], [], []
    for row in table.itertuples():
        destination = ROOT / row.result_dir
        if row.year not in cache:
            original = pd.read_csv(destination / "daily.csv", parse_dates=["date"])
            dates = pd.DatetimeIndex(original.date)
            frame = pd.read_csv(destination.parent / "predictions.csv", float_precision="round_trip")
            tickers = sorted(frame.ticker.unique())
            selected = raw.loc[raw.date_id.isin(dates) & raw.ticker_id.isin(tickers)]
            prices = adjusted_open_prices(selected, dates, tickers)
            cache[row.year] = prices
            cfg = BacktestConfig(top_k=20, holding_period=20, rebalance_every=20)
            result = run_backtest(prices, {date: tickers for date in dates}, cfg)
            benchmarks.append({"year": row.year, "policy": "equal_universe20", **result.metrics})
        prices = cache[row.year]
        signals = rankings(pd.read_csv(destination.parent / "predictions.csv", float_precision="round_trip"))
        cfg = BacktestConfig(**json.loads((destination / "metrics.json").read_text())["config"])
        for offset in (0, 5, 10, 15):
            shifted = {date: order for date, order in signals.items() if pd.Timestamp(date) >= prices.index[offset]}
            result = run_backtest(prices, shifted, cfg)
            if offset == 0:
                original = pd.read_csv(destination / "daily.csv")
                np.testing.assert_allclose(result.daily.nav, original.nav, rtol=0, atol=1e-6)
            else:
                phase_dir = output / "phase_checks" / row.trial / row.selection / row.policy / f"offset{offset}"
                phase_dir.mkdir(parents=True)
                result.daily.to_csv(phase_dir / "daily.csv", index=False)
            phases.append({"trial": row.trial, "candidate": row.candidate, "selection": row.selection,
                "year": row.year, "seed": row.seed, "policy": row.policy, "offset": offset, **result.metrics})
        if row.candidate == "control" and row.selection == "q_ndcg10" and row.policy == "rank_top5":
            prior = (f"us47-improve-custom-20261124T143643Z-c7bd4c/return_control_seed{row.seed}" if row.year == 2023
                else f"us47-improve-timefold-20261124T092923Z-b2139b/return_direct_fold2022_seed{row.seed}")
            old_cp = ROOT / "artifacts/modal" / prior / "best_finetuned.pt"
            old, new = load_checkpoint(old_cp).model.state_dict(), load_checkpoint(ROOT / row.checkpoint).model.state_dict()
            if set(old) != set(new):
                raise ValueError("Control architecture changed")
            for name in old:
                torch.testing.assert_close(new[name], old[name], rtol=0, atol=0)
            control_audits.append({"trial": row.trial, "prior_checkpoint": str(old_cp.relative_to(ROOT)),
                "repeated_checkpoint": row.checkpoint, "identical_tensors": len(old), "all_weights_bitwise_equal": True})
    phases = pd.DataFrame(phases)
    phases.to_csv(output / "phase_checks.csv", index=False)
    phases.groupby(["year", "candidate", "selection", "seed", "policy"]).agg(
        mean_return=("total_return", "mean"), min_return=("total_return", "min"),
        max_return=("total_return", "max"), mean_sharpe=("annualized_sharpe", "mean")).to_csv(output / "phase_summary.csv")
    pd.DataFrame(benchmarks).to_csv(output / "universe_benchmarks.csv", index=False)
    (output / "control_reproduction_audit.json").write_text(json.dumps(control_audits, indent=2)+"\n")
    linked = table.pivot(index=["candidate", "selection", "seed", "policy"], columns="year", values="total_return")
    if linked[[2022, 2023]].isna().any().any():
        raise ValueError("Each protocol must cover both years")
    linked["linked_two_validation_fold_return"] = (1+linked[2022])*(1+linked[2023])-1
    linked.to_csv(output / "linked_two_fold_returns.csv")

    # Explicitly package a single-model candidate; quarterly protocols retain
    # their full model sequence in the downloaded run directories.
    winner = table.loc[table.year.eq(2023) & table.protocol.ne("walkforward")].sort_values("total_return", ascending=False).iloc[0]
    checkpoint = ROOT / winner.checkpoint
    package = output / "candidate_strategy"
    model_dir = package / "models/model"
    model_dir.mkdir(parents=True)
    shutil.copy2(checkpoint, model_dir / "best.pt")
    shutil.copytree(checkpoint.parent / "data", model_dir / "data", ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
    for filename in ("summary.json", "experiment.json", "pretraining_summary.json", "history.jsonl"):
        shutil.copy2(checkpoint.parent / filename, model_dir / filename)
    cfg = json.loads(((ROOT / winner.result_dir) / "metrics.json").read_text())["config"]
    records = table.loc[table.candidate.eq(winner.candidate) & table.selection.eq(winner.selection)
        & table.seed.eq(winner.seed) & table.policy.eq(winner.policy)].to_dict("records")
    payload = {"kind": "return_portfolio_strategy", "name": winner.trial, "portfolio": cfg,
        "signal": asdict(ReturnSignalConfig(members=("model",))),
        "members": {"model": {"checkpoint": "models/model/best.pt", "sha256": sha256(model_dir / "best.pt")}},
        "scope": "Highest original-calendar 2023 validation return among the static checkpoints in this search. Reused validation, not independent test evidence.",
        "results": records, "test_evaluated": False,
        "selection": {"criterion": winner.selection, "epoch": int(winner.epoch), "seed": int(winner.seed),
                      "candidate": winner.candidate},
        "2022_comparison": "Separate same-protocol model trained only through 2021, not 2023 weights run backwards."}
    (package / "strategy.json").write_text(json.dumps(payload, indent=2)+"\n")
    for filename in ("comparison.csv", "seed_means.csv", "phase_summary.csv", "linked_two_fold_returns.csv", "checkpoint_inventory.json", "manifest.json"):
        shutil.copy2(output / filename, package / filename)
    archive_path = output / "candidate_strategy.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package))
    summary = {"training_runs": 20, "main_backtests": len(table), "backtests_including_phase_checks": len(phases),
        "checkpoint_count": manifest["checkpoint_count"], "test_evaluated": False,
        "winner": winner.to_dict(), "candidate_zip_sha256": sha256(archive_path),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
            (Path(__file__), ROOT / "scripts/evaluate_training_adaptations.py")},
        "phase_policy": "Fixed offsets 0/5/10/15; initial cash waits until offset. Report original offset0, never the maximum offset.",
        "all_prior_selected_checkpoints_preserved": True,
        "scope": "2022/2023 reused validation; seed/phase means are not ensemble returns or confidence intervals."}
    (output / "report.json").write_text(json.dumps(summary, indent=2)+"\n")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    selected = table.loc[table.policy.eq("rank_top5") & table.selection.isin(("q_ndcg10", "frozen", "walkforward"))].copy()
    selected["method"] = np.where(selected.candidate.eq("walkforward"), selected.selection, selected.candidate)
    order = ["control", "ema", "swa", "tail2", "frozen", "walkforward"]
    for ax, year in zip(axes, (2022, 2023)):
        subset = selected.loc[selected.year.eq(year)]
        for i, method in enumerate(order):
            values = subset.loc[subset.method.eq(method), "total_return"]*100
            ax.bar(i, values.mean(), color="#3572a5" if method != "tail2" else "#c67930", alpha=.65)
            ax.scatter([i]*len(values), values, c="black", s=25, zorder=3)
        ax.axhline(0, color="black", lw=.7)
        ax.set(xticks=range(len(order)), xticklabels=order, ylabel="Net total return (%)",
               title=f"Validation {year} · Top-5 rank weights")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Separate seed runs: bars = mean, dots = seeds 7 and 42; reused validation")
    fig.savefig(output / "training_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output.resolve())
