"""Summarize downloaded window trials, with matched-date baselines and a heatmap.

python scripts/summarize_window_sweep.py artifacts/modal/us47-windows-...
"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.evaluation import ndcg_at_k


def summarize(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "sweep_plan.json").read_text())
    dates = plan["signal_dates"]["validation"]
    selection_metric = "rank_ic" if "rank_ic" in plan["config"]["selection_metric"] else "ndcg"
    features = pd.read_parquet(ROOT / "data/processed/features/US_features.parquet",
                               columns=["date_id", "ticker_id", "T03"])
    features["signal_date"] = features.date_id.dt.strftime("%Y-%m-%d")
    daily, rows = [], []
    for job in plan["jobs"]:
        name = f"h{job['horizon']:02d}_l{job['lookback']:03d}"
        trial = directory / name
        summary = json.loads((trial / "summary.json").read_text())
        splits = json.loads((trial / "data/splits.json").read_text())
        for split in ("train", "validation"):
            if splits[split]["signal_dates"] != plan["signal_dates"][split]:
                raise ValueError(f"Unmatched {split} dates: {name}")
        if summary["horizon"] != job["horizon"] or summary["lookback"] != job["lookback"]:
            raise ValueError(f"Trial identity mismatch: {name}")
        if not (trial / "best.pt").is_file() or not (trial / "backbone_pretrained.pt").is_file():
            raise ValueError(f"Missing downloaded checkpoints: {name}")
        predictions = pd.read_csv(trial / "validation_predictions.csv")
        if sorted(predictions.signal_date.unique()) != dates:
            raise ValueError(f"Unmatched prediction dates: {name}")
        targets = pd.read_parquet(trial / "data/targets.parquet")
        targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
        target = targets.loc[targets.split.eq("validation") & targets.ranking_mask]
        frame = predictions.merge(target, left_on=["signal_date", "ticker"],
                                  right_on=["signal_date", "ticker_id"], validate="one_to_one")
        frame = frame.merge(features[["signal_date", "ticker_id", "T03"]],
                            on=["signal_date", "ticker_id"], validate="one_to_one")
        records = []
        for date, group in frame.groupby("signal_date", sort=True):
            labels = dict(zip(group.ticker, group.relevance.astype(float)))
            score = ndcg_at_k(group.sort_values("final_rank").ticker.tolist(), labels, summary["top_k"])
            momentum = ndcg_at_k(group.sort_values(["T03", "ticker"], ascending=[False, True]).ticker.tolist(),
                                 labels, summary["top_k"])
            gains = group.relevance.to_numpy()
            discount = 1/np.log2(np.arange(summary["top_k"])+2)
            expected_random = float(gains.mean()*discount.sum()/(np.sort(gains)[::-1][:len(discount)]*discount).sum())
            x = (-group.fused_rank_cost).rank().to_numpy()
            y = group.q.rank().to_numpy()
            ic = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
            records.append({"trial": name, "horizon": job["horizon"], "lookback": job["lookback"],
                            "signal_date": date, "ndcg": score, "random_expected": expected_random,
                            "momentum20_ndcg": momentum, "rank_ic": ic})
        daily.extend(records)
        metrics = pd.DataFrame(records)
        if abs(metrics.ndcg.mean()-summary["best_validation_ndcg"]) > 1e-6:
            raise ValueError(f"Exported predictions disagree with checkpoint summary: {name}")
        if summary.get("selection_metric") == "rank_ic" and abs(metrics.rank_ic.mean()-summary["best_validation_rank_ic"]) > 1e-6:
            raise ValueError(f"Exported Rank IC disagrees with selected checkpoint: {name}")
        monthly = metrics.groupby(metrics.signal_date.str[:7]).ndcg.mean()
        rows.append({
            "trial": name, "horizon": job["horizon"], "lookback": job["lookback"],
            "validation_ndcg": metrics.ndcg.mean(), "daily_ndcg_std": metrics.ndcg.std(),
            "random_expected_ndcg": metrics.random_expected.mean(),
            "momentum20_ndcg": metrics.momentum20_ndcg.mean(),
            "mean_rank_ic": metrics.rank_ic.mean(), "worst_month_ndcg": monthly.min(),
            "rank_ic_std": metrics.rank_ic.std(), "rank_ic_queries": metrics.rank_ic.count(),
            "positive_ic_fraction": metrics.rank_ic.dropna().gt(0).mean(),
            "initial_ndcg_before_finetune": summary["initial_validation_ndcg"],
            "best_epoch": summary["best_epoch"], "epochs_completed": summary["epochs_completed"],
            "train_queries": summary["train_queries"], "validation_queries": summary["validation_queries"],
            "checkpoint": str((trial / "best.pt").relative_to(directory)),
        })
    daily = pd.DataFrame(daily)
    table = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    matrix = daily.pivot(index="signal_date", columns="trial", values="ndcg").reindex(index=dates, columns=table.trial)
    if matrix.isna().any().any():
        raise ValueError("Missing daily scores in the matched comparison")
    # Circular moving-block bootstrap preserves short-range overlap; not IID days.
    block = max(plan["config"]["horizons"])
    rng = np.random.default_rng(plan["config"]["seed"])
    count = len(dates)
    starts = rng.integers(count, size=(2000, int(np.ceil(count/block))))
    indices = ((starts[..., None]+np.arange(block)) % count).reshape(2000, -1)[:, :count]
    boot = matrix.to_numpy()[indices].mean(axis=1)
    table["ndcg_ci_low"] = np.quantile(boot, .025, axis=0)
    table["ndcg_ci_high"] = np.quantile(boot, .975, axis=0)
    ic_matrix = daily.pivot(index="signal_date", columns="trial", values="rank_ic").reindex(index=dates, columns=table.trial)
    ic_boot = np.nanmean(ic_matrix.to_numpy()[indices], axis=1)
    table["rank_ic_ci_low"] = np.quantile(ic_boot, .025, axis=0)
    table["rank_ic_ci_high"] = np.quantile(ic_boot, .975, axis=0)
    primary = "mean_rank_ic" if selection_metric == "rank_ic" else "validation_ndcg"
    table = table.sort_values(primary, ascending=False).reset_index(drop=True)
    best, second = table.iloc[0], table.iloc[1]
    columns = list(matrix.columns)
    selection_boot = ic_boot if selection_metric == "rank_ic" else boot
    difference = selection_boot[:, columns.index(best.trial)]-selection_boot[:, columns.index(second.trial)]
    selection = {
        "selected_trial": best.trial, "horizon": int(best.horizon), "lookback": int(best.lookback),
        "validation_ndcg": float(best.validation_ndcg), "checkpoint": best.checkpoint,
        "validation_rank_ic": float(best.mean_rank_ic), "selection_metric": selection_metric,
        "runner_up": second.trial,
        "best_minus_runner_up": float(best[primary]-second[primary]),
        "paired_difference_ci_95": np.quantile(difference, [.025, .975]).tolist(),
        "bootstrap": {"type": "circular_moving_block", "block_sessions": block, "replicates": 2000},
        "scope": "Exploratory selection on validation 2023, seed 42, identical train/validation signal dates",
        "test_evaluated": False,
    }
    table.to_csv(directory / "window_sweep.csv", index=False)
    daily.to_csv(directory / "daily_validation_metrics.csv", index=False)
    monthly = daily.assign(month=daily.signal_date.str[:7]).groupby(["trial", "month"]).ndcg.mean().unstack(0)
    monthly.to_csv(directory / "monthly_validation_ndcg.csv")
    (directory / "selection.json").write_text(json.dumps(selection, indent=2)+"\n")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = table.pivot(index="horizon", columns="lookback", values=primary).sort_index().sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    values = grid.to_numpy()
    heat = ax.imshow(values, cmap="viridis", aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.4f}", ha="center", va="center", color="white" if value < values.mean() else "black")
    ax.set(xticks=range(len(grid.columns)), xticklabels=grid.columns,
           yticks=range(len(grid.index)), yticklabels=grid.index,
           xlabel="Lookback (trading sessions)", ylabel="Horizon (trading sessions)",
           title=f"Validation {selection_metric} · {count} matched dates · seed 42")
    fig.colorbar(heat, ax=ax, label="Mean Spearman Rank IC" if selection_metric == "rank_ic" else "NDCG@10")
    fig.savefig(directory / "window_sweep.png", dpi=250)
    fig.savefig(directory / "window_sweep.pdf")
    plt.close(fig)
    print(table.to_string(index=False))
    print(json.dumps(selection, indent=2))
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
