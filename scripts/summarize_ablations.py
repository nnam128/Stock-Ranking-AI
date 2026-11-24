"""Validate and summarize the 3 encoder x 4 task-head ablations."""

import argparse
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

from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k


def summarize(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "ablation_plan.json").read_text())
    dates = plan["signal_dates"]["validation"]
    rows, records = [], []
    for branch in plan["branch_modes"]:
        source_hash = hashlib.sha256((directory / f"{branch}_all/backbone_pretrained.pt").read_bytes()).hexdigest()
        for head in plan["head_modes"]:
            name = f"{branch}_{head}"
            trial = directory / name
            summary = json.loads((trial / "summary.json").read_text())
            if summary.get("selection_metric") != "rank_ic":
                raise ValueError(f"Checkpoint was not selected by Rank IC: {name}")
            if summary.get("checkpoint_selection_includes_initial", False) != plan.get("checkpoint_selection_includes_initial", False):
                raise ValueError(f"Mixed checkpoint selection protocols: {name}")
            splits = json.loads((trial / "data/splits.json").read_text())
            for split in ("train", "validation"):
                if splits[split]["signal_dates"] != plan["signal_dates"][split]:
                    raise ValueError(f"Mismatched cohort: {name}/{split}")
            if head != "all" and summary["pretraining"]["source_checkpoint_sha256"] != source_hash:
                raise ValueError(f"Task heads did not share the same pretrained backbone: {name}")
            predictions = pd.read_csv(trial / "validation_predictions.csv")
            targets = pd.read_parquet(trial / "data/targets.parquet")
            targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
            targets = targets.loc[targets.split.eq("validation") & targets.ranking_mask]
            frame = predictions.merge(targets, left_on=["signal_date", "ticker"],
                                       right_on=["signal_date", "ticker_id"], validate="one_to_one")
            daily = []
            for date, group in frame.groupby("signal_date", sort=True):
                relevance = dict(zip(group.ticker, group.relevance.astype(float)))
                order = group.sort_values("final_rank").ticker.tolist()
                score = ndcg_at_k(order, relevance, summary["top_k"])
                ic = spearman_rank_ic((-group.fused_rank_cost).tolist(), group.q.tolist())
                scores = dict(zip(group.ticker, -group.fused_rank_cost))
                q = dict(zip(group.ticker, group.q))
                discounts = 1/np.log2(np.arange(5)+2)
                gains = group.relevance.to_numpy()
                random5 = float(gains.mean()*discounts.sum()/(np.sort(gains)[::-1][:5]*discounts).sum())
                ndcg5 = ndcg_at_k(order, relevance, 5)
                daily.append({"trial": name, "signal_date": date, "rank_ic": ic, "ndcg": score,
                              "ic_at_10": spearman_rank_ic_at_k(order, scores, q, 10),
                              "ndcg_at_5": ndcg5, "random_ndcg_at_5": random5,
                              "ndcg5_minus_random": ndcg5-random5})
            metric = pd.DataFrame(daily)
            if metric.signal_date.tolist() != dates:
                raise ValueError(f"Missing validation dates: {name}")
            if abs(metric.rank_ic.mean()-summary["best_validation_rank_ic"]) > 1e-6:
                raise ValueError(f"Selected checkpoint Rank IC does not match export: {name}")
            if abs(metric.ndcg.mean()-summary["best_validation_ndcg"]) > 1e-6:
                raise ValueError(f"Selected checkpoint NDCG does not match export: {name}")
            rows.append({"trial": name, "branch_mode": branch, "head_mode": head,
                         "mean_rank_ic": metric.rank_ic.mean(), "rank_ic_std": metric.rank_ic.std(),
                         "rank_ic_ir": metric.rank_ic.mean()/metric.rank_ic.std(),
                         "positive_ic_fraction": metric.rank_ic.dropna().gt(0).mean(),
                         "rank_ic_queries": metric.rank_ic.count(), "validation_ndcg": metric.ndcg.mean(),
                         "ic_at_10": metric.ic_at_10.mean(), "ndcg_at_5": metric.ndcg_at_5.mean(),
                         "random_ndcg_at_5": metric.random_ndcg_at_5.mean(),
                         "ndcg5_minus_random": metric.ndcg5_minus_random.mean(),
                         "initial_rank_ic": summary["initial_validation_rank_ic"],
                         "selected_stage": summary.get("best_selection_stage", "finetuned"),
                         "best_finetuned_rank_ic": summary.get("best_finetuned_rank_ic", summary["best_validation_rank_ic"]),
                         "finetune_delta_ic": summary.get("best_finetuned_rank_ic", summary["best_validation_rank_ic"])
                                               - summary["initial_validation_rank_ic"],
                         "parameters": summary["parameters"], "best_epoch": summary["best_epoch"],
                         "epochs_completed": summary["epochs_completed"], "checkpoint": name+"/best.pt"})
            records.extend(daily)
    table = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    daily = pd.DataFrame(records)
    matrix = daily.pivot(index="signal_date", columns="trial", values="rank_ic").reindex(index=dates, columns=table.trial)
    block = plan["selected_window"]["horizon"]
    rng = np.random.default_rng(plan["seed"])
    count = len(dates)
    starts = rng.integers(count, size=(2000, int(np.ceil(count/block))))
    indices = ((starts[..., None]+np.arange(block)) % count).reshape(2000, -1)[:, :count]
    boot = np.nanmean(matrix.to_numpy()[indices], axis=1)
    table["ic_ci_low"] = np.quantile(boot, .025, axis=0)
    table["ic_ci_high"] = np.quantile(boot, .975, axis=0)
    for metric in ("ic_at_10", "ndcg_at_5", "ndcg5_minus_random"):
        values = daily.pivot(index="signal_date", columns="trial", values=metric).reindex(index=dates, columns=table.trial)
        samples = np.nanmean(values.to_numpy()[indices], axis=1)
        table[f"{metric}_ci_low"] = np.quantile(samples, .025, axis=0)
        table[f"{metric}_ci_high"] = np.quantile(samples, .975, axis=0)
    baseline = table.loc[table.trial.eq("parallel_all"), "mean_rank_ic"].iloc[0]
    table["delta_ic_vs_full"] = table.mean_rank_ic-baseline
    table = table.sort_values("mean_rank_ic", ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    columns = list(matrix.columns)
    gap = boot[:, columns.index(best.trial)]-boot[:, columns.index("parallel_all")]
    selection = {"selected_trial": best.trial, "selection_metric": "rank_ic",
                 "horizon": plan["selected_window"]["horizon"], "lookback": plan["selected_window"]["lookback"],
                 "validation_rank_ic": float(best.mean_rank_ic), "validation_ndcg": float(best.validation_ndcg),
                 "checkpoint": best.checkpoint, "delta_ic_vs_full": float(best.delta_ic_vs_full),
                 "paired_delta_ci_95": np.quantile(gap, [.025, .975]).tolist(),
                 "bootstrap": {"type": "circular_moving_block", "sessions": block, "replicates": 2000},
                 "scope": "Validation 2023, one fixed seed, selected window, shared pretrained backbone within each encoder type",
                 "test_evaluated": False}
    table.to_csv(directory / "ablation_comparison.csv", index=False)
    daily.to_csv(directory / "daily_validation_metrics.csv", index=False)
    daily.assign(month=daily.signal_date.str[:7]).groupby(["trial", "month"]).rank_ic.mean().unstack(0).to_csv(
        directory / "monthly_rank_ic.csv")
    (directory / "selection.json").write_text(json.dumps(selection, indent=2)+"\n")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = table.pivot(index="branch_mode", columns="head_mode", values="mean_rank_ic").reindex(
        index=plan["branch_modes"], columns=plan["head_modes"])
    fig, ax = plt.subplots(figsize=(9., 4.5), layout="constrained")
    values = grid.to_numpy()
    bound = max(float(np.abs(values).max()), .01)
    heat = ax.imshow(values, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:+.4f}", ha="center", va="center", color="white" if abs(value) > .65*bound else "black")
    ax.set(xticks=range(4), xticklabels=["All 3 heads", "Return only", "Volatility only", "LTR only"],
           yticks=range(3), yticklabels=["GRU + Transformer", "GRU only", "Transformer only"],
           title=f"Spearman Rank IC · h={selection['horizon']}, L={selection['lookback']} · {count} matched dates")
    fig.colorbar(heat, ax=ax, label="Mean daily Rank IC")
    fig.savefig(directory / "ablation_rank_ic.png", dpi=250)
    fig.savefig(directory / "ablation_rank_ic.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    for ax, metric, title in zip(axes, ("ic_at_10", "ndcg_at_5"), ("Spearman IC@10", "NDCG@5")):
        values = table.pivot(index="branch_mode", columns="head_mode", values=metric).reindex(
            index=plan["branch_modes"], columns=plan["head_modes"]).to_numpy()
        heat = ax.imshow(values, cmap="viridis", aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:+.4f}" if metric == "ic_at_10" else f"{value:.4f}",
                    ha="center", va="center", color="white" if value < values.mean() else "black")
        ax.set(xticks=range(4), xticklabels=["All", "Return", "Volatility", "LTR"],
               yticks=range(3), yticklabels=["GRU + Transformer", "GRU", "Transformer"], title=title)
        fig.colorbar(heat, ax=ax, shrink=.8)
    fig.suptitle(f"Ablation · h={selection['horizon']}, L={selection['lookback']} · {count} validation dates")
    fig.savefig(directory / "ablation_top_rankings.png", dpi=250)
    fig.savefig(directory / "ablation_top_rankings.pdf")
    plt.close(fig)
    print(table.to_string(index=False))
    print(json.dumps(selection, indent=2))
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
