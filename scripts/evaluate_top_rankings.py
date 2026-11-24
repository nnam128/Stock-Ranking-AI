"""Evaluate exported validation predictions before ablation; never train or reselect epochs.

python scripts/evaluate_top_rankings.py artifacts/modal/us47-windows-...
"""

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


def evaluate(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "sweep_plan.json").read_text())
    dates = plan["signal_dates"]["validation"]
    features = pd.read_parquet(ROOT / "data/processed/features/US_features.parquet",
                               columns=["date_id", "ticker_id", "T03"])
    features["signal_date"] = features.date_id.dt.strftime("%Y-%m-%d")
    daily, rows = [], []
    reference_cohort = None
    for job in plan["jobs"]:
        name = f"h{job['horizon']:02d}_l{job['lookback']:03d}"
        trial = directory / name
        summary = json.loads((trial / "summary.json").read_text())
        predictions = pd.read_csv(trial / "validation_predictions.csv")
        if sorted(predictions.signal_date.unique()) != dates:
            raise ValueError(f"Unmatched prediction dates: {name}")
        cohort = set(zip(predictions.signal_date, predictions.ticker))
        if reference_cohort is not None and cohort != reference_cohort:
            raise ValueError(f"Unmatched ticker cohort: {name}")
        reference_cohort = cohort
        targets = pd.read_parquet(trial / "data/targets.parquet")
        targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
        target = targets.loc[targets.split.eq("validation") & targets.ranking_mask]
        frame = predictions.merge(target, left_on=["signal_date", "ticker"],
                                  right_on=["signal_date", "ticker_id"], validate="one_to_one")
        frame = frame.merge(features[["signal_date", "ticker_id", "T03"]],
                            on=["signal_date", "ticker_id"], validate="one_to_one")
        if len(frame) != len(predictions) or not np.isfinite(frame[["q", "T03", "return_log_h", "fused_rank_cost"]]).all().all():
            raise ValueError(f"Missing labels/features or nonfinite scores: {name}")
        records = []
        for date, group in frame.groupby("signal_date", sort=True):
            if len(group) != 20 or sorted(group.final_rank.tolist()) != list(range(1, 21)):
                raise ValueError(f"Expected a complete ranked 20-stock universe: {name}/{date}")
            labels = dict(zip(group.ticker, group.relevance.astype(float)))
            q = dict(zip(group.ticker, group.q))
            scores = dict(zip(group.ticker, -group.fused_rank_cost))
            order = group.sort_values("final_rank").ticker.tolist()
            momentum_order = group.sort_values(["T03", "ticker"], ascending=[False, True]).ticker.tolist()
            momentum_scores = dict(zip(group.ticker, group.T03))
            top = group.set_index("ticker").loc[order[:5]]
            actual_top = set(group.sort_values(["q", "ticker"], ascending=[False, True]).ticker.iloc[:5])
            gains = group.relevance.to_numpy()
            discount = 1/np.log2(np.arange(5)+2)
            ideal = (np.sort(gains)[::-1][:5]*discount).sum()
            random_ndcg = float(gains.mean()*discount.sum()/ideal)
            universe_return = float(np.expm1(group.return_log_h).mean())
            top_return = float(np.expm1(top.return_log_h).mean())
            records.append({
                "trial": name, "horizon": job["horizon"], "lookback": job["lookback"], "signal_date": date,
                "rank_ic": spearman_rank_ic(list(scores.values()), group.q.tolist()),
                "ic_at_10": spearman_rank_ic_at_k(order, scores, q, 10),
                "ndcg_at_5": ndcg_at_k(order, labels, 5),
                "ndcg_at_10": ndcg_at_k(order, labels, summary["top_k"]),
                "random_ndcg_at_5": random_ndcg,
                "momentum_ic_at_10": spearman_rank_ic_at_k(momentum_order, momentum_scores, q, 10),
                "momentum_ndcg_at_5": ndcg_at_k(momentum_order, labels, 5),
                "top5_hit_fraction": len(set(order[:5]) & actual_top)/5,
                "top5_q": float(top.q.mean()), "universe_q": float(group.q.mean()),
                "top5_q_excess": float(top.q.mean()-group.q.mean()),
                "top5_forward_return": top_return, "universe_forward_return": universe_return,
                "top5_forward_return_excess": top_return-universe_return,
            })
        metrics = pd.DataFrame(records)
        if abs(metrics.ndcg_at_10.mean()-summary["best_validation_ndcg"]) > 1e-6:
            raise ValueError(f"Prediction/summary NDCG mismatch: {name}")
        if abs(metrics.rank_ic.mean()-summary["best_validation_rank_ic"]) > 1e-6:
            raise ValueError(f"Prediction/summary IC mismatch: {name}")
        metrics["ndcg5_minus_random"] = metrics.ndcg_at_5-metrics.random_ndcg_at_5
        metrics["ndcg5_minus_momentum"] = metrics.ndcg_at_5-metrics.momentum_ndcg_at_5
        daily.extend(metrics.to_dict("records"))
        rows.append({"trial": name, "horizon": job["horizon"], "lookback": job["lookback"],
                     **{col: metrics[col].mean() for col in metrics.columns if col not in
                        ("trial", "horizon", "lookback", "signal_date")},
                     "ic_at_10_queries": int(metrics.ic_at_10.count()),
                     "positive_ic_at_10_fraction": float(metrics.ic_at_10.dropna().gt(0).mean()),
                     "checkpoint": f"{name}/best.pt",
                     "checkpoint_sha256": hashlib.sha256((trial / "best.pt").read_bytes()).hexdigest()})
    daily = pd.DataFrame(daily)
    table = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
    count, block, replicates = len(dates), max(plan["config"]["horizons"]), 2000
    rng = np.random.default_rng(plan["config"]["seed"])
    starts = rng.integers(count, size=(replicates, int(np.ceil(count/block))))
    indices = ((starts[..., None]+np.arange(block)) % count).reshape(replicates, -1)[:, :count]
    for metric in ("ic_at_10", "ndcg_at_5", "ndcg5_minus_random", "ndcg5_minus_momentum",
                   "top5_q_excess", "top5_forward_return_excess", "top5_hit_fraction"):
        matrix = daily.pivot(index="signal_date", columns="trial", values=metric).reindex(index=dates, columns=table.trial)
        if matrix.notna().sum().eq(0).any():
            raise ValueError(f"No defined queries: {metric}")
        boot = np.nanmean(matrix.to_numpy()[indices], axis=1)
        table[f"{metric}_ci_low"] = np.quantile(boot, .025, axis=0)
        table[f"{metric}_ci_high"] = np.quantile(boot, .975, axis=0)
    table = table.sort_values("ndcg_at_5", ascending=False).reset_index(drop=True)
    table.to_csv(directory / "top_rankings.csv", index=False)
    daily.to_csv(directory / "daily_top_rankings.csv", index=False)
    daily.assign(month=daily.signal_date.str[:7]).groupby(["trial", "month"])[
        ["ic_at_10", "ndcg_at_5", "ndcg5_minus_random", "top5_hit_fraction", "top5_q_excess"]
    ].mean().to_csv(directory / "monthly_top_rankings.csv")
    report = {
        "scope": "Exploratory validation diagnostics of existing global-Rank-IC-selected checkpoints",
        "validation_dates": count, "first_date": dates[0], "last_date": dates[-1], "stocks_per_date": 20,
        "ic_at_10": "Spearman(-fused_rank_cost, future q) within predicted Top 10; retain score ties",
        "ndcg_at_5": "Linear dense-rank relevance of future q; ideal Top 5 uses all 20 candidates",
        "q": "Future return divided by floored future realized volatility; configured risk-free rate is zero",
        "random_baseline": {"expected_ic_at_10": 0, "expected_top5_hit_fraction": .25,
                            "ndcg_at_5": "Exact expectation over uniformly random ticker permutations"},
        "momentum_baseline": "Descending raw T03 (past 20-session log return), ticker breaks ties",
        "forward_returns": "Mean expm1(return_log_h) over overlapping forward windows; not a portfolio backtest",
        "bootstrap": {"type": "paired circular moving block", "block_sessions": block, "replicates": replicates,
                      "confidence": .95, "multiple_comparison_adjustment": False},
        "best_ndcg_at_5_trial": table.iloc[0].trial,
        "best_ic_at_10_trial": table.sort_values("ic_at_10", ascending=False).iloc[0].trial,
        "training_performed": False, "epochs_reselected": False, "test_evaluated": False,
        "ablations_launched_by_this_evaluation": False,
    }
    (directory / "top_rankings_summary.json").write_text(json.dumps(report, indent=2)+"\n")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    for ax, metric, title in zip(axes, ("ic_at_10", "ndcg_at_5"), ("Spearman IC@10", "NDCG@5")):
        grid = table.pivot(index="horizon", columns="lookback", values=metric).sort_index().sort_index(axis=1)
        values = grid.to_numpy()
        heat = ax.imshow(values, cmap="viridis", aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.4f}", ha="center", va="center", color="white" if value < values.mean() else "black")
        ax.set(xticks=range(len(grid.columns)), xticklabels=grid.columns, yticks=range(len(grid.index)),
               yticklabels=grid.index, xlabel="Lookback (sessions)", ylabel="Horizon (sessions)", title=title)
        fig.colorbar(heat, ax=ax, shrink=.8)
    fig.suptitle(f"Existing checkpoints · {count} matched validation dates · no retraining")
    fig.savefig(directory / "top_rankings.png", dpi=250)
    fig.savefig(directory / "top_rankings.pdf")
    plt.close(fig)
    print(table[["trial", "ic_at_10", "ndcg_at_5", "random_ndcg_at_5", "momentum_ndcg_at_5",
                 "top5_hit_fraction", "top5_q_excess", "top5_forward_return_excess"]].to_string(index=False))
    print(json.dumps(report, indent=2))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory)
