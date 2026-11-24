"""Evaluate fixed equal-weight ensembles of trained return heads; no refitting."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.inference.ensemble import average_return_scores
from stock_ranking.inference.rank_fusion import average_descending_ranks
from summarize_improvement_search import daily_metrics


def evaluate(directory):
    plan = json.loads((directory / "improvement_plan.json").read_text())
    jobs = plan["jobs"]
    sets = {candidate: [job["name"] for job in jobs if job["candidate"] == candidate]
            for candidate in sorted({job["candidate"] for job in jobs})}
    sets["all_members"] = [job["name"] for job in jobs]
    rows, records = [], []
    for name, members in sets.items():
        frames = [pd.read_csv(directory / member / "finetuned_validation_predictions.csv", float_precision="round_trip")
                  for member in members]
        expected = set(zip(frames[0].signal_date, frames[0].ticker))
        if any(set(zip(frame.signal_date, frame.ticker)) != expected
               or frame.duplicated(["signal_date", "ticker"]).any() for frame in frames):
            raise ValueError("Ensemble members must have the same dates and tickers")
        predictions = []
        for date in sorted(frames[0].signal_date.unique()):
            scores = average_return_scores([dict(zip(group.ticker, group.predicted_return_log_h))
                for frame in frames for group in [frame.loc[frame.signal_date.eq(date)]]])
            tickers = list(scores)
            costs = average_descending_ranks(list(scores.values()))
            order = sorted(range(len(tickers)), key=lambda i: (costs[i], tickers[i]))
            predictions.extend({"signal_date": date, "ticker": tickers[i], "predicted_return_log_h": scores[tickers[i]],
                                "fused_rank_cost": costs[i], "final_rank": rank}
                               for rank, i in enumerate(order, 1))
        output = directory / f"ensemble_{name}"
        output.mkdir(exist_ok=True)
        pd.DataFrame(predictions).to_csv(output / "validation_predictions.csv", index=False)
        metrics = daily_metrics(output, "validation_predictions.csv", target_trial=directory / members[0])
        count = len(metrics)
        rng = np.random.default_rng(42)
        block = plan["selected_window"]["horizon"]
        starts = rng.integers(count, size=(2000, int(np.ceil(count/block))))
        indices = ((starts[..., None]+np.arange(block)) % count).reshape(2000, -1)[:, :count]
        row = {"ensemble": name, "members": len(members), **metrics.mean().to_dict()}
        for metric in ("ndcg_at_10", "ndcg_at_5", "ic_at_10", "rank_ic", "ndcg10_minus_random"):
            boot = np.nanmean(metrics[metric].to_numpy()[indices], axis=1)
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.quantile(boot, [.025, .975])
        rows.append(row)
        records.extend(metrics.reset_index().assign(ensemble=name).to_dict("records"))
        manifest = {"aggregation": "Equal-weight mean of physical predicted log returns, followed by descending ranks",
                    "weights_fit_on_validation": False, "test_evaluated": False,
                    "members": [{"checkpoint": f"../{member}/best_finetuned.pt", "weight": 1/len(members),
                                 "sha256": hashlib.sha256((directory / member / "best_finetuned.pt").read_bytes()).hexdigest()}
                                for member in members]}
        (output / "ensemble_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    table = pd.DataFrame(rows).sort_values("ndcg_at_10", ascending=False)
    table.to_csv(directory / "ensemble_comparison.csv", index=False)
    pd.DataFrame(records).to_csv(directory / "daily_ensemble_metrics.csv", index=False)
    print(table[["ensemble", "members", "ndcg_at_10", "ndcg_at_5", "ic_at_10", "rank_ic"]].to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    evaluate(parser.parse_args().directory.resolve())
