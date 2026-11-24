"""Fit train-only ridge ranking baselines on the same dates as the neural search."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.data import load_ranking_data
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k


def evaluate(source, output):
    plan = json.loads((source / "sweep_plan.json").read_text())
    window = json.loads((source / "selection.json").read_text())
    data = load_ranking_data(ROOT / "configs/data/us_47_h5.json",
                             dataset_overrides={"horizon": window["horizon"], "lookback": window["lookback"], "top_k": 5},
                             signal_dates=plan["signal_dates"])
    output.mkdir(parents=True, exist_ok=False)
    data.save_artifacts(output / "data")

    def queries(split, centered):
        result = []
        for sample in data.datasets[split]:
            inputs, targets = sample.batch.inputs, sample.batch.targets
            valid = (inputs.valid_mask[0] & targets.ranking_mask[0]).numpy()
            if not valid.all():
                raise ValueError("Baseline comparison requires a fully labelled universe")
            x = np.concatenate((inputs.temporal[0, :, -1].numpy(), inputs.temporal[0].mean(1).numpy(),
                                inputs.snapshot[0].numpy()), axis=1).astype(float)
            if centered:
                x -= x.mean(axis=0)
            relevance = targets.relevance[0, :, 0].numpy().astype(float)
            y = relevance/(len(relevance)-1)-.5
            result.append((sample.metadata.signal_date, list(sample.metadata.tickers), x, y, relevance))
        return result

    daily, models = [], []
    for centered in (False, True):
        train, validation = queries("train", centered), queries("validation", centered)
        x = np.concatenate([query[2] for query in train])
        y = np.concatenate([query[3] for query in train])
        mean, scale = x.mean(0), x.std(0)
        scale = np.maximum(scale, 1e-8)
        z = (x-mean)/scale
        y_mean = y.mean()
        for alpha in (.001, .01, .1, 1.):
            coefficients = np.linalg.solve(z.T@z/len(z)+alpha*np.eye(z.shape[1]), z.T@(y-y_mean)/len(z))
            name = f"ridge_{'relative' if centered else 'raw'}_{alpha:g}"
            np.savez(output / f"{name}.npz", coefficients=coefficients, feature_mean=mean,
                     feature_scale=scale, intercept=y_mean)
            models.append({"model": name, "alpha": alpha, "cross_sectional_centering": centered,
                           "features": "last temporal + lookback-mean temporal + current snapshot",
                           "training_target": "future q dense-rank / (universe size - 1) - 0.5",
                           "train_queries": len(train), "validation_queries": len(validation)})
            for date, tickers, values, _, relevance in validation:
                scores = ((values-mean)/scale)@coefficients+y_mean
                order = sorted(range(len(tickers)), key=lambda i: (-scores[i], tickers[i]))
                ordered = [tickers[i] for i in order]
                labels = dict(zip(tickers, relevance))
                daily.append({"model": name, "signal_date": date,
                              "rank_ic": spearman_rank_ic(scores.tolist(), relevance.tolist()),
                              "ic_at_10": spearman_rank_ic_at_k(ordered, dict(zip(tickers, scores)), labels, 10),
                              "ndcg_at_5": ndcg_at_k(ordered, labels, 5)})
    frame = pd.DataFrame(daily)
    table = frame.groupby("model")[["rank_ic", "ic_at_10", "ndcg_at_5"]].mean().sort_values("ndcg_at_5", ascending=False)
    frame.to_csv(output / "daily_metrics.csv", index=False)
    table.to_csv(output / "comparison.csv")
    (output / "models.json").write_text(json.dumps({"scope": "Exploratory validation baselines; not test performance",
        "test_evaluated": False, "models": models, "seed": 42, "window": window,
        "coefficient_files": "NPZ analysis artifacts; neural checkpoints retain the centralized PyTorch format"}, indent=2)+"\n")
    print(table.to_string())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.source.resolve(), args.output.resolve())
