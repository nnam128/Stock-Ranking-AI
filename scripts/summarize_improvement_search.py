"""Compare Top-5 search trials, audit downloaded checkpoints, and nominate replications."""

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
import torch

from stock_ranking.data import load_ranking_data
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.training import FinalRankingValidator, load_checkpoint


def daily_metrics(trial, filename, *, target_trial=None):
    predictions = pd.read_csv(trial / filename, float_precision="round_trip")
    targets = pd.read_parquet((target_trial or trial) / "data/targets.parquet")
    targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
    targets = targets.loc[targets.split.eq("validation") & targets.ranking_mask]
    frame = predictions.merge(targets, left_on=["signal_date", "ticker"],
                               right_on=["signal_date", "ticker_id"], validate="one_to_one")
    if len(frame) != len(predictions):
        raise ValueError("Missing future labels in exported validation predictions")
    result = []
    for date, group in frame.groupby("signal_date", sort=True):
        if len(group) != 20 or sorted(group.final_rank) != list(range(1, 21)):
            raise ValueError("Expected the same complete 20-stock universe")
        ordered = group.sort_values("final_rank").ticker.tolist()
        labels = dict(zip(group.ticker, group.relevance.astype(float)))
        q = dict(zip(group.ticker, group.q))
        scores = dict(zip(group.ticker, -group.fused_rank_cost))
        top = group.set_index("ticker").loc[ordered[:5]]
        truth = set(group.sort_values(["q", "ticker"], ascending=[False, True]).ticker.iloc[:5])
        discount = 1/np.log2(np.arange(5)+2)
        gains = group.relevance.to_numpy()
        random5 = float(gains.mean()*discount.sum()/(np.sort(gains)[::-1][:5]*discount).sum())
        discount10 = 1/np.log2(np.arange(10)+2)
        random10 = float(gains.mean()*discount10.sum()/(np.sort(gains)[::-1][:10]*discount10).sum())
        result.append({"signal_date": date, "ndcg_at_5": ndcg_at_k(ordered, labels, 5),
                       "ndcg_at_10": ndcg_at_k(ordered, labels, 10),
                       "rank_ic": spearman_rank_ic(list(scores.values()), group.q.tolist()),
                       "ic_at_10": spearman_rank_ic_at_k(ordered, scores, q, 10),
                       "ndcg5_minus_random": ndcg_at_k(ordered, labels, 5)-random5,
                       "ndcg10_minus_random": ndcg_at_k(ordered, labels, 10)-random10,
                       "top5_hit_fraction": len(set(ordered[:5]) & truth)/5,
                       "top5_forward_return_excess": np.expm1(top.return_log_h).mean()-np.expm1(group.return_log_h).mean()})
    return pd.DataFrame(result).set_index("signal_date")


def summarize(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "improvement_plan.json").read_text())
    dates = (plan["signal_dates"] or json.loads((directory / plan["jobs"][0]["name"] / "data/splits.json").read_text()))["validation"]
    if isinstance(dates, dict):
        dates = dates["signal_dates"]
    window = plan["selected_window"]
    primary = plan.get("primary_metric", "ndcg_at_5")
    reference_trial = directory.parent / plan["evaluation_reference_trial"] if plan.get("evaluation_reference_trial") else None
    data = load_ranking_data(ROOT / plan.get("data_config", "configs/data/us_47_h5.json"),
                             dataset_overrides={"horizon": window["horizon"], "lookback": window["lookback"],
                                                "top_k": int(primary.rsplit("_", 1)[-1])},
                             signal_dates=plan["signal_dates"])
    data_cache = {(window["horizon"], window["lookback"]): data}
    rng = np.random.default_rng(42)
    count, block = len(dates), window["horizon"]
    starts = rng.integers(count, size=(2000, int(np.ceil(count/block))))
    indices = ((starts[..., None]+np.arange(block)) % count).reshape(2000, -1)[:, :count]

    def ci(values):
        return np.quantile(np.nanmean(np.asarray(values)[indices], axis=1), [.025, .975])

    rows, daily, audits = [], [], []
    for job in plan["jobs"]:
        name = job["name"]
        key = (job["horizon"], job["lookback"])
        if key not in data_cache:
            data_cache[key] = load_ranking_data(ROOT / plan.get("data_config", "configs/data/us_47_h5.json"),
                dataset_overrides={"horizon": key[0], "lookback": key[1], "top_k": int(primary.rsplit("_", 1)[-1])},
                signal_dates=plan["signal_dates"])
        trial_data = data_cache[key]
        trial = directory / name
        summary = json.loads((trial / "summary.json").read_text())
        if summary["selection_metric"] != "ndcg" or summary["top_k"] not in (5, 10):
            raise ValueError(f"Wrong selection metric: {name}")
        checkpoints = {stage: load_checkpoint(trial / filename) for stage, filename in
                       (("selected", "best.pt"), ("trained", "best_finetuned.pt"))}
        initial_path = trial / "backbone_pretrained.pt"
        initial = load_checkpoint(initial_path) if initial_path.is_file() else None
        if job["training_overrides"].get("freeze_encoders"):
            if initial is None:
                raise ValueError("Frozen trials require an initial encoder snapshot")
            for key, value in checkpoints["trained"].model.state_dict().items():
                if key.startswith(("temporal_encoder.", "cross_sectional_encoder.")):
                    torch.testing.assert_close(value, initial.model.state_dict()[key], rtol=0, atol=0)
        for stage, filename in (("selected", "validation_predictions.csv"), ("trained", "finetuned_validation_predictions.csv")):
            native_metrics = daily_metrics(trial, filename).reindex(dates)
            if native_metrics.ndcg_at_5.isna().any():
                raise ValueError(f"Unmatched validation dates: {name}")
            expected = summary["best_validation_ndcg" if stage == "selected" else "best_finetuned_ndcg"]
            if abs(native_metrics[f"ndcg_at_{summary['top_k']}"].mean()-expected) > 1e-6:
                raise ValueError(f"Export disagrees with selected weights: {name}/{stage}")
            cpu = FinalRankingValidator(trial_data.validation_source(), checkpoints[stage].postprocessor,
                                        selection_metric="ndcg").evaluate(checkpoints[stage].model)
            if abs(cpu.final_ndcg-expected) > .001:
                raise ValueError(f"CPU/GPU NDCG mismatch: {name}/{stage}")
            audits.append({"trial": name, "stage": stage, "selection_top_k": summary["top_k"],
                           "cpu_selection_ndcg": cpu.final_ndcg, "gpu_selection_ndcg": expected,
                           "absolute_error": abs(cpu.final_ndcg-expected)})
            metrics = daily_metrics(trial, filename, target_trial=reference_trial).reindex(dates) if reference_trial else native_metrics
            if metrics.ndcg_at_5.isna().any():
                raise ValueError("Evaluation reference must cover the same dates and tickers")
            row = {"trial": name, "candidate": job["candidate"], "seed": job["seed_override"], "stage": stage,
                   "horizon": job["horizon"], "lookback": job["lookback"],
                   "epoch": summary["best_epoch" if stage == "selected" else "best_finetuned_epoch"],
                   "initial_selection_ndcg": summary["initial_validation_ndcg"], "selection_top_k": summary["top_k"],
                   "native_selection_ndcg": expected, "parameters": summary["parameters"],
                   **metrics.mean().to_dict(), "checkpoint": f"{name}/{'best.pt' if stage == 'selected' else 'best_finetuned.pt'}"}
            for metric in ("ndcg_at_5", "ndcg_at_10", "ic_at_10", "rank_ic", "ndcg5_minus_random", "ndcg10_minus_random", "top5_forward_return_excess"):
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci(metrics[metric])
            rows.append(row)
            daily.extend(metrics.reset_index().assign(trial=name, candidate=job["candidate"],
                                                       seed=job["seed_override"], stage=stage).to_dict("records"))
        print(f"Verified {name}: selected={summary['best_validation_ndcg']:.4f}; "
              f"trained={summary['best_finetuned_ndcg']:.4f}; epoch={summary['best_epoch']}", flush=True)
    table, daily = pd.DataFrame(rows), pd.DataFrame(daily)
    table.sort_values(["stage", primary], ascending=[True, False]).to_csv(directory / "improvement_comparison.csv", index=False)
    daily.to_csv(directory / "daily_improvement_metrics.csv", index=False)
    trained = table.loc[table.stage.eq("trained")].sort_values(primary, ascending=False)
    if plan["stage"] == "screening":
        candidates = trained.candidate.iloc[:2].tolist()
        if "return_direct" not in candidates:
            candidates.append("return_direct")
        selection = {"replicate_candidates": candidates, "selection_basis": "best trained validation NDCG@5",
                     "scope": "Exploratory screening; one seed; not test performance", "test_evaluated": False}
        selection["replicate_candidates_by_metric"] = {}
        for metric in ("ndcg_at_5", "ndcg_at_10"):
            names = trained.sort_values(metric, ascending=False).candidate.iloc[:2].tolist()
            if "return_direct" not in names:
                names.append("return_direct")
            selection["replicate_candidates_by_metric"][metric] = names
        (directory / "screening_selection.json").write_text(json.dumps(selection, indent=2)+"\n")
    else:
        aggregated = []
        trained_daily = daily.loc[daily.stage.eq("trained")]
        seed_counts = trained_daily.groupby("candidate").seed.nunique()
        expected_seeds = len(plan.get("validation_seeds", [42, 7, 99]))
        if not seed_counts.eq(expected_seeds).all():
            raise ValueError("Incomplete initialization/shuffle seed replication")
        seed_mean = trained_daily.groupby(["candidate", "signal_date"])[
            ["ndcg_at_5", "ndcg_at_10", "ic_at_10", "rank_ic", "ndcg5_minus_random", "ndcg10_minus_random"]].mean()
        reference = seed_mean.loc[plan.get("control_candidate", "return_direct")].reindex(dates)
        for candidate, group in seed_mean.groupby(level=0):
            values = group.droplevel(0).reindex(dates)
            row = {"candidate": candidate, **values.mean().to_dict()}
            for metric in values.columns:
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci(values[metric])
            delta = values[primary]-reference[primary]
            row["primary_delta_vs_control"] = delta.mean()
            row["paired_delta_ci_low"], row["paired_delta_ci_high"] = ci(delta)
            aggregated.append(row)
        pd.DataFrame(aggregated).sort_values(primary, ascending=False).to_csv(directory / "replication_comparison.csv", index=False)
    report = {"stage": plan["stage"], "trials_verified": len(plan["jobs"]), "checkpoints_verified": len(audits),
              "bootstrap": {"type": "paired circular moving block", "block_sessions": block, "replicates": 2000,
                            "confidence": .95, "multiple_comparison_adjustment": False},
              "scope": "Exploratory validation search with epoch selection; intervals do not remove selection bias",
              "test_evaluated": False, "forward_returns": "Overlapping forward-window diagnostics, not a portfolio backtest",
              "evaluation_reference_trial": str(reference_trial) if reference_trial else None,
              "audits": audits}
    (directory / "improvement_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, max(4, len(trained)*.35)), layout="constrained")
    view = trained.sort_values(primary)
    ax.barh(view.trial, view[primary])
    random_mean = (view.ndcg_at_5-view.ndcg5_minus_random).mean() if primary == "ndcg_at_5" else (view.ndcg_at_10-view.ndcg10_minus_random).mean()
    ax.axvline(random_mean, linestyle="--", color="gray", label="Expected random")
    ax.set(xlabel=f"Best trained validation {primary}", title=f"{plan['stage'].title()} · {count} matched dates · test untouched")
    ax.legend()
    fig.savefig(directory / "improvement_comparison.png", dpi=250)
    fig.savefig(directory / "improvement_comparison.pdf")
    plt.close(fig)
    print(trained[["trial", "ndcg_at_10", "ndcg_at_5", "ic_at_10", "rank_ic", "epoch"]].to_string(index=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
