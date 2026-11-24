"""Audit controlled fine-tuning trials and isolate postprocessing on fixed weights.

Fusion comparisons are exploratory validation diagnostics, not a new test result
or an automatically deployed ranking policy.
"""

import argparse
from dataclasses import asdict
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
import torch

from stock_ranking.data import InputTransforms, RankingValidationSource, load_ranking_data
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.inference.rank_fusion import average_descending_ranks, fuse_ranks
from stock_ranking.training import FinalRankingValidator, load_checkpoint


def policy_metrics(predictions, targets, policy):
    frame = predictions.merge(targets, left_on=["signal_date", "ticker"],
                               right_on=["signal_date", "ticker_id"], validate="one_to_one")
    if len(frame) != len(predictions):
        raise ValueError("Prediction labels are incomplete")
    daily = []
    for date, group in frame.groupby("signal_date", sort=True):
        if len(group) != 20:
            raise ValueError("Expected 20 candidates per query")
        tickers = group.ticker.tolist()
        if policy == "return":
            costs = average_descending_ranks(group.predicted_return_log_h.tolist())
            order = sorted(range(len(tickers)), key=lambda i: (costs[i], tickers[i]))
        elif policy == "volatility":
            costs = average_descending_ranks((-group.predicted_volatility_h).tolist())
            order = sorted(range(len(tickers)), key=lambda i: (costs[i], tickers[i]))
        else:
            fused = fuse_ranks(group.risk_adjusted_score.tolist(), group.ltr_score.tolist(), tickers,
                               float(policy.removeprefix("fusion_")))
            costs, order = fused.costs, fused.order
        ordered = [tickers[i] for i in order]
        scores = dict(zip(tickers, [-value for value in costs]))
        labels = dict(zip(tickers, group.relevance.astype(float)))
        q = dict(zip(tickers, group.q))
        gains = group.relevance.to_numpy()
        discounts = 1/np.log2(np.arange(5)+2)
        random5 = float(gains.mean()*discounts.sum()/(np.sort(gains)[::-1][:5]*discounts).sum())
        daily.append({"signal_date": date, "rank_ic": spearman_rank_ic(list(scores.values()), group.q.tolist()),
                      "ic_at_10": spearman_rank_ic_at_k(ordered, scores, q, 10),
                      "ndcg_at_5": ndcg_at_k(ordered, labels, 5), "ndcg_at_10": ndcg_at_k(ordered, labels, 10),
                      "ndcg5_minus_random": ndcg_at_k(ordered, labels, 5)-random5})
    return pd.DataFrame(daily).set_index("signal_date")


@torch.inference_mode()
def export_initial(predictor, data):
    rows = []
    for batch in data.validation_source().iter_batches():
        for query in predictor.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema):
            rows.extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
    return pd.DataFrame(rows)


def diagnose(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "finetune_plan.json").read_text())
    window = plan["selected_window"]
    dates = plan["signal_dates"]["validation"]
    data = load_ranking_data(ROOT / "configs/data/us_47_h5.json",
                             dataset_overrides={"horizon": window["horizon"], "lookback": window["lookback"]},
                             signal_dates=plan["signal_dates"])
    source_path = directory.parent / plan["jobs"][0]["initialize_from"]
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != plan["source_checkpoint_sha256"]:
        raise ValueError("Initialization checkpoint hash mismatch")
    source_state = load_checkpoint(source_path).model.state_dict()
    rng = np.random.default_rng(plan["seed"])
    count, block = len(dates), window["horizon"]
    starts = rng.integers(count, size=(2000, int(np.ceil(count/block))))
    indices = ((starts[..., None]+np.arange(block)) % count).reshape(2000, -1)[:, :count]

    def ci(values):
        return np.quantile(np.nanmean(np.asarray(values)[indices], axis=1), [.025, .975]).tolist()

    comparisons, policies, all_daily, audits = [], [], [], []
    for job in plan["jobs"]:
        trial = directory / job["name"]
        summary = json.loads((trial / "summary.json").read_text())
        if not summary["checkpoint_selection_includes_initial"]:
            raise ValueError("Epoch zero was excluded")
        inputs = InputTransforms.from_dict(json.loads((trial / "data/input_transforms.json").read_text()))
        if inputs != data.input_transforms:
            raise ValueError("Input transforms mismatch")
        checkpoints = {stage: load_checkpoint(trial / filename) for stage, filename in (
            ("initial", "backbone_pretrained.pt"), ("finetuned", "best_finetuned.pt"), ("selected", "best.pt"))}
        for key, value in checkpoints["initial"].model.state_dict().items():
            torch.testing.assert_close(value, source_state[key], rtol=0, atol=0)
        expected = checkpoints["initial" if summary["best_epoch"] == 0 else "finetuned"]
        for key, value in checkpoints["selected"].model.state_dict().items():
            torch.testing.assert_close(value, expected.model.state_dict()[key], rtol=0, atol=0)
        audit = {"trial": job["name"], "shared_initial_weights_exact": True, "selected_weights_exact": True}
        for stage, predictor in checkpoints.items():
            result = FinalRankingValidator(data.validation_source(), predictor.postprocessor,
                                            selection_metric="rank_ic").evaluate(predictor.model)
            target_ic = summary[{"initial": "initial_validation_rank_ic", "finetuned": "best_finetuned_rank_ic",
                                 "selected": "best_validation_rank_ic"}[stage]]
            if abs(result.rank_ic-target_ic) > .001:
                raise ValueError(f"CPU/GPU mismatch: {job['name']}/{stage}")
            audit[stage] = {"cpu_rank_ic": result.rank_ic, "gpu_rank_ic": target_ic,
                            "absolute_error": abs(result.rank_ic-target_ic)}
        audit["in_sample_train_ic"] = FinalRankingValidator(
            RankingValidationSource(data.datasets["train"], batch_size=data.config.batch_size),
            checkpoints["finetuned"].postprocessor, selection_metric="rank_ic"
        ).evaluate(checkpoints["finetuned"].model).rank_ic
        audits.append(audit)
        targets = pd.read_parquet(trial / "data/targets.parquet")
        targets["signal_date"] = targets.date_id.dt.strftime("%Y-%m-%d")
        targets = targets.loc[targets.split.eq("validation") & targets.ranking_mask]
        initial = export_initial(checkpoints["initial"], data)
        initial.to_csv(trial / "initial_cpu_validation_predictions.csv", index=False)
        trained = pd.read_csv(trial / "finetuned_validation_predictions.csv", float_precision="round_trip")
        available = (["fusion_0", "fusion_0.25", "fusion_0.5", "fusion_0.75", "fusion_1", "return", "volatility"]
                     if job["head_mode"] == "all" else ["return"])
        default = "fusion_0.5" if job["head_mode"] == "all" else "return"
        defaults = {}
        for stage, predictions in (("initial", initial), ("finetuned", trained)):
            for policy in available:
                metric = policy_metrics(predictions, targets, policy).reindex(dates)
                if metric.rank_ic.isna().any():
                    raise ValueError("Missing matched dates or undefined Rank IC")
                row = {"trial": job["name"], "stage": stage, "policy": policy, **metric.mean().to_dict()}
                for name in ("rank_ic", "ic_at_10", "ndcg_at_5", "ndcg5_minus_random"):
                    row[f"{name}_ci_low"], row[f"{name}_ci_high"] = ci(metric[name])
                policies.append(row)
                all_daily.extend(metric.reset_index().assign(trial=job["name"], stage=stage, policy=policy).to_dict("records"))
                if policy == default:
                    defaults[stage] = metric
        before, after = defaults["initial"], defaults["finetuned"]
        if abs(after.rank_ic.mean()-summary["best_finetuned_rank_ic"]) > 1e-6:
            raise ValueError("Exported fine-tuned predictions disagree with checkpoint summary")
        if abs(after.ndcg_at_10.mean()-summary["best_finetuned_ndcg"]) > 1e-6:
            raise ValueError("Exported fine-tuned NDCG disagrees with checkpoint summary")
        row = {"trial": job["name"], "head_mode": job["head_mode"], **job["training_overrides"],
               "selected_epoch": summary["best_epoch"], "selected_rank_ic": summary["best_validation_rank_ic"],
               "best_finetuned_epoch": summary["best_finetuned_epoch"],
               "epochs_completed": summary["epochs_completed"], "train_ic": audit["in_sample_train_ic"]}
        for name in ("rank_ic", "ic_at_10", "ndcg_at_5"):
            row[f"initial_{name}"] = before[name].mean()
            row[f"finetuned_{name}"] = after[name].mean()
            row[f"delta_{name}"] = (after[name]-before[name]).mean()
            row[f"delta_{name}_ci_low"], row[f"delta_{name}_ci_high"] = ci(after[name]-before[name])
        comparisons.append(row)
        print(f"Verified {job['name']}: selected epoch {summary['best_epoch']}, "
              f"trained IC={after.rank_ic.mean():+.5f}, initial={before.rank_ic.mean():+.5f}", flush=True)
    table, policy_table = pd.DataFrame(comparisons), pd.DataFrame(policies)
    table.to_csv(directory / "finetune_comparison.csv", index=False)
    policy_table.to_csv(directory / "fusion_diagnostics.csv", index=False)
    daily_frame = pd.DataFrame(all_daily)
    daily_frame.to_csv(directory / "daily_finetune_fusion_metrics.csv", index=False)
    paired = []
    for (trial, stage), group in daily_frame.groupby(["trial", "stage"]):
        if "fusion_0.5" not in set(group.policy):
            continue
        baseline = group.loc[group.policy.eq("fusion_0.5")].set_index("signal_date").reindex(dates)
        for policy, candidate in group.groupby("policy"):
            if policy == "fusion_0.5":
                continue
            candidate = candidate.set_index("signal_date").reindex(dates)
            row = {"trial": trial, "stage": stage, "policy": policy, "baseline": "fusion_0.5"}
            for name in ("rank_ic", "ic_at_10", "ndcg_at_5"):
                delta = candidate[name]-baseline[name]
                row[f"delta_{name}"] = delta.mean()
                row[f"delta_{name}_ci_low"], row[f"delta_{name}_ci_high"] = ci(delta)
            paired.append(row)
    pd.DataFrame(paired).to_csv(directory / "paired_fusion_comparisons.csv", index=False)
    report = {"scope": "Exploratory validation diagnostics; one seed; fixed matched dates and pretrained weights",
              "test_evaluated": False, "checkpoint_selection_includes_initial": True,
              "trials_verified": len(audits), "checkpoints_verified": len(audits)*3,
              "initial_predictions_device": "CPU; task heads untrained; initialization is not proof of predictive skill",
              "finetuned_predictions_device": "GPU exports, verified against checkpoint summaries and CPU Rank IC",
              "bootstrap": {"type": "paired circular moving block", "sessions": block, "replicates": 2000,
                            "confidence": .95, "multiple_comparison_adjustment": False},
              "fusion_policy_changed_in_checkpoints": False, "audits": audits}
    (directory / "diagnostics.json").write_text(json.dumps(report, indent=2)+"\n")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("rank_ic", "ndcg_at_5"), ("Global Spearman IC", "NDCG@5")):
        x = np.arange(len(table))
        ax.bar(x-.18, table[f"initial_{metric}"], width=.36, label="Before fine-tuning (untrained heads)")
        ax.bar(x+.18, table[f"finetuned_{metric}"], width=.36, label="Best fine-tuned epoch")
        ax.set(xticks=x, xticklabels=table.trial, title=title)
        ax.tick_params(axis="x", labelrotation=25)
        random5 = (policy_table.ndcg_at_5-policy_table.ndcg5_minus_random).mean()
        ax.axhline(0 if metric == "rank_ic" else random5, color="gray", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Shared initialization · h={window['horizon']}, L={window['lookback']} · "
                 f"{count} validation dates · seed {plan['seed']}")
    fig.savefig(directory / "finetune_comparison.png", dpi=250)
    fig.savefig(directory / "finetune_comparison.pdf")
    plt.close(fig)
    print(table.to_string(index=False))
    print(policy_table.loc[policy_table.stage.eq("finetuned"),
                           ["trial", "policy", "rank_ic", "ic_at_10", "ndcg_at_5"]].to_string(index=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    diagnose(parser.parse_args().directory)
