"""Compare independent output fusion against concat with matched seeds and alpha grids."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from stock_ranking.inference import fuse_ranks
from stock_ranking.training import load_checkpoint, save_checkpoint, save_output_fusion
from summarize_improvement_search import daily_metrics


def fuse_prediction_frames(temporal, ranking, alpha):
    """Join only model predictions by date/ticker, independently of row order or labels."""
    keys = ["signal_date", "ticker"]
    merged = temporal.drop(columns=["ltr_score"], errors="ignore").merge(
        ranking[keys+["ltr_score"]], on=keys, how="outer", validate="one_to_one", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Component predictions must cover exactly the same dates and tickers")
    merged = merged.drop(columns="_merge")
    frames = []
    for _, group in merged.groupby("signal_date", sort=True):
        group = group.sort_values("ticker").copy()
        fused = fuse_ranks(group.risk_adjusted_score.tolist(), group.ltr_score.tolist(), group.ticker.tolist(), alpha)
        group["rank_q"], group["rank_ltr"] = fused.rank_q, fused.rank_ltr
        group["fused_rank_cost"] = fused.costs
        ranks = np.empty(len(group), dtype=int)
        ranks[list(fused.order)] = np.arange(1, len(group)+1)
        group["final_rank"] = ranks
        frames.append(group.sort_values("final_rank"))
    return pd.concat(frames, ignore_index=True)


def compare(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "improvement_plan.json").read_text())
    reference = directory.parent / plan["evaluation_reference_trial"]
    seeds, alphas = plan["validation_seeds"], plan["fusion_weights"]
    output = directory / "output_fusion"
    output.mkdir(exist_ok=False)
    rows, daily = [], []
    for seed in seeds:
        components = {name: directory / f"{name}_seed{seed}" for name in ("temporal", "ranking", "concat")}
        summaries = {name: json.loads((path / "summary.json").read_text()) for name, path in components.items()}
        predictions = {name: pd.read_csv(path / "finetuned_validation_predictions.csv", float_precision="round_trip")
                       for name, path in components.items()}
        for architecture in ("output", "concat"):
            for alpha in alphas:
                name = f"{architecture}_a{round(alpha*100):03d}_seed{seed}"
                trial = output / name
                trial.mkdir()
                fused = fuse_prediction_frames(predictions["temporal" if architecture == "output" else "concat"],
                                                predictions["ranking" if architecture == "output" else "concat"], alpha)
                fused.to_csv(trial / "predictions.csv", index=False)
                metrics = daily_metrics(trial, "predictions.csv", target_trial=reference)
                if metrics.isna().any().any():
                    raise ValueError("Output-fusion evaluation has missing daily metrics")
                if architecture == "output":
                    policy = trial / "fusion.json"
                    save_output_fusion(components["temporal"] / "best_finetuned.pt",
                                       components["ranking"] / "best_finetuned.pt", policy, fusion_weight=alpha)
                    parameters = summaries["temporal"]["parameters"]+summaries["ranking"]["parameters"]
                    epochs = {role: summaries[role]["best_finetuned_epoch"] for role in ("temporal", "ranking")}
                else:
                    policy = trial / "best.pt"
                    predictor = load_checkpoint(components["concat"] / "best_finetuned.pt")
                    save_checkpoint(predictor.model, policy, target_transforms=predictor.postprocessor.transforms,
                        inference_config=replace(predictor.postprocessor.config, fusion_weight=alpha),
                        manifest=predictor.manifest)
                    shutil.copytree(components["concat"] / "data", trial / "data")
                    parameters = summaries["concat"]["parameters"]
                    epochs = {"concat": summaries["concat"]["best_finetuned_epoch"]}
                rows.append({"trial": name, "architecture": architecture, "alpha": alpha, "seed": seed,
                             "parameters": parameters, "epochs": json.dumps(epochs), "checkpoint": str(policy),
                             **metrics.mean().to_dict()})
                daily.extend(metrics.reset_index().assign(architecture=architecture, alpha=alpha, seed=seed).to_dict("records"))
    table, daily = pd.DataFrame(rows), pd.DataFrame(daily)
    table.sort_values("ndcg_at_10", ascending=False).to_csv(output / "comparison.csv", index=False)
    daily.to_csv(output / "daily_metrics.csv", index=False)
    averaged = daily.groupby(["architecture", "alpha", "signal_date"]).mean(numeric_only=True)
    seed_means = table.groupby(["architecture", "alpha"])[["ndcg_at_10", "ndcg_at_5", "ic_at_10", "rank_ic"]].mean()
    seed_means.to_csv(output / "seed_means.csv")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "stock-ranking-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for architecture in ("output", "concat"):
        values = seed_means.loc[architecture]
        axes[0].plot(values.index, values.ndcg_at_10, marker="o", label=architecture)
        axes[1].plot(values.index, values.ic_at_10, marker="o", label=architecture)
    random10 = float((table.ndcg_at_10-table.ndcg10_minus_random).mean())
    axes[0].axhline(random10, color="gray", linestyle="--", label="Expected random")
    axes[0].set(ylabel="NDCG@10", title="Validation 2023 · mean of two trained seeds")
    axes[1].set(ylabel="Spearman IC@10", title="Top-10 ordering")
    for axis in axes:
        axis.set(xlabel="Weight on predicted q rank (alpha)", xticks=alphas)
        axis.legend()
    fig.savefig(output / "fusion_weights.png", dpi=200)
    fig.savefig(output / "fusion_weights.pdf")
    plt.close(fig)
    primary_alpha = plan["primary_fusion_weight"]
    delta = (averaged.loc[("output", primary_alpha), "ndcg_at_10"]
             -averaged.loc[("concat", primary_alpha), "ndcg_at_10"])
    if delta.isna().any():
        raise ValueError("Primary comparison must use matched dates")
    block = plan["selected_window"]["horizon"]
    rng = np.random.default_rng(42)
    starts = rng.integers(len(delta), size=(2000, int(np.ceil(len(delta)/block))))
    indices = ((starts[..., None]+np.arange(block)) % len(delta)).reshape(2000, -1)[:, :len(delta)]
    ci = np.quantile(delta.to_numpy()[indices].mean(axis=1), [.025, .975])
    best = table.loc[table.architecture.eq("output")].sort_values("ndcg_at_10", ascending=False).iloc[0]
    report = {"primary_alpha": primary_alpha, "seeds": seeds, "validation_dates": len(delta),
              "primary_ndcg10_delta_output_minus_concat": float(delta.mean()),
              "paired_moving_block_ci95": ci.tolist(), "block_sessions": block,
              "best_output_by_validation_ndcg10": best.to_dict(),
              "alpha_endpoints": "0 = Transformer LTR only; 1 = GRU predicted q only; original LTR/ticker tie-break retained",
              "checkpoint_selection": "Best trained epoch for each component, excluding epoch zero",
              "scope": "Exploratory validation 2023; fixed alpha .5 primary; other alphas selected on validation; no multiplicity adjustment",
              "test_evaluated": False}
    (output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    # Portable selected pair: both original checkpoints, preprocessing and selection provenance.
    package = output / "selected_output_model"
    package.mkdir()
    for role in ("temporal", "ranking"):
        source = directory / f"{role}_seed{int(best.seed)}"
        destination = package / role
        destination.mkdir()
        shutil.copy2(source / "best_finetuned.pt", destination / "best.pt")
        shutil.copytree(source / "data", destination / "data")
        for name in ("experiment.json", "summary.json", "history.jsonl"):
            shutil.copy2(source / name, destination / name)
    save_output_fusion(package / "temporal/best.pt", package / "ranking/best.pt", package / "fusion.json",
                       fusion_weight=float(best.alpha))
    checksums = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in package.rglob("*") if p.is_file()}
    (package / "selection.json").write_text(json.dumps({**report, "sha256": checksums}, indent=2)+"\n")
    with zipfile.ZipFile(output / "selected_output_model.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in package.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(package))
    print(seed_means.to_string())
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
