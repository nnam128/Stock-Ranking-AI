"""Replay averaged/selected checkpoints and quarterly forecasts on validation only."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.backtesting.experiment import _verify_preprocessing
from stock_ranking.data import adjusted_open_prices, load_ranking_data
from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.training import load_checkpoint


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(checkpoint, data, *, start=None, end=None):
    predictor = load_checkpoint(checkpoint, map_location="cpu")
    _verify_preprocessing(data, predictor, checkpoint.parent / "data")
    if list(predictor.model.heads) != ["return"] or predictor.model.branch_mode != "parallel":
        raise ValueError("Architecture changed during an independent training experiment")
    source = data.prediction_source("validation")
    if start is not None:
        dates = source.dataset.dates[source.positions]
        source.positions = source.positions[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    records = []
    for batch in source.iter_batches():
        for query in predictor.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema):
            if query.status != "ok":
                raise ValueError("Incomplete inference query")
            records.extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
    return pd.DataFrame(records)


def ranking_metrics(frame, targets):
    # Labels filter the metric calculation only, after complete input-only inference.
    labels = targets.loc[targets.split.eq("validation") & targets.ranking_mask].copy()
    labels["signal_date"] = labels.date_id.dt.strftime("%Y-%m-%d")
    scored = frame.merge(labels, left_on=["signal_date", "ticker"],
                         right_on=["signal_date", "ticker_id"], validate="one_to_one")
    rows = []
    for date, group in scored.groupby("signal_date", sort=True):
        if len(group) != 20:
            raise ValueError("Metrics require the full historical 20-stock universe")
        order = group.sort_values("final_rank").ticker.tolist()
        relevance = dict(zip(group.ticker, group.relevance.astype(float)))
        q = dict(zip(group.ticker, group.q))
        returns = dict(zip(group.ticker, group.return_log_h))
        return_relevance = (group.set_index("ticker").return_log_h.rank(method="dense")-1).to_dict()
        scores = dict(zip(group.ticker, -group.fused_rank_cost))
        rows.append({"signal_date": date, "q_ndcg5": ndcg_at_k(order, relevance, 5),
            "q_ndcg10": ndcg_at_k(order, relevance, 10),
            "q_rank_ic": spearman_rank_ic(list(scores.values()), list(q.values())),
            "q_ic10": spearman_rank_ic_at_k(order, scores, q, 10),
            "return_ndcg5": ndcg_at_k(order, return_relevance, 5),
            "return_rank_ic": spearman_rank_ic(list(scores.values()), list(returns.values()))})
    daily = pd.DataFrame(rows)
    return daily, {**daily.drop(columns="signal_date").mean().to_dict(), "label_queries": len(daily)}


def rankings(frame):
    if frame.duplicated(["signal_date", "ticker"]).any():
        raise ValueError("Duplicate forecast keys")
    result = {}
    for date, group in frame.groupby("signal_date", sort=True):
        if len(group) != 20 or sorted(group.final_rank) != list(range(1, 21)):
            raise ValueError("Expected complete input-only forecasts")
        result[date] = group.sort_values("final_rank").ticker.tolist()
    return result


def evaluate(groups, output):
    torch.set_num_threads(1)
    for group in groups:
        plan = json.loads((group / "improvement_plan.json").read_text())
        for job in plan["jobs"]:
            if not (group / job["name"] / "summary.json").is_file():
                raise ValueError(f"Download not complete: {group.name}/{job['name']}")
    output.mkdir(parents=True, exist_ok=False)
    raw_path = ROOT / "data/interim/US_cleaned.parquet"
    raw = pd.read_parquet(raw_path)
    policies = {"equal_top5": BacktestConfig(top_k=5, holding_period=20, rebalance_every=20),
        "rank_top5": BacktestConfig(top_k=5, holding_period=20, rebalance_every=20,
            weighting="rank", rank_weight_decay=.5, max_position_weight=.35)}
    cache, rows, audits, inventory, replay_audits = {}, [], [], [], []

    def environment(year, artifacts):
        if year not in cache:
            cfg = json.loads((artifacts / "config.json").read_text())
            # Quarterly artifacts restrict validation deployment. Metrics/backtest
            # still cover the original complete year, using identical initial transforms.
            next(s for s in cfg["splits"] if s["name"] == "validation").update(start=f"{year}-01-01", end=f"{year}-12-31")
            split_dates = json.loads((artifacts / "splits.json").read_text())["train"]["signal_dates"]
            config_path = ROOT / f"configs/data/{'us_47_fold2022' if year == 2022 else 'us_47_h5'}.json"
            data = load_ranking_data(config_path, dataset_overrides=cfg, signal_dates={"train": split_dates})
            dates = data.datasets["validation"].dates
            dates = dates[(dates.year == year)]
            selected = raw.loc[raw.date_id.isin(dates) & raw.ticker_id.isin(data.config.tickers)]
            prices = adjusted_open_prices(selected, dates, data.config.tickers)
            cache[year] = (data, prices)
        return cache[year]

    def retain(frame, data, prices, targets, identity, destination):
        destination.mkdir(parents=True)
        frame.to_csv(destination / "predictions.csv", index=False)
        daily, metrics = ranking_metrics(frame, targets)
        daily.to_csv(destination / "ranking_metrics_daily.csv", index=False)
        signals = rankings(frame)
        expected_dates = data.prediction_source("validation").dataset.dates[data.prediction_source("validation").positions].strftime("%Y-%m-%d")
        if set(signals) != set(expected_dates):
            raise ValueError("Input-only forecast calendar changed")
        for policy, cfg in policies.items():
            result = run_backtest(prices, signals, cfg)
            result_dir = destination / policy
            result_dir.mkdir()
            for name in ("daily", "trades", "positions", "cohorts", "events"):
                getattr(result, name).to_csv(result_dir / f"{name}.csv", index=False)
            (result_dir / "metrics.json").write_text(json.dumps({"net": result.metrics, "config": asdict(cfg)}, indent=2)+"\n")
            rows.append({**identity, "policy": policy, **metrics, **result.metrics,
                         "input_only_queries": len(signals), "result_dir": str(result_dir.relative_to(ROOT))})
        print(f"Evaluated {identity['trial']} / {identity['selection']}: {rows[-1]['total_return']:+.4f}, Sharpe {rows[-1]['annualized_sharpe']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
        return metrics

    for group in groups:
        plan = json.loads((group / "improvement_plan.json").read_text())
        for job in plan["jobs"]:
            trial = group / job["name"]
            summary = json.loads((trial / "summary.json").read_text())
            year = summary.get("evaluation_year", plan.get("evaluation_year"))
            wf = summary.get("protocol") == "walkforward"
            data, prices = environment(year, trial / "data")
            targets = pd.read_parquet(trial / "data/targets.parquet")
            identity = dict(trial=job["name"], candidate=job["candidate"], seed=job["seed_override"], year=year,
                            group=str(group.relative_to(ROOT)), protocol="walkforward" if wf else "retrospective_validation_selection")
            for checkpoint in sorted(trial.rglob("*.pt")):
                inventory.append({"path": str(checkpoint.relative_to(ROOT)), "bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint)})
            if wf:
                timeline = json.loads((trial / "timeline.json").read_text())
                for stage in timeline["training"]:
                    if stage["max_training_label_end"] > stage["training_cutoff"]:
                        raise ValueError("Future labels used for adaptation")
                segments = []
                for quarter in timeline["deployment"]:
                    if quarter["training_cutoff"] >= quarter["start"]:
                        raise ValueError("Adaptation cutoff must precede first forecast")
                    cp = trial / quarter["checkpoint"]
                    saved = json.loads((cp.parent / "data/config.json").read_text())
                    deployment = next(s for s in saved["splits"] if s["name"] == "validation")
                    if deployment != {"name": "validation", "start": quarter["start"], "end": quarter["end"]}:
                        raise ValueError("Quarterly checkpoint deployment does not match its forecast interval")
                    segments.append(predict(cp, data, start=quarter["start"], end=quarter["end"]))
                streams = {"frozen": predict(trial / "frozen/best.pt", data), "walkforward": pd.concat(segments, ignore_index=True)}
                q1end = timeline["deployment"][0]["end"]
                pd.testing.assert_frame_equal(streams["frozen"].loc[lambda f: f.signal_date.le(q1end)].reset_index(drop=True),
                                              streams["walkforward"].loc[lambda f: f.signal_date.le(q1end)].reset_index(drop=True))
                for selection, frame in streams.items():
                    saved = pd.read_csv(trial / f"{selection}_predictions.csv", float_precision="round_trip")
                    left = frame.set_index(["signal_date", "ticker"]).sort_index()
                    right = saved.set_index(["signal_date", "ticker"]).sort_index()
                    pd.testing.assert_index_equal(left.index, right.index)
                    error = float(np.max(np.abs(left.predicted_return_log_h-right.predicted_return_log_h)))
                    disagreements = int((left.final_rank != right.final_rank).sum())
                    # cuDNN/CPU GRU kernels and full-year vs quarterly batches
                    # produce small score differences. Portfolio replay below is
                    # the stricter check that these do not alter executed orders.
                    if error > 1e-4:
                        raise ValueError("CPU replay differs materially from GPU forecasts")
                    cpu_signals, gpu_signals = rankings(frame), rankings(saved)
                    for policy, cfg in policies.items():
                        cpu = run_backtest(prices, cpu_signals, cfg)
                        gpu = run_backtest(prices, gpu_signals, cfg)
                        nav_error = float(np.max(np.abs(cpu.daily.nav-gpu.daily.nav)))
                        replay_audits.append({**identity, "selection": selection, "policy": policy,
                            "max_prediction_error": error, "rank_disagreements": disagreements, "max_nav_error": nav_error})
                        if nav_error > 1e-5:
                            raise ValueError("CPU/GPU walk-forward replay changed portfolio NAV")
                    retain(frame, data, prices, targets, {**identity, "selection": selection, "epoch": 10}, output / job["name"] / selection)
            else:
                averaged = job["candidate"] in ("ema", "swa")
                choices = {"q_ndcg10": ("best_averaged.pt" if averaged else "best_finetuned.pt",
                    summary["best_averaged_epoch" if averaged else "best_finetuned_epoch"])}
                choices.update({criterion: (item["checkpoint"], item["epoch"])
                                for criterion, item in summary["alternate_checkpoints"].items()})
                for selection, (filename, epoch) in choices.items():
                    cp = trial / filename
                    frame = predict(cp, data)
                    result = retain(frame, data, prices, targets,
                        {**identity, "selection": selection, "epoch": epoch, "checkpoint": str(cp.relative_to(ROOT)), "checkpoint_sha256": sha256(cp)},
                        output / job["name"] / selection)
                    if selection == "q_ndcg10":
                        expected = summary["best_averaged_ndcg" if averaged else "best_finetuned_ndcg"]
                        error = abs(result["q_ndcg10"]-expected)
                        if error > .001:
                            raise ValueError("Downloaded selected checkpoint failed NDCG replay")
                        audits.append({**identity, "selection": selection, "cpu_ndcg10": result["q_ndcg10"],
                                       "gpu_ndcg10": expected, "absolute_error": error})
    table = pd.DataFrame(rows)
    controls = table.loc[table.candidate.eq("control") & table.selection.eq("q_ndcg10")].set_index(["year", "seed", "policy"])
    frozen = table.loc[table.selection.eq("frozen")].set_index(["year", "seed", "policy"])
    table["return_delta_vs_matched_control"] = [row.total_return-(frozen if row.protocol == "walkforward" else controls).loc[
        (row.year, row.seed, row.policy), "total_return"] for row in table.itertuples()]
    table.to_csv(output / "comparison.csv", index=False)
    table.groupby(["year", "candidate", "selection", "policy"])[["total_return", "annualized_sharpe", "max_drawdown", "return_delta_vs_matched_control"]].mean().to_csv(output / "seed_means.csv")
    pd.DataFrame(audits).to_csv(output / "checkpoint_replay_audit.csv", index=False)
    pd.DataFrame(replay_audits).to_csv(output / "walkforward_replay_audit.csv", index=False)
    (output / "checkpoint_inventory.json").write_text(json.dumps(inventory, indent=2)+"\n")
    (output / "manifest.json").write_text(json.dumps({"groups": [str(g.relative_to(ROOT)) for g in groups],
        "split": "validation", "test_evaluated": False, "policies": {n: asdict(c) for n,c in policies.items()},
        "prices": {"path": str(raw_path.relative_to(ROOT)), "sha256": sha256(raw_path)},
        "checkpoint_count": len(inventory), "walkforward": "Replay quarter-specific checkpoints, concatenate forecasts, backtest once per full year. No holdings reset at quarter boundaries.",
        "scope": "Exploratory reused validation 2022/2023; no untouched-test performance claim. Seed means are separate-run means, not ensemble returns.",
        "control": "Training/loss/selection: same pretrained source per seed/year. Walk-forward: frozen fixed-10-epoch control, no validation selection."}, indent=2)+"\n")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = evaluate([g.resolve() for g in args.groups], args.output.resolve())
    print(table.loc[table.policy.eq("rank_top5"), ["year", "trial", "selection", "epoch", "total_return", "annualized_sharpe", "max_drawdown", "return_delta_vs_matched_control"]].to_string(index=False))
