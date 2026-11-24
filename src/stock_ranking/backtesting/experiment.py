"""Run saved checkpoints and fixed benchmarks without training on evaluation dates."""

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re

import pandas as pd

from stock_ranking.data import InputTransforms, adjusted_open_prices, load_ranking_data
from stock_ranking.training import load_predictor

from .engine import run_backtest


def _verify_preprocessing(data, predictor, artifacts):
    saved = InputTransforms.from_dict(json.loads((artifacts / "input_transforms.json").read_text()))
    if (saved.source_columns != data.input_transforms.source_columns
            or saved.constant_features != data.input_transforms.constant_features
            or saved.fit_first_date != data.input_transforms.fit_first_date
            or saved.fit_last_date != data.input_transforms.fit_last_date
            or data.feature_schema != predictor.manifest.feature_schema):
        raise ValueError("Checkpoint input schema or train preprocessing window does not match")
    for name in ("means", "scales"):
        for key, value in getattr(saved, name).items():
            if not math.isclose(value, getattr(data.input_transforms, name)[key], rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Historical feature preprocessing changed: {key}")
    for key, value in asdict(predictor.postprocessor.transforms).items():
        if not math.isclose(value, getattr(data.target_transforms, key), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("Checkpoint target transforms do not match retained train dates")


def backtest_checkpoints(checkpoints, config, *, data_config, output_dir, split="validation"):
    if split not in ("validation", "test", "reserve"):
        raise ValueError("Backtest split must be validation, test or reserve")
    if not checkpoints or any(not re.fullmatch(r"[A-Za-z0-9_-]+", label) for label in checkpoints):
        raise ValueError("Supply named checkpoints with safe alphanumeric labels")
    if {"equal_weight_universe", "buy_hold_universe"} & set(checkpoints):
        raise ValueError("Checkpoint labels must not use reserved benchmark names")
    data_config, output = Path(data_config).resolve(), Path(output_dir).resolve()
    root = next(p for p in data_config.parents if (p / "pyproject.toml").is_file())
    source_paths = json.loads(data_config.read_text())
    output.mkdir(parents=True, exist_ok=False)
    raw_prices = pd.read_parquet(root / source_paths["prices_path"])
    results, sources = {}, []
    common_prices = None

    def retain(label, rankings, cfg, prices, risk_prices=None):
        result = run_backtest(prices, rankings, cfg, risk_prices=risk_prices)
        gross = run_backtest(prices, rankings, replace(cfg, commission_bps=0., slippage_bps=0.), risk_prices=risk_prices)
        destination = output / label
        destination.mkdir()
        for name in ("daily", "trades", "positions", "cohorts", "events"):
            getattr(result, name).to_csv(destination / f"{name}.csv", index=False)
        gross.daily.to_csv(destination / "daily_gross.csv", index=False)
        (destination / "metrics.json").write_text(json.dumps({"net": result.metrics, "gross": gross.metrics,
                                                             "config": asdict(cfg)}, indent=2)+"\n")
        results[label] = result
        return result

    for label, checkpoint in checkpoints.items():
        checkpoint = Path(checkpoint).resolve()
        predictor = load_predictor(checkpoint, map_location="cpu")
        component_paths = getattr(predictor, "checkpoint_paths", {}) or {"model": checkpoint}
        artifacts = next(iter(component_paths.values())).parent / "data"
        saved_config = json.loads((artifacts / "config.json").read_text())
        saved_splits = json.loads((artifacts / "splits.json").read_text())
        if predictor.manifest.horizon != config.holding_period:
            raise ValueError("Portfolio holding_period must match checkpoint prediction horizon")
        # Rebuild train-only preparation and verify it against frozen artifacts.
        # Evaluation signal selection below never reads supervised/label masks.
        data = load_ranking_data(data_config, dataset_overrides=saved_config,
                                 signal_dates={"train": saved_splits["train"]["signal_dates"]})
        _verify_preprocessing(data, predictor, artifacts)
        for component in component_paths.values():
            _verify_preprocessing(data, predictor, component.parent / "data")
        partition = next((s for s in data.config.splits if s.name == split), None)
        if partition is None:
            raise ValueError(f"Checkpoint does not declare split: {split}")
        all_dates = data.datasets[split].dates
        dates = all_dates
        dates = dates[(dates >= pd.Timestamp(partition.start)) & (dates <= pd.Timestamp(partition.end))]
        rows = raw_prices.loc[raw_prices.date_id.isin(dates) & raw_prices.ticker_id.isin(data.config.tickers)]
        prices = adjusted_open_prices(rows, dates, data.config.tickers)
        if common_prices is not None:
            pd.testing.assert_frame_equal(prices, common_prices)
        else:
            common_prices = prices
        rankings, predictions, coverage = {}, [], []
        for batch in data.prediction_source(split).iter_batches():
            for query in predictor.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema):
                rankings[query.signal_date] = [item.ticker for item in query.items]
                predictions.extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
                coverage.append({"signal_date": query.signal_date, "status": query.status,
                                 "candidates": query.eligible_count})
        risk_prices = None
        if config.weighting in ("inverse_volatility", "minimum_variance"):
            history_dates = all_dates[all_dates <= dates[-1]]
            history_rows = raw_prices.loc[raw_prices.date_id.isin(history_dates) & raw_prices.ticker_id.isin(data.config.tickers)]
            risk_prices = adjusted_open_prices(history_rows, history_dates, data.config.tickers)
        result = retain(label, rankings, config, prices, risk_prices)
        pd.DataFrame(predictions).to_csv(output / label / "predictions.csv", index=False)
        pd.DataFrame(coverage).to_csv(output / label / "signal_coverage.csv", index=False)
        sources.append({"label": label, "checkpoint": str(checkpoint),
                        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        "component_checkpoints": {role: {"path": str(component),
                            "sha256": hashlib.sha256(component.read_bytes()).hexdigest()}
                            for role, component in component_paths.items()},
                        "ranking_mode": predictor.postprocessor.ranking_mode,
                        "inference_config": asdict(predictor.postprocessor.config),
                        "heads": list(predictor.model.heads), "signal_queries": len(rankings),
                        "supervised_queries_not_used_for_signal_selection": len(data.datasets[split]),
                        "train_input_fit_last_date": data.input_transforms.fit_last_date,
                        "split_start": partition.start, "split_end": partition.end,
                        "data_source": data.provenance})
        print(f"{label}: net return={result.metrics['total_return']:.4f}, "
              f"Sharpe={result.metrics['annualized_sharpe']}, input-only signals={len(rankings)}", flush=True)
    universe_signals = {date: list(common_prices.columns) for date in common_prices.index}
    universe_config = replace(config, top_k=len(common_prices.columns), rank_buffer=None, weighting="equal", max_position_weight=1.)
    retain("equal_weight_universe", universe_signals, universe_config, common_prices)
    retain("buy_hold_universe", universe_signals,
           replace(universe_config, holding_period=len(common_prices)-2, rebalance_every=len(common_prices)), common_prices)
    comparison = pd.DataFrame([{"strategy": label, **result.metrics} for label, result in results.items()])
    comparison.to_csv(output / "comparison.csv", index=False)
    manifest = {"split": split, "test_evaluated": split == "test", "models": sources,
                "config": asdict(config), "price_policy": "open * adj_close / close; adjusted total-return proxy, fractional synthetic shares",
                "execution": "Close-t signal, open-t+1 market fill; predetermined holding sessions; net orders before costs",
                "overlap": "Independent cohorts, NAV/ceil(H/R) capital cap, no borrowing",
                "benchmark_policy": "Same calendar, initial capital and per-side execution costs; full-universe equal weights",
                "liquidity": "No volume participation/market impact model; missing held quotes cause an explicit failure",
                "turnover": "Two-sided absolute mid-price traded notional divided by pretrade NAV",
                "risk_estimation": "Historical simple adjusted-open returns through signal t, including prior-split history; never entry t+1 or later prices",
                "scope": "Fixed historical ticker universe; validation results are exploratory after model selection"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(comparison.to_string(index=False))
    return results
