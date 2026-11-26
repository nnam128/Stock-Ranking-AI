"""Package the explicitly finalized strategy and replay the extracted ZIP."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from backtest_frozen_multiyear import ROOT, forecasts, load_frozen, rankings, sha256

import numpy as np
import pandas as pd
import torch

from stock_ranking.backtesting import BacktestConfig, run_backtest
from stock_ranking.data import adjusted_open_prices
from stock_ranking.inference.ensemble import ReturnSignalConfig
from stock_ranking.training import load_checkpoint


def package(config_path, output):
    torch.set_num_threads(1)
    config = json.loads(config_path.read_text())
    if config["status"] != "final":
        raise ValueError("Only package an explicitly finalized configuration")
    source_checkpoint = ROOT / config["checkpoint"]["source_path"]
    expected_hash = config["checkpoint"]["sha256"]
    if sha256(source_checkpoint) != expected_hash:
        raise ValueError("The approved source checkpoint changed")
    source = load_checkpoint(source_checkpoint)
    if json.loads(json.dumps(asdict(source.model.config))) != config["model"]:
        raise ValueError("Final architecture does not match approved weights")
    if (sum(parameter.numel() for parameter in source.model.parameters()) != config["checkpoint"]["parameters"]
            or source.model.branch_mode != config["checkpoint"]["branch_mode"]
            or source.postprocessor.ranking_mode != config["inference"]["ranking_mode"]):
        raise ValueError("Final architecture or ranking policy changed")
    portfolio_path = ROOT / config["backtest_config"]
    portfolio = json.loads(portfolio_path.read_text())
    cfg = BacktestConfig(**portfolio)
    if cfg.top_k != source.postprocessor.config.top_k or cfg.holding_period != source.manifest.horizon:
        raise ValueError("Checkpoint and portfolio cutoff/horizon disagree")
    results_dir = ROOT / config["recorded_result"]["source_dir"]
    recorded = json.loads((results_dir / "continuous_2024_2026_aug/rank_top5/metrics.json").read_text())
    if recorded["config"] != portfolio or recorded["net"] != config["recorded_result"]["metrics"]:
        raise ValueError("Approved portfolio/configuration does not match the recorded result")
    output.mkdir(parents=True, exist_ok=False)
    model_dir = output / "models/model"
    model_dir.mkdir(parents=True)
    shutil.copy2(source_checkpoint, model_dir / "best.pt")
    shutil.copytree(source_checkpoint.parent / "data", model_dir / "data",
                    ignore=shutil.ignore_patterns("*.csv", "*.parquet"))
    history = output / "history"
    history.mkdir()
    for filename in ("experiment.json", "summary.json", "selection_manifest.json", "training_selection_manifest.json"):
        shutil.copy2(source_checkpoint.parent / filename, history / filename)
    shutil.copy2(config_path, output / "final_config.json")
    shutil.copy2(portfolio_path, output / "backtest_config.json")
    shutil.copy2(results_dir / "comparison.csv", output / "all_policy_comparison.csv")
    shutil.copy2(results_dir / "same_seed7_rank_comparison.csv", output / "same_seed7_comparison.csv")
    result_destination = output / "recorded_backtest"
    shutil.copytree(results_dir / "continuous_2024_2026_aug/rank_top5", result_destination)
    annual = output / "recorded_annual"
    for year in (2023, 2024, 2025, 2026):
        destination = annual / str(year)
        destination.mkdir(parents=True)
        shutil.copy2(results_dir / f"annual/{year}/rank_top5/metrics.json", destination / "metrics.json")
    strategy = {"kind": "return_portfolio_strategy", "name": config["name"], "status": "final",
        "signal": asdict(ReturnSignalConfig(members=("model",))), "portfolio": portfolio,
        "members": {"model": {"checkpoint": "models/model/best.pt", "sha256": expected_hash}},
        "selected_by": config["selected_by"], "test_evaluated": True, "reserve_evaluated": True,
        "scope": config["evaluation_scope"]["scope"]}
    (output / "strategy.json").write_text(json.dumps(strategy, indent=2, ensure_ascii=False)+"\n")
    selected = {"status": "final", "decision_date": config["decision_date"],
        "selected_at_utc": datetime.now(timezone.utc).isoformat(), "selected_by": config["selected_by"],
        "source_checkpoint": config["checkpoint"]["source_path"], "checkpoint_sha256": expected_hash,
        "weights_unchanged": True, "seed": config["seed"], "epoch": config["checkpoint"]["selected_epoch"],
        "training_selection": config["selection"], "portfolio": portfolio, "recorded_result": config["recorded_result"],
        "evaluation_scope": config["evaluation_scope"], "canonical_config": str(config_path.relative_to(ROOT)),
        "canonical_config_sha256": sha256(config_path), "canonical_portfolio_sha256": sha256(portfolio_path),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "readme_bytes": (ROOT / "README.md").stat().st_size}
    (output / "selection_manifest.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False)+"\n")
    inventory = [{"path": str(path.relative_to(output)), "sha256": sha256(path)}
                 for path in sorted(output.rglob("*")) if path.is_file()]
    (output / "files_sha256.json").write_text(json.dumps(inventory, indent=2)+"\n")
    archive_path = output.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output))

    # Verify the portable archive, not just the uncompressed source directory.
    with tempfile.TemporaryDirectory(prefix="stock-final-strategy-") as directory:
        temporary = Path(directory)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(temporary)
        for item in json.loads((temporary / "files_sha256.json").read_text()):
            if sha256(temporary / item["path"]) != item["sha256"]:
                raise ValueError("Extracted final artifact failed its file hash check")
        extracted = temporary / "models/model/best.pt"
        predictor, data = load_frozen(extracted, expected_hash, ROOT / config["data_sources"]["config_path"], "2022-12-31")
        for name, value in predictor.model.state_dict().items():
            torch.testing.assert_close(value, source.model.state_dict()[name], rtol=0, atol=0)
        frame, _ = forecasts(predictor, data, ["test", "reserve"])
        raw = pd.read_parquet(ROOT / config["data_sources"]["prices_path"])
        dates = data.datasets["test"].dates
        dates = dates[(dates >= pd.Timestamp(config["recorded_result"]["period"][0]))
                      & (dates <= pd.Timestamp(config["recorded_result"]["period"][1]))]
        if frame.signal_date.nunique() != len(dates):
            raise ValueError("Final replay must cover every input-only session")
        prices = adjusted_open_prices(raw.loc[raw.date_id.isin(dates)], dates, data.config.tickers)
        result = run_backtest(prices, rankings(frame), BacktestConfig(**json.loads((temporary / "backtest_config.json").read_text())))
        original = pd.read_csv(temporary / "recorded_backtest/daily.csv")
        nav_error = float(np.max(np.abs(result.daily.nav-original.nav)))
        if nav_error > 1e-5 or abs(result.metrics["total_return"]-recorded["net"]["total_return"]) > 1e-10:
            raise ValueError("Final strategy ZIP did not reproduce the approved backtest")
    audit = {"status": "verified", "archive_sha256": sha256(archive_path),
        "checkpoint_sha256": expected_hash, "weights_bitwise_identical": True,
        "from_extracted_zip": True, "cached_predictions_used": False, "input_only_queries": len(dates),
        "max_nav_error": nav_error, "metrics": result.metrics, "data_source": data.provenance,
        "archive_note": "This audit was written after ZIP replay; it is adjacent to, not inside, the immutable ZIP."}
    (output / "replay_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps({"status": "final", "directory": str(output), "archive": str(archive_path),
                      "archive_sha256": audit["archive_sha256"], "nav_replay_error": nav_error,
                      "total_return": result.metrics["total_return"]}, indent=2))
    return selected, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/final/us47_ndcg64_top5_rank.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    output = args.output or ROOT / json.loads(config_path.read_text())["final_artifact_dir"]
    package(config_path, output.resolve())
