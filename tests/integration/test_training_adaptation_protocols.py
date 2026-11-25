from copy import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from stock_ranking.data import DateSplit, RankingDataConfig, US_47_FEATURES, prepare_ranking_data
from stock_ranking.inference import InferenceManifest
from stock_ranking.models import MultitaskRankingModel
from stock_ranking.training import load_checkpoint, save_checkpoint
from stock_ranking.training.experiment import run_experiment
from stock_ranking.training.walkforward import matured_positions, run_walkforward_experiment


@pytest.fixture
def setup(tmp_path, monkeypatch):
    dates = pd.bdate_range("2021-11-01", "2022-04-15")
    frames = []
    for index, ticker in enumerate("ABCDEF"):
        t = np.arange(len(dates))
        prices = 100+t*.1+np.sin(t*.3+index)
        frame = pd.DataFrame({"market": "US", "ticker_id": ticker, "date_id": dates,
            "open": prices, "close": prices, "adj_close": prices, "volume": 1000.})
        for j, feature in enumerate(US_47_FEATURES):
            frame[feature] = np.sin(t*.17+index+j)+t*.01
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    config = RankingDataConfig(tickers=tuple("ABCDEF"), lookback=3, horizon=2, top_k=5,
        min_input_stocks=6, min_labelled_stocks=6, batch_size=16,
        splits=(DateSplit("train", "2021-11-01", "2021-12-31"), DateSplit("validation", "2022-01-01", "2022-04-15")))
    data = prepare_ranking_data(frame, frame, dates, config)
    def load_data(path, *, dataset_overrides=None, signal_dates=None):
        cfg = replace(data.config, **(dataset_overrides or {}))
        return replace(data, config=cfg, inference_config=replace(data.inference_config,
            top_k=cfg.top_k, fusion_weight=cfg.fusion_weight, horizon=cfg.horizon))
    monkeypatch.setattr("stock_ranking.training.experiment.load_ranking_data", load_data)
    monkeypatch.setattr("stock_ranking.training.walkforward.load_ranking_data", load_data)
    payload = json.loads((Path(__file__).resolve().parents[2] / "configs/experiments/us47_modal_pretrain.json").read_text())
    payload["model"] = dict(temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2,
        feedforward_size=16, fusion_hidden_size=8, head_names=["return"], head_hidden_sizes=[[4]], dropout=0.)
    payload.pop("pretraining")
    root = tmp_path / "project"
    path = root / "configs/experiments/run.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))
    (root / "pyproject.toml").write_text("[project]\nname='test-adaptation'\n")
    source_config = root / payload["data_config"]
    source_config.parent.mkdir(parents=True, exist_ok=True)
    source_config.write_text('{"prices_path":"prices.parquet"}')
    frame.to_parquet(root / "prices.parquet", index=False)
    torch.manual_seed(42)
    model = MultitaskRankingModel(data.model_config(**payload["model"]))
    checkpoint = root / "source/best.pt"
    data.save_artifacts(checkpoint.parent / "data")
    save_checkpoint(model, checkpoint, target_transforms=data.target_transforms, inference_config=data.inference_config,
        manifest=InferenceManifest("initial", "toy", "fold", 2, data.feature_schema), ranking_mode="return")
    (checkpoint.parent / "pretraining_summary.json").write_text('{"objective":"toy","future_targets_used":false}')
    return root, path, checkpoint, data


def test_alternative_selection_saves_real_trained_checkpoints_on_the_same_trajectory(setup):
    root, path, checkpoint, data = setup
    output = root / "selected"
    result = run_experiment(path, output, head_mode="return", initialize_from=checkpoint,
        initialization_scope="all", max_epochs=3, alternate_selection=True, use_pretraining=False)
    assert set(result["alternate_checkpoints"]) == {"return_ndcg5", "portfolio_return", "portfolio_sharpe"}
    assert all(item["epoch"] > 0 for item in result["alternate_checkpoints"].values())
    for item in result["alternate_checkpoints"].values():
        predictor = load_checkpoint(output / item["checkpoint"])
        assert list(predictor.model.heads) == ["return"]
    history = [json.loads(line) for line in (output / "selection_history.jsonl").read_text().splitlines()]
    assert len(history) == 3
    assert history[0]["input_only_queries"] > history[0]["return_label_queries"]


def test_alternative_selection_preserves_dropout_and_gradient_trajectory(setup):
    root, path, checkpoint, _ = setup
    payload = json.loads(path.read_text())
    payload["model"]["dropout"] = .2
    path.write_text(json.dumps(payload))
    histories = []
    for enabled in (False, True):
        output = root / f"trajectory_{enabled}"
        run_experiment(path, output, head_mode="return", initialize_from=checkpoint,
            initialization_scope="all", max_epochs=3, alternate_selection=enabled, use_pretraining=False)
        histories.append([{key: value for key, value in json.loads(line).items() if key != "seconds"}
            for line in (output / "history.jsonl").read_text().splitlines()])
    assert histories[0] == histories[1]


def test_return_selection_summary_and_export_retain_q_diagnostics(setup):
    root, path, checkpoint, _ = setup
    output = root / "return_selection"
    summary = run_experiment(path, output, head_mode="return", initialize_from=checkpoint,
        initialization_scope="all", max_epochs=3, selection_metric_override="return_ndcg5", use_pretraining=False,
        loss_overrides={"return_tail_weight": 2., "return_spearman_weight": .01})
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    best = max(history, key=lambda item: item["validation"]["selection_ndcg"])
    assert summary["selection_target"] == "return" and summary["selection_top_k"] == 5
    assert summary["best_finetuned_epoch"] == best["epoch"]
    assert summary["best_finetuned_ndcg"] == best["validation"]["final_ndcg"]
    assert summary["best_finetuned_selection_score"] == best["validation"]["selection_ndcg"]
    assert (output / "finetuned_validation_predictions.csv").is_file()


def test_walkforward_uses_matured_labels_and_preserves_the_frozen_control(setup):
    root, path, checkpoint, data = setup
    output = root / "walkforward"
    result = run_walkforward_experiment(path, output, initialize_from=checkpoint, dataset_overrides={},
        seed_override=42, device="cpu", source_revision="test", persist=None, data_config_override=None,
        options={"initial_epochs": 1, "update_epochs": 1, "rolling_queries": 15})
    assert result["quarterly_updates"] == 1 and result["validation_epoch_selection"] is False
    for item in result["timeline"]:
        assert item["max_training_label_end"] <= item["training_cutoff"]
    frozen = pd.read_csv(output / "frozen_predictions.csv")
    adapted = pd.read_csv(output / "walkforward_predictions.csv")
    pd.testing.assert_frame_equal(frozen.loc[frozen.signal_date.lt("2022-04-01")],
                                  adapted.loc[adapted.signal_date.lt("2022-04-01")])
    assert not np.array_equal(frozen.predicted_return_log_h, adapted.predicted_return_log_h)
    assert adapted.signal_date.max() == "2022-04-15"
    cfg = json.loads((output / "quarters/2022Q2/data/config.json").read_text())
    partition = next(part for part in cfg["splits"] if part["name"] == "validation")
    assert partition["start"] == "2022-04-01"
    assert not any(part["name"] in ("test", "reserve") for part in cfg["splits"])
    dataset = data.datasets["train"]
    old = matured_positions(dataset, "2022-03-31", minimum_stocks=6, window=15)
    changed = copy(dataset)
    changed.return_mask = dataset.return_mask.copy()
    changed.return_mask[dataset.dates > pd.Timestamp("2022-03-31")] = False
    np.testing.assert_array_equal(old, matured_positions(changed, "2022-03-31", minimum_stocks=6, window=15))
