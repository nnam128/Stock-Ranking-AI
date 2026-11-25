"""Exercise the experiment artifacts with the real data/trainer/checkpoint APIs."""

from pathlib import Path
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from stock_ranking.data import DateSplit, RankingDataConfig, US_47_FEATURES, prepare_ranking_data
from stock_ranking.training.experiment import run_experiment
from stock_ranking.training import load_checkpoint
import torch


@pytest.mark.parametrize("pretraining", [False, True])
@pytest.mark.parametrize("branch_mode", ["parallel", "gru", "transformer"])
def test_experiment_retains_preprocessing_best_checkpoint_and_epoch_history(tmp_path, monkeypatch, pretraining, branch_mode):
    dates = pd.bdate_range("2022-01-03", periods=35)
    frames = []
    for i, ticker in enumerate(("A", "B", "C")):
        t = np.arange(len(dates))
        p = 100+t*.1+np.sin(t*.3+i)
        frame = pd.DataFrame({"market": "US", "ticker_id": ticker, "date_id": dates,
                              "open": p, "high": p+1, "low": p-1, "close": p,
                              "adj_close": p, "volume": 1000.})
        for j, feature in enumerate(US_47_FEATURES):
            frame[feature] = np.sin(t*.17+i+j)+t*.01
        frames.append(frame)
    features = pd.concat(frames, ignore_index=True)
    config = RankingDataConfig(
        tickers=("A", "B", "C"), lookback=3, horizon=2, top_k=1,
        min_input_stocks=3, min_labelled_stocks=3, batch_size=8,
        splits=(DateSplit("train", str(dates[0].date()), str(dates[19].date())),
                DateSplit("validation", str(dates[20].date()), str(dates[-1].date()))),
    )
    data = prepare_ranking_data(features, features, dates, config)
    def load_data(path, *, dataset_overrides=None, signal_dates=None):
        resolved = replace(data.config, **(dataset_overrides or {}))
        return replace(data, config=resolved, inference_config=replace(data.inference_config,
            horizon=resolved.horizon, top_k=resolved.top_k, fusion_weight=resolved.fusion_weight))
    monkeypatch.setattr("stock_ranking.training.experiment.load_ranking_data", load_data)
    # Keep a tiny model but use the repository's actual experiment configuration.
    repository = Path(__file__).resolve().parents[2]
    payload = json.loads((repository / "configs/experiments/us47_modal_pilot.json").read_text())
    payload["model"] = dict(temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2,
                            feedforward_size=16, fusion_hidden_size=8, dropout=0.)
    if pretraining:
        payload["pretraining"] = {"max_epochs": 2, "patience": 2}
        payload["training"]["encoder_learning_rate"] = 3e-5
    root = tmp_path / "project"
    path = root / "configs/experiments/us47_modal_pilot.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload))
    (root / "pyproject.toml").write_text("[project]\nname = 'test-experiment'\n")
    data_path = root / payload["data_config"]
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text("{}")
    commits = []
    output = tmp_path / "run"
    summary = run_experiment(path, output, max_epochs=1, persist=lambda: commits.append(True), branch_mode=branch_mode)
    assert summary["epochs_completed"] == 1
    assert summary["best_epoch"] in (0, 1)
    assert summary["checkpoint_selection_includes_initial"]
    assert summary["best_validation_ndcg"] >= summary["initial_validation_ndcg"]
    assert summary["checkpoint_reload_verified"]
    assert summary["test_evaluated"] is False
    assert len(commits) == (6 if pretraining else 3)
    if pretraining:
        assert summary["pretraining"]["all_enabled_encoders_changed"]
        assert (output / "backbone_pretrained.pt").is_file()
        assert summary["pretraining"]["internal_validation_last_date"] < str(dates[20].date())
    assert (output / "best.pt").is_file()
    assert (output / "best_finetuned.pt").is_file()
    assert (output / "data/input_transforms.json").is_file()
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    assert history[0]["improved"] == (summary["best_epoch"] == 1)
    assert summary["best_finetuned_epoch"] == 1
    assert summary["best_finetuned_ndcg"] == history[0]["validation"]["final_ndcg"]
    initial = json.loads((output / "initial_validation.json").read_text())
    assert initial["epoch"] == 0
    assert initial["validation"]["final_ndcg"] == summary["initial_validation_ndcg"]
    predictions = pd.read_csv(output / "validation_predictions.csv")
    assert len(predictions) == len(data.datasets["validation"])*3
    assert predictions.signal_date.nunique() == len(data.datasets["validation"])
    trained_predictions = pd.read_csv(output / "finetuned_validation_predictions.csv")
    assert len(trained_predictions) == len(predictions)
    if branch_mode == "parallel" and not pretraining:
        for mode in ("ema", "swa"):
            averaged = tmp_path / mode
            result = run_experiment(path, averaged, max_epochs=3, head_mode="return",
                training_overrides={"averaging": mode, "averaging_start_epoch": 2})
            assert result["best_averaged_epoch"] >= 2
            saved = load_checkpoint(averaged / "best_averaged.pt")
            assert list(saved.model.heads) == ["return"]
            assert not any(name.startswith("module.") for name in saved.model.state_dict())
            history = [json.loads(line) for line in (averaged / "history.jsonl").read_text().splitlines()]
            assert history[-1]["averaging_updates"] > 0
    if pretraining:
        source = load_checkpoint(output / "backbone_pretrained.pt").model
        if summary["best_epoch"] == 0:
            selected = load_checkpoint(output / "best.pt").model
            for name, value in selected.state_dict().items():
                torch.testing.assert_close(value, source.state_dict()[name], rtol=0, atol=0)
        for head_mode in ("return", "volatility", "ltr", "return_volatility"):
            reused_output = tmp_path / head_mode
            reused = run_experiment(path, reused_output, max_epochs=1, branch_mode=branch_mode,
                                     head_mode=head_mode, initialize_from=output / "backbone_pretrained.pt")
            assert "reused_checkpoint" in reused["pretraining"]
            assert not (reused_output / "pretraining_history.jsonl").exists()
            initialized = load_checkpoint(reused_output / "backbone_pretrained.pt").model
            for name, value in initialized.state_dict().items():
                torch.testing.assert_close(value, source.state_dict()[name], rtol=0, atol=0)
            if head_mode == "return_volatility":
                predictor = load_checkpoint(reused_output / "best_finetuned.pt")
                assert set(predictor.model.heads) == {"return", "log_volatility"}
                assert predictor.postprocessor.config.fusion_weight == 1.
                assert not any(key.startswith("heads.ranking.") for key in predictor.model.state_dict())
                assert reused["ranking_mode"] == "fusion"
                predictions = pd.read_csv(reused_output / "finetuned_validation_predictions.csv")
                assert predictions.ltr_score.isna().all()
                assert predictions.rank_ltr.isna().all()
                expected = predictions.predicted_return_log_h/predictions.predicted_volatility_h.clip(
                    lower=predictor.postprocessor.config.volatility_floor)
                np.testing.assert_allclose(predictions.risk_adjusted_score, expected)
        independent_output = tmp_path / "new_heads"
        run_experiment(path, independent_output, max_epochs=1, branch_mode=branch_mode, head_mode="return",
                       initialize_from=output / "backbone_pretrained.pt", initialization_scope="encoders",
                       seed_override=7, training_overrides={"freeze_encoders": True}, selection_metric_override="ndcg")
        initialized = load_checkpoint(independent_output / "backbone_pretrained.pt").model
        trained = load_checkpoint(independent_output / "best_finetuned.pt").model
        for name, value in initialized.state_dict().items():
            if name.startswith(("temporal_encoder.", "cross_sectional_encoder.")):
                torch.testing.assert_close(value, source.state_dict()[name], rtol=0, atol=0)
                torch.testing.assert_close(trained.state_dict()[name], value, rtol=0, atol=0)
        assert any(not torch.equal(value, source.state_dict()[name])
                   for name, value in initialized.state_dict().items() if name.startswith("heads."))
        resolved = json.loads((independent_output / "experiment.json").read_text())
        assert resolved["seed"] == resolved["dataset"]["seed"] == 7
        if branch_mode == "parallel":
            for branch, heads, encoder in (("gru", "return_volatility", "temporal_encoder"),
                                            ("transformer", "ltr", "cross_sectional_encoder")):
                routed = tmp_path / f"routed-{branch}"
                run_experiment(path, routed, max_epochs=1, branch_mode=branch, head_mode=heads,
                    initialize_from=output / "backbone_pretrained.pt", initialization_scope="encoders",
                    training_overrides={"freeze_encoders": True}, selection_metric_override="ndcg")
                trained = load_checkpoint(routed / "best_finetuned.pt").model
                for name, value in getattr(trained, encoder).state_dict().items():
                    torch.testing.assert_close(value, getattr(source, encoder).state_dict()[name], rtol=0, atol=0)
