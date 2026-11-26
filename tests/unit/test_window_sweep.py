"""A window search compares the intersection, rather than different date samples."""

import json
from types import SimpleNamespace

import pandas as pd

from stock_ranking.training.sweep import plan_window_sweep


def test_window_plan_intersects_both_train_and_validation_across_every_combination(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n")
    (tmp_path / "base.json").write_text(json.dumps({"seed": 42, "data_config": "data.json"}))
    config = {"base_experiment": "base.json", "seed": 42, "horizons": [2, 3],
              "lookbacks": [2, 4], "matched_splits": ["train", "validation"]}
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(config))
    dates = pd.bdate_range("2020-01-01", periods=30)
    calls = []

    def fake_load(path, *, dataset_overrides):
        h, length = dataset_overrides["horizon"], dataset_overrides["lookback"]
        calls.append((h, length))
        return SimpleNamespace(datasets={
            "train": SimpleNamespace(signal_dates=dates[length:12-h]),
            "validation": SimpleNamespace(signal_dates=dates[15:24-h]),
        })

    monkeypatch.setattr("stock_ranking.training.sweep.load_ranking_data", fake_load)
    plan = plan_window_sweep(path)
    assert set(calls) == {(2, 2), (2, 4), (3, 2), (3, 4)}
    assert plan["signal_dates"]["train"] == dates[4:9].strftime("%Y-%m-%d").tolist()
    assert plan["signal_dates"]["validation"] == dates[15:21].strftime("%Y-%m-%d").tolist()
    assert len(plan["jobs"]) == 4
    assert plan["test_evaluated"] is False
