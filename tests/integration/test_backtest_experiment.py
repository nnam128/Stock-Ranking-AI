import json

import numpy as np
import pandas as pd
import torch
import pytest

from stock_ranking.backtesting import BacktestConfig
from stock_ranking.backtesting.experiment import backtest_checkpoints
from stock_ranking.data import DateSplit, RankingDataConfig, US_47_FEATURES, prepare_ranking_data
from stock_ranking.inference import InferenceManifest
from stock_ranking.models import MultitaskRankingModel
from stock_ranking.training import save_checkpoint, save_output_fusion


@pytest.mark.parametrize("output_fusion", [False, True])
@pytest.mark.parametrize("weighting", ["equal", "minimum_variance"])
def test_saved_checkpoint_to_net_nav_uses_input_only_signals_and_frozen_artifacts(tmp_path, monkeypatch, output_fusion, weighting):
    dates = pd.bdate_range("2022-01-03", periods=40)
    rows = []
    for index, ticker in enumerate(("A", "B", "C")):
        t = np.arange(len(dates))
        prices = 100+t*.1+np.sin(t*.3+index)
        frame = pd.DataFrame({"market": "US", "ticker_id": ticker, "date_id": dates,
                              "open": prices, "close": prices, "adj_close": prices, "volume": 1000.})
        for j, name in enumerate(US_47_FEATURES):
            frame[name] = np.sin(t*.17+index+j)+t*.01
        rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    cfg = RankingDataConfig(tickers=("A", "B", "C"), lookback=3, horizon=2, top_k=1,
        min_input_stocks=3, min_labelled_stocks=3, fusion_weight=1., batch_size=8,
        splits=(DateSplit("train", str(dates[0].date()), str(dates[19].date())),
                DateSplit("validation", str(dates[20].date()), str(dates[-1].date()))))
    data = prepare_ranking_data(frame, frame, dates, cfg)
    torch.manual_seed(271)
    model = MultitaskRankingModel(data.model_config(temporal_hidden_size=4, cross_hidden_size=4,
        attention_heads=1, feedforward_size=8, fusion_hidden_size=4,
        head_names=("return", "log_volatility"), head_hidden_sizes=((3,), (3,)), dropout=0.),
        branch_mode="gru" if output_fusion else "parallel")
    checkpoint = tmp_path / "model" / "best.pt"
    data.save_artifacts(checkpoint.parent / "data")
    save_checkpoint(model, checkpoint, target_transforms=data.target_transforms,
                    inference_config=data.inference_config,
                    manifest=InferenceManifest("toy", "toy-data", "fold-0", 2, data.feature_schema))
    if output_fusion:
        ranking = MultitaskRankingModel(data.model_config(temporal_hidden_size=4, cross_hidden_size=4,
            attention_heads=1, feedforward_size=8, fusion_hidden_size=4, head_names=("ranking",),
            head_hidden_sizes=((3,),), dropout=0.), branch_mode="transformer")
        ranking_path = tmp_path / "ranking/best.pt"
        data.save_artifacts(ranking_path.parent / "data")
        save_checkpoint(ranking, ranking_path, target_transforms=data.target_transforms,
            inference_config=data.inference_config, ranking_mode="ltr",
            manifest=InferenceManifest("toy-ranking", "toy-data", "fold-0", 2, data.feature_schema))
        reference = tmp_path / "fusion.json"
        save_output_fusion(checkpoint, ranking_path, reference)
        checkpoint = reference
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test-backtest'\n")
    config_path = tmp_path / "config.json"
    config_path.write_text('{"prices_path":"prices.parquet"}')
    frame.to_parquet(tmp_path / "prices.parquet", index=False)
    monkeypatch.setattr("stock_ranking.backtesting.experiment.load_ranking_data", lambda *args, **kwargs: data)
    execution = BacktestConfig(initial_cash=1000., top_k=1, holding_period=2, rebalance_every=2,
                               weighting=weighting, risk_lookback=5)
    first = backtest_checkpoints({"model": checkpoint}, execution, data_config=config_path,
                                 output_dir=tmp_path / "first")
    manifest = json.loads((tmp_path / "first/manifest.json").read_text())
    assert manifest["test_evaluated"] is False
    assert manifest["models"][0]["signal_queries"] == 20
    assert manifest["models"][0]["supervised_queries_not_used_for_signal_selection"] == 17
    assert set(first) == {"model", "equal_weight_universe", "buy_hold_universe"}
    assert first["model"].daily.cash.min() >= 0
    assert first["model"].cohorts.allocation_policy.eq(weighting).all()
    if weighting != "equal":
        assert first["model"].cohorts.risk_observations.eq(5).all()
    validation = data.datasets["validation"]
    for name in ("returns", "log_volatility", "relevance"):
        getattr(validation, name)[:] = np.nan
    for name in ("return_mask", "volatility_mask", "ranking_mask"):
        getattr(validation, name)[:] = False
    validation.positions = np.array([], dtype=int)
    second = backtest_checkpoints({"model": checkpoint}, execution, data_config=config_path,
                                  output_dir=tmp_path / "second")
    pd.testing.assert_frame_equal(first["model"].daily, second["model"].daily)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "first/model/predictions.csv"),
                                  pd.read_csv(tmp_path / "second/model/predictions.csv"))
