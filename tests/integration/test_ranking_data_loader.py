"""Prepared data can drive the actual trainer, validator and restored predictor."""

import numpy as np
import pandas as pd
import pytest
import torch

from stock_ranking.data import DateSplit, RankingDataConfig, US_47_FEATURES, prepare_ranking_data
from stock_ranking.inference import InferenceManifest, PredictionPostprocessor
from stock_ranking.losses import LossConfig, MultitaskLoss
from stock_ranking.models import MultitaskRankingModel
from stock_ranking.training import (
    FinalRankingValidator, Trainer, TrainingConfig, load_checkpoint, save_checkpoint,
)


def test_loader_trains_validates_and_restores_with_frozen_target_transforms(tmp_path):
    dates = pd.bdate_range("2022-01-03", periods=55)
    frames = []
    for index, ticker in enumerate(("A", "B", "C")):
        t = np.arange(len(dates))
        price = 100 + t*.1 + np.sin(t*.3+index)
        frame = pd.DataFrame({"market": "US", "ticker_id": ticker, "date_id": dates,
                              "open": price, "high": price+1, "low": price-1,
                              "close": price, "adj_close": price, "volume": 1000.})
        for j, name in enumerate(US_47_FEATURES):
            frame[name] = np.sin(t*.17+index+j)+t*.01
        frames.append(frame)
    features = pd.concat(frames, ignore_index=True)
    config = RankingDataConfig(
        tickers=("A", "B", "C"), lookback=3, horizon=2,
        min_input_stocks=3, min_labelled_stocks=3, top_k=1, batch_size=8,
        splits=(DateSplit("train", str(dates[0].date()), str(dates[29].date())),
                DateSplit("validation", str(dates[30].date()), str(dates[-1].date()))),
    )
    data = prepare_ranking_data(features, features, dates, config)
    torch.manual_seed(123)
    model = MultitaskRankingModel(data.model_config(
        temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2,
        feedforward_size=16, fusion_hidden_size=8,
        head_hidden_sizes=((4,), (4,), (4,)), dropout=0,
    ))
    trainer = Trainer(model, MultitaskLoss(LossConfig(top_k=1)),
                      TrainingConfig(max_epochs=2, patience=1))
    processor = PredictionPostprocessor(data.target_transforms, data.inference_config)
    validator = FinalRankingValidator(data.validation_source(), processor)
    result = trainer.fit(data.train_source(), validator)
    assert result.best_epoch >= 1
    assert result.history[0].training.optimizer_steps > 0
    assert result.history[0].validation.queries_used == len(data.datasets["validation"])
    batch = next(data.validation_source().iter_batches())
    with torch.inference_mode():
        expected = processor.process(model(batch.inputs), batch.metadata)
    path = tmp_path / "model.pt"
    save_checkpoint(model, path, target_transforms=data.target_transforms,
                    inference_config=data.inference_config,
                    manifest=InferenceManifest("loader-test", "toy-data", "fold-0", 2, data.feature_schema))
    restored = load_checkpoint(path)
    actual = restored.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema)
    for restored_query, original_query in zip(actual, expected):
        assert restored_query.signal_date == original_query.signal_date
        assert [x.ticker for x in restored_query.items] == [x.ticker for x in original_query.items]
        for restored_item, original_item in zip(restored_query.items, original_query.items):
            assert restored_item.final_rank == original_item.final_rank
            assert restored_item.risk_adjusted_score == pytest.approx(original_item.risk_adjusted_score, rel=1e-6)
            assert restored_item.predicted_return_log_h == pytest.approx(original_item.predicted_return_log_h, rel=1e-6, abs=1e-8)
