import numpy as np
import pandas as pd
import torch

from stock_ranking.data import RankingDataset, RankingPredictionSource


def test_prediction_dates_do_not_depend_on_future_labels_or_supervised_query_positions():
    dates = pd.bdate_range("2023-01-03", periods=6)
    shape = (6, 2)
    missing = np.full(shape, np.nan)
    mask = np.ones(shape, dtype=bool)
    data = RankingDataset(temporal=np.ones((*shape, 1), dtype=np.float32),
        snapshot=np.ones((*shape, 3), dtype=np.float32), input_mask=mask,
        returns=missing, log_volatility=missing, relevance=missing,
        return_mask=np.zeros(shape, bool), volatility_mask=np.zeros(shape, bool), ranking_mask=np.zeros(shape, bool),
        dates=dates, tickers=("A", "B"), positions=[], lookback=2,
        label_end_dates=[pd.NaT]*6, risk_free_return=0.)
    source = RankingPredictionSource(data, start=dates[0], end=dates[-1], min_input_stocks=2, batch_size=2)
    assert source.positions.tolist() == [1, 2, 3, 4, 5]
    first = list(source.iter_batches())
    assert first[0].inputs.temporal.shape == (2, 2, 2, 1)
    assert not hasattr(first[0], "targets")
    data.relevance[:] = 123.
    data.ranking_mask[:] = True
    data.positions = np.arange(6)
    second = list(source.iter_batches())
    for a, b in zip(first, second):
        assert a.metadata == b.metadata
        torch.testing.assert_close(a.inputs.temporal, b.inputs.temporal)
