"""Memory-efficient complete-date datasets and adapters for the existing trainer."""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from stock_ranking.inference import QueryMetadata
from stock_ranking.losses import MultitaskTargets
from stock_ranking.models import ModelInputs
from stock_ranking.training import (
    BaseBatchSource, BaseValidationSource, RankingValidationBatch, TrainingBatch,
)


@dataclass(frozen=True)
class RankingSample:
    batch: TrainingBatch
    metadata: QueryMetadata
    label_end_date: str


class RankingDataset(Dataset):
    """One item is a whole date; windows reference a shared daily feature grid.

    The N ticker positions never change between branches, labels or splits.
    Histories may cross into an earlier partition, using only dates <= signal t.
    Future label availability never edits the input/attention mask.
    """

    def __init__(self, *, temporal, snapshot, input_mask, returns, log_volatility,
                 relevance, return_mask, volatility_mask, ranking_mask,
                 dates, tickers, positions, lookback, label_end_dates, risk_free_return):
        self.temporal = temporal
        self.snapshot = snapshot
        self.input_mask = input_mask
        self.returns = returns
        self.log_volatility = log_volatility
        self.relevance = relevance
        self.return_mask = return_mask
        self.volatility_mask = volatility_mask
        self.ranking_mask = ranking_mask
        self.dates = pd.DatetimeIndex(dates)
        self.tickers = tuple(tickers)
        self.positions = np.asarray(positions, dtype=int)
        self.lookback = lookback
        self.label_end_dates = pd.DatetimeIndex(label_end_dates)
        self.risk_free_return = risk_free_return

    def __len__(self):
        return len(self.positions)

    @property
    def signal_dates(self):
        return self.dates[self.positions]

    def __getitem__(self, index):
        end = int(self.positions[index])
        start = end-self.lookback+1
        # Copy only this query so callers cannot mutate the shared daily arrays.
        def tensor(values, dtype=None):
            return torch.from_numpy(np.array(values, dtype=dtype, copy=True)).unsqueeze(0)
        inputs = ModelInputs(
            tensor(self.temporal[start:end+1].transpose(1, 0, 2), np.float32),
            tensor(self.snapshot[end], np.float32), tensor(self.input_mask[end], bool),
        )
        labels = MultitaskTargets(
            tensor(self.returns[end, :, None], np.float32),
            tensor(self.log_volatility[end, :, None], np.float32),
            tensor(self.relevance[end, :, None], np.float32),
            tensor(self.return_mask[end], bool), tensor(self.volatility_mask[end], bool),
            tensor(self.ranking_mask[end], bool),
        )
        return RankingSample(
            TrainingBatch(inputs, labels),
            QueryMetadata(self.dates[end].date().isoformat(), self.tickers, self.risk_free_return),
            self.label_end_dates[end].date().isoformat(),
        )


def collate_training(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    inputs = ModelInputs(**{
        f.name: torch.cat([getattr(s.batch.inputs, f.name) for s in samples], dim=0)
        for f in fields(ModelInputs)
    })
    targets = MultitaskTargets(**{
        f.name: torch.cat([getattr(s.batch.targets, f.name) for s in samples], dim=0)
        for f in fields(MultitaskTargets)
    })
    return TrainingBatch(inputs, targets)


def collate_validation(samples):
    batch = collate_training(samples)
    # Selection uses input validity, not future label availability. The existing
    # validator filters missing labels only after resolving the final ranks.
    return RankingValidationBatch(
        batch.inputs, batch.targets.relevance, batch.targets.ranking_mask,
        tuple(s.metadata for s in samples),
        standardized_return=batch.targets.standardized_return,
        return_mask=batch.targets.return_mask,
    )


def make_loader(dataset, *, batch_size=32, shuffle=False, seed=42, epoch=1,
                num_workers=0, validation=False):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if type(epoch) is not int or epoch < 1:
        raise ValueError("epoch must be a positive integer")
    if validation and shuffle:
        raise ValueError("Validation/test loaders preserve chronological order")
    generator = torch.Generator().manual_seed(seed+epoch)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=generator, drop_last=False,
                      collate_fn=collate_validation if validation else collate_training)


class RankingBatchSource(BaseBatchSource):
    def __init__(self, dataset, *, batch_size=32, seed=42, num_workers=0):
        self.dataset, self.batch_size = dataset, batch_size
        self.seed, self.num_workers = seed, num_workers

    def iter_batches(self, epoch):
        return iter(make_loader(self.dataset, batch_size=self.batch_size, shuffle=True,
                                seed=self.seed, epoch=epoch, num_workers=self.num_workers))


class RankingValidationSource(BaseValidationSource):
    def __init__(self, dataset, *, batch_size=32, num_workers=0):
        self.dataset, self.batch_size, self.num_workers = dataset, batch_size, num_workers

    def iter_batches(self):
        return iter(make_loader(self.dataset, batch_size=self.batch_size,
                                num_workers=self.num_workers, validation=True))


@dataclass(frozen=True)
class RankingPredictionBatch:
    inputs: ModelInputs
    metadata: tuple[QueryMetadata, ...]


class RankingPredictionSource:
    """Prediction dates depend only on past/current inputs, never future labels."""

    def __init__(self, dataset, *, start, end, min_input_stocks, batch_size=32):
        self.dataset, self.batch_size = dataset, batch_size
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        inside = (dataset.dates >= pd.Timestamp(start)) & (dataset.dates <= pd.Timestamp(end))
        ready = dataset.input_mask.sum(axis=1) >= min_input_stocks
        self.positions = np.flatnonzero(inside & ready & (np.arange(len(dataset.dates)) >= dataset.lookback-1))

    def iter_batches(self):
        d = self.dataset
        for start in range(0, len(self.positions), self.batch_size):
            positions = self.positions[start:start+self.batch_size]
            temporal = np.stack([d.temporal[i-d.lookback+1:i+1].transpose(1, 0, 2) for i in positions])
            inputs = ModelInputs(torch.from_numpy(temporal.copy()).float(),
                                 torch.from_numpy(d.snapshot[positions].copy()).float(),
                                 torch.from_numpy(d.input_mask[positions].copy()).bool())
            metadata = tuple(QueryMetadata(d.dates[i].date().isoformat(), d.tickers, d.risk_free_return) for i in positions)
            yield RankingPredictionBatch(inputs, metadata)
