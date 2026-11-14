"""Build complete date queries without compressing missing trading sessions."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch

from stock_ranking.inference.contracts import FeatureSchema, QueryMetadata
from stock_ranking.models import ModelConfig, ModelInputs

from .contracts import PreparedQueries


def _queries(features, schema, sessions):
    columns = list(dict.fromkeys(schema.temporal_features + schema.snapshot_features))
    required = {"market", "ticker_id", "date_id", *columns}
    if required - set(features.columns):
        raise ValueError(f"Missing query columns: {sorted(required - set(features.columns))}")
    if features.duplicated(["market", "ticker_id", "date_id"]).any():
        raise ValueError("Feature rows must be unique per market/date/ticker")
    for market, frame in features.groupby("market", sort=True):
        tickers = tuple(sorted(frame.ticker_id.unique()))
        dates = pd.DatetimeIndex(sessions[market] if sessions is not None else frame.date_id.unique()).sort_values()
        if dates.empty or dates.has_duplicates or dates.isna().any() or dates.tz is not None:
            raise ValueError("Query sessions must be unique, timezone-naive dates")
        if not frame.date_id.isin(dates).all():
            raise ValueError("Feature dates must belong to the query session calendar")
        grid = frame.set_index(["date_id", "ticker_id"]).reindex(
            pd.MultiIndex.from_product([dates, tickers], names=["date_id", "ticker_id"])
        )
        temporal = grid[list(schema.temporal_features)].to_numpy(dtype=np.float32).reshape(len(dates), len(tickers), -1)
        snapshot = grid[list(schema.snapshot_features)].to_numpy(dtype=np.float32).reshape(len(dates), len(tickers), -1)
        for end in range(len(dates)):
            if end + 1 < schema.lookback:
                yield market, dates[end], tickers, None, None, np.zeros(len(tickers), dtype=bool)
                continue
            history = temporal[end - schema.lookback + 1:end + 1].transpose(1, 0, 2)
            current = snapshot[end]
            mask = np.isfinite(history).all(axis=(1, 2)) & np.isfinite(current).all(axis=1)
            yield market, dates[end], tickers, history, current, mask


def query_coverage(features: pd.DataFrame, schema: FeatureSchema, *, sessions=None, min_stocks=20) -> pd.DataFrame:
    if type(min_stocks) is not int or min_stocks < 1:
        raise ValueError("min_stocks must be a positive integer")
    return pd.DataFrame([
        {"market": market, "date_id": date, "valid_stocks": int(mask.sum()),
         "minimum_stocks": min_stocks, "usable_query": int(mask.sum()) >= min_stocks}
        for market, date, _, _, _, mask in _queries(features, schema, sessions)
    ])


def iter_model_inputs(
    features: pd.DataFrame, schema: FeatureSchema, *, sessions=None,
    batch_size: int = 8, min_stocks: int = 20, risk_free_return: float = 0.0,
) -> Iterator[PreparedQueries]:
    """Yield separate market batches, preserving every ticker in a stable order.

    Missing history/features exclude the whole ticker with valid_mask=False.
    No imputation or invented values are introduced. An empty generator means
    the requested schema has no queries meeting the requested minimum universe.
    Targets remain separate and can be attached with TrainingBatch later.
    """
    if type(batch_size) is not int or batch_size < 1 or type(min_stocks) is not int or min_stocks < 1:
        raise ValueError("batch_size and min_stocks must be positive integers")
    histories, snapshots, masks, metadata = [], [], [], []
    current_market = None
    config = ModelConfig(temporal_features=len(schema.temporal_features), snapshot_features=len(schema.snapshot_features))

    def pack(market):
        batch = PreparedQueries(
            market=market,
            inputs=ModelInputs(
                torch.from_numpy(np.stack(histories).copy()),
                torch.from_numpy(np.stack(snapshots).copy()),
                torch.from_numpy(np.stack(masks).copy()),
            ),
            metadata=tuple(metadata), feature_schema=schema,
        )
        batch.validate(config)
        return batch

    for market, date, tickers, history, snapshot, mask in _queries(features, schema, sessions):
        if current_market is not None and current_market != market and histories:
            yield pack(current_market)
            histories, snapshots, masks, metadata = [], [], [], []
        current_market = market
        if history is None or int(mask.sum()) < min_stocks:
            continue
        histories.append(history)
        snapshots.append(snapshot)
        masks.append(mask)
        metadata.append(QueryMetadata(str(date.date()), tickers, risk_free_return))
        if len(histories) == batch_size:
            yield pack(market)
            histories, snapshots, masks, metadata = [], [], [], []
    if histories:
        yield pack(current_market)
