"""Opt-in OHLCV levels and contemporaneous cross-sectional ranks for ablation."""

import numpy as np
import pandas as pd

from .contracts import OHLCV_INPUT_IDS, RANK_INPUT_IDS


def add_optional_model_inputs(frame, feature_ids):
    requested = set(feature_ids) & (set(OHLCV_INPUT_IDS) | set(RANK_INPUT_IDS))
    if not requested:
        return frame
    result = frame.copy()
    known = pd.Series(True, index=result.index)
    for flag, expected in (("observed_row", True), ("price_valid", True), ("adj_close_valid", True),
                           ("volume_valid", True), ("query_eligible", True),
                           ("duplicate_conflict", False), ("missing_session", False)):
        if flag in result:
            known &= result[flag].astype("boolean").fillna(not expected).eq(expected)
    for feature, source in zip(OHLCV_INPUT_IDS, ("open", "high", "low", "close", "volume")):
        if feature not in requested:
            continue
        if source not in result:
            raise ValueError(f"Missing observed OHLCV source: {source}")
        values = pd.to_numeric(result[source], errors="raise")
        valid = known & np.isfinite(values) & (values.ge(0) if source == "volume" else values.gt(0))
        result[feature] = (np.log1p(values.where(valid)) if source == "volume" else np.log(values.where(valid)))
    for feature in RANK_INPUT_IDS:
        if feature not in requested:
            continue
        source = "T"+feature[1:]
        if source not in result:
            raise ValueError(f"Missing current feature for cross-sectional rank: {source}")
        values = result[source].where(known & np.isfinite(result[source]))
        grouped = values.groupby([result.market, result.date_id])
        ranks = grouped.rank(method="average", ascending=True)
        counts = grouped.transform("count")
        # [0,1] ascending ranks; tied constants/singletons are neutral .5.
        percentile = (ranks-1)/(counts-1).where(counts.gt(1))
        result[feature] = percentile.where(counts.ne(1), .5).where(values.notna())
    return result
