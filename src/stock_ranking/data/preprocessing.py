"""Frozen train-only input and target transforms, reusable at inference."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from stock_ranking.features.contracts import SCALED_FEATURES
from stock_ranking.inference import TargetTransforms


@dataclass(frozen=True)
class InputTransforms:
    source_columns: dict[str, str]
    means: dict[str, float]
    scales: dict[str, float]
    constant_features: tuple[str, ...]
    fit_first_date: str
    fit_last_date: str

    def __post_init__(self):
        if not self.source_columns or set(self.source_columns) != set(self.means) or set(self.means) != set(self.scales):
            raise ValueError("Input transform columns and statistics must have identical keys")
        if any(not np.isfinite(v) for v in self.means.values()):
            raise ValueError("Input transform means must be finite")
        if any(not np.isfinite(v) or v <= 0 for v in self.scales.values()):
            raise ValueError("Input transform scales must be finite and positive")

    def transform(self, frame):
        result = frame.copy()
        # Read the original frame so overwriting a temporal column cannot change
        # the source of a later snapshot feature such as C01 <- T01.
        for feature, source in self.source_columns.items():
            result[feature] = (frame[source] - self.means[feature]) / self.scales[feature]
        return result

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        return cls(**{**payload, "constant_features": tuple(payload["constant_features"])})


def fit_input_transforms(frame, feature_ids, fit_dates, *, epsilon=1e-8):
    sources = {name: SCALED_FEATURES.get(name, name) for name in feature_ids}
    train = frame.loc[frame.date_id.isin(fit_dates)]
    if train.empty:
        raise ValueError("No training input rows to fit preprocessing")
    means, scales, constant = {}, {}, []
    for feature, source in sources.items():
        if source not in train:
            raise ValueError(f"Missing raw source {source} for input feature {feature}")
        values = train[source].to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"No finite training values for {feature}")
        means[feature] = float(values.mean())
        std = float(values.std(ddof=0))
        if not np.isfinite(means[feature]) or not np.isfinite(std):
            raise ValueError(f"Nonfinite training statistics for {feature}")
        if std <= epsilon:
            constant.append(feature)
            scales[feature] = 1.
        else:
            scales[feature] = std + epsilon
    return InputTransforms(sources, means, scales, tuple(constant),
                           pd.Timestamp(min(fit_dates)).date().isoformat(),
                           pd.Timestamp(max(fit_dates)).date().isoformat())


def fit_target_transforms(returns, log_volatility, return_mask, volatility_mask, *, epsilon=1e-8):
    r = returns[return_mask]
    v = log_volatility[volatility_mask]
    if not len(r) or not len(v):
        raise ValueError("Train split must contain finite labels for both regression tasks")
    def scale(values):
        std = float(values.std(ddof=0))
        return std if std > epsilon else 1.
    return TargetTransforms(float(r.mean()), scale(r), float(v.mean()), scale(v))
