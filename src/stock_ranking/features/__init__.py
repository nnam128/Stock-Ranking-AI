"""The complete documented feature catalog and model-query preparation."""

from .contracts import (
    ALL_FEATURE_IDS, FEATURE_NAMES, SNAPSHOT_IDS, TEMPORAL_IDS,
    ExternalFeatureData, FeatureConfig, PreparedQueries, make_feature_schema,
)
from .engineering import FeatureScaler, compute_features, feature_coverage
from .batching import iter_model_inputs, query_coverage
from .sources import load_market_benchmark_prices

__all__ = [
    "ALL_FEATURE_IDS", "FEATURE_NAMES", "SNAPSHOT_IDS", "TEMPORAL_IDS",
    "ExternalFeatureData", "FeatureConfig", "PreparedQueries", "make_feature_schema",
    "FeatureScaler", "compute_features", "feature_coverage", "iter_model_inputs", "query_coverage",
    "load_market_benchmark_prices",
]
