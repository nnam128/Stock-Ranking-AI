"""Feature IDs, explicit formula choices, and the existing model boundary."""

from dataclasses import asdict, dataclass
import math

import pandas as pd

from stock_ranking.inference.contracts import FeatureSchema, QueryMetadata
from stock_ranking.models import ModelConfig, ModelInputs


FEATURE_NAMES = {
    "T01": "ret_1",  
    "T02": "ret_5", 
    "T03": "ret_20",
    "T04": "vol_20",
    "T05": "log_dv", 
    "T06": "volume_ratio_20", 
    "T07": "distance_ma_20",
    "T08": "intraday_range", 
    "T09": "candle_body", 
    "T10": "drawdown_20",
    "C01": "ret_1_scaled", 
    "C02": "ret_5_scaled", 
    "C03": "ret_20_scaled",
    "C04": "ret_5_vs_median", 
    "C05": "vol_20_scaled", 
    "C06": "vol_20_vs_median",
    "C07": "log_dv_vs_median", 
    "C08": "volume_ratio_vs_median",
    "C09": "distance_ma_vs_median", 
    "C10": "ret_5_vs_market",
    "G01": "return_dispersion", 
    "G02": "positive_breadth",
    "U02": "momentum_5_relative", 
    "U03": "momentum_20_relative",
    "U06": "market_excess_return", 
    "U07": "sector_excess_return",
    "U11": "downside_volatility_relative", 
    "U12": "drawdown_relative",
    "U13": "normalized_atr_relative", 
    "U15": "volatility_regime_relative",
    "U18": "traded_value_share", 
    "U20": "volume_trend_relative",
    "U21": "traded_value_trend_relative", 
    "U24": "zero_return_frequency_relative",
    "U26": "ma_ratio_relative", 
    "U27": "price_slope_relative",
    "U28": "rsi_relative", 
    "U30": "bollinger_position_relative",
    "U31": "price_range_position_relative", 
    "U38": "residual_momentum",
    "U41": "group_mean_return", 
    "U42": "group_median_momentum",
    "U44": "return_iqr", 
    "U46": "trend_breadth", 
    "U47": "group_median_volatility",
    "U57": "market_cap_relative", 
    "U59": "earnings_yield_relative", 
    "U60": "roe_relative",
}
TEMPORAL_IDS = tuple(key for key in FEATURE_NAMES if key.startswith("T"))
SNAPSHOT_IDS = tuple(key for key in FEATURE_NAMES if not key.startswith("T"))
ALL_FEATURE_IDS = TEMPORAL_IDS + SNAPSHOT_IDS
# Opt-in model inputs. Keep the original catalog/default US47 schema unchanged.
OHLCV_INPUT_IDS = tuple(f"P{i:02d}" for i in range(1, 6))
RANK_INPUT_IDS = tuple(f"R{i:02d}" for i in range(1, 11))
OPTIONAL_FEATURE_NAMES = dict(zip(OHLCV_INPUT_IDS,
    ("log_open", "log_high", "log_low", "log_close", "log1p_volume"))) | {
        f"R{i:02d}": f"percentile_rank_{FEATURE_NAMES[f'T{i:02d}']}" for i in range(1, 11)}
SCALED_FEATURES = {"C01": "T01", "C02": "T02", "C03": "T03", "C05": "T04"}
EXTERNAL_FEATURES = {
    "C10": "market_prices", "U06": "market_prices", "U38": "market_prices",
    "U07": "sector_prices + sector_membership", "U59": "financials", "U60": "financials",
}


@dataclass(frozen=True)
class FeatureConfig:
    """Defaults implement the document's proposals, not unrecorded conventions."""

    lookback: int = 60
    ddof: int = 0
    epsilon: float = 1e-8
    u06_horizon: int = 5
    u07_horizon: int = 5
    u42_horizon: int = 5
    slope_window: int = 20
    residual_window: int = 60
    residual_horizon: int = 20
    rsi_method: str = "sma"
    atr_method: str = "sma"
    technical_price_basis: str = "raw"
    zero_return_threshold: float = 1e-12
    scale_by_market: bool = True

    def __post_init__(self) -> None:
        for name in ("lookback", "u06_horizon", "u07_horizon", "slope_window", "residual_window", "residual_horizon"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.slope_window < 2 or self.residual_window < 2:
            raise ValueError("slope and regression windows must contain at least two sessions")
        if self.ddof not in (0, 1) or self.u42_horizon not in (5, 20):
            raise ValueError("ddof must be 0/1 and U42 horizon must be 5/20")
        if self.rsi_method not in ("sma", "wilder") or self.atr_method not in ("sma", "wilder"):
            raise ValueError("RSI/ATR methods must be 'sma' or 'wilder'")
        if self.technical_price_basis not in ("raw", "adjusted"):
            raise ValueError("technical_price_basis must be 'raw' or 'adjusted'")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(self.zero_return_threshold) or self.zero_return_threshold < 0:
            raise ValueError("zero_return_threshold must be finite and nonnegative")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExternalFeatureData:
    """Optional sources. See docs/FEATURE_PIPELINE.md for their exact schemas."""

    market_prices: pd.DataFrame | None = None
    sector_prices: pd.DataFrame | None = None
    sector_membership: pd.DataFrame | None = None
    financials: pd.DataFrame | None = None


def make_feature_schema(
    lookback: int = 60, *, feature_ids: tuple[str, ...] = ALL_FEATURE_IDS
) -> FeatureSchema:
    """Select IDs explicitly; defaults retain all 48, including C04 = U02."""
    allowed = set(ALL_FEATURE_IDS) | set(OPTIONAL_FEATURE_NAMES)
    if len(set(feature_ids)) != len(feature_ids) or set(feature_ids) - allowed:
        raise ValueError("feature_ids must be unique IDs from the documented catalog")
    return FeatureSchema(
        temporal_features=tuple(key for key in TEMPORAL_IDS + OHLCV_INPUT_IDS if key in feature_ids),
        snapshot_features=tuple(key for key in SNAPSHOT_IDS + RANK_INPUT_IDS if key in feature_ids),
        lookback=lookback,
    )


@dataclass(frozen=True)
class PreparedQueries:
    """Metadata stays outside ModelInputs so existing .to(device) calls still work."""

    market: str
    inputs: ModelInputs
    metadata: tuple[QueryMetadata, ...]
    feature_schema: FeatureSchema

    def model_config(self, **architecture) -> ModelConfig:
        return ModelConfig(
            temporal_features=len(self.feature_schema.temporal_features),
            snapshot_features=len(self.feature_schema.snapshot_features),
            **architecture,
        )

    def validate(self, config: ModelConfig) -> None:
        self.inputs.validate(config, lookback=self.feature_schema.lookback)
        if len(self.metadata) != self.inputs.valid_mask.shape[0]:
            raise ValueError("one metadata record is required per query")
        for item in self.metadata:
            if len(item.tickers) != self.inputs.valid_mask.shape[1]:
                raise ValueError("metadata ticker order must match the tensor ticker axis")
