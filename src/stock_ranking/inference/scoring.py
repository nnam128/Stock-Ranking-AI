"""Recover target units before computing the horizon risk-adjusted score."""

import math

from .contracts import TargetTransforms, _finite


def recover_return(standardized_return: float, transforms: TargetTransforms) -> float:
    _finite("standardized_return", standardized_return)
    result = standardized_return * transforms.return_scale + transforms.return_mean
    _finite("recovered return", result)
    return result


def recover_volatility(standardized_log_volatility: float, transforms: TargetTransforms) -> tuple[float, float]:
    _finite("standardized_log_volatility", standardized_log_volatility)
    log_volatility = (standardized_log_volatility * transforms.log_volatility_scale
                      + transforms.log_volatility_mean)
    try:
        volatility = math.exp(log_volatility)
    except OverflowError as error:
        raise ValueError("recovered volatility must be positive and finite") from error
    if not math.isfinite(volatility) or volatility <= 0:
        raise ValueError("recovered volatility must be positive and finite")
    return log_volatility, volatility


def recover_and_score(
    standardized_return: float, standardized_log_volatility: float,
    transforms: TargetTransforms, risk_free_return: float, volatility_floor: float,
) -> tuple[float, float, float, float]:
    for name, value in (
        ("standardized_return", standardized_return),
        ("standardized_log_volatility", standardized_log_volatility),
        ("risk_free_return", risk_free_return), ("volatility_floor", volatility_floor),
    ):
        _finite(name, value)
    if volatility_floor <= 0:
        raise ValueError("volatility_floor must be positive")
    predicted_return = recover_return(standardized_return, transforms)
    log_volatility, volatility = recover_volatility(standardized_log_volatility, transforms)
    score = (predicted_return - risk_free_return) / max(volatility, volatility_floor)
    _finite("recovered return", predicted_return)
    _finite("risk_adjusted_score", score)
    return predicted_return, log_volatility, volatility, score
