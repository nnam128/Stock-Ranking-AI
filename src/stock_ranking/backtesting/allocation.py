"""Signal-time selection and long-only weights using only historical prices."""

import numpy as np


def select_tickers(ranking, previous, top_k, rank_buffer=None):
    if rank_buffer is None:
        return tuple(ranking[:top_k])
    retained = [ticker for ticker in ranking[:rank_buffer] if ticker in previous][:top_k]
    additions = [ticker for ticker in ranking if ticker not in retained]
    return tuple((retained+additions)[:top_k])


def project_capped_simplex(values, cap):
    """Euclidean projection onto sum(w)=1, 0<=w<=cap, including boundary solutions."""
    values = np.asarray(values, dtype=float)
    if len(values)*cap < 1-1e-12:
        raise ValueError("Infeasible position cap")
    if abs(len(values)*cap-1) < 1e-12:
        return np.full(len(values), 1/len(values))
    low, high = values.min()-cap, values.max()
    for _ in range(60):
        middle = (low+high)/2
        if np.clip(values-middle, 0, cap).sum() > 1:
            low = middle
        else:
            high = middle
    return np.clip(values-(low+high)/2, 0, cap)


def _capped_proportions(values, cap):
    result = np.zeros(len(values))
    free = np.ones(len(values), dtype=bool)
    remaining = 1.
    while free.any():
        allocation = remaining*values[free]/values[free].sum()
        saturated = allocation > cap
        indices = np.flatnonzero(free)
        if not saturated.any():
            result[indices] = allocation
            break
        result[indices[saturated]] = cap
        free[indices[saturated]] = False
        remaining = 1-result.sum()
    return result


def allocation_weights(history, chosen, config):
    """Caller slices history through signal date; no entry or later quote is used."""
    equal = {ticker: 1/config.top_k for ticker in chosen}
    if config.weighting == "equal":
        return equal, "equal", 0
    if config.weighting == "rank":
        weights = _capped_proportions(config.rank_weight_decay**np.arange(len(chosen)), config.max_position_weight)
        return dict(zip(chosen, weights)), "rank", 0
    returns = history.loc[:, list(chosen)].tail(config.risk_lookback+1).pct_change(fill_method=None).iloc[1:].dropna()
    if len(returns) < config.risk_lookback:
        return equal, "equal_fallback_insufficient_history", len(returns)
    covariance = np.atleast_2d(np.cov(returns.to_numpy(), rowvar=False, ddof=1))
    variances = np.diag(covariance)
    if not np.isfinite(covariance).all() or (variances <= 1e-16).any():
        return equal, "equal_fallback_invalid_risk", len(returns)
    if config.weighting == "inverse_volatility":
        weights = _capped_proportions(1/np.sqrt(variances), config.max_position_weight)
    else:
        shrinkage = config.covariance_shrinkage
        covariance = (1-shrinkage)*covariance+shrinkage*np.diag(variances)
        largest = float(np.linalg.eigvalsh(covariance).max())
        weights = np.full(len(chosen), 1/len(chosen))
        for _ in range(1000):
            updated = project_capped_simplex(weights-covariance@weights/largest, config.max_position_weight)
            if np.max(np.abs(updated-weights)) < 1e-10:
                weights = updated
                break
            weights = updated
    return dict(zip(chosen, weights)), config.weighting, len(returns)
