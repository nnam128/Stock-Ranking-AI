"""Linear-gain NDCG on an already resolved final ticker order."""

from collections.abc import Mapping, Sequence
import math


def ndcg_at_k(
    ordered_tickers: Sequence[str], relevance: Mapping[str, float], top_k: int,
) -> float | None:
    """Filter missing labels without re-fusing ranks, then evaluate known labels.

    Return None when IDCG is zero or labelled candidates do not outnumber K.
    This uses the final tie-broken order, equivalent to scores = -final_rank.
    """
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if any(not isinstance(ticker, str) or not ticker.strip() for ticker in ordered_tickers):
        raise ValueError("ordered tickers must be nonempty strings")
    if len(set(ordered_tickers)) != len(ordered_tickers):
        raise ValueError("ordered tickers must be unique")
    gains = []
    for ticker in ordered_tickers:
        if ticker not in relevance:
            continue
        label = relevance[ticker]
        if (isinstance(label, bool) or not isinstance(label, (int, float))
                or not math.isfinite(label) or label < 0 or label != int(label)):
            raise ValueError("relevance must be finite nonnegative integer-valued labels")
        gains.append(label)
    if len(gains) <= top_k:
        return None
    discounts = [1 / math.log2(rank + 1) for rank in range(1, top_k + 1)]
    ideal = math.fsum(gain * discount for gain, discount
                      in zip(sorted(gains, reverse=True), discounts))
    if ideal == 0:
        return None
    actual = math.fsum(gain * discount for gain, discount in zip(gains, discounts))
    return min(1.0, max(0.0, actual / ideal))
