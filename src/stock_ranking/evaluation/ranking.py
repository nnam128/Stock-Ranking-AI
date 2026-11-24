"""Linear-gain NDCG on an already resolved final ticker order."""

from collections.abc import Mapping, Sequence
import math


def spearman_rank_ic(scores: Sequence[float], targets: Sequence[float]) -> float | None:
    """Cross-sectional Spearman with average ties; constant queries are undefined."""
    if len(scores) != len(targets):
        raise ValueError("Rank IC scores and targets must have equal lengths")
    if len(scores) < 2:
        return None

    def ranks(values):
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("Rank IC values must be finite")
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.]*len(values)
        start = 0
        while start < len(order):
            end = start+1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            for i in order[start:end]:
                result[i] = (start+1+end)/2
            start = end
        mean = (len(values)+1)/2
        return [value-mean for value in result]

    x, y = ranks(scores), ranks(targets)
    denominator = math.sqrt(math.fsum(v*v for v in x)*math.fsum(v*v for v in y))
    if denominator == 0:
        return None
    return min(1., max(-1., math.fsum(a*b for a, b in zip(x, y))/denominator))


def spearman_rank_ic_at_k(ordered_tickers: Sequence[str], scores: Mapping[str, float],
                           targets: Mapping[str, float], top_k: int) -> float | None:
    """Spearman within the model-selected Top-K, not the future actual Top-K.

    Missing future labels are filtered after selecting K; no lower-ranked stock
    is promoted using future label availability. Scores retain their real ties.
    """
    if type(top_k) is not int or top_k < 2:
        raise ValueError("Rank IC top_k must be an integer >= 2")
    if len(set(ordered_tickers)) != len(ordered_tickers):
        raise ValueError("Ordered tickers must be unique")
    selected = list(ordered_tickers[:top_k])
    if any(ticker not in scores for ticker in selected):
        raise ValueError("Every selected ticker must have a prediction score")
    known = [ticker for ticker in selected if ticker in targets]
    return spearman_rank_ic([scores[ticker] for ticker in known], [targets[ticker] for ticker in known])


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
