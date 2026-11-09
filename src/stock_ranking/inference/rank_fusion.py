"""Average descending ranks, followed by the proposal's deterministic tie-break."""

from collections.abc import Sequence
from dataclasses import dataclass

from .contracts import _finite


@dataclass(frozen=True)
class FusedRanks:
    rank_q: tuple[float, ...]
    rank_ltr: tuple[float, ...]
    costs: tuple[float, ...]
    order: tuple[int, ...]


def average_descending_ranks(values: Sequence[float]) -> tuple[float, ...]:
    for value in values:
        _finite("ranking value", value)
    # Small stock queries: direct comparisons make average ties explicit.
    return tuple(
        1 + sum(other > value for other in values)
        + (sum(other == value for other in values) - 1) / 2
        for value in values
    )


def fuse_ranks(
    risk_scores: Sequence[float], ltr_scores: Sequence[float],
    tickers: Sequence[str], fusion_weight: float,
) -> FusedRanks:
    _finite("fusion_weight", fusion_weight)
    if not 0 <= fusion_weight <= 1:
        raise ValueError("fusion_weight must be in [0, 1]")
    if not (len(risk_scores) == len(ltr_scores) == len(tickers)):
        raise ValueError("scores and tickers must have identical lengths")
    if any(not isinstance(ticker, str) or not ticker.strip() for ticker in tickers):
        raise ValueError("tickers must be nonempty strings")
    if len(set(tickers)) != len(tickers):
        raise ValueError("tickers must be unique within a query")
    rank_q = average_descending_ranks(risk_scores)
    rank_ltr = average_descending_ranks(ltr_scores)
    costs = tuple(fusion_weight * q + (1 - fusion_weight) * s
                  for q, s in zip(rank_q, rank_ltr))
    order = tuple(sorted(range(len(tickers)), key=lambda i: (costs[i], -ltr_scores[i], tickers[i])))
    return FusedRanks(rank_q, rank_ltr, costs, order)
