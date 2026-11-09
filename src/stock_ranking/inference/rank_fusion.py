"""Average descending ranks, followed by the proposal's deterministic tie-break."""

from collections.abc import Sequence
from dataclasses import dataclass

from .contracts import _finite


@dataclass(frozen=True)
class FusedRanks:
    rank_q: tuple[float, ...] | None
    rank_ltr: tuple[float, ...] | None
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
    risk_scores: Sequence[float] | None, ltr_scores: Sequence[float] | None,
    tickers: Sequence[str], fusion_weight: float,
) -> FusedRanks:
    _finite("fusion_weight", fusion_weight)
    if not 0 <= fusion_weight <= 1:
        raise ValueError("fusion_weight must be in [0, 1]")
    for scores in (risk_scores, ltr_scores):
        if scores is not None and len(scores) != len(tickers):
            raise ValueError("scores and tickers must have identical lengths")
    if fusion_weight > 0 and risk_scores is None:
        raise ValueError("risk scores are required when fusion_weight > 0")
    if fusion_weight < 1 and ltr_scores is None:
        raise ValueError("LTR scores are required when fusion_weight < 1")
    if any(not isinstance(ticker, str) or not ticker.strip() for ticker in tickers):
        raise ValueError("tickers must be nonempty strings")
    if len(set(tickers)) != len(tickers):
        raise ValueError("tickers must be unique within a query")
    rank_q = average_descending_ranks(risk_scores) if risk_scores is not None else None
    rank_ltr = average_descending_ranks(ltr_scores) if ltr_scores is not None else None
    costs = tuple(
        (fusion_weight * rank_q[i] if fusion_weight > 0 else 0.0)
        + ((1 - fusion_weight) * rank_ltr[i] if fusion_weight < 1 else 0.0)
        for i in range(len(tickers))
    )
    order = tuple(sorted(range(len(tickers)), key=lambda i: (
        costs[i], -ltr_scores[i] if ltr_scores is not None else 0.0, tickers[i],
    )))
    return FusedRanks(rank_q, rank_ltr, costs, order)
