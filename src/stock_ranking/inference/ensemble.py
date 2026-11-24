"""Equal-weight return ensembles after each member's frozen inverse transform."""

from collections.abc import Mapping, Sequence
import math


def average_return_scores(members: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not members or not members[0]:
        raise ValueError("Return ensemble needs members and tickers")
    tickers = set(members[0])
    if any(not isinstance(ticker, str) or not ticker.strip() for ticker in tickers):
        raise ValueError("Ensemble ticker names must be nonempty strings")
    if any(set(member) != tickers for member in members):
        raise ValueError("Return ensemble members must have identical ticker sets")
    if any(not math.isfinite(value) for member in members for value in member.values()):
        raise ValueError("Ensemble predicted returns must be finite")
    return {ticker: math.fsum(member[ticker] for member in members)/len(members) for ticker in sorted(tickers)}
