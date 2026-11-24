import pytest

from stock_ranking.inference.ensemble import average_return_scores


def test_return_ensemble_aligns_tickers_and_preserves_ties():
    assert average_return_scores([{"A": .03, "B": .01}, {"B": .03, "A": .01}]) == {"A": .02, "B": .02}
    assert average_return_scores([{"A": -.01}]) == {"A": -.01}


@pytest.mark.parametrize("members", [[], [{}], [{"A": 1.}, {"B": 1.}], [{"A": float("nan")}], [{"A": float("inf")} ]])
def test_return_ensemble_rejects_missing_candidates_or_nonfinite_returns(members):
    with pytest.raises(ValueError):
        average_return_scores(members)
