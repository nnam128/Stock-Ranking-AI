import math

import pytest
import torch
from torch import nn

from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic, spearman_rank_ic_at_k
from stock_ranking.inference import InferenceConfig, PredictionPostprocessor, QueryMetadata, TargetTransforms
from stock_ranking.models import BaseRankingModel, ModelInputs, ModelOutputs
from stock_ranking.training import BaseValidationSource, FinalRankingValidator, RankingValidationBatch, ValidationResult


@pytest.mark.parametrize("x,y,expected", [
    ([1, 2, 3], [10, 20, 30], 1.), ([1, 2, 3], [30, 20, 10], -1.),
    ([1, 1, 2], [5, 5, 9], 1.), ([1, 2, 3, 4, 5], [5, 6, 7, 8, 7], .8207826816681233),
    ([1, 2, 2], [10, 0, 5], -math.sqrt(3)/2),
])
def test_rank_ic_matches_spearman_with_average_ties(x, y, expected):
    assert spearman_rank_ic(x, y) == pytest.approx(expected)


def test_constant_queries_are_undefined_and_dense_labels_preserve_physical_q_ic():
    assert spearman_rank_ic([1, 1, 1], [1, 2, 3]) is None
    assert spearman_rank_ic([1], [2]) is None
    assert spearman_rank_ic([3, 1, 2], [.01, .01, .7]) == spearman_rank_ic([3, 1, 2], [0, 0, 1])
    with pytest.raises(ValueError):
        spearman_rank_ic([1, float("nan")], [2, 3])


def test_rank_ic_validation_ignores_artificial_ticker_tie_breaks():
    inputs = ModelInputs(torch.zeros(1, 3, 2, 1), torch.zeros(1, 3, 1), torch.ones(1, 3, dtype=torch.bool))

    class Model(BaseRankingModel):
        def __init__(self):
            super().__init__()
            self.scores = nn.Parameter(torch.tensor([[[1.], [1.], [0.]]]))

        def forward(self, inputs):
            return ModelOutputs(None, None, self.scores, inputs.valid_mask)

    class Source(BaseValidationSource):
        def __init__(self, tickers):
            self.tickers = tickers

        def iter_batches(self):
            yield RankingValidationBatch(inputs, torch.tensor([[[2.], [1.], [0.]]]), inputs.valid_mask,
                                          (QueryMetadata("2023-01-03", self.tickers, 0.),))

    processor = PredictionPostprocessor(TargetTransforms(0, 1, 0, 1), InferenceConfig(5, 1, .1), ranking_mode="ltr")
    model = Model().eval()
    first = FinalRankingValidator(Source(("A", "B", "C")), processor, selection_metric="rank_ic").evaluate(model)
    second = FinalRankingValidator(Source(("B", "A", "C")), processor, selection_metric="rank_ic").evaluate(model)
    assert first.final_ndcg == 1. and second.final_ndcg == .5
    assert first.score == second.score == pytest.approx(math.sqrt(3)/2)
    assert first.rank_ic_queries == first.queries_used == 1
    with torch.no_grad():
        model.scores.fill_(1)
    with pytest.raises(ValueError, match="Spearman Rank IC"):
        FinalRankingValidator(Source(("A", "B", "C")), processor, selection_metric="rank_ic").evaluate(model)


def test_rank_ic_policy_allows_negative_scores_and_rejects_invalid_values():
    assert ValidationResult(.5, 1, 1, rank_ic=-.2, selection_metric="rank_ic").score == -.2
    for value in (float("nan"), 1.01, -1.01):
        with pytest.raises(ValueError, match="rank_ic"):
            ValidationResult(.5, 1, 1, rank_ic=value)


def test_top_ic_selects_predicted_top_k_and_never_promotes_future_labelled_rows():
    order = ["A", "B", "C", "D"]
    scores = dict(zip(order, [4., 3., 2., 1.]))
    q = dict(zip(order, [1., 2., 100., 50.]))
    assert spearman_rank_ic_at_k(order, scores, q, 2) == -1.
    # Actual Top-2 would be C,D and give +1, which answers a different question.
    assert spearman_rank_ic_at_k(["C", "D", "A", "B"], scores, q, 2) == 1.
    del q["B"]
    assert spearman_rank_ic_at_k(order, scores, q, 2) is None


def test_ndcg_at_five_uses_the_ideal_top_five_from_the_full_universe():
    order = [str(i) for i in range(20)]
    relevance = {str(i): float(i) for i in range(20)}
    discounts = [1/math.log2(i+2) for i in range(5)]
    expected = sum(i*d for i, d in zip(range(5), discounts))/sum(i*d for i, d in zip(range(19, 14, -1), discounts))
    assert ndcg_at_k(order, relevance, 5) == pytest.approx(expected)
