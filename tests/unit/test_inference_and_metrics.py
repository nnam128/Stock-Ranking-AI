import math

import pytest
import torch

from stock_ranking.evaluation import ndcg_at_k
from stock_ranking.inference import (
    InferenceConfig, PredictionPostprocessor, QueryMetadata, TargetTransforms,
    average_descending_ranks, fuse_ranks, recover_and_score,
)
from stock_ranking.models import ModelOutputs


@pytest.fixture
def transforms():
    return TargetTransforms(0, 1, 0, 1)


@pytest.fixture
def outputs():
    return ModelOutputs(
        torch.tensor([[[3.0], [1.0], [2.0], [float("nan")]]]),
        torch.tensor([[[0.0], [0.0], [0.0], [float("nan")]]]),
        torch.tensor([[[2.0], [1.0], [3.0], [float("nan")]]]),
        torch.tensor([[True, True, True, False]]),
    )


def test_inverse_transforms_precede_exp_and_risk_adjusted_scoring():
    transforms = TargetTransforms(return_mean=3, return_scale=2,
                                  log_volatility_mean=math.log(2), log_volatility_scale=0.5)
    predicted_return, log_vol, volatility, q = recover_and_score(1, 0, transforms, 1, 0.1)
    assert predicted_return == 5
    assert log_vol == math.log(2)
    assert volatility == 2
    assert q == 2


def test_q_uses_floor_without_changing_recovered_volatility():
    transforms = TargetTransforms(0, 1, math.log(0.01), 1)
    _, _, volatility, q = recover_and_score(0.2, 0, transforms, 0.02, 0.1)
    assert volatility == pytest.approx(0.01)
    assert q == pytest.approx(1.8)


@pytest.mark.parametrize("log_vol", [1000.0, -1000.0])
def test_unrepresentable_volatility_is_rejected_instead_of_silently_clamped(transforms, log_vol):
    with pytest.raises(ValueError, match="volatility must be positive and finite"):
        recover_and_score(0, log_vol, transforms, 0, 0.1)


def test_average_ranks_use_descending_order_and_average_ties():
    assert average_descending_ranks([5, 5, 1, -1]) == (1.5, 1.5, 3.0, 4.0)


def test_rank_fusion_matches_proposal_example():
    result = fuse_ranks([3, 1, 2], [2, 1, 3], ["A", "B", "C"], 0.4)
    assert result.rank_q == (1, 3, 2)
    assert result.rank_ltr == (2, 3, 1)
    assert result.costs == pytest.approx((1.6, 3, 1.4))
    assert result.order == (2, 0, 1)


@pytest.mark.parametrize("weight,expected", [(0, (2, 0, 1)), (1, (0, 2, 1))])
def test_fusion_endpoints_recover_each_component_order(weight, expected):
    assert fuse_ranks([3, 1, 2], [2, 1, 3], ["A", "B", "C"], weight).order == expected


def test_cost_ties_use_ltr_then_ticker_and_are_permutation_independent():
    assert fuse_ranks([3, 2, 1], [1, 2, 3], ["A", "B", "C"], 0.5).order == (2, 1, 0)
    names = ["B", "A", "C"]
    result = fuse_ranks([2, 2, 0], [5, 5, 0], names, 0.5)
    assert [names[i] for i in result.order] == ["A", "B", "C"]
    permutation = [2, 0, 1]
    reordered = [names[i] for i in permutation]
    risk = [2, 2, 0]
    ltr = [5, 5, 0]
    result = fuse_ranks([risk[i] for i in permutation],
                        [ltr[i] for i in permutation], reordered, 0.5)
    assert [reordered[i] for i in result.order] == ["A", "B", "C"]


def test_postprocessor_produces_ordered_components_and_top_k(transforms, outputs):
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 2, 0.1, 0.4))
    metadata = [QueryMetadata("2026-01-01", ("A", "B", "C", None), 0)]
    ranking, = processor.process(outputs, metadata)
    assert ranking.status == "ok"
    assert ranking.eligible_count == 3
    assert ranking.horizon == 5
    assert [item.ticker for item in ranking.items] == ["C", "A", "B"]
    assert [item.final_rank for item in ranking.items] == [1, 2, 3]
    assert [item.ticker for item in ranking.top_k_items] == ["C", "A"]
    assert ranking.items[0].predicted_volatility_h == 1
    assert ranking.items[0].risk_adjusted_score == 2
    assert outputs.valid_mask.tolist() == [[True, True, True, False]]


def test_candidate_mask_excludes_context_without_mutating_input_validity(transforms):
    outputs = ModelOutputs(
        torch.tensor([[[3.0], [1.0], [2.0], [100.0]]]), torch.zeros(1, 4, 1),
        torch.tensor([[[2.0], [1.0], [3.0], [100.0]]]), torch.ones(1, 4, dtype=torch.bool),
    )
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 2, 0.1, 0.4))
    ranking, = processor.process(
        outputs, [QueryMetadata("2026-01-01", ("A", "B", "C", "CTX"), 0)],
        candidate_mask=torch.tensor([[True, True, True, False]]),
    )
    assert [item.ticker for item in ranking.items] == ["C", "A", "B"]
    assert outputs.valid_mask.all()


def test_k_must_be_smaller_than_candidate_count(transforms, outputs):
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 3, 0.1))
    ranking, = processor.process(outputs, [QueryMetadata("2026-01-01", ("A", "B", "C", None), 0)])
    assert ranking.status == "insufficient_candidates"
    assert ranking.eligible_count == 3
    assert ranking.items == ranking.top_k_items == ()


def test_postprocessor_reports_floor_use(transforms, outputs):
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 1, 2))
    ranking, = processor.process(outputs, [QueryMetadata("2026-01-01", ("A", "B", "C", None), 0)])
    assert all(item.volatility_floor_applied for item in ranking.items)
    assert all(item.predicted_volatility_h == 1 for item in ranking.items)


def test_ndcg_matches_hand_calculation_with_linear_gain():
    discount = 1 / math.log2(3)
    value = ndcg_at_k(["B", "A", "C"], {"A": 3, "B": 1, "C": 0}, 2)
    assert value == pytest.approx((1 + 3 * discount) / (3 + discount))
    assert ndcg_at_k(["A", "B", "C"], {"A": 3, "B": 1, "C": 0}, 2) == 1


def test_ndcg_uses_final_ticker_order_including_tie_breaks(transforms):
    outputs = ModelOutputs(*(torch.zeros(1, 3, 1) for _ in range(3)),
                           valid_mask=torch.ones(1, 3, dtype=torch.bool))
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 1, 0.1))
    ranking, = processor.process(outputs, [QueryMetadata("2026-01-01", ("B", "A", "C"), 0)])
    assert [item.ticker for item in ranking.items] == ["A", "B", "C"]
    assert ndcg_at_k([item.ticker for item in ranking.items], {"A": 0, "B": 2, "C": 1}, 1) == 0


def test_ndcg_filters_missing_labels_preserving_final_order():
    assert ndcg_at_k(["UNKNOWN", "A", "B"], {"A": 1, "B": 0}, 1) == 1
    assert ndcg_at_k(["A", "B"], {"A": 0, "B": 0}, 1) is None
    assert ndcg_at_k(["A", "B"], {"A": 1, "B": 0}, 2) is None


@pytest.mark.parametrize("label", [-1, 0.5, float("nan"), float("inf"), True])
def test_ndcg_rejects_invalid_present_labels(label):
    with pytest.raises(ValueError, match="relevance"):
        ndcg_at_k(["A", "B"], {"A": 1, "B": label}, 1)


@pytest.mark.parametrize("kwargs", [
    {"horizon": 1}, {"top_k": 0}, {"top_k": True},
    {"volatility_floor": 0}, {"fusion_weight": -0.1}, {"fusion_weight": float("nan")},
])
def test_invalid_inference_policy_is_rejected(kwargs):
    with pytest.raises(ValueError):
        InferenceConfig(**({"horizon": 5, "top_k": 2, "volatility_floor": 0.1} | kwargs))


@pytest.mark.parametrize("kwargs", [
    {"return_scale": 0}, {"log_volatility_scale": -1}, {"log_volatility_mean": float("inf")},
])
def test_invalid_fitted_target_statistics_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TargetTransforms(**({"return_mean": 0, "return_scale": 1,
                             "log_volatility_mean": 0, "log_volatility_scale": 1} | kwargs))


@pytest.mark.parametrize("tickers", [("A", "A", "C", None), ("A", None, "C", None), ("A", "B")])
def test_metadata_must_match_valid_ticker_positions(transforms, outputs, tickers):
    processor = PredictionPostprocessor(transforms, InferenceConfig(5, 1, 0.1))
    with pytest.raises(ValueError):
        processor.process(outputs, [QueryMetadata("2026-01-01", tickers, 0)])
