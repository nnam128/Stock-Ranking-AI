import math

import pytest
import torch

from stock_ranking.losses import LossConfig, MaskedHuberLoss, PairwiseNDCGLoss


def test_huber_matches_hand_calculation_and_gives_queries_equal_weight():
    # delta=1: errors 0.5 -> 0.125, 2 -> 1.5, -3 -> 2.5.
    predictions = torch.tensor([[[0.5], [2.0]], [[-3.0], [float("nan")]]], requires_grad=True)
    targets = torch.tensor([[[0.0], [0.0]], [[0.0], [float("nan")]]])
    mask = torch.tensor([[True, True], [True, False]])
    result = MaskedHuberLoss()(predictions, targets, mask)
    expected = ((0.125 + 1.5) / 2 + 2.5) / 2
    assert result.value.item() == pytest.approx(expected)
    assert (result.queries_used, result.queries_skipped) == (2, 0)
    result.value.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[[0.125], [0.25]], [[-0.5], [0.0]]]))


def test_huber_respects_delta_and_does_not_differentiate_labels():
    predictions = torch.tensor([[[2.0]]], requires_grad=True)
    targets = torch.zeros(1, 1, 1, requires_grad=True)
    result = MaskedHuberLoss(delta=0.5)(predictions, targets, torch.ones(1, 1, dtype=torch.bool))
    assert result.value.item() == pytest.approx(0.875)
    result.value.backward()
    assert targets.grad is None


@pytest.mark.parametrize("objective", [MaskedHuberLoss(), PairwiseNDCGLoss(top_k=2)])
def test_missing_labels_return_differentiable_zero_without_nan_gradients(objective):
    predictions = torch.full((2, 3, 1), float("nan"), requires_grad=True)
    targets = torch.full((2, 3, 1), float("nan"))
    result = objective(predictions, targets, torch.zeros(2, 3, dtype=torch.bool))
    assert result.value.item() == 0
    assert (result.queries_used, result.queries_skipped) == (0, 2)
    result.value.backward()
    assert predictions.grad.eq(0).all()


def test_two_item_ranking_loss_and_gradient_match_logistic_formula():
    scores = torch.tensor([[[0.0], [1.0]]], requires_grad=True)
    labels = torch.tensor([[[1], [0]]])
    result = PairwiseNDCGLoss(top_k=1)(scores, labels, torch.ones(1, 2, dtype=torch.bool))
    assert result.value.item() == pytest.approx(math.log1p(math.exp(1)))
    result.value.backward()
    gradient = 1 / (1 + math.exp(-1))
    torch.testing.assert_close(scores.grad, torch.tensor([[[-gradient], [gradient]]]))


def test_delta_ndcg_uses_linear_gain_and_current_score_positions():
    scores = torch.tensor([[[0.0], [3.0], [1.0]]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[[2.0], [0.0], [1.0]]], dtype=torch.float64, requires_grad=True)
    result = PairwiseNDCGLoss(top_k=2)(scores, labels, torch.ones(1, 3, dtype=torch.bool))
    discount_2 = 1 / math.log2(3)
    # Current positions: label 2 at rank 3, label 0 at rank 1, label 1 at rank 2.
    # Pair weights before common IDCG: 2, discount_2, 1-discount_2.
    expected = (
        2 * math.log1p(math.exp(3))
        + discount_2 * math.log1p(math.exp(1))
        + (1 - discount_2) * math.log1p(math.exp(2))
    ) / 3
    assert result.value.item() == pytest.approx(expected)
    result.value.backward()
    assert labels.grad is None
    assert torch.isfinite(scores.grad).all()


def test_top_k_zeroes_discount_for_pairs_entirely_below_cutoff():
    scores = torch.tensor([[[3.0], [2.0], [1.0]]])
    labels = torch.tensor([[[0], [1], [2]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    result = PairwiseNDCGLoss(top_k=1)(scores, labels, mask)
    expected = (math.log1p(math.exp(1)) + 2 * math.log1p(math.exp(2))) / 3
    assert result.value.item() == pytest.approx(expected)
    torch.testing.assert_close(
        PairwiseNDCGLoss(top_k=10)(scores, labels, mask).value,
        PairwiseNDCGLoss(top_k=3)(scores, labels, mask).value,
    )


def test_ranking_averages_queries_and_skips_equal_labels():
    scores = torch.tensor([[[2.0], [0.0], [float("nan")]],
                           [[0.0], [0.0], [0.0]], [[1.0], [2.0], [3.0]]])
    labels = torch.tensor([[[1.0], [0.0], [float("nan")]],
                           [[2.0], [1.0], [0.0]], [[1.0], [1.0], [1.0]]])
    mask = torch.tensor([[True, True, False], [True, True, True], [True, True, True]])
    result = PairwiseNDCGLoss(top_k=2)(scores, labels, mask)
    assert result.value.item() == pytest.approx((math.log1p(math.exp(-2)) + math.log(2)) / 2)
    assert (result.queries_used, result.queries_skipped) == (2, 1)


def test_ranking_never_pairs_items_from_different_queries():
    scores = torch.tensor([[[0.0]], [[1.0]]], requires_grad=True)
    labels = torch.tensor([[[1]], [[0]]])
    result = PairwiseNDCGLoss(top_k=1)(scores, labels, torch.ones(2, 1, dtype=torch.bool))
    assert result.value.item() == 0
    assert result.queries_skipped == 2
    result.value.backward()
    assert scores.grad.eq(0).all()


def test_tied_relevance_creates_no_pair_but_tied_scores_still_learn():
    scores = torch.zeros(1, 3, 1, requires_grad=True)
    labels = torch.tensor([[[1], [1], [0]]])
    result = PairwiseNDCGLoss(top_k=3)(scores, labels, torch.ones(1, 3, dtype=torch.bool))
    assert result.value.item() == pytest.approx(math.log(2))
    result.value.backward()
    assert (scores.grad[0, :2] < 0).all()
    assert scores.grad[0, 2] > 0


def test_ranking_gradient_matches_finite_differences_away_from_score_ties():
    scores = torch.tensor([[[0.2], [1.5], [-0.7]]], dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[[2], [0], [1]]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    objective = PairwiseNDCGLoss(top_k=2)
    assert torch.autograd.gradcheck(lambda s: objective(s, labels, mask).value, (scores,))


def test_extreme_score_differences_use_stable_softplus():
    scores = torch.tensor([[[-10000.0], [10000.0]]], requires_grad=True)
    labels = torch.tensor([[[1], [0]]])
    result = PairwiseNDCGLoss(top_k=1)(scores, labels, torch.ones(1, 2, dtype=torch.bool))
    assert result.value.item() == pytest.approx(20000)
    result.value.backward()
    assert torch.isfinite(scores.grad).all()


@pytest.mark.parametrize("bad_label", [-1.0, 0.5, float("nan"), float("inf")])
def test_ranking_rejects_invalid_active_labels(bad_label):
    labels = torch.tensor([[[1.0], [bad_label]]])
    with pytest.raises(ValueError):
        PairwiseNDCGLoss(top_k=1)(torch.zeros(1, 2, 1), labels, torch.ones(1, 2, dtype=torch.bool))


@pytest.mark.parametrize("kwargs", [
    {"top_k": 0}, {"top_k": True}, {"top_k": 1.5},
    {"return_weight": -1}, {"ranking_weight": float("nan")},
    {"huber_delta": 0}, {"huber_delta": True},
    {"return_weight": 0, "log_volatility_weight": 0, "ranking_weight": 0},
])
def test_loss_config_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        LossConfig(**({"top_k": 2} | kwargs))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_predictions_accumulate_losses_in_float32(dtype):
    scores = torch.tensor([[[0.0], [1.0]]], dtype=dtype, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    labels = torch.tensor([[[1.0], [0.0]]], dtype=dtype)
    for objective in (MaskedHuberLoss(), PairwiseNDCGLoss(top_k=1)):
        result = objective(scores, labels, mask)
        assert result.value.dtype == torch.float32
        assert torch.isfinite(result.value)
