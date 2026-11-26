"""Query-local pairwise logistic loss weighted by detached linear-gain delta NDCG."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import TaskLoss, _validate_task_inputs, _validate_top_k, _zero_loss


def dense_return_relevance(returns: Tensor, mask: Tensor) -> Tensor:
    """Train-only dense ranks of observed returns, independent of realized q labels."""
    labels = torch.zeros_like(returns)
    with torch.no_grad():
        for query in range(returns.shape[0]):
            values = returns[query, mask[query], 0]
            if not torch.isfinite(values).all():
                raise ValueError("Labelled returns must be finite for return ranking")
            labels[query, mask[query], 0] = torch.searchsorted(torch.unique(values, sorted=True), values).to(labels.dtype)
    return labels


class PairwiseNDCGLoss(nn.Module):
    def __init__(self, top_k: int) -> None:
        super().__init__()
        _validate_top_k(top_k)
        self.top_k = top_k

    def forward(self, scores: Tensor, relevance: Tensor, mask: Tensor) -> TaskLoss:
        _validate_task_inputs(scores, relevance, mask)
        selected_labels = relevance[mask]
        if selected_labels.is_complex() or selected_labels.dtype == torch.bool:
            raise ValueError("relevance must be nonnegative integer-valued labels")
        if (selected_labels < 0).any().item() or (
            selected_labels.is_floating_point()
            and (selected_labels != selected_labels.round()).any().item()
        ):
            raise ValueError("relevance must be nonnegative integer-valued labels")
        losses = []
        dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        for query in range(scores.shape[0]):
            selected = mask[query]
            query_scores = scores[query, selected, 0].to(dtype)
            gains = relevance[query, selected, 0].detach().to(dtype)
            if gains.numel() < 2 or gains.max() == gains.min():
                continue
            with torch.no_grad():
                positions = torch.arange(1, gains.numel() + 1, device=scores.device)
                discounts = 1 / torch.log2(positions.to(dtype) + 1)
                discounts = discounts.masked_fill(positions > self.top_k, 0)
                ideal_dcg = (gains.sort(descending=True).values * discounts).sum()
                # Stable score ties use input ticker order; no gradient through sorting.
                order = query_scores.detach().argsort(descending=True, stable=True)
                item_discounts = torch.empty_like(discounts)
                item_discounts[order] = discounts
                weights = (
                    (gains[:, None] - gains[None, :]).abs()
                    * (item_discounts[:, None] - item_discounts[None, :]).abs()
                    / ideal_dcg
                )
                pairs = (gains[:, None] > gains[None, :]) & (weights > 0)
                pair_weights = weights[pairs]
            if pair_weights.numel() == 0:
                continue
            differences = (query_scores[:, None] - query_scores[None, :])[pairs]
            losses.append((pair_weights * F.softplus(-differences)).sum() / pair_weights.sum())
        value = torch.stack(losses).mean() if losses else _zero_loss(scores)
        return TaskLoss(value, len(losses), scores.shape[0] - len(losses))
