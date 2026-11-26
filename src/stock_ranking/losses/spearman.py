"""Query-local sigmoid soft ranks correlated with exact average target ranks.

This O(N²) relaxation is deliberately small (N=20); it is not the permutahedron
projection implementation of fast-soft-sort. Prediction scale is normalized per
query so the head cannot sharpen ranks simply by multiplying all return scores.
"""

import torch
from torch import nn

from .contracts import TaskLoss, _validate_scalar, _validate_task_inputs, _zero_loss


class MaskedSoftSpearmanLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        _validate_scalar("temperature", temperature, allow_zero=False)
        self.temperature = temperature

    def forward(self, predictions, targets, mask):
        _validate_task_inputs(predictions, targets, mask)
        losses = []
        dtype = torch.float64 if predictions.dtype == torch.float64 else torch.float32
        for query in range(predictions.shape[0]):
            selected = mask[query]
            if selected.sum().item() < 2:
                continue
            truth = targets[query, selected, 0].detach().to(dtype)
            with torch.no_grad():
                greater = truth[None, :] > truth[:, None]
                tied = truth[None, :] == truth[:, None]
                hard = 1+greater.sum(dim=1).to(dtype)+(tied.sum(dim=1).to(dtype)-1)/2
                hard = hard-hard.mean()
                hard_norm = hard.square().sum().sqrt()
                if hard_norm.item() == 0:
                    continue
            values = predictions[query, selected, 0].to(dtype)
            centered = values-values.mean()
            normalized = centered/(centered.square().mean()+1e-6).sqrt()
            pairwise = torch.sigmoid((normalized[None, :]-normalized[:, None])/self.temperature)
            soft = .5+pairwise.sum(dim=1)  # Self-comparison contributes .5.
            soft = soft-soft.mean()
            correlation = (soft*hard).sum()/((soft.square().sum()+1e-6).sqrt()*hard_norm)
            losses.append(1-correlation)
        value = torch.stack(losses).mean() if losses else _zero_loss(predictions)
        return TaskLoss(value, len(losses), predictions.shape[0]-len(losses))
