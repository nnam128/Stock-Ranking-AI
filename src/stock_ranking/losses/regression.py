"""Masked Huber regression, giving each labelled query equal weight."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import TaskLoss, _validate_scalar, _validate_task_inputs, _zero_loss


class MaskedHuberLoss(nn.Module):
    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        _validate_scalar("delta", delta, allow_zero=False)
        self.delta = delta

    def forward(self, predictions: Tensor, targets: Tensor, mask: Tensor) -> TaskLoss:
        _validate_task_inputs(predictions, targets, mask)
        if not targets.is_floating_point():
            raise ValueError("regression targets must be floating point")
        losses = []
        for query in range(predictions.shape[0]):
            selected = mask[query]
            if not selected.any().item():
                continue
            # Select before arithmetic so missing NaN labels never enter autograd.
            dtype = torch.float64 if predictions.dtype == torch.float64 else torch.float32
            losses.append(F.huber_loss(
                predictions[query, selected].to(dtype),
                targets[query, selected].detach().to(dtype),
                reduction="mean", delta=self.delta,
            ))
        value = torch.stack(losses).mean() if losses else _zero_loss(predictions)
        return TaskLoss(value, len(losses), predictions.shape[0] - len(losses))
