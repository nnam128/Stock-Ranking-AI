"""Masked Huber regression, giving each labelled query equal weight."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import TaskLoss, _validate_scalar, _validate_task_inputs, _validate_top_k, _zero_loss


class MaskedHuberLoss(nn.Module):
    def __init__(self, delta: float = 1.0, *, tail_weight: float = 1., tail_top_k: int = 5) -> None:
        super().__init__()
        _validate_scalar("delta", delta, allow_zero=False)
        self.delta = delta
        _validate_scalar("tail_weight", tail_weight, allow_zero=False)
        _validate_top_k(tail_top_k)
        self.tail_weight, self.tail_top_k = tail_weight, tail_top_k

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
            values = targets[query, selected].detach().to(dtype)
            if self.tail_weight == 1.:
                losses.append(F.huber_loss(predictions[query, selected].to(dtype), values,
                                           reduction="mean", delta=self.delta))
                continue
            element_loss = F.huber_loss(
                predictions[query, selected].to(dtype),
                values, reduction="none", delta=self.delta,
            )
            with torch.no_grad():
                cutoff = values.flatten().topk(min(self.tail_top_k, values.numel())).values[-1]
                weights = torch.where(values >= cutoff, values.new_tensor(self.tail_weight), values.new_tensor(1.))
            losses.append((element_loss*weights).sum()/weights.sum())
        value = torch.stack(losses).mean() if losses else _zero_loss(predictions)
        return TaskLoss(value, len(losses), predictions.shape[0] - len(losses))
