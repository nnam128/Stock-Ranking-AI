"""Masked regression and query-local learning-to-rank objectives."""

from .contracts import LossConfig, MultitaskLossResult, MultitaskTargets, TaskLoss
from .multitask import MultitaskLoss
from .ranking import PairwiseNDCGLoss
from .regression import MaskedHuberLoss

__all__ = [
    "LossConfig",
    "MaskedHuberLoss",
    "MultitaskLoss",
    "MultitaskLossResult",
    "MultitaskTargets",
    "PairwiseNDCGLoss",
    "TaskLoss",
]
