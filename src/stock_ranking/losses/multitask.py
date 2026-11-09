"""Combine task objectives without mixing loss weights and inference rank fusion."""

from torch import nn

from stock_ranking.models.contracts import ModelOutputs

from .contracts import LossConfig, MultitaskLossResult, MultitaskTargets, TaskLoss
from .ranking import PairwiseNDCGLoss
from .regression import MaskedHuberLoss


class MultitaskLoss(nn.Module):
    def __init__(self, config: LossConfig) -> None:
        super().__init__()
        self.config = config
        self.regression = MaskedHuberLoss(config.huber_delta)
        self.ranking = PairwiseNDCGLoss(config.top_k)

    def forward(self, outputs: ModelOutputs, targets: MultitaskTargets) -> MultitaskLossResult:
        outputs.validate()
        targets.validate(outputs)
        reference = next(iter(outputs.predictions.values()))
        total = reference.new_zeros(())
        results = []
        tasks = (
            (outputs.standardized_return, targets.standardized_return, targets.return_mask,
             self.config.return_weight, self.regression),
            (outputs.standardized_log_volatility, targets.standardized_log_volatility,
             targets.log_volatility_mask, self.config.log_volatility_weight, self.regression),
            (outputs.ltr_score, targets.relevance, targets.ranking_mask,
             self.config.ranking_weight, self.ranking),
        )
        for predictions, labels, mask, weight, objective in tasks:
            if predictions is None and weight > 0:
                raise ValueError("absent task heads must have loss weight 0")
            if weight == 0:
                # Disabled tasks have no autograd connection to their head parameters.
                result = TaskLoss(reference.new_zeros(()), 0, outputs.valid_mask.shape[0])
            else:
                result = objective(predictions, labels, mask & outputs.valid_mask)
                total = total + weight * result.value
            results.append(result)
        return MultitaskLossResult(total, *results)
