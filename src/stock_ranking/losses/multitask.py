"""Combine task objectives without mixing loss weights and inference rank fusion."""

from torch import nn

from stock_ranking.models.contracts import ModelOutputs

from .contracts import LossConfig, MultitaskLossResult, MultitaskTargets, TaskLoss
from .ranking import PairwiseNDCGLoss, dense_return_relevance
from .regression import MaskedHuberLoss
from .spearman import MaskedSoftSpearmanLoss


class MultitaskLoss(nn.Module):
    def __init__(self, config: LossConfig) -> None:
        super().__init__()
        self.config = config
        self.regression = MaskedHuberLoss(config.huber_delta)
        self.return_regression = MaskedHuberLoss(config.huber_delta, tail_weight=config.return_tail_weight,
                                                tail_top_k=config.return_tail_top_k)
        self.ranking = PairwiseNDCGLoss(config.top_k)
        self.return_ranking = PairwiseNDCGLoss(config.return_ranking_top_k)
        self.return_spearman = MaskedSoftSpearmanLoss(config.return_spearman_temperature)

    def forward(self, outputs: ModelOutputs, targets: MultitaskTargets) -> MultitaskLossResult:
        outputs.validate()
        targets.validate(outputs)
        reference = next(iter(outputs.predictions.values()))
        total = reference.new_zeros(())
        results = []
        tasks = (
            (outputs.standardized_return, targets.standardized_return, targets.return_mask,
             self.config.return_weight, self.return_regression),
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
        auxiliary = TaskLoss(reference.new_zeros(()), 0, outputs.valid_mask.shape[0])
        if self.config.return_ranking_weight > 0:
            if outputs.standardized_return is None:
                raise ValueError("return ranking requires a return head")
            mask = targets.return_mask & outputs.valid_mask
            labels = dense_return_relevance(targets.standardized_return, mask)
            auxiliary = self.return_ranking(outputs.standardized_return, labels, mask)
            total = total+self.config.return_ranking_weight*auxiliary.value
        spearman = TaskLoss(reference.new_zeros(()), 0, outputs.valid_mask.shape[0])
        if self.config.return_spearman_weight > 0:
            if outputs.standardized_return is None:
                raise ValueError("return Spearman requires a return head")
            spearman = self.return_spearman(outputs.standardized_return, targets.standardized_return,
                                            targets.return_mask & outputs.valid_mask)
            total = total+self.config.return_spearman_weight*spearman.value
        return MultitaskLossResult(total, *results, auxiliary, spearman)
