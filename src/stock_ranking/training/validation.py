"""Concrete final-ranking NDCG validator using the same postprocessor as inference."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor

from stock_ranking.evaluation import ndcg_at_k, spearman_rank_ic
from stock_ranking.inference import PredictionPostprocessor, QueryMetadata
from stock_ranking.models import BaseRankingModel, ModelInputs
from stock_ranking.losses.ranking import dense_return_relevance

from .contracts import BaseValidator, ValidationResult


@dataclass(frozen=True)
class RankingValidationBatch:
    inputs: ModelInputs
    relevance: Tensor
    ranking_mask: Tensor
    metadata: tuple[QueryMetadata, ...]
    candidate_mask: Tensor | None = None
    standardized_return: Tensor | None = None
    return_mask: Tensor | None = None


class BaseValidationSource(ABC):
    @abstractmethod
    def iter_batches(self) -> Iterable[RankingValidationBatch]:
        """Return fresh validation batches on every call, using frozen train artifacts."""


class FinalRankingValidator(BaseValidator):
    def __init__(self, source: BaseValidationSource, postprocessor: PredictionPostprocessor,
                 *, selection_metric: str = "ndcg", selection_target: str = "q", selection_top_k: int | None = None) -> None:
        if selection_metric not in ("ndcg", "rank_ic"):
            raise ValueError("selection_metric must be ndcg or rank_ic")
        self.source = source
        self.postprocessor = postprocessor
        self.selection_metric = selection_metric
        if selection_target not in ("q", "return") or (selection_target == "return" and selection_metric != "ndcg"):
            raise ValueError("Return target supports NDCG selection only")
        if selection_top_k is not None and (type(selection_top_k) is not int or selection_top_k < 1):
            raise ValueError("selection_top_k must be a positive integer")
        self.selection_target, self.selection_top_k = selection_target, selection_top_k

    @torch.inference_mode()
    def evaluate(self, model: BaseRankingModel) -> ValidationResult:
        if model.training:
            raise ValueError("validation requires model.eval()")
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        scores = []
        rank_ics = []
        selection_scores = []
        separate_selection = self.selection_target != "q" or self.selection_top_k is not None
        seen_dates = set()
        for batch in self.source.iter_batches():
            inputs = ModelInputs(**{
                field.name: getattr(batch.inputs, field.name).to(device)
                for field in fields(ModelInputs)
            })
            outputs = model(inputs)
            if batch.relevance.shape != (*outputs.valid_mask.shape, 1):
                raise ValueError("validation relevance must have shape [B, N, 1]")
            if batch.ranking_mask.dtype != torch.bool or batch.ranking_mask.shape != outputs.valid_mask.shape:
                raise ValueError("validation ranking_mask must be boolean with shape [B, N]")
            if batch.relevance.is_complex() or batch.relevance.dtype == torch.bool:
                raise ValueError("validation relevance must be numeric integer-valued labels")
            candidate_mask = batch.candidate_mask.to(device) if batch.candidate_mask is not None else None
            rankings = self.postprocessor.process(outputs, batch.metadata, candidate_mask=candidate_mask)
            labelled = batch.ranking_mask.to(device) & outputs.valid_mask
            labelled = labelled.cpu()
            relevance = batch.relevance.detach().cpu()
            return_relevance = return_labelled = None
            if self.selection_target == "return":
                if batch.standardized_return is None or batch.return_mask is None:
                    raise ValueError("Return selection requires return labels and their independent mask")
                return_labelled = batch.return_mask.to(device) & outputs.valid_mask
                return_relevance = dense_return_relevance(batch.standardized_return.to(device), return_labelled).cpu()
                return_labelled = return_labelled.cpu()
            for query, ranking in enumerate(rankings):
                if ranking.signal_date in seen_dates:
                    raise ValueError("validation must contain each signal_date exactly once")
                seen_dates.add(ranking.signal_date)
                if ranking.status != "ok":
                    continue
                labels = {
                    batch.metadata[query].tickers[i]: relevance[query, i, 0].item()
                    for i in labelled[query].nonzero().flatten().tolist()
                }
                score = ndcg_at_k([item.ticker for item in ranking.items], labels, ranking.top_k)
                if score is not None:
                    scores.append(score)
                known = [item for item in ranking.items if item.ticker in labels]
                # Dense q labels preserve q's ordering and ties exactly. Ranking
                # them again is equivalent to Spearman against physical future q.
                rank_ic = spearman_rank_ic([-item.fused_rank_cost for item in known],
                                           [labels[item.ticker] for item in known])
                if rank_ic is not None:
                    rank_ics.append(rank_ic)
                if separate_selection:
                    selection_labels = labels
                    if self.selection_target == "return":
                        selection_labels = {batch.metadata[query].tickers[i]: return_relevance[query, i, 0].item()
                            for i in return_labelled[query].nonzero().flatten().tolist()}
                    value = ndcg_at_k([item.ticker for item in ranking.items], selection_labels,
                                      self.selection_top_k or ranking.top_k)
                    if value is not None:
                        selection_scores.append(value)
        if not scores:
            raise ValueError("validation has no usable queries for final NDCG@K")
        if self.selection_metric == "rank_ic" and not rank_ics:
            raise ValueError("validation has no usable queries for Spearman Rank IC")
        if separate_selection and not selection_scores:
            raise ValueError("validation has no usable queries for the separate selection metric")
        return ValidationResult(math.fsum(scores) / len(scores),
                                 len(rank_ics) if self.selection_metric == "rank_ic" else len(scores),
                                 self.postprocessor.config.top_k,
                                 math.fsum(rank_ics)/len(rank_ics) if rank_ics else None,
                                 len(rank_ics), self.selection_metric,
                                 math.fsum(selection_scores)/len(selection_scores) if separate_selection else None,
                                 self.selection_target, self.selection_top_k)
