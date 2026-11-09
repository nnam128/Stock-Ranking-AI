"""Concrete final-ranking NDCG validator using the same postprocessor as inference."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor

from stock_ranking.evaluation import ndcg_at_k
from stock_ranking.inference import PredictionPostprocessor, QueryMetadata
from stock_ranking.models import BaseRankingModel, ModelInputs

from .contracts import BaseValidator, ValidationResult


@dataclass(frozen=True)
class RankingValidationBatch:
    inputs: ModelInputs
    relevance: Tensor
    ranking_mask: Tensor
    metadata: tuple[QueryMetadata, ...]
    candidate_mask: Tensor | None = None


class BaseValidationSource(ABC):
    @abstractmethod
    def iter_batches(self) -> Iterable[RankingValidationBatch]:
        """Return fresh validation batches on every call, using frozen train artifacts."""


class FinalRankingValidator(BaseValidator):
    def __init__(self, source: BaseValidationSource, postprocessor: PredictionPostprocessor) -> None:
        self.source = source
        self.postprocessor = postprocessor

    @torch.inference_mode()
    def evaluate(self, model: BaseRankingModel) -> ValidationResult:
        if model.training:
            raise ValueError("validation requires model.eval()")
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        scores = []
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
        if not scores:
            raise ValueError("validation has no usable queries for final NDCG@K")
        return ValidationResult(math.fsum(scores) / len(scores), len(scores), self.postprocessor.config.top_k)
