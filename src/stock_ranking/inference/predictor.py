"""Shared postprocessing for inference and final-ranking validation."""

from collections.abc import Sequence

import torch
from torch import Tensor

from stock_ranking.models import ModelOutputs

from .contracts import InferenceConfig, QueryMetadata, QueryRanking, RankedPrediction, TargetTransforms
from .rank_fusion import fuse_ranks
from .scoring import recover_and_score


class PredictionPostprocessor:
    def __init__(self, transforms: TargetTransforms, config: InferenceConfig) -> None:
        self.transforms = transforms
        self.config = config

    def process(
        self, outputs: ModelOutputs, metadata: Sequence[QueryMetadata],
        *, candidate_mask: Tensor | None = None,
    ) -> tuple[QueryRanking, ...]:
        """Rank eligible input-valid tickers; never use future targets here.

        candidate_mask may exclude a context token from selection without changing
        the model's attention context. All scalar postprocessing runs on CPU.
        """
        outputs.validate()
        if len(metadata) != outputs.valid_mask.shape[0]:
            raise ValueError("metadata must contain one entry per query")
        if candidate_mask is None:
            candidate_mask = outputs.valid_mask
        if candidate_mask.dtype != torch.bool or candidate_mask.shape != outputs.valid_mask.shape:
            raise ValueError("candidate_mask must be boolean with shape [B, N]")
        if candidate_mask.device != outputs.valid_mask.device:
            raise ValueError("candidate_mask must share the output device")
        valid = outputs.valid_mask.detach().cpu()
        candidates = (candidate_mask & outputs.valid_mask).detach().cpu()
        returns = outputs.standardized_return.detach().cpu()
        log_vols = outputs.standardized_log_volatility.detach().cpu()
        scores = outputs.ltr_score.detach().cpu()
        rankings = []
        for query, info in enumerate(metadata):
            if len(info.tickers) != valid.shape[1]:
                raise ValueError("ticker metadata must have length N, including padding")
            valid_tickers = [info.tickers[i] for i in valid[query].nonzero().flatten().tolist()]
            if any(not isinstance(ticker, str) or not ticker.strip() for ticker in valid_tickers):
                raise ValueError("every input-valid ticker must have a nonempty name")
            if len(set(valid_tickers)) != len(valid_tickers):
                raise ValueError("input-valid tickers must be unique within a query")
            indices = candidates[query].nonzero().flatten().tolist()
            if len(indices) <= self.config.top_k:
                rankings.append(QueryRanking(info.signal_date, self.config.horizon, self.config.top_k,
                                             len(indices), "insufficient_candidates", ()))
                continue
            recovered = [recover_and_score(
                returns[query, i, 0].item(), log_vols[query, i, 0].item(), self.transforms,
                info.risk_free_return, self.config.volatility_floor,
            ) for i in indices]
            tickers = [info.tickers[i] for i in indices]
            ltr = [scores[query, i, 0].item() for i in indices]
            fused = fuse_ranks([value[3] for value in recovered], ltr, tickers, self.config.fusion_weight)
            items = []
            for final_rank, i in enumerate(fused.order, start=1):
                predicted_return, log_volatility, volatility, q = recovered[i]
                items.append(RankedPrediction(
                    tickers[i], predicted_return, log_volatility, volatility, ltr[i], q,
                    fused.rank_q[i], fused.rank_ltr[i], fused.costs[i], final_rank,
                    volatility < self.config.volatility_floor,
                ))
            rankings.append(QueryRanking(info.signal_date, self.config.horizon, self.config.top_k,
                                         len(indices), "ok", tuple(items)))
        return tuple(rankings)
