"""Shared postprocessing for inference and final-ranking validation."""

from collections.abc import Sequence

import torch
from torch import Tensor

from stock_ranking.models import ModelInputs, ModelOutputs, MultitaskRankingModel

from .contracts import (
    FeatureSchema, InferenceConfig, InferenceManifest, QueryMetadata,
    QueryRanking, RankedPrediction, TargetTransforms,
)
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


class Predictor:
    """Own a model and its fold artifacts for inference on prepared tensors.

    predict() sets the owned model to eval and leaves it there. Inputs must use
    the model's floating dtype; tensors and candidate masks are moved to its device.
    No future labels or feature/data implementation is required.
    """

    def __init__(
        self, model: MultitaskRankingModel, postprocessor: PredictionPostprocessor,
        manifest: InferenceManifest,
    ) -> None:
        self.model = model
        self.postprocessor = postprocessor
        self.manifest = manifest
        self.validate()

    def validate(self) -> None:
        schema = self.manifest.feature_schema
        if (len(schema.temporal_features) != self.model.config.temporal_features
                or len(schema.snapshot_features) != self.model.config.snapshot_features):
            raise ValueError("feature schema dimensions must match model config")
        if self.manifest.horizon != self.postprocessor.config.horizon:
            raise ValueError("inference horizon must match training manifest")

    @torch.inference_mode()
    def predict(
        self, inputs: ModelInputs, metadata: Sequence[QueryMetadata],
        *, feature_schema: FeatureSchema, candidate_mask: Tensor | None = None,
    ) -> tuple[QueryRanking, ...]:
        self.validate()
        if feature_schema != self.manifest.feature_schema:
            raise ValueError("input feature schema must match checkpoint feature order and lookback")
        if inputs.temporal.ndim != 4 or inputs.temporal.shape[2] != feature_schema.lookback:
            raise ValueError("input history length must match checkpoint lookback")
        parameter = next(self.model.parameters())
        if inputs.temporal.dtype != parameter.dtype or inputs.snapshot.dtype != parameter.dtype:
            raise ValueError("input feature dtype must match model parameter dtype")
        moved = ModelInputs(
            inputs.temporal.to(parameter.device), inputs.snapshot.to(parameter.device),
            inputs.valid_mask.to(parameter.device),
        )
        if candidate_mask is not None:
            candidate_mask = candidate_mask.to(parameter.device)
        self.model.eval()
        return self.postprocessor.process(self.model(moved), metadata, candidate_mask=candidate_mask)
