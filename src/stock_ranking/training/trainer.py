"""End-to-end training with query-aware reporting and final-ranking early stopping."""

from collections.abc import Callable, Iterable
from copy import deepcopy

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from stock_ranking.losses import MultitaskLoss
from stock_ranking.models import BaseRankingModel

from .contracts import (
    BaseBatchSource,
    BaseValidator,
    EpochMetrics,
    EpochRecord,
    FitResult,
    TaskLossSummary,
    TrainingBatch,
    TrainingConfig,
    ValidationResult,
)


_TASKS = ("return_loss", "log_volatility_loss", "ranking_loss", "return_ranking_loss", "return_spearman_loss")


class Trainer:
    def __init__(
        self,
        model: BaseRankingModel,
        objective: MultitaskLoss,
        config: TrainingConfig,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.objective = objective.to(self.device)
        self.config = config
        self.averaged_model = None
        # Construct after moving the model, so optimizer references match its device.
        parameters = self.model.parameters()
        if config.encoder_learning_rate is not None:
            encoders = [p for module in (self.model.temporal_encoder, self.model.cross_sectional_encoder)
                        if module is not None for p in module.parameters()]
            encoder_ids = {id(parameter) for parameter in encoders}
            parameters = [
                {"params": encoders, "lr": config.encoder_learning_rate, "name": "encoders"},
                {"params": [p for p in self.model.parameters() if id(p) not in encoder_ids],
                 "lr": config.learning_rate, "name": "fusion_and_heads"},
            ]
        self.optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)

    def train_epoch(self, batches: Iterable[TrainingBatch], *, epoch: int = 1) -> EpochMetrics:
        """Train once over batches; missing all enabled labels means no optimizer step."""
        self.model.train()
        frozen = self.config.freeze_encoders or epoch <= self.config.encoder_warmup_epochs
        for name in ("temporal_encoder", "cross_sectional_encoder"):
            encoder = getattr(self.model, name, None)
            if encoder is not None:
                encoder.requires_grad_(not frozen)
                if frozen:
                    encoder.eval()
        sums = dict.fromkeys(_TASKS, 0.0)
        used = dict.fromkeys(_TASKS, 0)
        skipped = dict.fromkeys(_TASKS, 0)
        batches_seen = optimizer_steps = skipped_batches = 0
        max_norm = 0.0
        for batch in batches:
            self.optimizer.zero_grad(set_to_none=True)
            batch = batch.to(self.device)
            result = self.objective(self.model(batch.inputs), batch.targets)
            if not torch.isfinite(result.total).item():
                raise FloatingPointError("training loss is not finite; optimizer step cancelled")
            batches_seen += 1
            for name in _TASKS:
                task = getattr(result, name)
                if task is None:
                    continue
                sums[name] += task.value.detach().item() * task.queries_used
                used[name] += task.queries_used
                skipped[name] += task.queries_skipped
            if not any(getattr(result, name) is not None and getattr(result, name).queries_used for name in _TASKS):
                skipped_batches += 1
                continue
            result.total.backward()
            norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm, error_if_nonfinite=True
            )
            max_norm = max(max_norm, norm.item())
            self.optimizer.step()
            if self.config.averaging != "none" and epoch >= self.config.averaging_start_epoch:
                if self.averaged_model is None:
                    average_fn = get_ema_multi_avg_fn(self.config.ema_decay) if self.config.averaging == "ema" else None
                    self.averaged_model = AveragedModel(self.model, multi_avg_fn=average_fn, use_buffers=True)
                self.averaged_model.update_parameters(self.model)
            optimizer_steps += 1
        if batches_seen == 0:
            raise ValueError("training epoch contained no batches")
        summaries = {
            name: TaskLossSummary(sums[name] / used[name] if used[name] else None,
                                  used[name], skipped[name])
            for name in _TASKS
        }
        weights = (
            self.objective.config.return_weight,
            self.objective.config.log_volatility_weight,
            self.objective.config.ranking_weight,
            self.objective.config.return_ranking_weight,
            self.objective.config.return_spearman_weight,
        )
        total = sum(weight * (summaries[name].mean or 0.0)
                    for name, weight in zip(_TASKS, weights))
        return EpochMetrics(
            batches_seen, optimizer_steps, skipped_batches,
            *(summaries[name] for name in _TASKS[:3]), total, max_norm, summaries["return_ranking_loss"], summaries["return_spearman_loss"],
        )

    @property
    def validation_model(self):
        return self.averaged_model.module if self.averaged_model is not None else self.model

    def fit(
        self, source: BaseBatchSource, validator: BaseValidator, *,
        on_epoch_end: Callable[[EpochRecord], None] | None = None,
        initial_validation: ValidationResult | None = None,
    ) -> FitResult:
        """Select by the validator's metric and restore the model in memory.

        Data and validation adapters must implement the proposal's fold protocol.
        This is not an exact-resume checkpoint: RNG/data-source state is not saved.
        The returned model remains in eval mode and can be saved separately.
        Pass the evaluation of the current weights as initial_validation to keep
        the pre-fine-tuning model eligible as epoch 0 without evaluating it twice.
        Patience tracks progress between trained epochs. min_delta controls that
        patience only; every strictly better checkpoint remains eligible.
        Raw checkpoints restore Adam moments; averaged checkpoints clear them
        because no optimizer state corresponds to the averaged parameters.
        """
        history = []
        best_score = float("-inf")
        patience_score = float("-inf")
        best_epoch = bad_epochs = 0
        best_model = best_optimizer = None
        best_is_averaged = False
        best_validation = None
        if initial_validation is not None:
            if not isinstance(initial_validation, ValidationResult):
                raise TypeError("initial_validation must be ValidationResult")
            if initial_validation.top_k != self.objective.config.top_k:
                raise ValueError("validation top_k must match loss top_k")
            best_validation = initial_validation
            best_score = initial_validation.score
            best_model = deepcopy(self.model.state_dict())
            best_optimizer = deepcopy(self.optimizer.state_dict())
        stopped_early = False
        for epoch in range(1, self.config.max_epochs + 1):
            if self.config.encoder_warmup_epochs and epoch == self.config.encoder_warmup_epochs + 1:
                patience_score, bad_epochs = float("-inf"), 0
            if self.config.averaging != "none" and epoch == self.config.averaging_start_epoch:
                patience_score, bad_epochs = float("-inf"), 0
            training = self.train_epoch(source.iter_batches(epoch), epoch=epoch)
            if training.optimizer_steps == 0:
                raise ValueError("training epoch has no usable labels for enabled tasks")
            evaluation_model = self.validation_model.eval()
            with torch.inference_mode():
                validation = validator.evaluate(evaluation_model)
            if not isinstance(validation, ValidationResult):
                raise TypeError("validator must return ValidationResult")
            if validation.top_k != self.objective.config.top_k:
                raise ValueError("validation top_k must match loss top_k")
            if best_validation is not None and any(getattr(validation, name) != getattr(best_validation, name)
                for name in ("selection_metric", "selection_target", "selection_top_k")):
                raise ValueError("Checkpoint selection metric or target cannot change during fit")
            improved = validation.score > best_score
            averaged = self.averaged_model is not None
            record = EpochRecord(epoch, training, validation, improved,
                                 self.config.averaging if averaged else "raw",
                                 int(self.averaged_model.n_averaged) if averaged else 0)
            history.append(record)
            if improved:
                best_score, best_epoch = validation.score, epoch
                best_validation = validation
                best_model = deepcopy(evaluation_model.state_dict())
                best_optimizer = deepcopy(self.optimizer.state_dict())
                best_is_averaged = averaged
            if validation.score > patience_score + self.config.min_delta:
                patience_score, bad_epochs = validation.score, 0
            else:
                bad_epochs += 1
            if on_epoch_end is not None:
                on_epoch_end(record)
            averaging_ready = self.config.averaging == "none" or epoch >= self.config.averaging_start_epoch
            if bad_epochs >= self.config.patience and epoch > self.config.encoder_warmup_epochs and averaging_ready:
                stopped_early = epoch < self.config.max_epochs
                break
        self.model.load_state_dict(best_model)
        if best_is_averaged:
            # Averaged weights have no corresponding Adam moments for exact resume.
            self.optimizer.state.clear()
        else:
            self.optimizer.load_state_dict(best_optimizer)
        self.averaged_model = None
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        return FitResult(tuple(history), best_epoch, best_validation.final_ndcg, stopped_early,
                         best_validation.rank_ic, best_validation.selection_metric, best_validation.score,
                         best_validation.selection_target, best_validation.selection_top_k)
