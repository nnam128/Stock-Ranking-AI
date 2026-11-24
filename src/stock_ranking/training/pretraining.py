"""Train-only masked feature reconstruction for the existing GRU and Transformer."""

from copy import deepcopy
from dataclasses import dataclass, fields
import hashlib
import math
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from stock_ranking.models import ModelInputs


@dataclass(frozen=True)
class PretrainingConfig:
    max_epochs: int = 20
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    mask_ratio: float = .3
    validation_fraction: float = .2
    max_grad_norm: float = 1.

    def __post_init__(self):
        for name in ("max_epochs", "patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "weight_decay", "mask_ratio", "validation_fraction", "max_grad_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.max_grad_norm == 0:
            raise ValueError("Learning rate and clipping norm must be positive")
        if not 0 < self.mask_ratio < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("Mask and validation fractions must be strictly between zero and one")


def _encoder_hash(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode()+value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _collate_inputs(samples):
    # Task targets are deliberately absent from the pretraining batch.
    return ModelInputs(**{field.name: torch.cat([getattr(s.batch.inputs, field.name) for s in samples])
                          for field in fields(ModelInputs)})


class MaskedReconstruction(nn.Module):
    """Only encoders and temporary decoders; fusion/task heads are not optimized."""

    def __init__(self, model):
        super().__init__()
        self.temporal = model.temporal_encoder
        self.cross = model.cross_sectional_encoder
        self.temporal_decoder = (nn.Linear(self.temporal.output_dim, model.config.temporal_features)
                                 if self.temporal is not None else None)
        self.cross_decoder = (nn.Linear(self.cross.output_dim, model.config.snapshot_features)
                              if self.cross is not None else None)

    def forward(self, inputs, mask_ratio, generator):
        valid = inputs.valid_mask

        def mask(values):
            selected = torch.rand(values.shape, device=values.device, generator=generator) < mask_ratio
            selected &= valid[..., None]
            if not selected.any():
                selected[valid.nonzero()[0, 0], valid.nonzero()[0, 1], 0] = True
            return selected

        zero = inputs.snapshot.new_zeros(())
        temporal_loss = snapshot_loss = zero
        time_count = cross_count = zero
        if self.temporal is not None:
            temporal_target = inputs.temporal[:, :, -1, :]
            temporal_mask = mask(temporal_target)
            corrupted = inputs.temporal.clone()
            corrupted[:, :, -1, :] = temporal_target.masked_fill(temporal_mask, 0.)
            temporal = self.temporal_decoder(self.temporal(corrupted, valid))
            temporal_loss = F.huber_loss(temporal[temporal_mask], temporal_target[temporal_mask], reduction="sum")
            time_count = temporal_mask.sum()
        if self.cross is not None:
            snapshot_mask = mask(inputs.snapshot)
            snapshot = self.cross_decoder(self.cross(inputs.snapshot.masked_fill(snapshot_mask, 0.), valid))
            snapshot_loss = F.huber_loss(snapshot[snapshot_mask], inputs.snapshot[snapshot_mask], reduction="sum")
            cross_count = snapshot_mask.sum()
        return temporal_loss, time_count, snapshot_loss, cross_count


def pretrain_encoders(model, train_dataset, config, *, seed, batch_size, device="cpu", on_epoch_end=None):
    """Use a chronological holdout inside train, never the ranking validation/test sets.

    Historical windows may include earlier train observations. Reconstruction
    targets are features at the signal date; future task labels are never read.
    """
    count = len(train_dataset)
    cut = int(count*(1-config.validation_fraction))
    if cut < 1 or cut >= count:
        raise ValueError("Pretraining needs nonempty train and internal holdout queries")
    dates = train_dataset.signal_dates
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Pretraining queries must be unique and chronological")
    model.to(device)
    enabled = {name: module for name, module in (("gru", model.temporal_encoder),
                                                ("transformer", model.cross_sectional_encoder)) if module is not None}
    modules = tuple(enabled.values())
    before = [_encoder_hash(module) for module in modules]
    reconstructor = MaskedReconstruction(model).to(device)
    optimizer = torch.optim.AdamW(reconstructor.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_loss = float("inf")
    best_state = None
    best_epoch = bad_epochs = 0
    history = []

    def evaluate_epoch(epoch, training):
        reconstructor.train(training)
        subset = Subset(train_dataset, range(cut) if training else range(cut, count))
        loader = DataLoader(subset, batch_size=batch_size, shuffle=training, collate_fn=_collate_inputs,
                            generator=torch.Generator().manual_seed(seed+epoch), num_workers=0)
        generator = torch.Generator(device=device).manual_seed(seed+epoch if training else seed)
        sums = [0., 0., 0., 0.]
        with torch.set_grad_enabled(training):
            for inputs in loader:
                inputs = ModelInputs(**{f.name: getattr(inputs, f.name).to(device) for f in fields(ModelInputs)})
                if training:
                    optimizer.zero_grad(set_to_none=True)
                time_sum, time_count, cross_sum, cross_count = reconstructor(inputs, config.mask_ratio, generator)
                active = ([time_sum/time_count] if reconstructor.temporal is not None else [])
                active += ([cross_sum/cross_count] if reconstructor.cross is not None else [])
                loss = sum(active)/len(active)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Pretraining loss is not finite")
                if training:
                    loss.backward()
                    nn.utils.clip_grad_norm_(reconstructor.parameters(), config.max_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                for index, value in enumerate((time_sum, time_count, cross_sum, cross_count)):
                    sums[index] += value.detach().item()
        time_mean = sums[0]/sums[1] if sums[1] else None
        cross_mean = sums[2]/sums[3] if sums[3] else None
        active = [value for value in (time_mean, cross_mean) if value is not None]
        return {"temporal_loss": time_mean, "snapshot_loss": cross_mean, "loss": sum(active)/len(active)}

    for epoch in range(1, config.max_epochs+1):
        started = time.monotonic()
        training = evaluate_epoch(epoch, True)
        validation = evaluate_epoch(epoch, False)
        improved = validation["loss"] < best_loss
        if improved:
            best_loss, best_epoch, bad_epochs = validation["loss"], epoch, 0
            best_state = [deepcopy(module.state_dict()) for module in modules]
        else:
            bad_epochs += 1
        record = {"epoch": epoch, "training": training, "internal_validation": validation,
                  "improved": improved, "seconds": time.monotonic()-started}
        history.append(record)
        if on_epoch_end is not None:
            on_epoch_end(record)
        if bad_epochs >= config.patience:
            break
    for module, state in zip(modules, best_state):
        module.load_state_dict(state)
    model.zero_grad(set_to_none=True)
    model.eval()
    after = [_encoder_hash(module) for module in modules]
    return {
        "objective": "masked_current_feature_reconstruction", "future_targets_used": False,
        "train_queries": cut, "internal_validation_queries": count-cut,
        "train_first_date": str(dates[0].date()), "train_last_date": str(dates[cut-1].date()),
        "internal_validation_first_date": str(dates[cut].date()),
        "internal_validation_last_date": str(dates[-1].date()),
        "best_epoch": best_epoch, "best_reconstruction_loss": best_loss,
        "epochs_completed": len(history), "stopped_early": len(history) < config.max_epochs,
        "encoder_hashes_before": before, "encoder_hashes_after": after,
        "enabled_encoders": list(enabled),
        "all_enabled_encoders_changed": all(a != b for a, b in zip(before, after)),
        "both_encoders_changed": len(modules) == 2 and all(a != b for a, b in zip(before, after)),
    }
