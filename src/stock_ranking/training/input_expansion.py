"""Widen input matrices while preserving the pretrained function at initialization."""

from dataclasses import asdict
import math

import torch


@torch.no_grad()
def initialize_expanded_inputs(model, source, data, source_inputs):
    source_schema, target_schema = source.manifest.feature_schema, data.feature_schema
    if source_schema.lookback != target_schema.lookback or model.branch_mode != source.model.branch_mode:
        raise ValueError("Input expansion requires the same branch architecture and lookback")
    old, new = asdict(source.model.config), asdict(model.config)
    for key in ("temporal_features", "snapshot_features"):
        old.pop(key)
        new.pop(key)
    same_targets = all(math.isclose(value, asdict(data.target_transforms)[key], rel_tol=1e-12, abs_tol=1e-15)
                       for key, value in asdict(source.postprocessor.transforms).items())
    if old != new or not same_targets:
        raise ValueError("Only input feature counts may change; target transforms must match")
    for attr in ("temporal_features", "snapshot_features"):
        before, after = getattr(source_schema, attr), getattr(target_schema, attr)
        if tuple(after[:len(before)]) != tuple(before):
            raise ValueError("Expanded branch features must append to the original ordered schema")
    for feature, column in source_inputs.source_columns.items():
        if data.input_transforms.source_columns.get(feature) != column:
            raise ValueError("Original feature source changed during expansion")
        for attr in ("means", "scales"):
            if not math.isclose(getattr(source_inputs, attr)[feature], getattr(data.input_transforms, attr)[feature],
                                rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError("Original train-only feature statistics changed")
    if (source_inputs.fit_first_date != data.input_transforms.fit_first_date
            or source_inputs.fit_last_date != data.input_transforms.fit_last_date):
        raise ValueError("Input expansion must retain the original train fitting dates")
    before, after = source.model.state_dict(), model.state_dict()
    if set(before) != set(after):
        raise ValueError("Input expansion must preserve all model components")
    expanded = []
    allowed = {"temporal_encoder.gru.weight_ih_l0", "cross_sectional_encoder.projection.weight"}
    for name, value in before.items():
        target = after[name]
        if target.shape == value.shape:
            target.copy_(value)
        elif (name in allowed and target.ndim == value.ndim == 2
              and target.shape[0] == value.shape[0] and target.shape[1] > value.shape[1]):
            target.zero_()
            target[:, :value.shape[1]].copy_(value)
            expanded.append({"parameter": name, "old_inputs": value.shape[1], "new_inputs": target.shape[1]})
        else:
            raise ValueError(f"Unexpected architecture change: {name}")
    return {"expanded_parameters": expanded, "new_columns_initialization": "zero",
            "original_statistics_verified": True,
            "added_temporal_features": list(target_schema.temporal_features[len(source_schema.temporal_features):]),
            "added_snapshot_features": list(target_schema.snapshot_features[len(source_schema.snapshot_features):])}
