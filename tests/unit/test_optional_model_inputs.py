from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from stock_ranking.data import InputTransforms, RankingDataConfig
from stock_ranking.features import make_feature_schema
from stock_ranking.features.contracts import OHLCV_INPUT_IDS, RANK_INPUT_IDS
from stock_ranking.features.model_inputs import add_optional_model_inputs
from stock_ranking.inference import FeatureSchema, InferenceConfig, InferenceManifest, PredictionPostprocessor, Predictor, TargetTransforms
from stock_ranking.models import ModelConfig, ModelInputs, MultitaskRankingModel
from stock_ranking.training import load_checkpoint, save_checkpoint
from stock_ranking.training.input_expansion import initialize_expanded_inputs


def test_optional_inputs_are_current_observations_with_exact_rank_ties_and_known_peer_mask():
    frame = pd.DataFrame({"market": "US", "date_id": pd.to_datetime(["2023-01-03"]*4+["2023-01-04"]*4),
        "ticker_id": list("ABCD")*2, "open": 10., "high": 12., "low": 9., "close": 11., "volume": 99.,
        "T01": [1., 2., 2., 4.]*2, "T02": 5., "duplicate_conflict": False,
        "future_return": [100., -100., 0., 4.]*2})
    original = frame.copy()
    output = add_optional_model_inputs(frame, OHLCV_INPUT_IDS+("R01", "R02"))
    np.testing.assert_allclose(output.P01, np.log(10.))
    np.testing.assert_allclose(output.P05, np.log(100.))
    np.testing.assert_allclose(output.R01, [0., .5, .5, 1.]*2)
    np.testing.assert_allclose(output.R02, .5)
    pd.testing.assert_frame_equal(frame, original)
    changed = frame.copy()
    changed.loc[changed.date_id.eq("2023-01-04"), ["open", "T01", "future_return"]] = [10000., -1000., 1e10]
    second = add_optional_model_inputs(changed, OHLCV_INPUT_IDS+("R01", "R02"))
    pd.testing.assert_frame_equal(output.iloc[:4], second.iloc[:4])
    frame.loc[3, "duplicate_conflict"] = True
    masked = add_optional_model_inputs(frame, ("R01",))
    np.testing.assert_allclose(masked.R01.iloc[:3], [0., .75, .75])
    assert pd.isna(masked.R01.iloc[3])


def test_optional_feature_registry_does_not_change_legacy_default_features():
    cfg = RankingDataConfig()
    assert len(cfg.feature_ids) == 47
    extended = make_feature_schema(20, feature_ids=cfg.feature_ids+OHLCV_INPUT_IDS+RANK_INPUT_IDS)
    assert len(extended.temporal_features) == 15 and len(extended.snapshot_features) == 47
    assert extended.temporal_features[:10] == make_feature_schema(20, feature_ids=cfg.feature_ids).temporal_features
    assert extended.snapshot_features[-10:] == RANK_INPUT_IDS


def test_input_expansion_preserves_predictions_then_learns_new_channels_and_roundtrips(tmp_path):
    torch.manual_seed(7)
    base_schema = FeatureSchema(("T01", "T02"), ("C01", "C02", "C03"), 3)
    new_schema = FeatureSchema(base_schema.temporal_features+OHLCV_INPUT_IDS, base_schema.snapshot_features+RANK_INPUT_IDS, 3)
    cfg = ModelConfig(temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16, fusion_hidden_size=8,
        head_names=("return",), head_hidden_sizes=((4,),), dropout=0.)
    base = MultitaskRankingModel(cfg).eval()
    transforms = TargetTransforms(0., 1., 0., 1.)
    source = Predictor(base, PredictionPostprocessor(transforms, InferenceConfig(2, 1, .1), ranking_mode="return"),
        InferenceManifest("base", "toy", "fold", 2, base_schema))
    def inputs_for(schema):
        names = schema.temporal_features+schema.snapshot_features
        return InputTransforms({n:n for n in names}, {n:0. for n in names}, {n:1. for n in names}, (), "2020-01-01", "2020-01-03")
    old_inputs, new_inputs = inputs_for(base_schema), inputs_for(new_schema)
    data = SimpleNamespace(feature_schema=new_schema, input_transforms=new_inputs, target_transforms=transforms)
    expanded = MultitaskRankingModel(replace(cfg, temporal_features=7, snapshot_features=13)).eval()
    metadata = initialize_expanded_inputs(expanded, source, data, old_inputs)
    assert len(metadata["expanded_parameters"]) == 2
    mask = torch.ones(2, 4, dtype=torch.bool)
    original = ModelInputs(torch.randn(2, 4, 3, 2), torch.randn(2, 4, 3), mask)
    augmented = ModelInputs(torch.cat([original.temporal, torch.randn(2, 4, 3, 5)], dim=-1),
                            torch.cat([original.snapshot, torch.randn(2, 4, 10)], dim=-1), mask)
    torch.testing.assert_close(expanded(augmented).standardized_return, base(original).standardized_return, atol=1e-6, rtol=1e-6)
    expanded(augmented).standardized_return.sum().backward()
    assert expanded.temporal_encoder.gru.weight_ih_l0.grad[:, 2:].abs().sum() > 0
    assert expanded.cross_sectional_encoder.projection.weight.grad[:, 3:].abs().sum() > 0
    path = tmp_path / "expanded.pt"
    save_checkpoint(expanded, path, target_transforms=transforms, inference_config=source.postprocessor.config,
        manifest=InferenceManifest("expanded", "toy", "fold", 2, new_schema), ranking_mode="return")
    loaded = load_checkpoint(path)
    torch.testing.assert_close(loaded.model(augmented).standardized_return, expanded(augmented).standardized_return, rtol=0, atol=0)
    tampered = replace(new_inputs, means={**new_inputs.means, "T01": 1.})
    with pytest.raises(ValueError, match="statistics changed"):
        initialize_expanded_inputs(expanded, source, SimpleNamespace(**{**vars(data), "input_transforms": tampered}), old_inputs)
