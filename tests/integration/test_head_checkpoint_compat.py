from dataclasses import asdict

import pytest
import torch
from torch import nn

from stock_ranking.inference import (
    FeatureSchema, InferenceConfig, InferenceManifest, PredictionPostprocessor,
    QueryMetadata, TargetTransforms, load_inference_checkpoint, save_inference_checkpoint,
)
from stock_ranking.models import (
    ConcatFusion, CrossSectionalTransformerEncoder, ModelConfig, ModelInputs, ModelOutputs,
    TemporalGRUEncoder, load_model_checkpoint, save_model_checkpoint,
)


class LegacyHead(nn.Module):
    """Original v1 layout, independent of the new head construction/migration."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(10, 7)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(7, 1)

    def forward(self, embedding, mask):
        hidden = self.dropout(self.activation(self.hidden(embedding)))
        return self.output(hidden).masked_fill(~mask[..., None], 0)


class LegacyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.temporal_encoder = TemporalGRUEncoder(config)
        self.cross_sectional_encoder = CrossSectionalTransformerEncoder(config)
        self.fusion = ConcatFusion(config)
        self.return_head = LegacyHead()
        self.log_volatility_head = LegacyHead()
        self.ranking_head = LegacyHead()

    def forward(self, inputs):
        mask = inputs.valid_mask
        shared = self.fusion(self.temporal_encoder(inputs.temporal, mask),
                             self.cross_sectional_encoder(inputs.snapshot, mask), mask)
        return ModelOutputs(self.return_head(shared, mask), self.log_volatility_head(shared, mask),
                            self.ranking_head(shared, mask), mask)


@pytest.mark.parametrize("kind", ["model", "inference"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_v1_single_layer_checkpoint_migrates_without_changing_predictions(tmp_path, kind, dtype):
    torch.manual_seed(251)
    config = ModelConfig(
        temporal_features=2, snapshot_features=3, temporal_hidden_size=8,
        cross_hidden_size=8, attention_heads=2, feedforward_size=16,
        fusion_hidden_size=10, head_hidden_sizes=[[7], [7], [7]], dropout=0.1,
    )
    legacy_model = LegacyModel(config).to(dtype=dtype).eval()
    inputs = ModelInputs(torch.randn(1, 3, 5, 2, dtype=dtype),
                         torch.randn(1, 3, 3, dtype=dtype), torch.ones(1, 3, dtype=torch.bool))
    legacy_config = asdict(config)
    del legacy_config["head_names"]
    del legacy_config["head_hidden_sizes"]
    legacy_config["head_hidden_size"] = 7
    path = tmp_path / "v1.pt"
    migrated_path = tmp_path / "v2.pt"
    with torch.inference_mode():
        expected = legacy_model(inputs)
    if kind == "model":
        torch.save({"format_version": 1, "config": legacy_config,
                    "state_dict": legacy_model.state_dict()}, path)
        restored = load_model_checkpoint(path)
        with torch.inference_mode():
            actual = restored(inputs)
        for name, values in expected.predictions.items():
            torch.testing.assert_close(actual.predictions[name], values, rtol=0, atol=0)
        assert restored.config.head_hidden_sizes == ((7,), (7,), (7,))
        save_model_checkpoint(restored, migrated_path)
    else:
        transforms = TargetTransforms(0.01, 0.2, -1, 0.5)
        inference_config = InferenceConfig(5, 1, 0.1, 0.4)
        schema = FeatureSchema(("t1", "t2"), ("c1", "c2", "c3"), 5)
        manifest = InferenceManifest("v1-model", "toy", "fold-1", 5, schema)
        torch.save({
            "checkpoint_type": "stock_ranking_inference", "format_version": 1,
            "model_config": legacy_config, "state_dict": legacy_model.state_dict(),
            "target_transforms": asdict(transforms), "inference_config": asdict(inference_config),
            "manifest": asdict(manifest),
        }, path)
        metadata = (QueryMetadata("2026-01-01", ("A", "B", "C"), 0),)
        expected_ranks = PredictionPostprocessor(transforms, inference_config).process(expected, metadata)
        restored = load_inference_checkpoint(path)
        assert restored.predict(inputs, metadata, feature_schema=schema) == expected_ranks
        assert restored.manifest == manifest
        save_inference_checkpoint(restored, migrated_path)
    assert torch.load(migrated_path, weights_only=True)["format_version"] == 2
