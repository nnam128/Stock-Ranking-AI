"""Prediction policy for a separately trained GRU and Transformer pair."""

from dataclasses import replace

from stock_ranking.models.output_fusion import OutputFusionModel

from .predictor import PredictionPostprocessor, Predictor


class OutputFusionPredictor(Predictor):
    def __init__(self, temporal, ranking, *, fusion_weight=.5, checkpoint_paths=None):
        temporal.validate()
        ranking.validate()
        if (temporal.manifest.feature_schema != ranking.manifest.feature_schema
                or temporal.manifest.horizon != ranking.manifest.horizon
                or temporal.manifest.fold_id != ranking.manifest.fold_id
                or temporal.postprocessor.transforms != ranking.postprocessor.transforms
                or replace(temporal.postprocessor.config, fusion_weight=0.)
                != replace(ranking.postprocessor.config, fusion_weight=0.)):
            raise ValueError("Output fusion requires matching feature schema, horizon, fold and target transforms")
        parameters = [next(component.model.parameters()) for component in (temporal, ranking)]
        if parameters[0].device != parameters[1].device or parameters[0].dtype != parameters[1].dtype:
            raise ValueError("Output fusion components must share device and floating dtype")
        self.components = {"temporal": temporal, "ranking": ranking}
        self.checkpoint_paths = dict(checkpoint_paths or {})
        processor = PredictionPostprocessor(temporal.postprocessor.transforms,
                    replace(temporal.postprocessor.config, fusion_weight=fusion_weight))
        super().__init__(OutputFusionModel(temporal.model, ranking.model).eval(), processor,
                         replace(temporal.manifest, model_version="output-fusion-"+temporal.manifest.model_version))
