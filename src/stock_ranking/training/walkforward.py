"""Quarterly adaptation with frozen historical transforms and matured labels only."""

from copy import copy, deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
import torch

from stock_ranking.data import InputTransforms, RankingBatchSource, load_ranking_data
from stock_ranking.inference import InferenceManifest, PredictionPostprocessor, Predictor
from stock_ranking.losses import LossConfig, MultitaskLoss

from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import TrainingConfig
from .trainer import Trainer


def matured_positions(dataset, cutoff, *, minimum_stocks, window=None):
    cutoff = pd.Timestamp(cutoff)
    complete = (dataset.return_mask & dataset.input_mask).sum(axis=1) >= minimum_stocks
    keep = complete & dataset.label_end_dates.notna() & (dataset.label_end_dates <= cutoff) & (dataset.dates <= cutoff)
    positions = np.flatnonzero(keep)
    if window is not None:
        if type(window) is not int or window < 1:
            raise ValueError("Training window must be positive")
        positions = positions[-window:]
    return positions


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def run_walkforward_experiment(config_path, output_dir, *, initialize_from, dataset_overrides,
        seed_override, device, source_revision, persist, data_config_override, options):
    config_path = Path(config_path).resolve()
    root = next(parent for parent in config_path.parents if (parent / "pyproject.toml").is_file())
    specification = json.loads(config_path.read_text())
    seed = specification["seed"] if seed_override is None else seed_override
    _seed(seed)
    output, source_path = Path(output_dir), Path(initialize_from)
    output.mkdir(parents=True, exist_ok=False)
    initial_epochs = options.get("initial_epochs", 10)
    update_epochs = options.get("update_epochs", 5)
    window = options.get("rolling_queries", 252)
    if any(type(value) is not int or value < 1 for value in (initial_epochs, update_epochs, window)):
        raise ValueError("Walk-forward budgets and window must be positive integers")
    data = load_ranking_data(root / (data_config_override or specification["data_config"]),
                             dataset_overrides={**(dataset_overrides or {}), "seed": seed})
    source = load_checkpoint(source_path, map_location=device)
    if source.model.branch_mode != "parallel" or list(source.model.heads) != ["return"]:
        raise ValueError("Walk-forward requires the original parallel return-only architecture")
    saved_inputs = InputTransforms.from_dict(json.loads((source_path.parent / "data/input_transforms.json").read_text()))
    if (saved_inputs != data.input_transforms or source.postprocessor.transforms != data.target_transforms
            or source.manifest.feature_schema != data.feature_schema):
        raise ValueError("Initial transforms/schema must match the train-only pretrained source")
    data.save_artifacts(output / "data")
    partition = next(split for split in data.config.splits if split.name == "validation")
    year = pd.Timestamp(partition.start).year
    calendar = data.datasets["validation"].dates
    evaluation_dates = calendar[(calendar >= pd.Timestamp(partition.start)) & (calendar <= pd.Timestamp(partition.end))]
    initial_cutoff = calendar[calendar.get_loc(evaluation_dates[0])-1]
    base_dataset = data.datasets["train"]
    initial_positions = matured_positions(base_dataset, initial_cutoff, minimum_stocks=data.config.min_labelled_stocks)
    # Never accidentally include earlier unassigned dates or any evaluation labels at initialization.
    initial_positions = np.intersect1d(initial_positions, base_dataset.positions)
    if not len(initial_positions):
        raise ValueError("No matured initial train queries")
    model = source.model.to(device)
    training_values = dict(specification["training"])
    training_values.update(max_epochs=max(initial_epochs, update_epochs), patience=max(initial_epochs, update_epochs))
    objective = MultitaskLoss(LossConfig(top_k=data.config.top_k, return_weight=1.,
                                        log_volatility_weight=0., ranking_weight=0.))
    timeline, training_history = [], []

    def fit_past(positions, epochs, training_seed, factor, cutoff, label):
        if not len(positions) or base_dataset.label_end_dates[positions].max() > cutoff:
            raise ValueError("Training labels are unavailable at the forecast cutoff")
        _seed(training_seed)
        dataset = copy(base_dataset)
        dataset.positions = positions
        values = {**training_values, "learning_rate": specification["training"]["learning_rate"]*factor,
                  "encoder_learning_rate": specification["training"].get("encoder_learning_rate", 3e-5)*factor}
        trainer = Trainer(model, objective, TrainingConfig(**values), device=device)
        source_batches = RankingBatchSource(dataset, batch_size=data.config.batch_size, seed=training_seed)
        for epoch in range(1, epochs+1):
            metric = trainer.train_epoch(source_batches.iter_batches(epoch), epoch=epoch)
            training_history.append({"stage": label, "epoch": epoch, "training": asdict(metric)})
        model.eval()
        item = {"stage": label, "training_cutoff": cutoff.date().isoformat(), "queries": len(positions),
                "first_signal": dataset.dates[positions[0]].date().isoformat(),
                "last_signal": dataset.dates[positions[-1]].date().isoformat(),
                "max_training_label_end": dataset.label_end_dates[positions].max().date().isoformat(),
                "epochs": epochs, "optimizer_reset": True, "learning_rate_factor": factor,
                "normalization_fit_last_date": data.input_transforms.fit_last_date}
        timeline.append(item)
        print(f"WF {label}: queries={len(positions)} labels through {item['max_training_label_end']} <= {item['training_cutoff']}", flush=True)

    def checkpoint(destination, owned_model, name, start, end):
        destination.mkdir(parents=True)
        shutil.copytree(output / "data", destination / "data", ignore=shutil.ignore_patterns("*.parquet", "*.csv"))
        config = json.loads((destination / "data/config.json").read_text())
        for split in config["splits"]:
            if split["name"] == "validation":
                split.update(start=start.date().isoformat(), end=end.date().isoformat())
        # Only initial train and this deployment interval are allowed by the CLI loader.
        config["splits"] = [split for split in config["splits"] if split["name"] in ("train", "validation")]
        (destination / "data/config.json").write_text(json.dumps(config, indent=2)+"\n")
        split_record = json.loads((destination / "data/splits.json").read_text())
        dataset = data.datasets["validation"]
        valid = dataset.positions[(dataset.dates[dataset.positions] >= start)
            & (dataset.dates[dataset.positions] <= end) & (dataset.label_end_dates[dataset.positions] <= end)]
        split_record = {"train": split_record["train"], "validation": {"start": start.date().isoformat(),
            "end": end.date().isoformat(), "signal_dates": dataset.dates[valid].strftime("%Y-%m-%d").tolist()}}
        (destination / "data/splits.json").write_text(json.dumps(split_record, indent=2)+"\n")
        manifest = InferenceManifest(name, hashlib.sha256(json.dumps(timeline, sort_keys=True).encode()).hexdigest(),
                                     name, data.config.horizon, data.feature_schema)
        save_checkpoint(owned_model, destination / "best.pt", target_transforms=data.target_transforms,
                        inference_config=data.inference_config, manifest=manifest, ranking_mode="return")
        (destination / "training_asof.json").write_text(json.dumps(timeline[-1], indent=2)+"\n")
        return manifest

    fit_past(initial_positions, initial_epochs, seed, 1., initial_cutoff, "initial")
    frozen = deepcopy(model).eval()
    frozen_manifest = checkpoint(output / "frozen", frozen, f"frozen_{year}_seed{seed}", evaluation_dates[0], evaluation_dates[-1])
    frozen_predictor = Predictor(frozen, PredictionPostprocessor(data.target_transforms, data.inference_config,
                                                                 ranking_mode="return"), frozen_manifest)
    rows = {"frozen": [], "walkforward": []}
    quarter_records = []
    for index, quarter in enumerate(sorted(evaluation_dates.to_period("Q").unique())):
        dates = evaluation_dates[evaluation_dates.to_period("Q") == quarter]
        start, end = dates[0], dates[-1]
        cutoff = calendar[calendar.get_loc(start)-1]
        if index:
            positions = matured_positions(base_dataset, cutoff, minimum_stocks=data.config.min_labelled_stocks, window=window)
            fit_past(positions, update_epochs, seed+index*1000, options.get("learning_rate_factor", .1), cutoff, str(quarter))
        path = output / "quarters" / str(quarter)
        manifest = checkpoint(path, model, f"walkforward_{quarter}_seed{seed}", start, end)
        predictor = Predictor(model, PredictionPostprocessor(data.target_transforms, data.inference_config,
                                                             ranking_mode="return"), manifest)
        prediction_source = data.prediction_source("validation")
        prediction_source.positions = prediction_source.positions[calendar[prediction_source.positions].isin(dates)]
        for batch in prediction_source.iter_batches():
            for mode, owned in (("frozen", frozen_predictor), ("walkforward", predictor)):
                for query in owned.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema):
                    rows[mode].extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
        quarter_records.append({"quarter": str(quarter), "start": start.date().isoformat(), "end": end.date().isoformat(),
                                "training_cutoff": cutoff.date().isoformat(), "checkpoint": str(path.relative_to(output) / "best.pt")})
        (output / "timeline.json").write_text(json.dumps({"training": timeline, "deployment": quarter_records}, indent=2)+"\n")
        if persist is not None:
            persist()
    for mode, records in rows.items():
        frame = pd.DataFrame(records)
        if frame.duplicated(["signal_date", "ticker"]).any():
            raise ValueError("Quarter streams overlap")
        frame.to_csv(output / f"{mode}_predictions.csv", index=False)
    if set(zip(pd.DataFrame(rows['frozen']).signal_date, pd.DataFrame(rows['frozen']).ticker)) != set(zip(pd.DataFrame(rows['walkforward']).signal_date, pd.DataFrame(rows['walkforward']).ticker)):
        raise ValueError("Frozen and adapted models must use identical inference dates/tickers")
    (output / "training_history.json").write_text(json.dumps(training_history, indent=2)+"\n")
    summary = {"protocol": "walkforward", "seed": seed, "evaluation_year": year, "initial_epochs": initial_epochs,
               "update_epochs": update_epochs, "rolling_queries": window, "quarterly_updates": len(quarter_records)-1,
               "source_revision": source_revision, "initial_checkpoint_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
               "test_evaluated": False, "validation_epoch_selection": False,
               "normalization": "Frozen at initial train period; no future refitting", "timeline": timeline,
               "prediction_queries": pd.DataFrame(rows['walkforward']).signal_date.nunique()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if persist is not None:
        persist()
    return summary
