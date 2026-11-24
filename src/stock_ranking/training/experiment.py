"""Run a configured train/validation experiment and retain its fold artifacts."""

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from stock_ranking.data import load_ranking_data
from stock_ranking.inference import InferenceManifest, PredictionPostprocessor
from stock_ranking.losses import LossConfig, MultitaskLoss
from stock_ranking.models import ModelInputs, MultitaskRankingModel

from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import TrainingConfig
from .pretraining import PretrainingConfig, pretrain_encoders
from .trainer import Trainer
from .validation import FinalRankingValidator


def run_experiment(config_path, output_dir, *, device="cpu", source_revision=None,
                   max_epochs=None, persist=None, dataset_overrides=None, signal_dates=None):
    """Do not evaluate test/reserve; persist() can commit a remote Volume."""
    config_path = Path(config_path).resolve()
    root = next(p for p in config_path.parents if (p / "pyproject.toml").is_file())
    config = json.loads(config_path.read_text())
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    started = time.monotonic()
    if dataset_overrides or signal_dates is not None:
        data = load_ranking_data(root / config["data_config"], dataset_overrides=dataset_overrides,
                                 signal_dates=signal_dates)
    else:
        data = load_ranking_data(root / config["data_config"])
    if not len(data.datasets["validation"]):
        raise ValueError("Validation must contain usable queries")
    data.save_artifacts(output / "data")
    model = MultitaskRankingModel(data.model_config(**config["model"]))
    loss_config = LossConfig(top_k=data.config.top_k, **config["loss"])
    training_values = dict(config["training"])
    if max_epochs is not None:
        training_values["max_epochs"] = max_epochs
    training_config = TrainingConfig(**training_values)
    trainer = Trainer(model, MultitaskLoss(loss_config), training_config, device=device)
    processor = PredictionPostprocessor(data.target_transforms, data.inference_config)
    validator = FinalRankingValidator(data.validation_source(), processor)
    dataset_version = hashlib.sha256(json.dumps(data.provenance, sort_keys=True).encode()).hexdigest()
    manifest = InferenceManifest(output.name, dataset_version, "fold-0", data.config.horizon,
                                 data.feature_schema)
    source_hash = hashlib.sha256()
    source_files = sorted((root / "src/stock_ranking").rglob("*.py"))
    source_files += [config_path, root / config["data_config"], root / "pyproject.toml"]
    for path in source_files:
        source_hash.update(str(path.relative_to(root)).encode()+b"\0"+path.read_bytes())
    resolved = {
        "name": config["name"], "seed": seed, "source_revision": source_revision,
        "source_sha256": source_hash.hexdigest(),
        "model": asdict(model.config), "loss": asdict(loss_config),
        "dataset": asdict(data.config),
        "training": asdict(training_config), "device": str(device),
        "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        "packages": {name: version(name) for name in
                     ("torch", "numpy", "pandas", "pyarrow", "exchange-calendars")},
        "test_evaluated": False,
    }
    pretraining_config = PretrainingConfig(**config["pretraining"]) if "pretraining" in config else None
    if pretraining_config is not None:
        resolved["pretraining"] = asdict(pretraining_config)
    (output / "experiment.json").write_text(json.dumps(resolved, indent=2)+"\n")
    pretraining_summary = None
    if pretraining_config is not None:
        def save_pretraining_epoch(record):
            with (output / "pretraining_history.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            print(f"Pretrain {record['epoch']}: loss={record['training']['loss']:.6f} "
                  f"internal_val={record['internal_validation']['loss']:.6f} "
                  f"best={record['improved']}", flush=True)
            if persist is not None:
                persist()

        pretraining_summary = pretrain_encoders(
            model, data.datasets["train"], pretraining_config, seed=seed,
            batch_size=data.config.batch_size, device=device, on_epoch_end=save_pretraining_epoch,
        )
        (output / "pretraining_summary.json").write_text(json.dumps(pretraining_summary, indent=2)+"\n")
        save_checkpoint(model, output / "backbone_pretrained.pt", target_transforms=data.target_transforms,
                        inference_config=data.inference_config,
                        manifest=InferenceManifest(output.name+"-pretrained", dataset_version, "fold-0",
                                                   data.config.horizon, data.feature_schema))
        if persist is not None:
            persist()
        # Fine-tuning dropout/shuffle uses a fixed seed independent of SSL duration.
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        initial = validator.evaluate(model.eval())
    print(f"Initial validation NDCG@{initial.top_k}: {initial.final_ndcg:.6f}", flush=True)
    epoch_start = time.monotonic()

    def save_epoch(record):
        nonlocal epoch_start
        payload = asdict(record)
        payload["seconds"] = time.monotonic()-epoch_start
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(payload)+"\n")
        if record.improved:
            save_checkpoint(model, output / "best.pt", target_transforms=data.target_transforms,
                            inference_config=data.inference_config, manifest=manifest)
        print(f"Epoch {record.epoch}: loss={record.training.total_loss:.6f} "
              f"val_ndcg@{record.validation.top_k}={record.validation.final_ndcg:.6f} "
              f"best={record.improved} seconds={payload['seconds']:.1f}", flush=True)
        if persist is not None:
            persist()
        epoch_start = time.monotonic()

    result = trainer.fit(data.train_source(), validator, on_epoch_end=save_epoch)
    restored = load_checkpoint(output / "best.pt", map_location=device)
    rows = []
    # Check the saved model, then export only held-out validation predictions.
    with torch.inference_mode():
        for index, batch in enumerate(data.validation_source().iter_batches()):
            predictions = restored.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema)
            if index == 0:
                device_inputs = ModelInputs(batch.inputs.temporal.to(device),
                                            batch.inputs.snapshot.to(device),
                                            batch.inputs.valid_mask.to(device))
                expected = model(device_inputs)
                actual = restored.model(device_inputs)
                for name in expected.predictions:
                    torch.testing.assert_close(actual.predictions[name], expected.predictions[name])
            for query in predictions:
                rows.extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
    pd.DataFrame(rows).to_csv(output / "validation_predictions.csv", index=False)
    summary = {
        "run_id": output.name, "epochs_completed": len(result.history),
        "horizon": data.config.horizon, "lookback": data.config.lookback,
        "best_epoch": result.best_epoch, "best_validation_ndcg": result.best_ndcg,
        "initial_validation_ndcg": initial.final_ndcg,
        "top_k": data.config.top_k, "stopped_early": result.stopped_early,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_queries": len(data.datasets["train"]),
        "validation_queries": len(data.datasets["validation"]),
        "checkpoint_reload_verified": True, "test_evaluated": False,
        "total_seconds": time.monotonic()-started,
    }
    if pretraining_summary is not None:
        summary["pretraining"] = pretraining_summary
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if persist is not None:
        persist()
    print(json.dumps(summary, indent=2), flush=True)
    return summary
