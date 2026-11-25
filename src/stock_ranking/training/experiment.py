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

from stock_ranking.data import InputTransforms, load_ranking_data
from stock_ranking.inference import InferenceManifest, PredictionPostprocessor
from stock_ranking.losses import LossConfig, MultitaskLoss
from stock_ranking.models import ModelInputs, MultitaskRankingModel

from .checkpoint import load_checkpoint, save_checkpoint
from .contracts import TrainingConfig
from .pretraining import PretrainingConfig, pretrain_encoders
from .trainer import Trainer
from .validation import FinalRankingValidator


def run_experiment(config_path, output_dir, *, device="cpu", source_revision=None,
                   max_epochs=None, persist=None, dataset_overrides=None, signal_dates=None,
                   branch_mode="parallel", head_mode="all", initialize_from=None, training_overrides=None,
                   model_overrides=None, loss_overrides=None, ranking_mode_override=None,
                   selection_metric_override=None, seed_override=None, initialization_scope="all", use_pretraining=True,
                   data_config_override=None, alternate_selection=False, walkforward_options=None):
    """Do not evaluate test/reserve; persist() can commit a remote Volume."""
    if walkforward_options is not None:
        from .walkforward import run_walkforward_experiment
        return run_walkforward_experiment(config_path, output_dir, initialize_from=initialize_from,
            dataset_overrides=dataset_overrides, seed_override=seed_override, device=device,
            source_revision=source_revision, persist=persist, data_config_override=data_config_override,
            options=walkforward_options)
    config_path = Path(config_path).resolve()
    root = next(p for p in config_path.parents if (p / "pyproject.toml").is_file())
    config = json.loads(config_path.read_text())
    data_relative = data_config_override or config["data_config"]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    seed = config["seed"] if seed_override is None else seed_override
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if initialization_scope not in ("all", "encoders", "expand_inputs"):
        raise ValueError("initialization_scope must be all, encoders or expand_inputs")
    if seed_override is not None:
        dataset_overrides = {**(dataset_overrides or {}), "seed": seed}
    if head_mode == "return_volatility":
        dataset_overrides = {**(dataset_overrides or {}), "fusion_weight": 1.}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    started = time.monotonic()
    if dataset_overrides or signal_dates is not None:
        data = load_ranking_data(root / data_relative, dataset_overrides=dataset_overrides,
                                 signal_dates=signal_dates)
    else:
        data = load_ranking_data(root / data_relative)
    if not len(data.datasets["validation"]):
        raise ValueError("Validation must contain usable queries")
    data.save_artifacts(output / "data")
    model_options = dict(config["model"])
    model_options.update(model_overrides or {})
    loss_options = dict(config["loss"])
    if head_mode not in ("all", "return", "volatility", "ltr", "return_volatility"):
        raise ValueError("Unknown head ablation")
    if head_mode != "all":
        selected_names = (["return", "log_volatility"] if head_mode == "return_volatility" else
                          [{"return": "return", "volatility": "log_volatility", "ltr": "ranking"}[head_mode]])
        names = model_options.get("head_names", ["return", "log_volatility", "ranking"])
        rows = model_options.get("head_hidden_sizes", [[32], [32], [32]])
        model_options["head_names"] = selected_names
        model_options["head_hidden_sizes"] = [rows[list(names).index(name)] for name in selected_names]
        loss_options.update(return_weight=float("return" in selected_names),
                            log_volatility_weight=float("log_volatility" in selected_names),
                            ranking_weight=float("ranking" in selected_names))
    loss_options.update(loss_overrides or {})
    ranking_mode = ranking_mode_override or ("fusion" if head_mode in ("all", "return_volatility") else head_mode)
    model = MultitaskRankingModel(data.model_config(**model_options), branch_mode=branch_mode)
    loss_config = LossConfig(top_k=data.config.top_k, **loss_options)
    training_values = dict(config["training"])
    training_values.update(training_overrides or {})
    if max_epochs is not None:
        training_values["max_epochs"] = max_epochs
    training_config = TrainingConfig(**training_values)
    trainer = Trainer(model, MultitaskLoss(loss_config), training_config, device=device)
    processor = PredictionPostprocessor(data.target_transforms, data.inference_config, ranking_mode=ranking_mode)
    selection_metric = selection_metric_override or config.get("selection_metric", "ndcg")
    return_selection = selection_metric == "return_ndcg5"
    validator = FinalRankingValidator(data.validation_source(), processor,
        selection_metric="ndcg" if return_selection else selection_metric,
        selection_target="return" if return_selection else "q", selection_top_k=5 if return_selection else None)
    dataset_version = hashlib.sha256(json.dumps(data.provenance, sort_keys=True).encode()).hexdigest()
    manifest = InferenceManifest(output.name, dataset_version, "fold-0", data.config.horizon,
                                 data.feature_schema)
    source_hash = hashlib.sha256()
    source_files = sorted((root / "src/stock_ranking").rglob("*.py"))
    source_files += [config_path, root / data_relative, root / "pyproject.toml"]
    for path in source_files:
        source_hash.update(str(path.relative_to(root)).encode()+b"\0"+path.read_bytes())
    resolved = {
        "name": config["name"], "seed": seed, "source_revision": source_revision,
        "data_config": data_relative,
        "branch_mode": branch_mode, "head_mode": head_mode, "ranking_mode": ranking_mode,
        "selection_metric": selection_metric,
        "selection_target": validator.selection_target,
        "selection_top_k": validator.selection_top_k or data.config.top_k,
        "alternate_selection": alternate_selection,
        "checkpoint_selection_includes_initial": True,
        "initialization_scope": initialization_scope,
        "source_sha256": source_hash.hexdigest(),
        "model": asdict(model.config), "loss": asdict(loss_config),
        "dataset": asdict(data.config),
        "training": asdict(training_config), "device": str(device),
        "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        "packages": {name: version(name) for name in
                     ("torch", "numpy", "pandas", "pyarrow", "exchange-calendars")},
        "test_evaluated": False,
    }
    pretraining_config = PretrainingConfig(**config["pretraining"]) if "pretraining" in config and use_pretraining else None
    pretraining_summary = None
    if pretraining_config is not None:
        resolved["pretraining"] = asdict(pretraining_config)
    if initialize_from is not None:
        source_path = Path(initialize_from)
        source = load_checkpoint(source_path, map_location=device)
        source_inputs = InputTransforms.from_dict(json.loads((source_path.parent / "data/input_transforms.json").read_text()))
        if initialization_scope == "expand_inputs":
            from .input_expansion import initialize_expanded_inputs
            resolved["input_expansion"] = initialize_expanded_inputs(model, source, data, source_inputs)
        else:
            if ((initialization_scope == "all" and source.model.branch_mode != branch_mode)
                    or source.manifest.feature_schema != data.feature_schema):
                raise ValueError("Pretrained branch architecture and feature schema must match")
            if source_inputs != data.input_transforms or source.postprocessor.transforms != data.target_transforms:
                raise ValueError("Pretrained fold transforms must match the ablation fold")
            attrs = ("temporal_encoder", "cross_sectional_encoder") + (("fusion",) if initialization_scope == "all" else ())
            for attr in attrs:
                destination_module = getattr(model, attr)
                if destination_module is not None:
                    source_module = getattr(source.model, attr)
                    if source_module is None:
                        raise ValueError(f"Source checkpoint has no {attr} to initialize")
                    destination_module.load_state_dict(source_module.state_dict(), strict=True)
            if initialization_scope == "all":
                for name, head in model.heads.items():
                    head.load_state_dict(source.model.heads[name].state_dict(), strict=True)
        pretraining_summary = json.loads((source_path.parent / "pretraining_summary.json").read_text())
        pretraining_summary = {**pretraining_summary, "reused_checkpoint": str(source_path),
                               "source_checkpoint_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest()}
        resolved["initialization"] = pretraining_summary["source_checkpoint_sha256"]
        del source
    (output / "experiment.json").write_text(json.dumps(resolved, indent=2)+"\n")
    if pretraining_config is not None and initialize_from is None:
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
    if pretraining_summary is not None:
        (output / "pretraining_summary.json").write_text(json.dumps(pretraining_summary, indent=2)+"\n")
        save_checkpoint(model, output / "backbone_pretrained.pt", target_transforms=data.target_transforms,
                        inference_config=data.inference_config,
                        manifest=InferenceManifest(output.name+"-pretrained", dataset_version, "fold-0",
                                                   data.config.horizon, data.feature_schema), ranking_mode=ranking_mode)
        if persist is not None:
            persist()
        # Fine-tuning dropout/shuffle uses a fixed seed independent of SSL duration.
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    (output / "experiment.json").write_text(json.dumps(resolved, indent=2)+"\n")
    with torch.inference_mode():
        initial = validator.evaluate(model.eval())
    print(f"Initial validation {selection_metric}: {initial.score:.6f}; NDCG@{initial.top_k}: {initial.final_ndcg:.6f}", flush=True)
    (output / "initial_validation.json").write_text(json.dumps({"epoch": 0, "validation": asdict(initial)}, indent=2)+"\n")
    save_checkpoint(model, output / "best.pt", target_transforms=data.target_transforms,
                    inference_config=data.inference_config, manifest=manifest, ranking_mode=ranking_mode)
    if persist is not None:
        persist()
    epoch_start = time.monotonic()
    best_finetuned_validation = None
    best_finetuned_epoch = 0
    best_averaged_validation = None
    best_averaged_epoch = 0
    alternatives = {}
    selection_audit = None
    if alternate_selection:
        if head_mode != "return":
            raise ValueError("Alternative Top-5 selection requires return-only")
        from stock_ranking.backtesting import BacktestConfig
        from .selection import Top5CheckpointSelection
        paths = json.loads((root / data_relative).read_text())
        raw_prices = pd.read_parquet(root / paths["prices_path"])
        selection_audit = Top5CheckpointSelection(data, raw_prices,
            BacktestConfig(top_k=5, holding_period=data.config.horizon, rebalance_every=data.config.horizon,
                           weighting="rank", rank_weight_decay=.5, max_position_weight=.35))

    def save_epoch(record):
        nonlocal epoch_start, best_finetuned_validation, best_finetuned_epoch, best_averaged_validation, best_averaged_epoch
        snapshot = trainer.validation_model
        payload = asdict(record)
        payload["encoders_frozen"] = training_config.freeze_encoders or record.epoch <= training_config.encoder_warmup_epochs
        payload["seconds"] = time.monotonic()-epoch_start
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(payload)+"\n")
        if record.improved:
            save_checkpoint(snapshot, output / "best.pt", target_transforms=data.target_transforms,
                            inference_config=data.inference_config, manifest=manifest, ranking_mode=ranking_mode)
        if best_finetuned_validation is None or record.validation.score > best_finetuned_validation.score:
            best_finetuned_validation, best_finetuned_epoch = record.validation, record.epoch
            save_checkpoint(snapshot, output / "best_finetuned.pt", target_transforms=data.target_transforms,
                            inference_config=data.inference_config, manifest=manifest, ranking_mode=ranking_mode)
        if record.evaluation_weights != "raw" and (best_averaged_validation is None or record.validation.score > best_averaged_validation.score):
            best_averaged_validation, best_averaged_epoch = record.validation, record.epoch
            save_checkpoint(snapshot, output / "best_averaged.pt", target_transforms=data.target_transforms,
                            inference_config=data.inference_config, manifest=manifest, ranking_mode=ranking_mode)
        if selection_audit is not None:
            audit = selection_audit.evaluate(snapshot)
            with (output / "selection_history.jsonl").open("a") as stream:
                stream.write(json.dumps({"epoch": record.epoch, **audit})+"\n")
            for criterion in ("return_ndcg5", "portfolio_return", "portfolio_sharpe"):
                value = audit[criterion]
                if value is not None and (criterion not in alternatives or value > alternatives[criterion]["score"]):
                    alternatives[criterion] = {"score": value, "epoch": record.epoch,
                        "checkpoint": f"best_{criterion}.pt", "evaluation_weights": record.evaluation_weights}
                    save_checkpoint(snapshot, output / f"best_{criterion}.pt", target_transforms=data.target_transforms,
                        inference_config=data.inference_config, manifest=manifest, ranking_mode=ranking_mode)
        print(f"Epoch {record.epoch}: loss={record.training.total_loss:.6f} "
              f"val_{selection_metric}={record.validation.score:.6f} "
              f"ndcg@{record.validation.top_k}={record.validation.final_ndcg:.6f} "
              f"best={record.improved} seconds={payload['seconds']:.1f}", flush=True)
        if persist is not None:
            persist()
        epoch_start = time.monotonic()

    result = trainer.fit(data.train_source(), validator, on_epoch_end=save_epoch, initial_validation=initial)
    restored = load_checkpoint(output / "best.pt", map_location=device)

    @torch.inference_mode()
    def export_predictions(predictor, filename, *, verify_selected=False):
        rows = []
        for index, batch in enumerate(data.validation_source().iter_batches()):
            predictions = predictor.predict(batch.inputs, batch.metadata, feature_schema=data.feature_schema)
            if verify_selected and index == 0:
                device_inputs = ModelInputs(batch.inputs.temporal.to(device),
                                            batch.inputs.snapshot.to(device),
                                            batch.inputs.valid_mask.to(device))
                expected = model(device_inputs)
                actual = predictor.model(device_inputs)
                for name in expected.predictions:
                    torch.testing.assert_close(actual.predictions[name], expected.predictions[name])
            for query in predictions:
                rows.extend({"signal_date": query.signal_date, **asdict(item)} for item in query.items)
        pd.DataFrame(rows).to_csv(output / filename, index=False)

    export_predictions(restored, "validation_predictions.csv", verify_selected=True)
    finetuned = load_checkpoint(output / "best_finetuned.pt", map_location=device)
    export_predictions(finetuned, "finetuned_validation_predictions.csv")
    summary = {
        "run_id": output.name, "epochs_completed": len(result.history),
        "horizon": data.config.horizon, "lookback": data.config.lookback,
        "branch_mode": branch_mode, "head_mode": head_mode, "ranking_mode": ranking_mode,
        "best_epoch": result.best_epoch, "best_validation_ndcg": result.best_ndcg,
        "best_validation_rank_ic": result.best_rank_ic, "selection_metric": result.selection_metric,
        "best_selection_score": result.best_score,
        "selection_target": result.selection_target,
        "selection_top_k": result.selection_top_k or data.config.top_k,
        "rank_ic_queries_at_best": (initial if result.best_epoch == 0 else
                                    result.history[result.best_epoch-1].validation).rank_ic_queries,
        "checkpoint_selection_includes_initial": True,
        "best_selection_stage": "initial" if result.best_epoch == 0 else "finetuned",
        "best_finetuned_epoch": best_finetuned_epoch,
        "best_finetuned_rank_ic": best_finetuned_validation.rank_ic,
        "best_finetuned_ndcg": best_finetuned_validation.final_ndcg,
        "best_finetuned_selection_score": best_finetuned_validation.score,
        "encoder_warmup_epochs": training_config.encoder_warmup_epochs,
        "freeze_encoders": training_config.freeze_encoders,
        "initial_validation_ndcg": initial.final_ndcg,
        "initial_validation_rank_ic": initial.rank_ic,
        "top_k": data.config.top_k, "stopped_early": result.stopped_early,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_queries": len(data.datasets["train"]),
        "validation_queries": len(data.datasets["validation"]),
        "checkpoint_reload_verified": True, "test_evaluated": False,
        "total_seconds": time.monotonic()-started,
    }
    if pretraining_summary is not None:
        summary["pretraining"] = pretraining_summary
    summary["averaging"] = training_config.averaging
    summary["best_averaged_epoch"] = best_averaged_epoch
    summary["best_averaged_ndcg"] = best_averaged_validation.final_ndcg if best_averaged_validation else None
    summary["alternate_checkpoints"] = alternatives
    (output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if persist is not None:
        persist()
    print(json.dumps(summary, indent=2), flush=True)
    return summary
