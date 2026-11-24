"""A bounded, reproducible search over adaptation protocols and model capacity."""

from copy import deepcopy
import json
from pathlib import Path


def improvement_jobs(config_path, *, source_sweep, selected_window):
    config = json.loads(Path(config_path).read_text())
    jobs = []
    source = f"{source_sweep}/{selected_window['selected_trial']}/backbone_pretrained.pt"
    training_keys = ("learning_rate", "encoder_learning_rate", "encoder_warmup_epochs", "freeze_encoders")
    for candidate in config["candidates"]:
        training = {key: candidate[key] for key in training_keys if key in candidate}
        training.update(patience=config["patience"])
        job = {
            "name": candidate["name"], "candidate": candidate["name"], "seed_override": config["seed"],
            "branch_mode": "parallel", "head_mode": candidate["head_mode"],
            "horizon": selected_window["horizon"], "lookback": selected_window["lookback"],
            "dataset_overrides": {"top_k": config["top_k"]},
            "selection_metric_override": config["primary_metric"],
            "training_overrides": training, "loss_overrides": candidate.get("loss", {}),
            "use_pretraining": not candidate.get("scratch", False),
        }
        if "ranking_mode" in candidate:
            job["ranking_mode_override"] = candidate["ranking_mode"]
        if candidate.get("size") == "small":
            job["model_overrides"] = deepcopy(config["small_model"])
        elif not candidate.get("scratch", False):
            job["initialize_from"] = source
        jobs.append(job)
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("Search candidate names must be unique")
    return jobs


def replication_jobs(jobs, candidates, seeds):
    selected = {job["candidate"]: job for job in jobs}
    result = []
    for candidate in candidates:
        for seed in seeds:
            job = deepcopy(selected[candidate])
            job["name"] = f"{candidate}_seed{seed}"
            job["seed_override"] = seed
            if job.get("initialize_from"):
                # Fixed pretrained encoders, fresh fusion/task heads and shuffle.
                job["initialization_scope"] = "encoders"
            result.append(job)
    return result
