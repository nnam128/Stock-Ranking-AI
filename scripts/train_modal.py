"""Run: .venv/bin/python -m modal run scripts/train_modal.py --variant deep --epochs 20"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import shutil
import uuid
import zipfile

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/workspace")
RUNS = Path("/runs")
EXPERIMENTS = {
    "pilot": "configs/experiments/us47_modal_pilot.json",
    "deep": "configs/experiments/us47_modal_deep.json",
    "pretrain": "configs/experiments/us47_modal_pretrain.json",
}
SWEEP_CONFIG = "configs/experiments/us47_window_sweep.json"
IMPROVEMENT_CONFIG = "configs/experiments/us47_improvement_search.json"
FOLD2022_CONFIG = "configs/data/us_47_fold2022.json"
volume = modal.Volume.from_name("stock-ranking-training-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "numpy==2.3.2", "pandas==2.3.2",
                 "pyarrow==26.0.1", "exchange-calendars==4.13.3")
    .env({"PYTHONPATH": str(REMOTE / "src"), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    .add_local_dir(ROOT / "src/stock_ranking", str(REMOTE / "src/stock_ranking"),
                   ignore=["**/__pycache__/**", "**/*.pyc", "**/.gitkeep"])
    .add_local_file(ROOT / "pyproject.toml", str(REMOTE / "pyproject.toml"))
)
for relative in (
    *EXPERIMENTS.values(), SWEEP_CONFIG, IMPROVEMENT_CONFIG, FOLD2022_CONFIG, "configs/data/us_47_h5.json",
    "data/processed/features/US_features.parquet",
    "data/processed/features/feature_manifest.json", "data/interim/US_cleaned.parquet",
):
    image = image.add_local_file(ROOT / relative, str(REMOTE / relative))

app = modal.App("stock-ranking-backbone-pilot", image=image)


def _bundle(path):
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.name != "artifacts.zip")
    with zipfile.ZipFile(path / "artifacts.zip", "w", compression=zipfile.ZIP_STORED) as archive:
        for file in files:
            archive.write(file, str(file.relative_to(path)))
    volume.commit()
    return [str(file.relative_to(path)) for file in files]


def _verify_sources(source_hashes):
    for relative, expected in source_hashes.items():
        content = (REMOTE / relative).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Uploaded source mismatch: {relative}, bytes={len(content)}, sha256={actual}")


@app.function(gpu="T4", cpu=2, memory=4096, timeout=1200, volumes={str(RUNS): volume})
def train(run_id: str, epochs: int, source_revision: str, source_hashes: dict, variant: str):
    experiment = EXPERIMENTS[variant]
    _verify_sources(source_hashes)
    import torch
    from stock_ranking.training.experiment import run_experiment

    torch.set_num_threads(2)
    try:
        summary = run_experiment(REMOTE / experiment, RUNS / run_id, device="cuda",
                                 source_revision=source_revision, max_epochs=epochs, persist=volume.commit)
    finally:
        volume.commit()
    files = _bundle(RUNS / run_id)
    return {"summary": summary, "files": files, "archive": "artifacts.zip"}


@app.function(gpu="T4", cpu=2, memory=4096, timeout=1200, max_containers=3, volumes={str(RUNS): volume})
def train_window(sweep_id: str, job: dict, signal_dates: dict, epochs: int,
                 source_revision: str, source_hashes: dict):
    _verify_sources(source_hashes)
    import torch
    from stock_ranking.training.experiment import run_experiment

    torch.set_num_threads(2)
    volume.reload()
    name = f"h{job['horizon']:02d}_l{job['lookback']:03d}"
    path = RUNS / sweep_id / name
    print(f"Starting {name} on matched train/validation dates", flush=True)
    try:
        summary = run_experiment(REMOTE / EXPERIMENTS["pretrain"], path, device="cuda",
                                 source_revision=source_revision, max_epochs=epochs, persist=volume.commit,
                                 dataset_overrides={"horizon": job["horizon"], "lookback": job["lookback"]},
                                 signal_dates=signal_dates,
                                 initialize_from=RUNS / job["initialize_from"] if job.get("initialize_from") else None)
    finally:
        volume.commit()
    files = _bundle(path)
    return {"name": name, "summary": summary, "files": files, "archive": "artifacts.zip"}


@app.function(gpu="T4", cpu=2, memory=4096, timeout=1200, max_containers=3, volumes={str(RUNS): volume})
def train_ablation(group_id: str, job: dict, signal_dates: dict, epochs: int,
                    source_revision: str, source_hashes: dict):
    _verify_sources(source_hashes)
    import torch
    from stock_ranking.training.experiment import run_experiment
    from stock_ranking.training.run_artifacts import recover_experiment_output

    torch.set_num_threads(2)
    volume.reload()
    name = job.get("name", f"{job['branch_mode']}_{job['head_mode']}")
    path = RUNS / group_id / name
    completed, backup = recover_experiment_output(path)
    if completed is not None:
        files = _bundle(path)
        return {"name": name, "summary": completed, "files": files, "archive": "artifacts.zip"}
    if backup is not None:
        print(f"Preserved incomplete attempt at {backup}; restarting {name}", flush=True)
        volume.commit()
    initialize_from = RUNS / job["initialize_from"] if job.get("initialize_from") else None
    print(f"Starting ablation {name}", flush=True)
    try:
        summary = run_experiment(REMOTE / EXPERIMENTS["pretrain"], path, device="cuda",
                                 source_revision=source_revision, max_epochs=epochs, persist=volume.commit,
                                 dataset_overrides={"horizon": job["horizon"], "lookback": job["lookback"],
                                                    **job.get("dataset_overrides", {})},
                                 signal_dates=signal_dates, branch_mode=job["branch_mode"],
                                 head_mode=job["head_mode"], initialize_from=initialize_from,
                                 training_overrides=job.get("training_overrides"),
                                 **{key: job[key] for key in ("model_overrides", "loss_overrides", "ranking_mode_override",
                                     "selection_metric_override", "seed_override", "initialization_scope", "use_pretraining", "data_config_override",
                                     "alternate_selection", "walkforward_options")
                                    if key in job})
    finally:
        volume.commit()
    files = _bundle(path)
    return {"name": name, "summary": summary, "files": files, "archive": "artifacts.zip"}


def _download(remote_prefix, filenames, destination, archive_name=None):
    destination.mkdir(parents=True, exist_ok=False)
    if archive_name is not None:
        if archive_name != "artifacts.zip":
            raise ValueError("Unexpected archive name")
        local_archive = destination / archive_name
        with local_archive.open("wb") as stream:
            for chunk in volume.read_file(f"{remote_prefix}/{archive_name}"):
                stream.write(chunk)
        with zipfile.ZipFile(local_archive) as archive:
            if set(archive.namelist()) != set(filenames):
                raise ValueError("Run archive manifest mismatch")
            for filename in archive.namelist():
                if Path(filename).is_absolute() or ".." in Path(filename).parts:
                    raise ValueError("Invalid artifact path")
            archive.extractall(destination)
        return
    for filename in filenames:
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid artifact path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in volume.read_file(f"{remote_prefix}/{filename}"):
                stream.write(chunk)


@app.local_entrypoint()
def main(epochs: int = 20, output_dir: str = "artifacts/modal", variant: str = "pilot", sweep: bool = False,
          ablation_from: str = "", reuse_sweep: str = "", finetune_from: str = "",
          improve_from: str = "", replicate_from: str = "", validate_from: str = "", search_top_k: int = 5,
          job_plan: str = "", resume_from: str = ""):
    if not 1 <= epochs <= 50:
        raise ValueError("epochs must be between 1 and 50")
    if variant not in EXPERIMENTS:
        raise ValueError(f"variant must be one of {tuple(EXPERIMENTS)}")
    if search_top_k not in (5, 10):
        raise ValueError("search_top_k must be 5 or 10")
    if sum((bool(sweep), bool(ablation_from), bool(finetune_from), bool(improve_from), bool(replicate_from), bool(validate_from), bool(job_plan), bool(resume_from))) > 1:
        raise ValueError("Choose one experiment group")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / "src/stock_ranking").rglob("*.py")}
    for relative in (*EXPERIMENTS.values(), SWEEP_CONFIG, IMPROVEMENT_CONFIG, FOLD2022_CONFIG, "configs/data/us_47_h5.json"):
        source_hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = ROOT / destination
    if improve_from or replicate_from or validate_from or job_plan or resume_from:
        sys.path.insert(0, str(ROOT / "src"))
        from stock_ranking.training.improvement import improvement_jobs, replication_jobs

        search = json.loads((ROOT / IMPROVEMENT_CONFIG).read_text())
        if resume_from:
            source_dir = Path(resume_from).resolve()
            plan = json.loads((source_dir / "improvement_plan.json").read_text())
            plan.setdefault("original_source_revision", plan["source_revision"])
            jobs = plan["jobs"]
            search_top_k = int(plan["primary_metric"].rsplit("_", 1)[-1])
            plan.setdefault("recovery_revisions", []).append(revision)
        elif job_plan:
            plan = json.loads(Path(job_plan).read_text())
            jobs = plan["jobs"]
        elif improve_from:
            source_dir = Path(improve_from).resolve()
            selection = json.loads((source_dir / "selection.json").read_text())
            signal_dates = json.loads((source_dir / "sweep_plan.json").read_text())["signal_dates"]
            jobs = improvement_jobs(ROOT / IMPROVEMENT_CONFIG, source_sweep=source_dir.name, selected_window=selection)
            plan = {"stage": "screening", "source_sweep": source_dir.name, "selected_window": selection,
                    "signal_dates": signal_dates, "jobs": jobs}
        elif replicate_from:
            source_dir = Path(replicate_from).resolve()
            parent = json.loads((source_dir / "improvement_plan.json").read_text())
            selection = json.loads((source_dir / "screening_selection.json").read_text())
            candidates = selection.get("replicate_candidates_by_metric", {}).get(f"ndcg_at_{search_top_k}", selection["replicate_candidates"])
            jobs = replication_jobs(parent["jobs"], candidates, search["replication_seeds"])
            plan = {**parent, "stage": "replication", "source_screening": source_dir.name, "jobs": jobs}
        else:
            from copy import deepcopy
            import pandas as pd
            source_dir = Path(validate_from).resolve()
            parent = json.loads((source_dir / "improvement_plan.json").read_text())
            comparison = pd.read_csv(source_dir / "replication_comparison.csv").sort_values(f"ndcg_at_{search_top_k}", ascending=False)
            candidates = comparison.candidate.tolist()
            templates = {job["candidate"]: job for job in parent["jobs"]}
            jobs = []
            for candidate in candidates:
                for seed in (42, 7):
                    job = deepcopy(templates[candidate])
                    job.update(name=f"{candidate}_fold2022_seed{seed}", seed_override=seed,
                               initialize_from=None, initialization_scope="all", data_config_override=FOLD2022_CONFIG)
                    jobs.append(job)
            plan = {**parent, "stage": "temporal_validation", "source_replication": source_dir.name,
                    "signal_dates": None, "jobs": jobs, "data_config": FOLD2022_CONFIG,
                    "validation_seeds": [42, 7], "initialization": "Fresh training/pretraining on 2020-2021 only; validate 2022"}
        group_id = source_dir.name if resume_from else "us47-improve-"+("replicate-" if replicate_from else "timefold-" if validate_from else "custom-" if job_plan else "")+suffix
        if resume_from:
            destination = source_dir
        else:
            destination /= group_id
            destination.mkdir(parents=True, exist_ok=False)
        for job in jobs:
            job["dataset_overrides"]["top_k"] = search_top_k
        plan.update(source_revision=revision, max_epochs=epochs, primary_metric=f"ndcg_at_{search_top_k}",
                    test_evaluated=False)
        plan.setdefault("checkpoint_selection_includes_initial", True)
        (destination / "improvement_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        summaries = [json.loads((destination / job["name"] / "summary.json").read_text()) for job in jobs
                     if (destination / job["name"] / "summary.json").is_file()]
        pending = [job for job in jobs if not (destination / job["name"] / "summary.json").is_file()]
        arguments = [(group_id, job, plan["signal_dates"], epochs, revision, source_hashes) for job in pending]
        for result in train_ablation.starmap(arguments, order_outputs=False):
            partial = destination / result["name"]
            if partial.exists():
                partial.rename(partial.with_name(partial.name+"-incomplete-"+uuid.uuid4().hex[:8]))
            _download(f"{group_id}/{result['name']}", result["files"], destination / result["name"], result.get("archive"))
            summaries.append(result["summary"])
            (destination / "improvement_results.json").write_text(json.dumps(summaries, indent=2)+"\n")
            if result['summary'].get('protocol') == 'walkforward':
                print(f"Downloaded {len(summaries)}/{len(jobs)}: {result['name']} fixed-budget past-only walk-forward", flush=True)
            else:
                target = result['summary'].get('selection_target', 'q')
                cutoff = result['summary'].get('selection_top_k', search_top_k)
                print(f"Downloaded {len(summaries)}/{len(jobs)}: {result['name']} "
                      f"epoch={result['summary']['best_epoch']} {target} NDCG@{cutoff}={result['summary']['best_selection_score']:.6f}", flush=True)
        print("Downloaded improvement experiments to", destination)
        return
    if finetune_from:
        source_dir = Path(finetune_from).resolve()
        selection = json.loads((source_dir / "selection.json").read_text())
        window_plan = json.loads((source_dir / "sweep_plan.json").read_text())
        checkpoint = source_dir / selection["selected_trial"] / "backbone_pretrained.pt"
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        experiment = json.loads((ROOT / EXPERIMENTS["pretrain"]).read_text())
        group_id = "us47-finetune-"+suffix
        destination /= group_id
        destination.mkdir(parents=True, exist_ok=False)
        jobs = []
        for head in ("all", "return"):
            for factor in (1, 10):
                training = {key: experiment["training"][key]/factor
                            for key in ("learning_rate", "encoder_learning_rate")}
                jobs.append({"name": f"{head}_lr_div{factor}", "branch_mode": "parallel", "head_mode": head,
                             "horizon": selection["horizon"], "lookback": selection["lookback"],
                             "initialize_from": f"{source_dir.name}/{selection['selected_trial']}/backbone_pretrained.pt",
                             "training_overrides": training})
        plan = {"source_sweep": source_dir.name, "selected_window": selection,
                "signal_dates": window_plan["signal_dates"], "source_checkpoint_sha256": checkpoint_hash,
                "source_revision": revision, "seed": experiment["seed"], "max_epochs": epochs,
                "jobs": jobs, "checkpoint_selection_includes_initial": True, "test_evaluated": False}
        (destination / "finetune_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        arguments = [(group_id, job, plan["signal_dates"], epochs, revision, source_hashes) for job in jobs]
        summaries = []
        for result in train_ablation.starmap(arguments, order_outputs=False):
            _download(f"{group_id}/{result['name']}", result["files"], destination / result["name"], result.get("archive"))
            summaries.append(result["summary"])
            (destination / "finetune_results.json").write_text(json.dumps(summaries, indent=2)+"\n")
            print(f"Downloaded {len(summaries)}/{len(jobs)}: {result['name']} "
                  f"epoch={result['summary']['best_epoch']} IC={result['summary']['best_selection_score']:.6f}", flush=True)
        print("Downloaded all fine-tuning diagnostics to", destination)
        return
    if ablation_from:
        source_dir = Path(ablation_from).resolve()
        selection = json.loads((source_dir / "selection.json").read_text())
        window_plan = json.loads((source_dir / "sweep_plan.json").read_text())
        group_id = "us47-ablations-"+suffix
        destination /= group_id
        destination.mkdir(parents=True, exist_ok=False)
        horizon, lookback = selection["horizon"], selection["lookback"]
        winner = selection["selected_trial"]
        base = json.loads((source_dir / winner / "summary.json").read_text())
        reuse_baseline = base.get("checkpoint_selection_includes_initial", False)
        summaries = []
        if reuse_baseline:
            shutil.copytree(source_dir / winner, destination / "parallel_all")
            summaries.append({**base, "branch_mode": "parallel", "head_mode": "all", "ranking_mode": "fusion"})
        plan = {"source_sweep": source_dir.name, "selected_window": selection,
                "signal_dates": window_plan["signal_dates"], "seed": 42, "max_epochs": epochs,
                "branch_modes": ["parallel", "gru", "transformer"],
                "head_modes": ["all", "return", "volatility", "ltr"],
                "checkpoint_selection_includes_initial": True, "baseline_reused": reuse_baseline,
                "test_evaluated": False,
                "policies": {"all": "q/LTR rank fusion at w=0.5", "return": "higher predicted return first",
                             "volatility": "lower predicted volatility first", "ltr": "higher LTR score first"}}
        (destination / "ablation_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        sources = {"parallel": f"{source_dir.name}/{winner}/backbone_pretrained.pt"}

        def run_stage(jobs):
            arguments = [(group_id, job, plan["signal_dates"], epochs, revision, source_hashes) for job in jobs]
            for result in train_ablation.starmap(arguments, order_outputs=False):
                _download(f"{group_id}/{result['name']}", result["files"], destination / result["name"], result.get("archive"))
                summaries.append(result["summary"])
                (destination / "ablation_results.json").write_text(json.dumps(summaries, indent=2)+"\n")
                print(f"Downloaded {len(summaries)}/12: {result['name']} "
                      f"score={result['summary'].get('best_selection_score', result['summary']['best_validation_ndcg']):.6f}", flush=True)

        baseline_jobs = [] if reuse_baseline else [{"branch_mode": "parallel", "head_mode": "all",
            "horizon": horizon, "lookback": lookback, "initialize_from": sources["parallel"]}]
        run_stage(baseline_jobs + [{"branch_mode": branch, "head_mode": "all", "horizon": horizon, "lookback": lookback}
                                  for branch in ("gru", "transformer")])
        sources.update({branch: f"{group_id}/{branch}_all/backbone_pretrained.pt" for branch in ("gru", "transformer")})
        run_stage([{"branch_mode": branch, "head_mode": head, "horizon": horizon, "lookback": lookback,
                    "initialize_from": sources[branch]}
                   for branch in plan["branch_modes"] for head in ("return", "volatility", "ltr")])
        print("Downloaded all ablation checkpoints and artifacts to", destination)
        return
    if sweep:
        sys.path.insert(0, str(ROOT / "src"))
        from stock_ranking.training.sweep import plan_window_sweep

        sweep_id = "us47-windows-"+suffix
        destination /= sweep_id
        destination.mkdir(parents=True, exist_ok=False)
        plan = plan_window_sweep(ROOT / SWEEP_CONFIG)
        if reuse_sweep:
            reused = Path(reuse_sweep).resolve()
            original_plan = json.loads((reused / "sweep_plan.json").read_text())
            if original_plan["signal_dates"] != plan["signal_dates"]:
                raise ValueError("Pretrained reuse requires identical matched cohorts")
            for job in plan["jobs"]:
                name = f"h{job['horizon']:02d}_l{job['lookback']:03d}"
                if not (reused / name / "backbone_pretrained.pt").is_file():
                    raise ValueError(f"Missing pretrained checkpoint: {name}")
                job["initialize_from"] = f"{reused.name}/{name}/backbone_pretrained.pt"
            plan["reused_pretraining_sweep"] = reused.name
        plan["source_revision"] = revision
        plan["max_epochs_override"] = epochs
        (destination / "sweep_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        print("Matched query counts:", {k: len(v) for k, v in plan["signal_dates"].items()}, flush=True)
        arguments = [(sweep_id, job, plan["signal_dates"], epochs, revision, source_hashes) for job in plan["jobs"]]
        summaries = []
        for result in train_window.starmap(arguments, order_outputs=False):
            _download(f"{sweep_id}/{result['name']}", result["files"], destination / result["name"], result.get("archive"))
            summaries.append(result["summary"])
            (destination / "sweep_results.json").write_text(json.dumps(summaries, indent=2)+"\n")
            print(f"Downloaded {len(summaries)}/{len(arguments)}: {result['name']} "
                  f"score={result['summary'].get('best_selection_score', result['summary']['best_validation_ndcg']):.6f}", flush=True)
        print("Downloaded all sweep checkpoints and artifacts to", destination)
        return
    run_id = f"us47-{variant}-"+suffix
    result = train.remote(run_id, epochs, revision, source_hashes, variant)
    destination /= run_id
    _download(run_id, result["files"], destination, result.get("archive"))
    print(json.dumps(result["summary"], indent=2))
    print("Downloaded run artifacts to", destination)
