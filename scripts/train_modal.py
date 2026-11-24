"""Run: .venv/bin/python -m modal run scripts/train_modal.py --variant deep --epochs 20"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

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
    *EXPERIMENTS.values(), SWEEP_CONFIG, "configs/data/us_47_h5.json",
    "data/processed/features/US_features.parquet",
    "data/processed/features/feature_manifest.json", "data/interim/US_cleaned.parquet",
):
    image = image.add_local_file(ROOT / relative, str(REMOTE / relative))

app = modal.App("stock-ranking-backbone-pilot", image=image)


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
    files = [str(path.relative_to(RUNS / run_id)) for path in (RUNS / run_id).rglob("*") if path.is_file()]
    return {"summary": summary, "files": sorted(files)}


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
                                 signal_dates=signal_dates)
    finally:
        volume.commit()
    files = [str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()]
    return {"name": name, "summary": summary, "files": sorted(files)}


def _download(remote_prefix, filenames, destination):
    destination.mkdir(parents=True, exist_ok=False)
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
def main(epochs: int = 20, output_dir: str = "artifacts/modal", variant: str = "pilot", sweep: bool = False):
    if not 1 <= epochs <= 50:
        raise ValueError("epochs must be between 1 and 50")
    if variant not in EXPERIMENTS:
        raise ValueError(f"variant must be one of {tuple(EXPERIMENTS)}")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / "src/stock_ranking").rglob("*.py")}
    for relative in (*EXPERIMENTS.values(), SWEEP_CONFIG, "configs/data/us_47_h5.json"):
        source_hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = ROOT / destination
    if sweep:
        sys.path.insert(0, str(ROOT / "src"))
        from stock_ranking.training.sweep import plan_window_sweep

        sweep_id = "us47-windows-"+suffix
        destination /= sweep_id
        destination.mkdir(parents=True, exist_ok=False)
        plan = plan_window_sweep(ROOT / SWEEP_CONFIG)
        plan["source_revision"] = revision
        plan["max_epochs_override"] = epochs
        (destination / "sweep_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
        print("Matched query counts:", {k: len(v) for k, v in plan["signal_dates"].items()}, flush=True)
        arguments = [(sweep_id, job, plan["signal_dates"], epochs, revision, source_hashes) for job in plan["jobs"]]
        summaries = []
        for result in train_window.starmap(arguments, order_outputs=False):
            _download(f"{sweep_id}/{result['name']}", result["files"], destination / result["name"])
            summaries.append(result["summary"])
            (destination / "sweep_results.json").write_text(json.dumps(summaries, indent=2)+"\n")
            print(f"Downloaded {len(summaries)}/{len(arguments)}: {result['name']} "
                  f"NDCG={result['summary']['best_validation_ndcg']:.6f}", flush=True)
        print("Downloaded all sweep checkpoints and artifacts to", destination)
        return
    run_id = f"us47-{variant}-"+suffix
    result = train.remote(run_id, epochs, revision, source_hashes, variant)
    destination /= run_id
    _download(run_id, result["files"], destination)
    print(json.dumps(result["summary"], indent=2))
    print("Downloaded run artifacts to", destination)
