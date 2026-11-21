"""Run: .venv/bin/python -m modal run scripts/train_modal.py --variant deep --epochs 20"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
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
    *EXPERIMENTS.values(), "configs/data/us_47_h5.json",
    "data/processed/features/US_features.parquet",
    "data/processed/features/feature_manifest.json", "data/interim/US_cleaned.parquet",
):
    image = image.add_local_file(ROOT / relative, str(REMOTE / relative))

app = modal.App("stock-ranking-backbone-pilot", image=image)


@app.function(gpu="T4", cpu=2, memory=4096, timeout=1200, volumes={str(RUNS): volume})
def train(run_id: str, epochs: int, source_revision: str, source_hashes: dict, variant: str):
    experiment = EXPERIMENTS[variant]
    for relative, expected in source_hashes.items():
        content = (REMOTE / relative).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Uploaded source mismatch: {relative}, bytes={len(content)}, sha256={actual}")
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


@app.local_entrypoint()
def main(epochs: int = 20, output_dir: str = "artifacts/modal", variant: str = "pilot"):
    if not 1 <= epochs <= 50:
        raise ValueError("epochs must be between 1 and 50")
    if variant not in EXPERIMENTS:
        raise ValueError(f"variant must be one of {tuple(EXPERIMENTS)}")
    run_id = f"us47-{variant}-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / "src/stock_ranking").rglob("*.py")}
    for relative in (*EXPERIMENTS.values(), "configs/data/us_47_h5.json"):
        source_hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    result = train.remote(run_id, epochs, revision, source_hashes, variant)
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = ROOT / destination
    destination = destination / run_id
    destination.mkdir(parents=True, exist_ok=False)
    for filename in result["files"]:
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid artifact path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in volume.read_file(f"{run_id}/{filename}"):
                stream.write(chunk)
    print(json.dumps(result["summary"], indent=2))
    print("Downloaded run artifacts to", destination)
