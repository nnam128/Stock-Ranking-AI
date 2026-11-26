"""Package the highest available trained NDCG@10 checkpoint on matched validation dates."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd


def package(output, directories):
    tables, dates = [], None
    for directory in directories:
        plan = json.loads((directory / "improvement_plan.json").read_text())
        if plan["stage"] == "temporal_validation":
            continue  # Different validation years are reported separately.
        splits = plan["signal_dates"] or json.loads((directory / plan["jobs"][0]["name"] / "data/splits.json").read_text())
        current_dates = splits["validation"]
        if isinstance(current_dates, dict):
            current_dates = current_dates["signal_dates"]
        if dates is not None and dates != current_dates:
            raise ValueError("Do not maximize across different validation dates")
        dates = current_dates
        table = pd.read_csv(directory / "improvement_comparison.csv")
        table = table.loc[table.stage.eq("trained")].copy()
        templates = {job["name"]: job for job in plan["jobs"]}
        for key in ("horizon", "lookback"):
            if key not in table:
                table[key] = table.trial.map(lambda name: templates[name][key])
        table["directory"] = str(directory)
        table["evaluation_reference_trial"] = plan.get("evaluation_reference_trial", "")
        tables.append(table)
    catalog = pd.concat(tables, ignore_index=True).sort_values(
        ["ndcg_at_10", "ndcg_at_5", "trial"], ascending=[False, False, True])
    best = catalog.iloc[0]
    if best.epoch < 1:
        raise ValueError("Selected report checkpoint must have trained task heads")
    source = Path(best.directory) / best.trial
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "best_finetuned.pt", output / "best.pt")
    for filename in ("experiment.json", "summary.json"):
        shutil.copy2(source / filename, output / filename)
    (output / "data").mkdir()
    for filename in ("config.json", "feature_schema.json", "input_transforms.json", "target_transforms.json",
                     "inference_config.json", "manifest.json", "splits.json"):
        shutil.copy2(source / "data" / filename, output / "data" / filename)
    evaluation_floor = None
    if best.evaluation_reference_trial:
        reference = Path(best.directory).parent / best.evaluation_reference_trial
        reference_config = reference / "data/inference_config.json"
        shutil.copy2(reference_config, output / "data/evaluation_reference_inference_config.json")
        evaluation_floor = json.loads(reference_config.read_text())["volatility_floor"]
    checkpoint_hash = hashlib.sha256((output / "best.pt").read_bytes()).hexdigest()
    manifest = {"criterion": "Highest measured trained-checkpoint validation NDCG@10 among supplied matched-date runs",
                "source_trial": str(source), "checkpoint_sha256": checkpoint_hash,
                "evaluation_reference_trial": best.evaluation_reference_trial,
                "evaluation_volatility_floor": evaluation_floor,
                "epoch": int(best.epoch), "horizon": int(best.horizon), "lookback": int(best.lookback),
                "ndcg_at_10": float(best.ndcg_at_10), "ndcg_at_5": float(best.ndcg_at_5),
                "native_selection_ndcg": float(best.native_selection_ndcg) if "native_selection_ndcg" in best and pd.notna(best.native_selection_ndcg) else None,
                "ic_at_10": float(best.ic_at_10), "rank_ic": float(best.rank_ic),
                "ndcg10_minus_random": float(best.ndcg10_minus_random),
                "ndcg10_random_delta_ci_95": [float(best.ndcg10_minus_random_ci_low), float(best.ndcg10_minus_random_ci_high)],
                "validation_dates": len(dates), "first_date": dates[0], "last_date": dates[-1],
                "test_evaluated": False, "initial_epoch_zero_excluded": True,
                "scope": "Exploratory validation maximum after model/epoch search; not an unbiased test estimate",
                "historical_summaries": "summary.json records the source experiment; selection_manifest.json identifies the packaged trained weights"}
    (output / "selection_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    catalog.to_csv(output / "matched_validation_catalog.csv", index=False)
    archive_path = output.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.rglob("*")):
            if file.is_file():
                archive.write(file, str(file.relative_to(output)))
    print(json.dumps(manifest, indent=2))
    print("Bundle:", archive_path)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    package(args.output.resolve(), [directory.resolve() for directory in args.directories])
