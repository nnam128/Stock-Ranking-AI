"""Reload downloaded ablations on CPU and reproduce validation before/after fine-tuning."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from stock_ranking.data import InputTransforms, RankingValidationSource, load_ranking_data
from stock_ranking.training import FinalRankingValidator
from stock_ranking.training.checkpoint import load_checkpoint


def audit(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "ablation_plan.json").read_text())
    window = plan["selected_window"]
    data = load_ranking_data(ROOT / "configs/data/us_47_h5.json",
                             dataset_overrides={"horizon": window["horizon"], "lookback": window["lookback"]},
                             signal_dates=plan["signal_dates"])
    records, checkpoint_count = [], 0
    for branch in plan["branch_modes"]:
        source_state = load_checkpoint(directory / f"{branch}_all/backbone_pretrained.pt").model.state_dict()
        for head in plan["head_modes"]:
            name = f"{branch}_{head}"
            trial = directory / name
            summary = json.loads((trial / "summary.json").read_text())
            transforms = InputTransforms.from_dict(json.loads((trial / "data/input_transforms.json").read_text()))
            if transforms != data.input_transforms:
                raise ValueError(f"Input transforms do not reproduce: {name}")
            expected_heads = {"return", "log_volatility", "ranking"} if head == "all" else {
                {"return": "return", "volatility": "log_volatility", "ltr": "ranking"}[head]}
            record = {"trial": name, "checks": {}}
            has_finetuned = (trial / "best_finetuned.pt").is_file()
            files = [("backbone_pretrained.pt", "initial"),
                     ("best_finetuned.pt" if has_finetuned else "best.pt", "trained")]
            if has_finetuned:
                files.append(("best.pt", "selected"))
            for filename, prefix in files:
                checkpoint_count += 1
                checkpoint = load_checkpoint(trial / filename, map_location="cpu")
                model = checkpoint.model
                if prefix == "initial" and head != "all":
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, source_state[key], rtol=0, atol=0)
                if model.branch_mode != branch or set(model.heads) != expected_heads:
                    raise ValueError(f"Ablation modules mismatch: {name}/{filename}")
                if ((model.temporal_encoder is None) != (branch == "transformer")
                        or (model.cross_sectional_encoder is None) != (branch == "gru")):
                    raise ValueError(f"Disabled encoder still present: {name}/{filename}")
                parameters = sum(parameter.numel() for parameter in model.parameters())
                if parameters != summary["parameters"]:
                    raise ValueError(f"Parameter count mismatch: {name}/{filename}")
                # Rebuilding targets on macOS versus Linux can differ at ~1e-16.
                # Inference below always uses the saved checkpoint transforms.
                saved_floats = {**asdict(checkpoint.postprocessor.transforms),
                                **asdict(checkpoint.postprocessor.config)}
                rebuilt_floats = {**asdict(data.target_transforms), **asdict(data.inference_config)}
                if (checkpoint.manifest.feature_schema != data.feature_schema or any(
                        not math.isclose(saved_floats[key], value, rel_tol=1e-12, abs_tol=1e-15)
                        for key, value in rebuilt_floats.items())):
                    raise ValueError(f"Fold artifacts mismatch: {name}/{filename}")
                validation = FinalRankingValidator(data.validation_source(), checkpoint.postprocessor,
                                                    selection_metric="rank_ic").evaluate(model)
                ic_key = ("initial_validation_rank_ic" if prefix == "initial" else
                          "best_finetuned_rank_ic" if prefix == "trained" and has_finetuned else "best_validation_rank_ic")
                ndcg_key = ("initial_validation_ndcg" if prefix == "initial" else
                            "best_finetuned_ndcg" if prefix == "trained" and has_finetuned else "best_validation_ndcg")
                ic_error = abs(validation.rank_ic-summary[ic_key])
                ndcg_error = abs(validation.final_ndcg-summary[ndcg_key])
                # Tiny CPU/GPU forward differences can swap nearly tied stocks;
                # rank metrics are discontinuous. Retain the observed errors.
                if ic_error > 1e-3 or ndcg_error > 1e-3:
                    raise ValueError(f"CPU validation differs from saved GPU results: {name}/{filename}: {validation}")
                record[prefix] = {**asdict(validation), "parameters": parameters,
                                  "heads": sorted(model.heads), "ranking_mode": checkpoint.postprocessor.ranking_mode,
                                  "absolute_ic_error_vs_gpu": ic_error, "absolute_ndcg_error_vs_gpu": ndcg_error,
                                  "sha256": hashlib.sha256((trial / filename).read_bytes()).hexdigest()}
                if prefix == "trained":
                    # In-sample diagnostic only; never used for checkpoint selection.
                    train_source = RankingValidationSource(data.datasets["train"], batch_size=data.config.batch_size)
                    train_result = FinalRankingValidator(train_source, checkpoint.postprocessor,
                                                          selection_metric="rank_ic").evaluate(model)
                    record["in_sample_train"] = asdict(train_result)
            record["checks"] = {"cpu_reload_and_validation": True, "disabled_modules_absent": True,
                                "parameter_count": True, "fold_transforms": True,
                                "shared_initial_weights": True}
            record["finetune_delta_ic"] = record["trained"]["rank_ic"]-record["initial"]["rank_ic"]
            record["checkpoint_selection_includes_initial"] = summary.get("checkpoint_selection_includes_initial", False)
            record["train_validation_ic_gap"] = record["in_sample_train"]["rank_ic"]-record["trained"]["rank_ic"]
            records.append(record)
            print(f"Verified {name}: initial={record['initial']['rank_ic']:+.5f} "
                  f"trained={record['trained']['rank_ic']:+.5f} "
                  f"train={record['in_sample_train']['rank_ic']:+.5f}", flush=True)
    report = {"trials_verified": len(records), "checkpoints_verified": checkpoint_count,
              "scope": "CPU inference on matched validation and in-sample train diagnostics; no training, no test evaluation",
              "epoch_zero_excluded_from_training_selection": all(
                  not record["checkpoint_selection_includes_initial"] for record in records),
              "cpu_gpu_metric_absolute_tolerance": .001,
              "initial_head_weights": "Untrained task heads after encoder-only reconstruction pretraining",
              "finetune_regressions": sum(record["finetune_delta_ic"] < 0 for record in records),
              "trials": records}
    (directory / "checkpoint_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
