import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


def load_packager():
    path = Path(__file__).resolve().parents[2] / "scripts/package_best_ranking_checkpoint.py"
    spec = importlib.util.spec_from_file_location("report_checkpoint_packager", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.package


def make_run(path, date="2023-01-03"):
    trial = path / "candidate"
    (trial / "data").mkdir(parents=True)
    (path / "improvement_plan.json").write_text(json.dumps({"stage": "replication",
        "signal_dates": {"validation": [date]}, "jobs": [{"name": "candidate", "horizon": 20, "lookback": 20}]}))
    metrics = dict(trial="candidate", ndcg_at_10=.65, ndcg_at_5=.6, epoch=2, ic_at_10=.1,
                   rank_ic=.05, checkpoint="candidate/best_finetuned.pt", ndcg10_minus_random=.04,
                   ndcg10_minus_random_ci_low=-.01, ndcg10_minus_random_ci_high=.09)
    pd.DataFrame([{**metrics, "stage": "selected", "epoch": 0, "ndcg_at_10": .9},
                  {**metrics, "stage": "trained"}]).to_csv(path / "improvement_comparison.csv", index=False)
    (trial / "best_finetuned.pt").write_bytes(b"trained checkpoint")
    for filename in ("experiment.json", "summary.json"):
        (trial / filename).write_text("{}")
    for filename in ("config.json", "feature_schema.json", "input_transforms.json", "target_transforms.json",
                     "inference_config.json", "manifest.json", "splits.json"):
        (trial / "data" / filename).write_text("{}")
    return path


def test_report_maximum_excludes_epoch_zero_and_other_validation_years(tmp_path):
    run = make_run(tmp_path / "run")
    fold = tmp_path / "different_year"
    fold.mkdir()
    (fold / "improvement_plan.json").write_text('{"stage": "temporal_validation"}')
    output = tmp_path / "selected"
    result = load_packager()(output, [run, fold])
    assert result["ndcg_at_10"] == .65
    assert result["epoch"] == 2
    assert (output / "best.pt").read_bytes() == b"trained checkpoint"
    assert output.with_suffix(".zip").is_file()


def test_report_rejects_maximizing_over_unmatched_validation_dates(tmp_path):
    first = make_run(tmp_path / "first")
    second = make_run(tmp_path / "second", "2023-01-04")
    with pytest.raises(ValueError, match="different validation dates"):
        load_packager()(tmp_path / "selected", [first, second])
