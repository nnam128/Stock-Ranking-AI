"""Plan horizon/lookback experiments on identical supervised date cohorts."""

import json
from pathlib import Path

from stock_ranking.data import load_ranking_data


def plan_window_sweep(config_path):
    path = Path(config_path).resolve()
    root = next(p for p in path.parents if (p / "pyproject.toml").is_file())
    config = json.loads(path.read_text())
    base = json.loads((root / config["base_experiment"]).read_text())
    if config["seed"] != base["seed"]:
        raise ValueError("Sweep and base experiment must use the same seed")
    for field in ("horizons", "lookbacks"):
        values = config[field]
        minimum = 2 if field == "horizons" else 1
        if not values or len(set(values)) != len(values) or any(type(x) is not int or x < minimum for x in values):
            raise ValueError(f"Invalid {field}")
    if config["matched_splits"] != ["train", "validation"]:
        raise ValueError("Match train/validation; test and reserve must remain untouched")
    common = None
    jobs = []
    for horizon in config["horizons"]:
        for lookback in config["lookbacks"]:
            data = load_ranking_data(root / base["data_config"],
                                     dataset_overrides={"horizon": horizon, "lookback": lookback})
            dates = {name: set(data.datasets[name].signal_dates.strftime("%Y-%m-%d"))
                     for name in config["matched_splits"]}
            common = dates if common is None else {name: common[name] & dates[name] for name in dates}
            jobs.append({"horizon": horizon, "lookback": lookback,
                         "original_queries": {name: len(values) for name, values in dates.items()}})
    if any(not values for values in common.values()):
        raise ValueError("No common train or validation dates survive across all windows")
    return {"config": config, "signal_dates": {name: sorted(values) for name, values in common.items()},
            "jobs": jobs, "test_evaluated": False,
            "selection_policy": config.get("selection_metric", "best_finetuned_validation_ndcg_at_10")+
                                " on matched dates; one fixed seed"}
