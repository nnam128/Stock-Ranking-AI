from copy import deepcopy
from pathlib import Path

from stock_ranking.training import TrainingConfig
from stock_ranking.training.improvement import improvement_jobs, replication_jobs


def test_search_uses_one_window_top_five_and_valid_adaptation_settings():
    config = Path(__file__).resolve().parents[2] / "configs/experiments/us47_improvement_search.json"
    jobs = improvement_jobs(config, source_sweep="saved_sweep", selected_window={
        "selected_trial": "h20_l020", "horizon": 20, "lookback": 20})
    assert len(jobs) == len({job["name"] for job in jobs}) == 14
    for job in jobs:
        assert job["dataset_overrides"]["top_k"] == 5
        assert job["selection_metric_override"] == "ndcg"
        assert job["horizon"] == job["lookback"] == 20
        TrainingConfig(max_epochs=20, **job["training_overrides"])
        if "scratch" in job["name"]:
            assert not job["use_pretraining"] and "initialize_from" not in job
    original = deepcopy(jobs)
    replicas = replication_jobs(jobs, ["return_warm5", "small_return_scratch"], [42, 7, 99])
    assert {job["seed_override"] for job in replicas} == {42, 7, 99}
    assert len({job["name"] for job in replicas}) == 6
    assert all(job["initialization_scope"] == "encoders" for job in replicas if job.get("initialize_from"))
    replicas[0]["training_overrides"]["learning_rate"] = 9
    assert jobs == original
