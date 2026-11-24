import json

from stock_ranking.training.run_artifacts import recover_experiment_output


def test_completed_remote_retry_reuses_summary_without_mutating_weights(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    (path / "summary.json").write_text(json.dumps({"best_epoch": 4}))
    (path / "best.pt").write_bytes(b"completed weights")
    summary, backup = recover_experiment_output(path)
    assert summary == {"best_epoch": 4} and backup is None
    assert (path / "best.pt").read_bytes() == b"completed weights"


def test_incomplete_remote_retry_keeps_partial_checkpoint_in_a_backup(tmp_path):
    path = tmp_path / "run"
    path.mkdir()
    (path / "best.pt").write_bytes(b"partial weights")
    summary, backup = recover_experiment_output(path)
    assert summary is None and not path.exists()
    assert (backup / "best.pt").read_bytes() == b"partial weights"
    assert recover_experiment_output(path) == (None, None)
