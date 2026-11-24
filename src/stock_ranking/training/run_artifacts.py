"""Preserve run artifacts when a remote worker is retried."""

import json
from pathlib import Path
import uuid


def recover_experiment_output(path):
    """Reuse completed output; archive incomplete output before a fresh attempt.

    This does not resume optimizer/RNG state and never deletes partial weights.
    Call only for a retry of the same named experiment, after its worker stopped.
    """
    path = Path(path)
    summary = path / "summary.json"
    if summary.is_file():
        return json.loads(summary.read_text()), None
    if not path.exists():
        return None, None
    backup = path.with_name(path.name+"-incomplete-"+uuid.uuid4().hex[:8])
    path.rename(backup)
    return None, backup
