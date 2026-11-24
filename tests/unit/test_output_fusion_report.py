import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def load_fuser(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("compare_output_fusion", scripts / "compare_output_fusion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fuse_prediction_frames


def test_output_fusion_joins_by_date_and_ticker_instead_of_prediction_row_position(monkeypatch):
    temporal = pd.DataFrame({"signal_date": ["2023-01-03"]*3, "ticker": ["A", "B", "C"],
                             "risk_adjusted_score": [3., 2., 1.]})
    ranking = pd.DataFrame({"signal_date": ["2023-01-03"]*3, "ticker": ["C", "A", "B"],
                            "ltr_score": [3., 2., 1.]})
    fuse = load_fuser(monkeypatch)
    assert fuse(temporal, ranking, 1.).ticker.tolist() == ["A", "B", "C"]
    assert fuse(temporal, ranking, 0.).ticker.tolist() == ["C", "A", "B"]
    with pytest.raises(ValueError, match="exactly the same"):
        fuse(temporal, ranking.iloc[:-1], .5)
