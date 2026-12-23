"""Model search v2 (D-066): shrinkage factor and shrink rule, and the frozen-file guard."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.pipelines import model_search_v2 as v2


def test_lambda_is_the_clipped_no_intercept_slope_and_shrink_applies_it() -> None:
    f = pd.DataFrame({"prediction": [1.0, 2.0, -1.0], "actual": [0.5, 1.0, -0.5]})
    assert v2._lambda(f, "ret") == pytest.approx(0.5)
    assert v2._lambda(f.assign(actual=-f["actual"]), "ret") == 0.0  # negative slope is clipped
    assert v2._shrink(f, 0.5, "ret")["prediction"].tolist() == [0.5, 1.0, -0.5]
    g = pd.DataFrame({"prediction": [0.4], "har": [0.2], "actual": [0.3]})
    s = v2._shrink(g, 0.5, "vol")["prediction"].iloc[0]
    assert s == pytest.approx(np.exp(np.log(0.2) + 0.5 * (np.log(0.4) - np.log(0.2))))  # geometric pull to HAR


def test_confirm_refuses_a_changed_frozen_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "search" / "v2"
    run.mkdir(parents=True)
    (run / "frozen.json").write_text("{}")
    (run / "frozen.sha256").write_text(hashlib.sha256(b"other").hexdigest())
    monkeypatch.setattr(v2, "_store", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        v2.confirm()
