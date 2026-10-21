"""H6 (D-062): Holm adjustment used by the regime-conditional evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.pipelines.real_regimes import holm


def test_holm_matches_the_step_down_definition_and_skips_nan() -> None:
    p = pd.Series([0.01, 0.04, np.nan, 0.03, 0.20])
    adj = holm(p)
    # sorted 0.01, 0.03, 0.04, 0.20 with m = 4 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert adj.tolist()[:2] == pytest.approx([0.04, 0.09]) and np.isnan(adj.iloc[2])
    assert adj.iloc[3] == pytest.approx(0.09) and adj.iloc[4] == pytest.approx(0.20)
    assert (adj.dropna() >= p.dropna()).all()
