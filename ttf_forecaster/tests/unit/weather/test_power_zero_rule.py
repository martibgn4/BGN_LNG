"""D-058: an exact-zero German wind/solar daily value is a vendor placeholder and becomes NaN (never 0)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ttf_forecaster.features.power import apply_zero_as_missing_rule
from ttf_forecaster.settings import load_config

RULE = load_config("sources/power")["features"]["quality_rules"]["zero_as_missing"]


def _obs(sid: str, values: list[float]) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({"series_id": [sid] * n, "value": values, "quality_flag": ["ok"] * n,
                         "event_time": pd.date_range("2026-10-15", periods=n, freq="D", tz="UTC")})


def test_zero_wind_and_solar_rows_become_nan_and_others_are_untouched() -> None:
    obs = pd.concat([_obs("power.de.wind_onshore_fc_mw", [5000.0, 0.0]),
                     _obs("power.de.solar_fc_tennet_mw", [0.0, 300.0]),
                     _obs("power.de.wind_total_gen_mw", [0.0, 1.0]),
                     _obs("power.de.gen_gas_mw", [0.0, 2.0])], ignore_index=True)
    out, removed = apply_zero_as_missing_rule(obs, RULE)
    assert removed == {"power.de.solar_fc_tennet_mw": 1, "power.de.wind_onshore_fc_mw": 1,
                       "power.de.wind_total_gen_mw": 1}
    gas = out[out["series_id"] == "power.de.gen_gas_mw"]["value"].tolist()
    assert gas == [0.0, 2.0]  # out of scope: a zero gas generation day is possible
    zeros = out[out["quality_flag"] == "missing_input"]
    assert len(zeros) == 3 and zeros["value"].isna().all()
    assert np.isclose(out["value"].dropna().sum(), 5000.0 + 300.0 + 1.0 + 2.0)
