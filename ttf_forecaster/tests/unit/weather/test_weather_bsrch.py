"""BSRCH COMDTY:WEATHER parsing (D-077) on SYNTHETIC frames shaped like the live result: local days, leads, fields."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from ttf_forecaster.data import weather_bql as wb
from ttf_forecaster.data import weather_bsrch as ws


def _raw(first_local: str, n: int, offset: str = "+03:00") -> pd.DataFrame:
    days = pd.date_range(first_local, periods=n, freq="D")
    return pd.DataFrame({
        "Reported Time": (days - pd.Timedelta(hours=3)).tz_localize("UTC"),
        "Location Time": [f"{d:%Y-%m-%d}T00:00:00{offset}" for d in days],
        "Heating Degree Days (�C)": [None] + [8.0 + i for i in range(n - 1)],
        "Cooling Degree Days (�C)": 0.0, "Temperature (�C)": 9.5, "Wind Speed (m/s)": 4.0,
        "Solar Radiation (W/m�)": 50.0})


def test_forecast_rows_follow_the_bql_convention_on_local_days() -> None:
    raw = _raw("2026-10-22", 15)  # EEE on UTC+3: reported 21:00 UTC the day before, local day = the run day
    f = ws.forecast_frame(raw, "EEE", date(2026, 10, 22), "ECMWF", "ENSEMBLE_MEAN", "mean", pd.Timestamp("2026-10-26", tz="UTC"))
    hdd = f.loc[f["series_id"] == "weather.eeu.hdd18_degc_day"].sort_values("valid_time")
    assert hdd["valid_time"].iloc[0] == pd.Timestamp("2026-10-22", tz="UTC")       # lead 0 = the run day (local)
    assert hdd["lead_hours"].tolist() == [24.0 * i for i in range(15)]
    assert hdd["value"].iloc[1] == 8.0 and pd.isna(hdd["value"].iloc[0])            # HDD null on the analysis day
    assert (hdd["issue_time"] == pd.Timestamp("2026-10-22", tz="UTC")).all()
    assert (hdd["publication_time"] == pd.Timestamp("2026-10-22", tz="UTC") + pd.Timedelta(hours=wb.PUBLICATION_HOUR_UTC)).all()
    assert set(f["series_id"].str.split(".").str[2]) == {"hdd18_degc_day", "cdd18_degc_day", "t2m_mean_degc",
                                                         "wind_speed_m_s", "solar_rad_w_m2"}
    assert (f["model"] == "ECMWF_ENSEMBLE_MEAN").all() and (f["source"] == ws.SOURCE).all()


def test_fahrenheit_degree_days_are_not_taken_for_celsius() -> None:
    raw = _raw("2026-10-22", 3, "+01:00").rename(columns={"Heating Degree Days (�C)": "Heating Degree Days (�F)"})
    f = ws.forecast_frame(raw, "DE", date(2026, 10, 22), "GFS", "DETERMINISTIC", "det", pd.Timestamp("2026-10-26", tz="UTC"))
    assert "weather.de.hdd18_degc_day" not in set(f["series_id"])


def test_observations_use_the_local_day_and_next_day_publication() -> None:
    raw = _raw("2026-10-20", 3, "+02:00").drop(columns=["Solar Radiation (W/m�)"])
    o = ws.observation_frame(raw, "NWE", pd.Timestamp("2026-10-26", tz="UTC"))
    h = o.loc[o["series_id"] == "weather.nwe.hdd18_obs_degc_day"].sort_values("event_time")
    assert h["event_time"].dt.date.tolist() == [date(2026, 10, 20), date(2026, 10, 21), date(2026, 10, 22)]
    assert h["publication_time"].iloc[0] == pd.Timestamp("2026-10-20", tz="UTC") + pd.Timedelta(
        days=wb.OBS_PUBLICATION_DAYS, hours=wb.OBS_PUBLICATION_HOUR_UTC)


def test_missing_location_time_is_refused() -> None:
    with pytest.raises(ValueError, match="Location Time"):
        ws.forecast_frame(_raw("2026-10-22", 3).drop(columns=["Location Time"]), "DE", date(2026, 10, 22), "ECMWF",
                          "ENSEMBLE_MEAN", "mean", pd.Timestamp("2026-10-26", tz="UTC"))
