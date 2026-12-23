"""Bloomberg weather through BSRCH ``COMDTY:WEATHER`` (provider WSI), straight from Python, no Excel (user request
2026-10-26, from the user's Bloomberg_WeatherData_EFOR workbook).

Same data as the BQL ``weather()`` route (``weather_bql``): checked 2026-10-26 on the ECMWF ensemble-mean run of 2026-10-22,
HDD for DE, NWE, CEE, SEE and EEE identical to the stored BQL values on every common day (max abs diff 0.0, EEE once local
times are used), and DE observed HDD identical for 2026-10-05..18. So the rows reuse the BQL series ids, model labels,
issue-time convention and publication rules, and differ only in ``source``.

Request: ``location`` (country code or region code), ``model`` (ECMWF / GFS / ACTUALS), ``type`` (ENSEMBLE_MEAN,
DETERMINISTIC, ENSEMBLE_MIN/MAX/MEDIAN), ``publication_date`` = the run (always explicit: without it the newest, possibly
incomplete run is returned), ``frequency=DAILY``, ``location_time=true`` (the day is the location's local date, which matters
for EEE on UTC+2/3). Archive: runs back to at least 2025-06 (2024-01 returned nothing).
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from ttf_forecaster.data import weather_bql as wb
from ttf_forecaster.data.base import FORECAST_SCHEMA, OBSERVATION_SCHEMA, PitGrade, validate_frame

SOURCE = "bloomberg_bsrch_weather"
DOMAIN = "COMDTY:WEATHER"
# BSRCH location code -> (internal key, geography): the BQL locations of weather_bql.LOCATIONS.
LOCATIONS: dict[str, tuple[str, str]] = {
    "DE": ("de", "DE"), "NL": ("nl", "NL"), "FR": ("fr", "FR"), "GB": ("gb", "GB"), "IT": ("it", "IT"),
    "BE": ("be", "BE"), "AT": ("at", "AT"), "PL": ("pl", "PL"),
    "NWE": ("nwe", "NWE"), "CEE": ("cen", "CEN"), "EEE": ("eeu", "EEU"), "SEE": ("seu", "SEU"),
}
# BSRCH column header prefix -> BQL field name (headers carry a degree sign whose encoding varies, so match by prefix).
COLUMNS = {"Heating Degree Days": "HDD_18C", "Cooling Degree Days": "CDD_18C", "Temperature": "TEMPERATURE",
           "Wind Speed": "WIND_SPEED", "Solar Radiation": "SOLAR_RADIATION"}
Runner = Callable[[str, dict[str, str]], pd.DataFrame]


def _field_of(col: str) -> str | None:
    for prefix, field in COLUMNS.items():
        if col.startswith(prefix) and not (field == "HDD_18C" and "F)" in col) and not (field == "CDD_18C" and "F)" in col):
            return field
    return None


def _local_days(raw: pd.DataFrame) -> pd.Series:
    if "Location Time" not in raw.columns:
        raise ValueError(f"BSRCH result lacks 'Location Time' (request location_time=true): {list(raw.columns)}")
    return pd.to_datetime(raw["Location Time"].astype(str).str[:10])


def forecast_options(location: str, run: date, est_source: str, model_type: str,
                     fields: tuple[str, ...] = wb.FORECAST_FIELDS) -> dict[str, str]:
    return {"provider": "wsi", "location": location, "model": est_source, "type": model_type, "frequency": "DAILY",
            "publication_date": f"{run:%Y-%m-%d}T00:00:00", "location_time": "true", "fields": "|".join(fields)}


def actual_options(location: str, start: date, end: date) -> dict[str, str]:
    return {"provider": "wsi", "location": location, "model": "ACTUALS", "frequency": "DAILY",
            "target_start_date": f"{start:%Y-%m-%d}", "target_end_date": f"{end:%Y-%m-%d}", "location_time": "true",
            "fields": "|".join(wb.OBSERVED_FIELDS)}


def forecast_frame(raw: pd.DataFrame, location: str, run: date, est_source: str, model_type: str, member: str,
                   ingestion_time: pd.Timestamp) -> pd.DataFrame:
    """FORECAST_SCHEMA rows in the BQL convention: issue = run 00:00 UTC, valid = local day (00:00 UTC stamp),
    lead = days after the run, publication = issue + ``weather_bql.PUBLICATION_HOUR_UTC``."""
    key, geo = LOCATIONS[location]
    days = _local_days(raw)
    issue = pd.Timestamp(run, tz="UTC")
    valid = pd.DatetimeIndex(days).tz_localize("UTC")
    leads = ((valid - issue).days).to_numpy()
    keep = leads >= 0
    rows = []
    for col in raw.columns:
        field = _field_of(str(col))
        if field is None or field not in wb.FORECAST_FIELDS:
            continue
        n = int(keep.sum())
        rows.append(pd.DataFrame({
            "series_id": [wb.series_id(key, field, observed=False)] * n,
            "issue_time": [issue] * n, "valid_time": valid[keep], "lead_hours": leads[keep] * 24.0,
            "model": [f"{est_source}_{model_type}"] * n, "member": [member] * n,
            "value": pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)[keep],
            "geography": [geo] * n, "publication_time": [issue + pd.Timedelta(hours=wb.PUBLICATION_HOUR_UTC)] * n,
            "ingestion_time": [ingestion_time] * n, "revision": np.zeros(n, dtype="int64"),
            "unit": [wb.FIELDS[field][1]] * n, "source": [SOURCE] * n, "quality_flag": ["ok"] * n,
            "entitlement": [wb.ENTITLEMENT] * n, "pit_grade": [PitGrade.A.value] * n,
            "publication_time_estimated": [True] * n, "source_timezone": ["UTC"] * n}))
    if not rows:
        raise ValueError(f"{location} {run} {est_source} {model_type}: no known field in {list(raw.columns)}")
    return validate_frame(pd.concat(rows, ignore_index=True), FORECAST_SCHEMA)


def observation_frame(raw: pd.DataFrame, location: str, ingestion_time: pd.Timestamp) -> pd.DataFrame:
    """OBSERVATION_SCHEMA rows in the BQL convention: event = local observed day (00:00 UTC stamp), published
    ``weather_bql.OBS_PUBLICATION_DAYS`` later at ``OBS_PUBLICATION_HOUR_UTC``."""
    key, geo = LOCATIONS[location]
    events = pd.DatetimeIndex(_local_days(raw)).tz_localize("UTC")
    pub = events + pd.Timedelta(days=wb.OBS_PUBLICATION_DAYS, hours=wb.OBS_PUBLICATION_HOUR_UTC)
    rows = []
    for col in raw.columns:
        field = _field_of(str(col))
        if field is None or field not in wb.OBSERVED_FIELDS:
            continue
        n = len(events)
        rows.append(pd.DataFrame({
            "series_id": [wb.series_id(key, field, observed=True)] * n, "event_time": events,
            "value": pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float), "geography": [geo] * n,
            "publication_time": pub, "ingestion_time": [ingestion_time] * n, "revision": np.zeros(n, dtype="int64"),
            "unit": [wb.FIELDS[field][1]] * n, "source": [SOURCE] * n, "quality_flag": ["ok"] * n,
            "entitlement": [wb.ENTITLEMENT] * n, "pit_grade": [PitGrade.B.value] * n,
            "publication_time_estimated": [True] * n, "source_timezone": ["UTC"] * n}))
    if not rows:
        raise ValueError(f"{location}: no observed field in {list(raw.columns)}")
    return validate_frame(pd.concat(rows, ignore_index=True), OBSERVATION_SCHEMA)
