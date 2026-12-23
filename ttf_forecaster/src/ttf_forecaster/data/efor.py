"""Bloomberg Energy Forecasts (EFOR<GO>) from BSRCH ``COMDTY:MODEL`` (D-057, verified 2026-10-21).

What the domain returns (measured 2026-10-21, docs/bloomberg_discovery.md section 12):

* one row per reported time (hourly; 15-minute for load), two columns: ``Reported Time (UTC)`` and the value, whose
  header names the quantity and its unit (``Wind Generation (KW)``, ``... (Mean Ensemble)`` for the ensemble mean);
* ``weather_publication_date`` is the weather-model **init** time: an ECMWF 00Z request returns a curve that starts
  at init+7h (GFS init+5h). ECMWF runs at 00/12Z, GFS at 00/06/12/18Z;
* runs are served back about 9.5 days only; an older init returns 0 rows. A re-requested run returned the same
  values, so each run is a genuine vintage;
* exactly the 173 (model, location, provider, weather model, subtype) variants in
  ``configs/sources/bloomberg_efor.yaml`` return rows; every other European location returned 0 rows.

Store layout: FORECAST_SCHEMA rows, ``issue_time`` = init, ``valid_time`` = reported time, ``model`` =
``EFOR_<ECMWF|GFS>``, ``member`` = ``deterministic`` | ``ens_mean``. ``publication_time`` = init + the configured lag
(ASSUMED, ``publication_time_estimated`` = True), grade A. KW is converted to MW. Entries have no ticker, so the
ticker adapter refuses them; only ``LiveEforAdapter`` reads them, under the same authorisation as every live request.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.data.base import FORECAST_SCHEMA, PitGrade, validate_frame
from ttf_forecaster.data.bloomberg import BloombergConfig, check_live_environment
from ttf_forecaster.settings import load_config

SOURCE = "bloomberg_bsrch_efor"
ENTITLEMENT = "licensed_bloomberg"
TIME_COLUMN = "Reported Time (UTC)"
SUBTYPES = ("Deterministic", "Ensemble")
MEMBERS = {"Deterministic": "deterministic", "Ensemble": "ens_mean"}
_UNIT_FACTORS = {("KW", "MW"): 1e-3, ("MW", "MW"): 1.0, ("Mcm/d", "MCM/d"): 1.0, ("GWh", "GWh"): 1.0}


@dataclass(frozen=True)
class Variant:
    """One request: a registered series under one weather model and subtype."""

    series_id: str
    model: str
    location: str
    provider: str
    weather_model: str
    subtype: str


def load_efor_config(config_dir: str | None = None) -> dict[str, Any]:
    """The ``efor`` block and the ``series`` of ``sources/bloomberg_efor.yaml``."""
    return dict(load_config("sources/bloomberg_efor", config_dir))


def variants(cfg: dict[str, Any], *, known_only: bool = True) -> list[Variant]:
    """Every (series, weather model, subtype) variant in the registry. ``known`` entries only by default."""
    out = []
    for sid, entry in (cfg.get("series") or {}).items():
        if known_only and entry.get("status") != "known":
            continue
        e = entry["efor"]
        for v in e["variants"]:
            wm, sub = str(v).split("/")
            if sub not in SUBTYPES:
                raise ValueError(f"{sid}: unknown subtype {sub!r}")
            out.append(Variant(sid, str(e["model"]), str(e["location"]), str(e["provider"]), wm, sub))
    return out


def init_times(now: pd.Timestamp, cfg: dict[str, Any], weather_model: str) -> list[pd.Timestamp]:
    """Init times of ``weather_model`` inside the served window that are published by ``now`` (oldest first)."""
    e = cfg["efor"]
    now = pd.Timestamp(now).tz_convert("UTC")
    lag = pd.Timedelta(hours=float(e["publication_lag_hours"][weather_model]))
    start = (now - pd.Timedelta(days=float(e["lookback_days"]))).floor("D")
    hours = {int(h) for h in e["init_hours"][weather_model]}
    grid = pd.date_range(start, now.floor("h"), freq="h", tz="UTC")
    return [t for t in grid if t.hour in hours and t + lag <= now]


def request_options(v: Variant, init: pd.Timestamp, cfg: dict[str, Any]) -> dict[str, str]:
    """BSRCH overrides for one variant and init, as the user's workbook builds them."""
    e = cfg["efor"]
    opts = {"model": v.model, "location": v.location, "weather_model": v.weather_model, "subtype": v.subtype,
            "provider": v.provider, "weather_publication_date": f"{pd.Timestamp(init):%Y-%m-%dT%H:%M:%S}",
            "tz_name": str(e["tz_name"])}
    if v.subtype == "Ensemble":
        opts["ensemble_type"] = str(e["ensemble_type"])
    return opts


def _value_unit(header: str, v: Variant) -> str:
    """Vendor unit from a value header; checks the subtype label so a deterministic run is never stored as a mean."""
    is_mean = header.endswith("(Mean Ensemble)")
    if is_mean != (v.subtype == "Ensemble"):
        raise ValueError(f"{v.series_id}: header {header!r} does not match subtype {v.subtype}")
    units = re.findall(r"\(([^()]+)\)", header)
    if not units:
        raise ValueError(f"{v.series_id}: no unit in header {header!r}")
    return units[0]


def to_forecast_rows(df: pd.DataFrame, v: Variant, init: pd.Timestamp, cfg: dict[str, Any],
                     request_time: pd.Timestamp) -> pd.DataFrame:
    """FORECAST_SCHEMA rows from one BSRCH result. Raises on an unexpected layout or unit; empty in, empty out."""
    if df is None or df.empty:
        return pd.DataFrame(columns=FORECAST_SCHEMA.names)
    if len(df.columns) != 2 or df.columns[0] != TIME_COLUMN:
        raise ValueError(f"{v.series_id}: unexpected columns {list(df.columns)}")
    e = cfg["efor"]
    m = e["models"][v.model]
    vendor_unit = _value_unit(str(df.columns[1]), v)
    if vendor_unit != m["vendor_unit"]:
        raise ValueError(f"{v.series_id}: vendor unit {vendor_unit!r}, registry says {m['vendor_unit']!r}")
    factor = _UNIT_FACTORS[(vendor_unit, str(m["unit"]))]
    init = pd.Timestamp(init).tz_convert("UTC")
    valid = pd.to_datetime(df[TIME_COLUMN], utc=True)
    if valid.duplicated().any():
        raise ValueError(f"{v.series_id}: duplicate reported times for init {init}")
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float) * factor
    n = len(df)
    pub = init + pd.Timedelta(hours=float(e["publication_lag_hours"][v.weather_model]))
    request_time = pd.Timestamp(request_time).tz_convert("UTC")
    out = pd.DataFrame({
        "series_id": [v.series_id] * n,
        "issue_time": [init] * n,
        "valid_time": valid.to_numpy(),
        "lead_hours": ((valid - init).dt.total_seconds() / 3600.0).to_numpy(),
        "model": [f"EFOR_{v.weather_model}"] * n,
        "member": [MEMBERS[v.subtype]] * n,
        "value": values,
        "geography": [v.location] * n,
        "publication_time": [pub] * n,
        "ingestion_time": [request_time] * n,
        "revision": np.zeros(n, dtype="int64"),
        "unit": [str(m["unit"])] * n,
        "source": [SOURCE] * n,
        "quality_flag": ["ok"] * n,
        "entitlement": [ENTITLEMENT] * n,
        "pit_grade": [PitGrade.A.value] * n,
        "publication_time_estimated": [True] * n,
        "source_timezone": ["UTC"] * n,
    })
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True)
    out = out.loc[np.isfinite(out["value"].to_numpy(dtype=float))]
    return validate_frame(out.reset_index(drop=True), FORECAST_SCHEMA) if len(out) else out


@dataclass
class LiveEforAdapter:
    """BSRCH through xbbg. Refuses unless live calls are authorised (``check_live_environment``). ``client``
    (default ``xbbg.blp``) is injectable for tests."""

    config: BloombergConfig
    efor_cfg: dict[str, Any]
    client: Any | None = None

    def __post_init__(self) -> None:
        check_live_environment(self.config)
        known = {s.series_id for s in self.config.series.values()
                 if s.source_file == "bloomberg_efor.yaml" and s.status == "known"}
        missing = sorted({v.series_id for v in variants(self.efor_cfg)} - known)
        if missing:
            raise ValueError(f"EFOR series not known in the Bloomberg registry: {missing}")

    def _blp(self) -> Any:
        if self.client is None:
            from xbbg import blp  # noqa: PLC0415 - only on an authorised live request

            self.client = blp
        return self.client

    def fetch(self, v: Variant, init: pd.Timestamp) -> pd.DataFrame:
        """The raw BSRCH result for one variant and init."""
        return self._blp().bsrch(str(self.efor_cfg["efor"]["domain"]), request_options(v, init, self.efor_cfg))


def request_time_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


__all__ = ["SOURCE", "LiveEforAdapter", "Variant", "init_times", "load_efor_config", "request_options",
           "request_time_now", "to_forecast_rows", "variants"]
