"""Pipeline-flow, LNG send-out, supply and demand feature family (``flows__*``), FeatureBuilder contract.

Each origin reads ``resolve_as_of(observations, origin)`` for measured series and
``resolve_forecasts_as_of(forecasts, origin)`` for the Gassco outage sheet. Forecast rows are read
only once published by the origin: a planned outage is visible from its sheet issue time, never
before, and a gas day with no published value is NaN (no back-fill).

Columns (GWh/d unless stated; ``{k}`` = ``component_change_days``, ``{h}`` = ``outage_forward_days``):

======================================  ===========================================================
flows__no_flow_gwhd                     last Norwegian pipeline flow (staleness-limited)
flows__no_flow_chg_{k}d_gwhd            flow minus flow k days earlier
flows__no_utilisation_pct               flow / technical capacity (NaN: no capacity in the store)
flows__no_outage_adj_capacity_gwhd      capacity − unavailable on the last flow day (NaN: no capacity)
flows__no_unavailable_next{h}d_gwhd     mean published Gassco planned + unplanned outage, next h days
flows__lng_sendout_gwhd                 last EU LNG send-out
flows__lng_sendout_chg_{k}d_gwhd        send-out change over k days
flows__lng_utilisation_pct              send-out / send-out capacity
flows__supply_surprise_gwhd             mean(last r days) − mean(previous b days) of total supply
flows__supply_cum_dev_{n}d_twh          Σ over last n days of (supply − prior-years seasonal normal)
flows__ru_to_eu_mcmd_chg{k}d           change in Russian pipeline supply (CE + SE Europe), MCM/d
flows__nl_production_chg{k}d_mcmd       change in Dutch gas production, MCM/d
flows__demand_fr_total_vs_normal_gwhd   French total demand minus its prior-years seasonal normal
flows__demand_be_total_vs_normal_mcmd   Belgian demand (industry + LDZ + power) minus its normal, MCM/d
======================================  ===========================================================

Total supply is the sum of ``supply_series``; a day missing any component is NaN (never 0).
Every series is read through its configured id; publication lags are those stored with the rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.data.base import (
    FORECAST_SCHEMA,
    MARKET_TZ,
    OBSERVATION_SCHEMA,
    DataBundle,
    DataError,
    PitGrade,
    validate_frame,
    worst_grade,
)
from ttf_forecaster.data.fundamentals import grades_of, to_daily
from ttf_forecaster.features.point_in_time import (
    resolve_as_of,
    resolve_forecasts_as_of,
    to_utc_timestamp,
)
from ttf_forecaster.features.storage import origin_local_day
from ttf_forecaster.fundamentals.scenarios import gas_year, seasonal_normal
from ttf_forecaster.settings import load_config

FAMILY = "flows"


def default_flows_params(config_dir: str | None = None) -> dict[str, Any]:
    """``flows_features`` block of ``sources/fundamentals.yaml``."""
    return dict(load_config("sources/fundamentals", config_dir)["flows_features"])


def _column_names(p: Mapping[str, Any]) -> list[str]:
    lags = [int(k) for k in p["change_lags_days"]]
    h, n = int(p["outage_forward_days"]), int(p["cumulative_window_days"])
    k = int(p["component_change_days"])
    cols = ["no_flow_gwhd", *[f"no_flow_chg_{d}d_gwhd" for d in lags], "no_utilisation_pct",
            "no_outage_adj_capacity_gwhd", f"no_unavailable_next{h}d_gwhd", "lng_sendout_gwhd",
            *[f"lng_sendout_chg_{d}d_gwhd" for d in lags], "lng_utilisation_pct",
            "supply_surprise_gwhd", f"supply_cum_dev_{n}d_twh",
            f"ru_to_eu_mcmd_chg{k}d", f"nl_production_chg{k}d_mcmd",
            "demand_fr_total_vs_normal_gwhd", "demand_be_total_vs_normal_mcmd"]
    return [f"{FAMILY}__{c}" for c in cols]


def _observed_ids(p: Mapping[str, Any]) -> list[str]:
    """Observation series behind the flows columns (the unavailable one only if configured)."""
    ids = [p["norway_flow_series"], p["norway_capacity_series"], p["lng_sendout_series"],
           p["lng_capacity_series"], p["nl_production_series"], p["demand_fr_series"],
           *p["supply_series"], *p["ru_series"], *p["demand_be_series"]]
    if p.get("norway_unavailable_series"):
        ids.append(p["norway_unavailable_series"])
    return ids


def _forecast_ids(p: Mapping[str, Any]) -> list[str]:
    return list(p["norway_unavailable_forecast_series"])


def _empty() -> pd.Series:
    return pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _past(s: pd.Series, day: pd.Timestamp) -> pd.Series:
    return s.loc[s.index <= day].dropna()


def _daily(resolved: pd.DataFrame, series_id: str, sign: int = 1) -> pd.Series:
    """One observed series as a daily float Series; ``sign`` corrects a stored convention."""
    return to_daily(resolved, series_id) * float(sign)


def _read_sign(p: Mapping[str, Any], series_id: str) -> int:
    return int(dict(p.get("read_sign") or {}).get(series_id, 1))


def _sum_daily(parts: list[pd.Series]) -> pd.Series:
    """Day-by-day sum; a day missing any component is NaN (never 0). Empty if any part is empty."""
    if not parts or any(s.empty for s in parts):
        return _empty()
    frame = pd.concat(parts, axis=1)
    return frame.sum(axis=1, min_count=frame.shape[1])


def _forecast_daily(resolved_fc: pd.DataFrame, series_id: str) -> pd.Series:
    """One forecast series, one value per gas day (``valid_time`` converted to the local gas day)."""
    rows = resolved_fc.loc[resolved_fc["series_id"] == series_id]
    if rows.empty:
        return _empty()
    day = rows["valid_time"].dt.tz_convert(MARKET_TZ).dt.tz_localize(None).dt.normalize()
    out = pd.Series(rows["value"].astype(float).to_numpy(), index=pd.DatetimeIndex(day),
                    name=series_id)
    if out.index.has_duplicates:
        raise DataError(f"{series_id}: several forecast rows per gas day after resolution "
                        "(model or member); the feature cannot choose between them")
    return out.sort_index()


def _level_and_changes(s: pd.Series, day: pd.Timestamp, stale: int,
                       lags: list[int]) -> tuple[pd.Timestamp | None, float, dict[int, float]]:
    past = _past(s, day)
    if past.empty or (day - past.index[-1]).days > stale:
        return None, np.nan, {k: np.nan for k in lags}
    last = past.index[-1]
    v = float(past.iloc[-1])
    changes = {}
    for k in lags:
        ref = last - pd.Timedelta(days=k)
        changes[k] = v - float(past.loc[ref]) if ref in past.index else np.nan
    return last, v, changes


def _vs_normal(s: pd.Series, day: pd.Timestamp, stale: int, p: Mapping[str, Any]) -> float:
    """Latest value within the staleness limit minus its seasonal normal (prior gas years only)."""
    last, v, _ = _level_and_changes(s, day, stale, [])
    if last is None:
        return np.nan
    norm = seasonal_normal(_past(s, day), pd.DatetimeIndex([last]), int(gas_year(day)),
                           window_days=int(p["normal_window_days"]),
                           min_years=int(p["normal_min_years"]))["mean"].iloc[0]
    return v - float(norm) if np.isfinite(norm) else np.nan


def _one_origin(resolved: pd.DataFrame, forecasts: pd.DataFrame, origin: pd.Timestamp,
                p: Mapping[str, Any], cols: list[str]) -> dict[str, float]:
    out = dict.fromkeys(cols, np.nan)
    day = origin_local_day(origin)
    stale = int(p["max_staleness_days"])
    lags = [int(k) for k in p["change_lags_days"]]
    k_comp = int(p["component_change_days"])
    f = lambda name: f"{FAMILY}__{name}"  # noqa: E731

    no = _daily(resolved, p["norway_flow_series"])
    cap = _daily(resolved, p["norway_capacity_series"])
    last, v, ch = _level_and_changes(no, day, stale, lags)
    if last is not None:
        out[f("no_flow_gwhd")] = v
        for k in lags:
            out[f(f"no_flow_chg_{k}d_gwhd")] = ch[k]
        c = float(cap.get(last, np.nan))
        if np.isfinite(c) and c > 0:
            out[f("no_utilisation_pct")] = v / c * 100.0
            if p.get("norway_unavailable_series"):
                u = float(_daily(resolved, p["norway_unavailable_series"]).get(last, np.nan))
                out[f("no_outage_adj_capacity_gwhd")] = c - u if np.isfinite(u) else np.nan

    # Outage sheet: forecast planned + unplanned, every day of the window must be published.
    h = int(p["outage_forward_days"])
    unav_fc = _sum_daily([_forecast_daily(forecasts, s) for s in _forecast_ids(p)])
    fwd = unav_fc.reindex(pd.date_range(day + pd.Timedelta(days=1), periods=h, freq="D"))
    if fwd.notna().all():
        out[f(f"no_unavailable_next{h}d_gwhd")] = float(fwd.mean())

    lng = _daily(resolved, p["lng_sendout_series"])
    lcap = _daily(resolved, p["lng_capacity_series"])
    last_l, vl, chl = _level_and_changes(lng, day, stale, lags)
    if last_l is not None:
        out[f("lng_sendout_gwhd")] = vl
        for k in lags:
            out[f(f"lng_sendout_chg_{k}d_gwhd")] = chl[k]
        c = float(lcap.get(last_l, np.nan))
        if np.isfinite(c) and c > 0:
            out[f("lng_utilisation_pct")] = vl / c * 100.0

    supply = _sum_daily([_daily(resolved, s) for s in p["supply_series"]])
    supply = _past(supply, day)
    if not supply.empty and (day - supply.index[-1]).days <= stale:
        end = supply.index[-1]
        full = supply.reindex(pd.date_range(end - pd.Timedelta(days=400), end, freq="D"))
        r, b = int(p["surprise_recent_days"]), int(p["surprise_baseline_days"])
        recent, base = full.iloc[-r:], full.iloc[-(r + b):-r]
        if recent.notna().all() and base.notna().sum() >= b // 2:
            out[f("supply_surprise_gwhd")] = float(recent.mean() - base.mean())
        n = int(p["cumulative_window_days"])
        window = full.iloc[-n:]
        if window.notna().all():
            before = int(min(gas_year(day), gas_year(window.index[0])))
            norm = seasonal_normal(supply, window.index, before,
                                   window_days=int(p["normal_window_days"]),
                                   min_years=int(p["normal_min_years"]))["mean"]
            if norm.notna().all():
                out[f(f"supply_cum_dev_{n}d_twh")] = float((window - norm.to_numpy()).sum() / 1000.0)

    ru = _sum_daily([_daily(resolved, s) for s in p["ru_series"]])
    _, _, ch_ru = _level_and_changes(ru, day, stale, [k_comp])
    out[f(f"ru_to_eu_mcmd_chg{k_comp}d")] = ch_ru[k_comp]

    nl = _daily(resolved, p["nl_production_series"])
    _, _, ch_nl = _level_and_changes(nl, day, stale, [k_comp])
    out[f(f"nl_production_chg{k_comp}d_mcmd")] = ch_nl[k_comp]

    fr = _daily(resolved, p["demand_fr_series"])
    out[f("demand_fr_total_vs_normal_gwhd")] = _vs_normal(fr, day, stale, p)

    be = _sum_daily([_daily(resolved, s, _read_sign(p, s)) for s in p["demand_be_series"]])
    out[f("demand_be_total_vs_normal_mcmd")] = _vs_normal(be, day, stale, p)
    return out


def _grades(observations: pd.DataFrame, forecasts: pd.DataFrame, p: Mapping[str, Any],
            cols: list[str]) -> dict[str, str]:
    def g(frame: pd.DataFrame, ids: list[str]) -> str:
        found = grades_of(frame, ids)
        return worst_grade(found).value if found else PitGrade.B.value

    unav_obs = [p["norway_unavailable_series"]] if p.get("norway_unavailable_series") else []
    # First matching prefix wins; ordered from the most specific to the most general.
    groups: list[tuple[str, pd.DataFrame, list[str]]] = [
        ("no_unavailable", forecasts, _forecast_ids(p)),
        ("no_outage_adj", observations, [p["norway_capacity_series"], *unav_obs]),
        ("no_", observations, [p["norway_flow_series"], p["norway_capacity_series"]]),
        ("lng_", observations, [p["lng_sendout_series"], p["lng_capacity_series"]]),
        ("supply_", observations, list(p["supply_series"])),
        ("ru_", observations, list(p["ru_series"])),
        ("nl_", observations, [p["nl_production_series"]]),
        ("demand_fr", observations, [p["demand_fr_series"]]),
        ("demand_be", observations, list(p["demand_be_series"])),
    ]
    out = {}
    for c in cols:
        name = c.split("__", 1)[1]
        for prefix, frame, ids in groups:
            if name.startswith(prefix):
                out[c] = g(frame, ids)
                break
    return out


def build_flows_features(
    bundle: DataBundle, origins: pd.DatetimeIndex, params: dict[str, object] | None = None
) -> pd.DataFrame:
    """Flow features at each origin (FeatureBuilder contract); see module docstring."""
    p: dict[str, Any] = default_flows_params()
    p.update(params or {})
    idx = pd.DatetimeIndex([to_utc_timestamp(o) for o in origins], name="origin_time")
    cols = _column_names(p)
    obs = bundle.observations
    validate_frame(obs, OBSERVATION_SCHEMA)
    fc = bundle.forecasts
    validate_frame(fc, FORECAST_SCHEMA)
    sub = obs.loc[obs["series_id"].isin(set(_observed_ids(p)))]
    fsub = fc.loc[fc["series_id"].isin(set(_forecast_ids(p)))]
    if len(idx):
        sub = sub.loc[sub["publication_time"] <= idx.max()]
        fsub = fsub.loc[fsub["publication_time"] <= idx.max()]
    rows = [_one_origin(resolve_as_of(sub, o, validate=False),
                        resolve_forecasts_as_of(fsub, o, validate=False), o, p, cols)
            for o in idx]
    frame = pd.DataFrame(rows, index=idx, columns=cols).astype(float)
    frame.attrs["pit_grade"] = _grades(sub, fsub, p, cols)
    return frame
