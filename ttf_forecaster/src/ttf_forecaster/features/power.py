"""Power-sector feature family (``power__*``), point-in-time.

Features (all at origin ``t``, from rows with ``publication_time <= t`` via the as-of resolvers):

* DE wind and solar **day-ahead forecast** level and anomaly vs a prior-years normal of the SAME forecast
  (optionally capacity-scaled). Solar is a three-TSO sum (TransnetBW missing), so its normal must be built
  from that sum too, never from the national actual;
* DE **observed residual load** (load - wind - solar actuals), trailing-window mean vs a prior-years normal;
* DE residual load **forecast** and its revision: NaN in the store (no national DE load forecast; D-056);
* gas burn (GWh/d of fuel) for DE, FR, NL, GB (generation x efficiency) and ES, IT (the store's own burn),
  trailing-window total vs a prior-years normal;
* DE next-7-day gas and coal/lignite **outage plans** (BSRCH forecast rows, mean over days +1..+7);
* French nuclear availability: forward schedule level, anomaly vs normal, revision vs one week ago;
* hydro proxy: French reservoir level deviation from a prior-years normal, in percent;
* clean spark / clean dark spreads, their difference and the gas-to-coal switching gas price.

Point-in-time rules implemented here (see ``configs/sources/power.yaml``):

* ``quality_rules.gen_outlier``: a generation row above k x its seasonal prior-years median is NaN
  (``outlier_suspect``). Applied to the observations before derivation.
* Observed daily series are indexed by LOCAL day (UTC midnight stamp, as the forecasts), because the
  store stamps local midnight as 22:00 or 23:00 UTC of the previous day.

Prices are read as observation series (front-month settles) whose ``publication_time`` already
encodes the cross-commodity lag (PIT policy section 4). Efficiencies are ``requires_user_input``;
while null, the dependent features are NaN with a flag - never a guessed constant.

Conventions: EUR/MWh electric for spreads; ``eurusd`` = USD per EUR; API2 converted with the
configured MWh/t; emission factors in tCO2 per MWh thermal.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.data.base import (
    FORECAST_SCHEMA,
    OBSERVATION_SCHEMA,
    DataBundle,
    PitGrade,
    validate_frame,
    worst_grade,
)
from ttf_forecaster.data.derived import load_derived_specs, with_derived_series
from ttf_forecaster.features.point_in_time import (
    latest_value_per_series,
    resolve_as_of,
    resolve_forecasts_as_of,
)
from ttf_forecaster.features.weather import (
    FlagLog,
    gas_year,
    gas_year_start,
    merged_params,
    noleap_doy,
    origin_day,
    origin_index,
    window_offsets,
)
from ttf_forecaster.settings import get, load_config

FAMILY = "power"
POWER_CONFIG = "sources/power"
_GAS_MW_TO_GWH_PER_DAY = 24.0 / 1000.0  # MW daily mean -> GWh per day (before the efficiency)


# ---------------------------------------------------------------------------------------------
# Pure economics (unit-tested by hand)
# ---------------------------------------------------------------------------------------------


def coal_eur_per_mwh_th(api2_usd_t: float, eurusd: float, mwh_per_t: float) -> float:
    """API2 USD/t -> EUR/MWh thermal. ``eurusd`` is USD per EUR."""
    return api2_usd_t / eurusd / mwh_per_t


def clean_spark_spread(power: float, gas: float, eua: float, eff_gas: float,
                       ef_gas: float) -> float:
    """CSS (EUR/MWh_e) = P_power - P_gas/eff - EUA * EF_gas/eff."""
    return power - gas / eff_gas - eua * ef_gas / eff_gas


def clean_dark_spread(power: float, coal_th: float, eua: float, eff_coal: float,
                      ef_coal: float) -> float:
    """CDS (EUR/MWh_e) = P_power - P_coal_th/eff - EUA * EF_coal/eff."""
    return power - coal_th / eff_coal - eua * ef_coal / eff_coal


def switching_gas_price(coal_th: float, eua: float, eff_gas: float, eff_coal: float,
                        ef_gas: float, ef_coal: float) -> float:
    """Gas price (EUR/MWh_th) at which CSS == CDS:
    ``eff_gas/eff_coal * (P_coal + EUA*EF_coal) - EUA*EF_gas``."""
    return eff_gas / eff_coal * (coal_th + eua * ef_coal) - eua * ef_gas


def gas_burn_gwh_per_day(gen_mw_daily_mean: float, gas_efficiency: float) -> float:
    """Gas-fired daily-mean MW -> GWh/d of fuel (GCV basis; efficiency per MWh GCV, D-034)."""
    return gen_mw_daily_mean * _GAS_MW_TO_GWH_PER_DAY / gas_efficiency


# ---------------------------------------------------------------------------------------------
# PIT helpers
# ---------------------------------------------------------------------------------------------


def local_day(event_time: pd.Series | pd.DatetimeIndex, market_tz: str) -> pd.DatetimeIndex:
    """UTC event times -> the LOCAL calendar day stamped at UTC midnight (the daily convention of
    ``features/weather.py``). The store stamps local midnight as 22:00 / 23:00 UTC of the previous day,
    so a UTC floor would move every observed day back by one."""
    idx = pd.DatetimeIndex(event_time)
    return idx.tz_convert(market_tz).tz_localize(None).normalize().tz_localize("UTC")


class SeriesIndex:
    """A frame split once by ``series_id`` (D-060 speed-up). The per-origin helpers read one series at a time; scanning
    the whole bundle (millions of weather and EFOR rows) on every call made the power family ~3.7 s per origin.
    Selection only: the rows returned are exactly the rows a ``series_id`` mask would return."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.empty = frame.iloc[0:0]
        self.parts = {str(k): g for k, g in frame.groupby("series_id", sort=False)} if len(frame) else {}

    def get(self, series_id: str) -> pd.DataFrame:
        return self.parts.get(str(series_id), self.empty)

    def many(self, ids: Sequence[str]) -> pd.DataFrame:
        found = [self.parts[str(i)] for i in dict.fromkeys(ids) if str(i) in self.parts]
        return pd.concat(found) if found else self.empty


def _forecast_daily(frame: pd.DataFrame | SeriesIndex, series_id: str, as_of: pd.Timestamp,
                    lo: pd.Timestamp, hi: pd.Timestamp, min_points: int) -> pd.DataFrame:
    """Daily mean of the latest visible forecast per valid time for ``series_id`` (UTC days in
    [lo, hi]). Columns ``value, n, issue_min``; days with < ``min_points`` rows are NaN."""
    if isinstance(frame, SeriesIndex):
        frame = frame.get(series_id)
    sub = frame.loc[(frame["series_id"] == series_id) & (frame["valid_time"] >= lo)
                    & (frame["valid_time"] < hi + pd.Timedelta(days=1))
                    & (frame["publication_time"] <= as_of)]
    if sub.empty:
        return pd.DataFrame(columns=["value", "n", "issue_min"])
    r = resolve_forecasts_as_of(sub, as_of, validate=False)
    day = r["valid_time"].dt.floor("D")
    g = r.assign(day=day).groupby("day")
    out = pd.DataFrame({"value": g["value"].mean(), "n": g["value"].count(),
                        "issue_min": g["issue_time"].min()})
    out.loc[out["n"] < min_points, "value"] = np.nan
    return out


def _window_mean(daily: pd.DataFrame, days: pd.DatetimeIndex) -> float:
    if daily.empty or not set(days) <= set(daily.index):
        return np.nan
    v = daily.loc[days, "value"]
    return float(v.mean()) if v.notna().all() else np.nan


def _observed(obs: pd.DataFrame | SeriesIndex, series_id: str, as_of: pd.Timestamp, lo: pd.Timestamp,
              market_tz: str) -> pd.Series:
    """Observed daily values visible at ``as_of`` (latest vintage per event), indexed by local day."""
    if isinstance(obs, SeriesIndex):
        obs = obs.get(series_id)
    sub = obs.loc[(obs["series_id"] == series_id) & (obs["event_time"] >= lo)
                  & (obs["publication_time"] <= as_of)]
    if sub.empty:
        return pd.Series(dtype=float)
    r = resolve_as_of(sub, as_of, validate=False)
    r = r.loc[r["event_time"] <= as_of]
    return pd.Series(r["value"].astype(float).to_numpy(),
                     index=local_day(r["event_time"], market_tz))


def prior_years_normal(history: pd.Series, target_days: pd.DatetimeIndex, cutoff: pd.Timestamp,
                       window_years: int, min_years: int, half_window: int,
                       capacity: pd.Series | None = None,
                       capacity_now: float | None = None) -> float:
    """Mean of ``history`` around the same calendar days in each of the previous ``window_years``
    years (+-``half_window`` days), using only days before ``cutoff`` (start of the origin's gas
    year). If ``capacity`` is given, each year's mean is scaled by ``capacity_now / capacity``
    (latest capacity at that time). NaN if fewer than ``min_years`` years contribute."""
    if history.empty:
        return np.nan
    year_means: list[float] = []
    k = pd.Timedelta(days=half_window)
    for y in range(1, window_years + 1):
        vals: list[float] = []
        ref = target_days[0] - pd.DateOffset(years=y)
        for d in target_days:
            dy = d - pd.DateOffset(years=y)
            lo, hi = dy - k, dy + k
            if hi >= cutoff:
                vals = []
                break
            seg = history.loc[(history.index >= lo) & (history.index <= hi)]
            vals.extend(seg.dropna().tolist())
        if not vals:
            continue
        m = float(np.mean(vals))
        if capacity is not None and capacity_now is not None:
            past = capacity.loc[capacity.index <= ref]
            if past.empty or past.iloc[-1] <= 0:
                continue
            m *= capacity_now / float(past.iloc[-1])
        year_means.append(m)
    return float(np.mean(year_means)) if len(year_means) >= min_years else np.nan


def apply_gen_quality_rule(obs: pd.DataFrame, rule: Mapping[str, Any], market_tz: str
                           ) -> tuple[pd.DataFrame, dict[str, int]]:
    """Set generation rows above ``k x`` their seasonal prior-years median to NaN (``outlier_suspect``).

    Baseline for a row on local day ``d``: the values of the same series on the days within
    +-``window_days`` (noleap calendar, circular is not needed for the gas year) of ``d`` in calendar
    years STRICTLY BEFORE ``d``'s year, when at least ``min_points`` such values exist. Rows with no
    baseline are not judged. Only the high side is tested: a generation print above the baseline is
    the failure seen in the store. Returns the frame and {series_id: rows removed}.
    """
    out = obs.copy()
    removed: dict[str, int] = {}
    if out.empty:
        return out, removed
    k, half = float(rule["k"]), int(rule["window_days"])
    min_pts = int(rule["min_points"])
    patterns = [rule["applies_to"]] if isinstance(rule["applies_to"], str) else list(rule["applies_to"])
    targets = sorted(s for s in out["series_id"].unique()
                     if any(fnmatch.fnmatchcase(s, str(p)) for p in patterns))
    for sid in targets:
        idx = out.index[out["series_id"] == sid]
        if len(idx) == 0:
            continue
        days = local_day(out.loc[idx, "event_time"], market_tz)
        years = np.asarray(days.year)
        doy = noleap_doy(days)
        val = out.loc[idx, "value"].to_numpy(dtype=float)
        yrs = sorted(set(years.tolist()))
        pos = {y: i for i, y in enumerate(yrs)}
        table = np.full((len(yrs), 366), np.nan)
        for y, j, v in zip(years, doy, val):
            if not np.isnan(v):
                cell = table[pos[y], j - 1]
                table[pos[y], j - 1] = v if np.isnan(cell) else 0.5 * (cell + v)
        base: dict[tuple[int, int], float] = {}
        for y in yrs:
            prior = [pos[yy] for yy in yrs if yy < y]
            if not prior:
                continue
            block = table[prior]
            for j in range(1, 367):
                seg = block[:, max(0, j - 1 - half): min(366, j + half)]
                good = seg[~np.isnan(seg)]
                if good.size >= min_pts:
                    base[(y, j)] = float(np.median(good))
        flag = np.zeros(len(idx), dtype=bool)
        for n, (y, j, v) in enumerate(zip(years, doy, val)):
            b = base.get((int(y), int(j)))
            if b is not None and b > 0 and not np.isnan(v) and v > k * b:
                flag[n] = True
        if flag.any():
            rows = idx[flag]
            out.loc[rows, "value"] = np.nan
            out.loc[rows, "quality_flag"] = "outlier_suspect"
        removed[sid] = int(flag.sum())
    return out, removed


def apply_zero_as_missing_rule(obs: pd.DataFrame, rule: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Set exact-zero rows of the series matched by ``rule["applies_to"]`` to NaN (``missing_input``).

    For daily German wind and solar generation and forecasts a zero daily mean is physically impossible: it is a
    vendor placeholder, and "unavailable = NaN, never 0" applies (D-058). Returns the frame and {series_id: rows}.
    """
    out = obs.copy()
    removed: dict[str, int] = {}
    if out.empty:
        return out, removed
    patterns = [rule["applies_to"]] if isinstance(rule["applies_to"], str) else list(rule["applies_to"])
    for sid in sorted(out["series_id"].unique()):
        if not any(fnmatch.fnmatchcase(sid, str(pat)) for pat in patterns):
            continue
        rows = out.index[(out["series_id"] == sid) & (out["value"] == 0.0)]
        if len(rows):
            out.loc[rows, "value"] = np.nan
            out.loc[rows, "quality_flag"] = "missing_input"
        removed[sid] = int(len(rows))
    return out, removed


# ---------------------------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------------------------


def _econ(cfg: Mapping[str, Any], p: Mapping[str, Any], key: str) -> float | None:
    override = (p.get("economics") or {}).get(key)
    if override is not None:
        return float(override)
    node = get(cfg, "economics", key)
    return None if node.get("value") is None else float(node["value"])


def build_power_features(
    bundle: DataBundle, origins: pd.DatetimeIndex, params: dict[str, object] | None = None
) -> pd.DataFrame:
    """Power features at each origin (``FeatureBuilder`` contract).

    Args:
        bundle: ``forecasts`` (BSRCH outage plans, day-ahead forecasts) and ``observations`` (actuals,
            capacities, reservoir levels, prices) in canonical schemas, internal series ids as in
            ``configs/sources/power.yaml``.
        origins: tz-aware origins.
        params: overrides of ``power.yaml::features``; ``economics`` {key: value} overrides
            ``power.yaml::economics`` values (e.g. efficiencies in tests, labelled synthetic).

    Returns:
        ``power__*`` frame indexed by ``origin_time``; ``attrs``: ``pit_grade``, ``flags``,
        ``units``, ``economics_status``, ``quality_removed`` (rows set to NaN by the quality rule).
    """
    cfg = load_config(POWER_CONFIG, params.get("config_dir") if params else None)  # type: ignore[arg-type]
    p = merged_params(get(cfg, "features"), params)
    idx = origin_index(origins)
    tz = str(p["market_tz"])
    norms = p["normals"]
    start_month = int(norms["gas_year_start_month"])
    max_age = pd.Timedelta(hours=float(p["max_forecast_age_hours"]))
    hist_span = pd.DateOffset(years=int(norms["window_years"]) + 1)
    n_win, n_min, n_half = int(norms["window_years"]), int(norms["min_years"]), int(norms["smoothing_half_window_days"])

    eff_g, eff_c = _econ(cfg, p, "gas_plant_efficiency"), _econ(cfg, p, "coal_plant_efficiency")
    ef_g, ef_c = _econ(cfg, p, "gas_emission_factor_t_per_mwh_th"), _econ(
        cfg, p, "coal_emission_factor_t_per_mwh_th")
    coal_cv = _econ(cfg, p, "coal_energy_mwh_per_t")

    fc, obs = bundle.forecasts, bundle.observations
    if len(fc):
        validate_frame(fc, FORECAST_SCHEMA)
    if len(obs):
        validate_frame(obs, OBSERVATION_SCHEMA)
    # Quality rule first, so the derived GW series inherit the NaN rows (D-034, D-056 step 3).
    removed: dict[str, int] = {}
    if len(obs) and "gen_outlier" in (p.get("quality_rules") or {}):
        obs, removed = apply_gen_quality_rule(obs, p["quality_rules"]["gen_outlier"], tz)
    if len(obs) and "zero_as_missing" in (p.get("quality_rules") or {}):
        obs, zeros = apply_zero_as_missing_rule(obs, p["quality_rules"]["zero_as_missing"])
        removed.update({f"{k} (zero)": v for k, v in zeros.items()})
    # D-034: GW / GWh ids are derived from the raw MW components, point-in-time (data/derived.py).
    bundle = with_derived_series(DataBundle(obs, fc, bundle.curves, bundle.contracts),
                                 load_derived_specs(cfg))
    fc, obs = bundle.forecasts, bundle.observations

    max_stale_ro = pd.Timedelta(days=int(p["residual_load_obs"]["max_staleness_days"]))

    flags = FlagLog()
    grades: dict[str, str] = {}
    units: dict[str, str] = {}
    rows: list[dict[str, float]] = []

    fc_i, obs_i = SeriesIndex(fc), SeriesIndex(obs)

    def grade_of(frame: SeriesIndex, ids: Sequence[str], default: PitGrade) -> PitGrade:
        sub = frame.many(ids)
        return default if sub.empty else worst_grade(list(sub["pit_grade"].unique()))

    def put(out: dict[str, float], col: str, val: float, grade: PitGrade, unit: str,
            origin: pd.Timestamp, reason: str) -> None:
        out[col] = val
        grades[col] = grade.value
        units[col] = unit
        if np.isnan(val):
            flags.add(col, origin, reason)

    def fresh(daily: pd.DataFrame, days: pd.DatetimeIndex, origin: pd.Timestamp) -> bool:
        return (not daily.empty and set(days) <= set(daily.index)
                and bool((daily.loc[days, "issue_min"] >= origin - max_age).all()))

    for origin in idx:
        o_day = origin_day(origin, tz)
        cutoff = gas_year_start(gas_year(origin.tz_convert(tz), start_month), tz, start_month)
        lo_obs = origin - hist_span
        out: dict[str, float] = {}

        def days_of(spec: Mapping[str, Any]) -> pd.DatetimeIndex:
            s, e = window_offsets(spec, o_day, tz)
            return pd.date_range(o_day + pd.Timedelta(days=s), o_day + pd.Timedelta(days=e),
                                 freq="D")

        # --- renewables: day-ahead forecast vs a prior-years normal of the SAME forecast ---------
        ren = p["renewables"]
        rdays = days_of(ren["window"])
        for geo in ren["geographies"]:
            for tech in ren["techs"]:
                sid = ren["forecast_template"].format(geo=geo, tech=tech)
                cid = ren["capacity_template"].format(geo=geo, tech=tech)
                g = grade_of(fc_i, [sid], PitGrade.A)
                daily = _forecast_daily(fc_i, sid, origin, rdays[0], rdays[-1],
                                        int(ren["min_points_per_day"]))
                lvl = _window_mean(daily, rdays) if fresh(daily, rdays, origin) else np.nan
                put(out, f"{FAMILY}__{geo}_{tech}_fc_gw", lvl, g, "GW", origin,
                    "missing_or_stale_forecast")
                # Same definition for level and normal: the normal is the prior years' forecast for the
                # same valid days (strictly before the gas year), so the TransnetBW gap cancels for solar.
                hist_d = _forecast_daily(fc_i, sid, origin, lo_obs, cutoff - pd.Timedelta(days=1), 1)
                hist = hist_d["value"].dropna() if not hist_d.empty else pd.Series(dtype=float)
                cap = _observed(obs_i, cid, origin, pd.Timestamp("1900-01-01", tz="UTC"), tz)
                cap_now = float(cap.iloc[-1]) if len(cap) else None
                normal = prior_years_normal(hist, rdays, cutoff, n_win, n_min, n_half,
                                            cap if len(cap) else None, cap_now)
                ga = worst_grade([g, grade_of(obs_i, [cid], PitGrade.B)])
                col = f"{FAMILY}__{geo}_{tech}_fc_anom_gw"
                put(out, col, lvl - normal, ga, "GW", origin,
                    "normal_unavailable" if np.isnan(normal) else "missing_or_stale_forecast")
                if not len(cap) and not np.isnan(normal):
                    flags.add(col, origin, "normal_not_capacity_adjusted")

        # --- observed residual load (load - wind - solar actuals), trailing window ----------------
        ro = p["residual_load_obs"]
        ids_ro = [ro["load"], ro["wind"], ro["solar"]]
        resid = pd.concat({"l": _observed(obs_i, ro["load"], origin, lo_obs, tz),
                            "w": _observed(obs_i, ro["wind"], origin, lo_obs, tz),
                            "s": _observed(obs_i, ro["solar"], origin, lo_obs, tz)}, axis=1).dropna()
        ro_val, ro_norm = np.nan, np.nan
        if not resid.empty:
            last = resid.index.max()
            wdays = pd.date_range(end=last, periods=int(ro["window_days"]), freq="D")
            if (o_day - last) <= max_stale_ro and set(wdays) <= set(resid.index):
                series_ro = resid["l"] - resid["w"] - resid["s"]
                ro_val = float(series_ro.loc[wdays].mean())
                ro_norm = prior_years_normal(series_ro, wdays, cutoff, n_win, n_min, n_half)
        put(out, f"{FAMILY}__de_residual_load_obs_anom_gw", ro_val - ro_norm,
            worst_grade([grade_of(obs_i, ids_ro, PitGrade.B)]), "GW", origin,
            "normal_unavailable" if np.isnan(ro_norm) else "missing_or_stale_actual")

        # --- residual load (forecast; needs a national DE load forecast: absent -> NaN) -----------
        rl = p["residual_load"]
        ldays = days_of(rl["window"])
        step = pd.Timedelta(days=int(rl["revision_step_days"]))
        for geo in rl["geographies"]:
            lid = rl["load_template"].format(geo=geo)
            ids = [lid] + [ren["forecast_template"].format(geo=geo, tech=t) for t in ren["techs"]]
            g = grade_of(fc_i, ids, PitGrade.A)

            def residual(as_of: pd.Timestamp, check_fresh: bool) -> float:
                vals = []
                for sid in ids:
                    d = _forecast_daily(fc_i, sid, as_of, ldays[0], ldays[-1], 1)
                    if check_fresh and not fresh(d, ldays, as_of):
                        return np.nan
                    vals.append(_window_mean(d, ldays))
                return vals[0] - sum(vals[1:])

            now = residual(origin, True)
            prev = residual(origin - step, False)
            put(out, f"{FAMILY}__{geo}_residual_load_fc_gw", now, g, "GW", origin,
                "missing_or_stale_component")
            put(out, f"{FAMILY}__{geo}_residual_load_rev_gw", now - prev, g, "GW", origin,
                "missing_component_in_either_state")

        # --- gas burn, one rule per country, all countries on the same day -----------------------
        gb = p["gas_burn"]
        per_country: dict[str, pd.Series] = {}
        for geo, node in gb["countries"].items():
            s = _observed(obs_i, str(node["series"]), origin, lo_obs, tz)
            if node["kind"] == "generation_mw":
                s = s.map(lambda v: gas_burn_gwh_per_day(v, eff_g)) if eff_g else s * np.nan
            per_country[geo] = s
        gas_total = (pd.concat(per_country, axis=1).dropna().sum(axis=1)
                     if per_country else pd.Series(dtype=float))
        gb_val, gb_norm = np.nan, np.nan
        if not gas_total.empty:
            last = gas_total.index.max()
            gdays = pd.date_range(end=last, periods=int(gb["window_days"]), freq="D")
            if ((o_day - last) <= pd.Timedelta(days=int(gb["max_staleness_days"]))
                    and set(gdays) <= set(gas_total.index)):
                gb_val = float(gas_total.loc[gdays].mean())
                gb_norm = prior_years_normal(gas_total, gdays, cutoff, n_win, n_min, n_half)
        gb_reason = ("requires_user_input:gas_plant_efficiency" if eff_g is None
                     else "normal_unavailable" if np.isnan(gb_norm) else "missing_or_stale_actual")
        put(out, f"{FAMILY}__gas_burn_vs_normal_gwhd", gb_val - gb_norm,
            worst_grade([grade_of(obs_i, [str(n["series"]) for n in gb["countries"].values()],
                                  PitGrade.B)]), "GWh/d", origin, gb_reason)

        # --- French nuclear ---------------------------------------------------------------------
        nu = p["nuclear"]
        ndays = days_of(nu["window"])
        nstep = pd.Timedelta(days=int(nu["revision_step_days"]))
        g = grade_of(fc_i, [nu["forecast_series"]], PitGrade.A)
        nd = _forecast_daily(fc_i, nu["forecast_series"], origin, ndays[0], ndays[-1], 1)
        nlvl = _window_mean(nd, ndays)
        npd = _forecast_daily(fc_i, nu["forecast_series"], origin - nstep, ndays[0], ndays[-1], 1)
        nprev = _window_mean(npd, ndays)
        no_new = (not nd.empty and not npd.empty and set(ndays) <= set(nd.index)
                  and set(ndays) <= set(npd.index)
                  and bool((nd.loc[ndays, "issue_min"] == npd.loc[ndays, "issue_min"]).all()))
        put(out, f"{FAMILY}__fr_nuclear_avail_fc_gw", nlvl, g, "GW", origin, "missing_schedule")
        # An unchanged schedule IS information for REMIT (no new message = no change), so a zero
        # revision is legitimate here, unlike weather runs; flagged for transparency only.
        put(out, f"{FAMILY}__fr_nuclear_avail_rev_gw", nlvl - nprev, g, "GW", origin,
            "missing_schedule_in_either_state")
        if no_new:
            flags.add(f"{FAMILY}__fr_nuclear_avail_rev_gw", origin, "no_new_message_zero_revision")
        nhist = _observed(obs_i, nu["actual_series"], origin, lo_obs, tz)
        nnorm = prior_years_normal(nhist, ndays, cutoff, n_win, n_min, n_half)
        put(out, f"{FAMILY}__fr_nuclear_avail_anom_gw", nlvl - nnorm,
            worst_grade([g, grade_of(obs_i, [nu["actual_series"]], PitGrade.B)]), "GW", origin,
            "normal_unavailable" if np.isnan(nnorm) else "missing_schedule")

        # --- next-7-day outage plans (BSRCH forecast rows, D-056) -------------------------------
        ou = p["outages"]
        odays = days_of(ou["window"])
        for name, sid in ou["series"].items():
            d = _forecast_daily(fc_i, str(sid), origin, odays[0], odays[-1], 1)
            val = _window_mean(d, odays) if fresh(d, odays, origin) else np.nan
            put(out, f"{FAMILY}__{name}_next7d_gw", val, grade_of(fc_i, [str(sid)], PitGrade.A),
                "GW", origin, "missing_or_stale_forecast")

        # --- hydro proxy -------------------------------------------------------------------------
        hy = p["hydro"]
        for sid in hy["series"]:
            name = sid.split(".")[1]
            h = _observed(obs_i, sid, origin, lo_obs, tz)
            col = f"{FAMILY}__hydro_reservoir_anom_pct_{name}"
            gh = grade_of(obs_i, [sid], PitGrade.B)
            if h.empty or (o_day - h.index.max()).days > int(hy["max_staleness_days"]):
                put(out, col, np.nan, gh, "pct", origin, "stale_or_missing")
                continue
            last_day = pd.DatetimeIndex([h.index.max()])
            hn = prior_years_normal(h, last_day, cutoff, n_win, n_min, n_half)
            val = 100.0 * (float(h.iloc[-1]) - hn) / hn if hn and not np.isnan(hn) else np.nan
            put(out, col, val, gh, "pct", origin, "normal_unavailable")

        # --- spreads and switching ----------------------------------------------------------------
        pr = p["prices"]
        ids = [pr["power"], pr["gas"], pr["coal"], pr["carbon"], pr["eurusd"]]
        sub = obs_i.many(ids)
        sub = sub.loc[sub["event_time"] >= origin - pd.Timedelta(days=30)]
        latest = (latest_value_per_series(resolve_as_of(sub, origin, validate=False), origin,
                                          max_staleness=pd.Timedelta(
                                              days=int(pr["max_staleness_days"])))
                  if len(sub) else pd.Series(dtype=float))
        pw, gs, co, ca, fx = (float(latest.get(s, np.nan)) for s in ids)
        gp = worst_grade([grade_of(obs_i, ids, PitGrade.A)])
        econ_missing = [k for k, v in {"gas_plant_efficiency": eff_g,
                                       "coal_plant_efficiency": eff_c,
                                       "gas_emission_factor": ef_g,
                                       "coal_emission_factor": ef_c,
                                       "coal_energy_mwh_per_t": coal_cv}.items() if v is None]
        reason = ("requires_user_input:" + ",".join(econ_missing)) if econ_missing else \
            "missing_or_stale_price"
        if econ_missing:
            css = cds = sw = np.nan
        else:
            coal_th = coal_eur_per_mwh_th(co, fx, coal_cv)  # type: ignore[arg-type]
            css = clean_spark_spread(pw, gs, ca, eff_g, ef_g)  # type: ignore[arg-type]
            cds = clean_dark_spread(pw, coal_th, ca, eff_c, ef_c)  # type: ignore[arg-type]
            sw = switching_gas_price(coal_th, ca, eff_g, eff_c, ef_g, ef_c)  # type: ignore[arg-type]
        put(out, f"{FAMILY}__clean_spark_eur_mwh", css, gp, "EUR/MWh_e", origin, reason)
        put(out, f"{FAMILY}__clean_dark_eur_mwh", cds, gp, "EUR/MWh_e", origin, reason)
        put(out, f"{FAMILY}__spark_minus_dark_eur_mwh", css - cds, gp, "EUR/MWh_e", origin, reason)
        put(out, f"{FAMILY}__switch_gas_price_eur_mwh", sw, gp, "EUR/MWh_th", origin, reason)
        put(out, f"{FAMILY}__gas_minus_switch_eur_mwh", gs - sw, gp, "EUR/MWh_th", origin, reason)
        rows.append(out)

    frame = pd.DataFrame(rows, index=idx)
    frame.attrs["pit_grade"] = {c: grades[c] for c in frame.columns}
    frame.attrs["flags"] = flags.flags
    frame.attrs["units"] = {c: units[c] for c in frame.columns}
    frame.attrs["quality_removed"] = removed
    frame.attrs["economics_status"] = {
        k: ("params_override" if (p.get("economics") or {}).get(k) is not None
            else get(cfg, "economics", k, "status"))
        for k in get(cfg, "economics")
    }
    return frame


__all__ = [
    "apply_gen_quality_rule",
    "build_power_features",
    "clean_dark_spread",
    "clean_spark_spread",
    "coal_eur_per_mwh_th",
    "gas_burn_gwh_per_day",
    "local_day",
    "prior_years_normal",
    "switching_gas_price",
]
