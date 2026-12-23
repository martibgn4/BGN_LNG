"""Forward runs: fair value of future delivery periods under historical weather years.

For a pricing date t and delivery hours H:
- fuels: the forward settlement on t of the contract covering each delivery month. TTF and API2 use the
  monthly contract when listed, else the Cal contract. EUA uses the December contract of the delivery
  year. Gasoil uses the front month.
- fleet: units in the market at the delivery date (src/fleet.py). From 2026, the Bundesnetzagentur
  expected additions (gas, batteries, pumped hydro) are added, and the expected closures of units that
  are now operating are removed (ZuUndRueckbau.xlsx, 05.11.2026).
- weather: each historical year 2015-2025 gives hourly load factors (generation / installed capacity in
  that month), a load shape and hydro output. Weather-year dates are shifted by whole days so weekdays
  line up with the delivery year; public holidays are not aligned.
- capacity: monthly wind/solar capacity at the delivery month (src/capacity.py, extrapolated, approved).
- demand: the weather-year load scaled so its annual mean equals the trailing-12-month mean DE-LU load
  as of t. Year-to-year level differences (economy) are removed; the seasonal and hourly shape is kept.
- must-run biomass, other RES, other conventional: average 2025 profile by (month, weekday, hour).
- availability, thermal must-run, imports, storage, bid parameters: from the calibration (Task B).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibrate as cal
from . import capacity, fleet, fuels, stack
from .units import BERLIN

ROOT = Path(__file__).resolve().parents[1]
WEATHER_YEARS = list(range(2015, 2026))
ZUB = ROOT / "data" / "raw" / "plants" / "bnetza_zu_und_rueckbau_20261117.xlsx"


# ------------------------------------------------------------------ weather years
def weather_panel() -> pd.DataFrame:
    """Hourly 2015-2025: load factors on/off/solar, load, hydro. Index UTC."""
    a = pd.read_parquet(ROOT / "data" / "raw" / "smard" / "smard_hour_DE_2015_2022.parquet")
    b = pd.read_parquet(ROOT / "data" / "raw" / "smard" / "smard_hour_from_2023-01-01.parquet")
    b = b[b.index < pd.Timestamp("2026-01-01", tz=BERLIN)]
    cols = ["gen_wind_onshore", "gen_wind_offshore", "gen_solar", "load_actual", "gen_hydro"]
    h = pd.concat([a[cols], b[cols]]).sort_index()
    h = h[~h.index.duplicated()]
    cap = capacity.hourly_capacity(h.index)
    out = pd.DataFrame(index=h.index)
    out["lf_on"] = (h.gen_wind_onshore / cap.wind_on).clip(0, 1)
    out["lf_off"] = (h.gen_wind_offshore / cap.wind_off).clip(0, 1)
    out["lf_sol"] = (h.gen_solar / cap.solar).clip(0, 1)
    out["load"] = h.load_actual
    out["hydro"] = h.gen_hydro
    out = out.interpolate(limit=3)
    # Structural break (ASSUMPTION, REPORT.md): grid-fed solar and offshore load factors drop from 2023
    # (solar ~0.104 -> ~0.091: self-consumption and negative-price curtailment; offshore ~0.40 -> ~0.33:
    # curtailment and wakes). Rescale 2015-2022 to the 2023-2025 mean so that old weather years carry
    # weather variation, not the old feed-in level.
    yr = out.index.tz_convert(BERLIN).year
    for c in ("lf_sol", "lf_off"):
        old, new = out.loc[yr < 2023, c].mean(), out.loc[(yr >= 2023) & (yr <= 2025), c].mean()
        out.loc[yr < 2023, c] *= new / old
    out.attrs["regime_scaling"] = "lf_sol, lf_off for 2015-2022 scaled to 2023-2025 mean"
    return out


def _align(year_src: int, year_dst: int) -> int:
    """Days to add to source dates so that weekdays match the destination year (within +-3 days)."""
    d0 = pd.Timestamp(f"{year_src}-01-01").dayofweek
    d1 = pd.Timestamp(f"{year_dst}-01-01").dayofweek
    k = (d0 - d1) % 7
    return -k if k <= 3 else 7 - k


def weather_year_inputs(panel: pd.DataFrame, wy: int, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """Map delivery hours (UTC) to weather-year wy by local wall clock (date shifted for weekday
    alignment). Feb 29 and DST gaps fall back to the nearest available hour."""
    loc = hours.tz_convert(BERLIN).tz_localize(None)
    src = panel.copy()
    src_loc = src.index.tz_convert(BERLIN).tz_localize(None)
    src = src[~src_loc.duplicated()].set_axis(src_loc[~src_loc.duplicated()])
    out = []
    for y in sorted(set(loc.year)):
        m = loc.year == y
        shift = _align(wy, y)
        # same month/day/hour in wy, then shift by `shift` days
        tgt = loc[m]
        try:
            base = pd.to_datetime({"year": np.full(m.sum(), wy), "month": tgt.month, "day": tgt.day,
                                   "hour": tgt.hour}, errors="coerce")
        except Exception:
            base = pd.Series(pd.NaT, index=range(m.sum()))
        base = pd.DatetimeIndex(base).fillna(pd.Timestamp(f"{wy}-02-28 00:00")) + pd.Timedelta(days=shift)
        base = base.where(base.year == wy, base - pd.Timedelta(days=7) * np.sign(base.year - wy))
        rows = src.reindex(base, method="nearest", tolerance=pd.Timedelta(hours=2))
        out.append(rows.set_axis(hours[m]))
    return pd.concat(out)


# ------------------------------------------------------------------ fleet and fuels at a date
def expected_changes() -> dict:
    v = pd.read_excel(ZUB, header=None, sheet_name=0)
    yrs = v.iloc[5, 1:6].astype(int).tolist()
    add = {}
    for i in range(6, 12):
        name = str(v.iloc[i, 0])
        add[name] = dict(zip(yrs, v.iloc[i, 1:6].fillna(0).astype(float).tolist()))
    w = pd.read_excel(ZUB, header=None, sheet_name=1)
    hdr = w.index[w.iloc[:, 0].astype(str).str.startswith("MaStR-Nr. der Stromerzeugungseinheit")]
    clos = w.iloc[hdr[-1] + 1:].dropna(subset=[0, 5])
    clos.columns = ["mastr_id", "operator", "name", "category", "fuel", "mw"]
    return {"additions": add, "closures": clos}


def fleet_for(date: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """(thermal units, extra battery MW) for a delivery date, including expected changes from 2026."""
    f = fleet.fleet_on(min(date, pd.Timestamp("2026-11-05")))
    extra_bat = 0.0
    if date > pd.Timestamp("2026-11-05"):
        ch = expected_changes()
        y = date.year
        gas_add = sum(v for k, v in ch["additions"].get("Erdgas", {}).items() if k <= y)
        bat_add = sum(v for k, v in ch["additions"].get("Batteriespeicher", {}).items() if k <= y)
        if gas_add > 0:   # new gas: modelled as CCGT of the delivery vintage (assumption)
            p = fleet.TECH["CCGT"]
            eff = float(np.clip(p["a"] + p["b"] * (y - p["y0"]), p["lo"], p["hi"]))
            f = pd.concat([f, pd.DataFrame([{"mastr_id": "EXPECTED_GAS", "name": "expected gas additions",
                                             "tech": "CCGT", "fuel": "gas", "net_mw": gas_add,
                                             "year_commissioned": y, "chp": "Ja", "eff": eff, "ef": 0.202,
                                             "vom": p["vom"], "status": "expected"}])], ignore_index=True)
        # closures: KVBG closures start in 2028 per the BNetzA table; other categories are removed when
        # the unit is operating today (the per-unit year is not in the file, so all are taken by the
        # delivery year 2027 = a conservative reading, stated in REPORT.md)
        cl = ch["closures"]
        cl = cl[~cl.category.astype(str).str.startswith("Kohleausstieg") | (y >= 2028)]
        ids = set()
        for s in cl.mastr_id.astype(str):
            ids |= {x.strip() for x in s.split(",")}
        f = f[~f.mastr_id.isin(ids)]
        extra_bat = bat_add
    return f, extra_bat


def _contract_px(series: str, period: str, asof: pd.Timestamp) -> float | None:
    f = fuels._settles(series, extra=series == "gasoil_m")
    f = f[(f.period.astype(str) == period) & (f.date <= asof)]
    return None if f.empty else float(f.sort_values("date").px.iloc[-1])


def fuel_curve(asof: pd.Timestamp, months: list[pd.Period]) -> pd.DataFrame:
    """Forward fuels per delivery month known at the close of `asof`."""
    spot = pd.read_parquet(fuels.bb.RAW / "spot_daily.parquet")
    fx = float(spot.eurusd.loc[:asof].dropna().iloc[-1])
    gasoil_front = fuels.front("gasoil_m", 1, "M", extra=True).loc[:asof].dropna().iloc[-1]
    rows = {}
    for m in months:
        ttf = _contract_px("ttf_m", str(m), asof) or _contract_px("ttf_y", str(m.year), asof)
        api2 = _contract_px("api2_m", str(m), asof) or _contract_px("api2_y", str(m.year), asof)
        eua = _contract_px("eua_dec", str(m.year), asof)
        rows[m] = {"ttf": ttf, "gas": ttf + fuels.GAS_ADDON_HHV,
                   "coal": api2 / fx / fuels.API2_MWH_PER_T + fuels.COAL_TRANSPORT_TH,
                   "eua": eua, "oil": gasoil_front / fx / fuels.GASOIL_MWH_PER_T, "lignite": fuels.LIGNITE_TH,
                   "api2_usd_t": api2, "eurusd": fx}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ run
def load_calibration(tag: str | None = None) -> dict:
    """tag None = data/derived/calibration.json (the model in use); else calibration_<tag>.json."""
    name = "calibration.json" if tag is None else f"calibration_{tag}.json"
    return json.load(open(cal.OUT / name))


def must_run_profile(h: pd.DataFrame, hours: pd.DatetimeIndex) -> np.ndarray:
    """Biomass + other RES + other conventional: 2025 mean by (month, weekday, hour)."""
    x = h[(h.day >= "2025-01-01") & (h.day <= "2025-12-31")]
    loc = x.index.tz_convert(BERLIN)
    v = x[["gen_biomass", "gen_other_renewable", "gen_other_conventional"]].sum(1)
    prof = v.groupby([loc.month, loc.dayofweek >= 5, loc.hour]).mean()
    l2 = hours.tz_convert(BERLIN)
    keys = list(zip(l2.month, l2.dayofweek >= 5, l2.hour))
    return prof.reindex(keys).to_numpy()


def trailing_load(h: pd.DataFrame, asof: pd.Timestamp) -> float:
    x = h.load_actual[(h.day <= asof) & (h.day > asof - pd.Timedelta(days=365))]
    return float(x.mean())


def build_forward_case(asof: pd.Timestamp, hours: pd.DatetimeIndex, wy: int, calib: dict, h: pd.DataFrame,
                       panel: pd.DataFrame, overrides: dict | None = None) -> stack.Case:
    """overrides: optional dict to switch input groups for attribution:
    fuel (DataFrame by month), avail_delta (fuel -> {month: delta}), load_level (float), cap_scale (float),
    cap_scale_solar (float)."""
    ov = overrides or {}
    parts = calib["data_parts"]
    P = stack.Params(**calib["params"])
    w = weather_year_inputs(panel, wy, hours)
    cap = capacity.hourly_capacity(hours)
    loc = hours.tz_convert(BERLIN)
    days = pd.DatetimeIndex(sorted(set(loc.tz_localize(None).normalize())))
    months = sorted(set(days.to_period("M")))
    fc = ov.get("fuel", None)
    if fc is None:
        fc = fuel_curve(asof, months)
    wy_mean = panel.load[panel.index.tz_convert(BERLIN).year == wy].mean()
    level = ov.get("load_level", trailing_load(h, asof))
    load = (w.load / wy_mean * level).to_numpy()
    cs = ov.get("cap_scale", 1.0)
    wind = (w.lf_on * cap.wind_on + w.lf_off * cap.wind_off).to_numpy() * cs
    css = ov.get("cap_scale_solar", 1.0)              # capture-rate runs: scale installed solar
    solar = (w.lf_sol * cap.solar).to_numpy() * cs * css
    mr = must_run_profile(h, hours) + w.hydro.to_numpy()
    T = np.empty((len(days), len(stack.GRID)))
    cref = np.empty(len(days))
    fleets = {}
    av_delta = ov.get("avail_delta", {})
    for i, d in enumerate(days):
        key = d.to_period("M")
        if key not in fleets:
            fleets[key] = fleet_for(d)
        units, _ = fleets[key]
        m = d.month
        av = {f: parts["avail"][f][str(m)] + av_delta.get(f, {}).get(str(key), 0.0) for f in parts["avail"]}
        mr_th = {f: parts["mr"][f][str(m)] * (P.kappa_chp if f == "gas" else 1.0) for f in parts["mr"]}
        fd = fc.loc[key]
        T[i] = stack.thermal_curve(units, av, mr_th, fd)
        cref[i] = stack.c_ref(fd)
    day_idx = np.searchsorted(days.values, loc.tz_localize(None).normalize().values)
    s = parts["storage"]
    _, extra_bat = fleets[months[len(months) // 2]]
    bat = fleet.storage_on(min(days[0], pd.Timestamp("2026-11-05")))["battery_mw"] + extra_bat
    st = stack.Storage(phs_mw=s["phs_mw"], phs_mwh=cal.PHS_MWH, bat_mw=bat, bat_mwh=1.5 * bat)
    freeze = solar_freeze_mw()
    sol_scale = np.minimum(1.0, freeze / (cap.solar.to_numpy() * cs * css))
    anchor = None
    if calib.get("mode") == "nb":
        # neighbour block: the neighbour forward index on `asof` for each delivery month. Overrides:
        # nb_index (Series by month, for attribution), anchor_shift ({'YYYY-MM': EUR/MWh}, for scenarios)
        from . import neighbours
        idx = ov.get("nb_index")
        if idx is None:
            idx = neighbours.index_price(asof, months)
        shift = ov.get("anchor_shift", {})
        idx = pd.Series({m: idx[m] + shift.get(str(m), 0.0) for m in idx.index})
        anchor = neighbours.hourly_anchor(hours, idx)
    return stack.Case(index=hours, load=load, wind=wind, solar=solar, mr=mr, day_idx=day_idx, T=T, cref=cref,
                      storage=st, days=days, sol_scale=sol_scale, anchor=anchor)


def solar_freeze_mw() -> float:
    """Mean monthly solar capacity over the calibration period (2024-2025): the non-curtailable stock."""
    m = capacity.monthly_capacity()
    return float(m.solar.loc["2024-01":"2025-12"].mean())


def delivery_hours(start: str, end_exclusive: str) -> pd.DatetimeIndex:
    a = pd.Timestamp(start, tz=BERLIN).tz_convert("UTC")
    b = pd.Timestamp(end_exclusive, tz=BERLIN).tz_convert("UTC")
    return pd.date_range(a, b, freq="h", inclusive="left")


def is_peak(index: pd.DatetimeIndex) -> np.ndarray:
    """EEX Phelix DE peak: Monday-Friday 08:00-20:00 local (holidays included)."""
    loc = index.tz_convert(BERLIN)
    return (loc.dayofweek < 5) & (loc.hour >= 8) & (loc.hour < 20)


def run_weather_years(asof, hours, calib, h, panel, years=WEATHER_YEARS, overrides=None) -> pd.DataFrame:
    """Hourly model price for each weather year: DataFrame (hours x years)."""
    P = stack.Params(**calib["params"])
    out = {}
    for wy in years:
        case = build_forward_case(asof, hours, wy, calib, h, panel, overrides)
        out[wy] = stack.run(case, P).price
    return pd.DataFrame(out)
