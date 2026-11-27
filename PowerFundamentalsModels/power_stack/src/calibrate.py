"""Backtest and calibration of the stack against real DE-LU day-ahead prices.

Training: 2024-01-01 .. 2025-12-31 (local delivery days). Out of sample: 2026-01-01 .. latest.
Data-derived pieces (estimated on training only, no price fitting):
- availability factor per fuel and calendar month = 99.5th pct of hourly generation / fleet capacity
- thermal must-run per fuel and month = median generation in hours with price < 0.6 x c_ref
- pumped hydro usable power = 99.5th pct of generation; energy = 99th pct of daily pumping energy x eta
- import curve NI0, k: OLS of daily net imports on (daily mean price - c_ref)
Calibrated to price (free parameters, Nelder-Mead on training MAE): phi_inflex_solar, phi_inflex_wind,
b_sub, phi_merch, scar_A, scar_m0, kappa_chp.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import fleet, fuels, stack
from .units import BERLIN

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"
TRAIN = ("2024-01-01", "2025-12-31")
TEST_START = "2026-01-01"
GEN_FUEL = {"lignite": "gen_lignite", "coal": "gen_hard_coal", "gas": "gen_gas"}


def load_hourly() -> pd.DataFrame:
    h = pd.read_parquet(ROOT / "data" / "raw" / "smard" / "smard_hour_from_2023-01-01.parquet")
    loc = h.index.tz_convert(BERLIN)
    h["day"] = loc.tz_localize(None).normalize()
    h["month"] = loc.month
    h["wind"] = h.gen_wind_onshore + h.gen_wind_offshore
    h["solar"] = h.gen_solar
    h["mr_other"] = h[["gen_biomass", "gen_hydro", "gen_other_renewable", "gen_other_conventional"]].sum(1, min_count=4)
    return h


def fleet_capacity_by_fuel(days: pd.DatetimeIndex) -> pd.DataFrame:
    months = days.to_period("M").unique()
    rows = {}
    for m in months:
        f = fleet.fleet_on(m.to_timestamp() + pd.Timedelta(days=14))
        rows[m] = f.groupby("fuel").net_mw.sum()
    return pd.DataFrame(rows).T.fillna(0)


PHS_MWH = 40_000.0   # brief: "~40 GWh - verify". SMARD cannot verify reservoir size (daily pumping
                     # reaches 66 GWh = several cycles); kept as the brief's figure, flagged in REPORT.md


def remit_shape() -> dict:
    """Seasonal availability shape by fuel from Bloomberg REMIT (unavailable MW, Nov 2025 - Nov 2028
    incl. planned), normalised by market + reserve capacity (REMIT covers reserve units as well)."""
    o = pd.read_parquet(ROOT / "data" / "raw" / "bloomberg" / "outages_de_bsrch.parquet").set_index("Applicable Date")
    o.index = pd.to_datetime(o.index)
    pl = fleet.plants()
    allcap = pl[pl.status.eq("InBetrieb") | pl.reserve_now].groupby("fuel_de").net_mw.sum()
    cols = {"lignite": ("Lignite", "Braunkohle"), "coal": ("Coal", "Steinkohle"), "gas": ("Natural Gas", "Erdgas")}
    out = {}
    for f, (c, de) in cols.items():
        u = (o[c] / allcap[de]).groupby(o.index.month).mean()
        a = 1 - u
        out[f] = (a / a.max()).round(3).to_dict()
    return out


ECON_AVAIL_EFF = {"lignite": (0.376, 0.400, 3.5), "coal": (0.409, 0.338, 3.5)}   # fleet-mean eff, EF, VOM


def economic_availability(tr: pd.DataFrame, fl: pd.DataFrame, capm: pd.DataFrame, f: str, col: str,
                          margin: float = 25.0, min_hours: int = 20) -> dict:
    """Availability by calendar month = 90th pct of hourly output in hours where the price is at least
    `margin` EUR/MWh above the fleet-average SRMC (the units should be running), / fleet capacity.
    Months with fewer than `min_hours` such hours are left to the fallback."""
    eff, ef, vom = ECON_AVAIL_EFF[f]
    d = fl.reindex(tr.day.values)
    fuel = d.lignite.to_numpy() if f == "lignite" else d.coal.to_numpy()
    srmc = fuel / eff + ef / eff * d.eua.to_numpy() + vom
    run = tr.price_de_lu.to_numpy() > srmc + margin
    x = tr[run]
    per = x.day.dt.to_period("M")
    q = x[col].groupby(per).quantile(0.9)
    n = x[col].groupby(per).size()
    a = (q / capm[f].reindex(q.index))[n >= min_hours].clip(0.3, 0.95)
    return a.groupby(a.index.month).mean().round(3).to_dict()


def estimate_data_parts(h: pd.DataFrame, fl: pd.DataFrame) -> dict:
    tr = h[(h.day >= TRAIN[0]) & (h.day <= TRAIN[1])].dropna(subset=["price_de_lu", "load_actual"])
    capm = fleet_capacity_by_fuel(pd.DatetimeIndex(tr.day.unique()))
    per = tr.day.dt.to_period("M")
    avail, mr = {}, {}
    cref = fl.apply(stack.c_ref, axis=1)
    low = tr.price_de_lu < 0.6 * tr.day.map(cref)
    shape = remit_shape()
    for f, col in GEN_FUEL.items():
        # level: peak output over the whole training period / fleet capacity (peak hours are when the
        # fleet is needed); seasonal shape: REMIT unavailability (actual + planned), relative to its best month
        q = tr[col].groupby(per).quantile(0.995)
        level = float((q / capm[f].reindex(q.index)).max())
        avail[f] = {m: round(min(0.95, level * shape[f][m]), 3) for m in range(1, 13)}
        if f in ECON_AVAIL_EFF:
            # v2 (2026-11-18): lignite and coal from "in the money" hours. The REMIT shape understated the
            # summer outage season: the model ran 2-3 GW too much lignite and 1-2 GW too much coal.
            econ = economic_availability(tr, fl, capm, f, col)
            avail[f] = {m: econ.get(m, avail[f][m]) for m in range(1, 13)}
        m = tr[low][col].groupby(tr[low].month).median()
        m = m.reindex(range(1, 13))
        fallback = tr[col].groupby(tr.month).quantile(0.05)
        mr[f] = m.fillna(fallback).round(0).to_dict()
    avail["oil"] = {m: 0.9 for m in range(1, 13)}          # no oil generation series: assumption
    phs_p = tr.gen_pumped_storage.quantile(0.995)
    daily_pump = tr.pumped_storage_consumption.groupby(tr.day).sum()
    st = {"phs_mw": float(phs_p), "phs_mwh_charge": float(daily_pump.quantile(0.99)),
          "phs_capacity_list_mw": float(fleet.storage_on(pd.Timestamp("2025-07-01"))["phs_mw"])}
    return {"avail": avail, "mr": mr, "storage": st, "n_low_price_hours": int(low.sum())}


def fit_imports(h: pd.DataFrame, fl: pd.DataFrame) -> dict:
    flows = pd.read_parquet(ROOT / "data" / "raw" / "bloomberg" / "flows_net_daily_bbg.parquet")
    ni = -flows.sum(axis=1, min_count=10)                  # + = net import into DE
    tr = h[(h.day >= TRAIN[0]) & (h.day <= TRAIN[1])]
    px = tr.groupby("day").price_de_lu.mean()
    df = pd.DataFrame({"ni": ni, "x": px - fl.apply(stack.c_ref, axis=1)}).dropna()
    df = df.loc[TRAIN[0]:TRAIN[1]]
    X = np.c_[np.ones(len(df)), df.x]
    beta, *_ = np.linalg.lstsq(X, df.ni.to_numpy(), rcond=None)
    r2 = 1 - ((df.ni - X @ beta) ** 2).sum() / ((df.ni - df.ni.mean()) ** 2).sum()
    # spread to neighbours (descriptive, for the report)
    nb = tr.groupby("day").price_neighbours_avg.mean()
    sp = pd.DataFrame({"ni": ni, "spread": px - nb}).dropna().loc[TRAIN[0]:TRAIN[1]]
    b2 = np.polyfit(sp.spread, sp.ni, 1)
    return {"ni0": float(beta[0]), "ni_k": float(beta[1]), "r2": float(r2), "n_days": len(df),
            "ni_max": float(df.ni.max()), "ex_max": float(-df.ni.min()),
            "vs_neighbour_spread_slope_mw_per_eur": float(b2[0]), "vs_neighbour_spread_intercept": float(b2[1])}


def build_case(h: pd.DataFrame, fl: pd.DataFrame, parts: dict, start: str, end: str, kappa_chp: float = 1.0,
               storage: stack.Storage | None = None, anchor_mode: str = "gas") -> stack.Case:
    x = h[(h.day >= start) & (h.day <= end)].dropna(subset=["load_actual", "wind", "solar", "mr_other"])
    days = pd.DatetimeIndex(sorted(x.day.unique()))
    fleets = {}
    T = np.empty((len(days), len(stack.GRID)))
    for i, d in enumerate(days):
        key = d.to_period("M")
        if key not in fleets:
            fleets[key] = fleet.fleet_on(d)
        m = d.month
        av = {f: parts["avail"][f][m] if isinstance(parts["avail"][f], dict) and m in parts["avail"][f]
              else parts["avail"][f][str(m)] for f in parts["avail"]}
        mr = {f: (parts["mr"][f].get(m, parts["mr"][f].get(str(m))) * (kappa_chp if f == "gas" else 1.0))
              for f in parts["mr"]}
        T[i] = stack.thermal_curve(fleets[key], av, mr, fl.loc[d])
    cref = np.array([stack.c_ref(fl.loc[d]) for d in days])
    day_idx = np.searchsorted(days.values, x.day.values)
    if storage is None:
        s = parts["storage"]
        bat = fleet.storage_on(days[len(days) // 2])["battery_mw"]
        storage = stack.Storage(phs_mw=s["phs_mw"], phs_mwh=PHS_MWH, bat_mw=bat, bat_mwh=1.5 * bat)
    anchor = None
    if anchor_mode == "nb":     # neighbour block: ex-ante neighbour forward index (known before each month)
        from . import neighbours
        months = sorted(set(days.to_period("M")))
        anchor = neighbours.hourly_anchor(x.index, neighbours.ex_ante_monthly(months))
    return stack.Case(index=x.index, load=x.load_actual.to_numpy(), wind=x.wind.to_numpy(),
                      solar=x.solar.to_numpy(), mr=x.mr_other.to_numpy(), day_idx=day_idx, T=T, cref=cref,
                      storage=storage, days=days, anchor=anchor)


def subset_days(case: stack.Case, every: int = 2) -> stack.Case:
    keep_days = np.arange(len(case.days))[::every]
    m = np.isin(case.day_idx, keep_days)
    remap = -np.ones(len(case.days), dtype=int)
    remap[keep_days] = np.arange(len(keep_days))
    return stack.Case(index=case.index[m], load=case.load[m], wind=case.wind[m], solar=case.solar[m],
                      mr=case.mr[m], day_idx=remap[case.day_idx[m]], T=case.T[keep_days], cref=case.cref[keep_days],
                      storage=case.storage, days=case.days[keep_days],
                      anchor=None if case.anchor is None else case.anchor[m])


FREE = ["phi_inflex_solar", "phi_inflex_wind", "b_sub", "phi_merch", "scar_A", "scar_m0", "kappa_chp"]
BOUNDS = {"phi_inflex_solar": (0, 0.9), "phi_inflex_wind": (0, 0.9), "b_sub": (-150, 0), "phi_merch": (0, 0.6),
          "scar_A": (0, 50000), "scar_m0": (0.0, 0.5), "kappa_chp": (0.3, 2.0),
          "ni0": (-12000, 14000), "ni_k": (5, 1000)}


def metrics(y: pd.Series, yhat: pd.Series, resid: pd.Series | None = None) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "f": yhat}).dropna()
    loc = df.index.tz_convert(BERLIN)
    e = df.f - df.y

    def agg(g):
        return pd.DataFrame({"n": e.groupby(g).size(), "mae": e.abs().groupby(g).mean(),
                             "rmse": (e ** 2).groupby(g).mean() ** 0.5, "bias": e.groupby(g).mean(),
                             "neg_actual": (df.y < 0).groupby(g).mean(), "neg_model": (df.f < 0).groupby(g).mean(),
                             "zero_actual": (df.y.abs() < 0.01).groupby(g).mean(),
                             "zero_model": (df.f.abs() < 0.26).groupby(g).mean()})
    out = {"year": agg(loc.year).rename_axis("local_year"),
           "month": agg(loc.to_period("M").astype(str)).rename_axis("local_month"),
           "hour": agg(loc.hour).rename_axis("local_hour_start")}
    if resid is not None:
        b = pd.cut(resid.reindex(df.index) / 1000, [-60, -10, 0, 10, 20, 30, 40, 50, 90])
        out["resid_gw"] = agg(b).rename_axis("residual_load_gw")
    return out


def calibrate(h, fl, parts, imp, kappas=(1.0, 1.3, 1.6), maxiter=120, log=print, mode: str = "gas",
              start: dict | None = None) -> tuple[stack.Params, dict]:
    """Outer grid on kappa_chp (it changes the thermal curves), Nelder-Mead on the other free parameters.
    mode 'gas': import curve around the German gas anchor, ni0/ni_k fitted on daily flows (fixed).
    mode 'nb' : import curve around the ex-ante neighbour forward index; ni0/ni_k calibrated on prices
                (daily flows only validate)."""
    if mode == "nb":
        base = stack.Params(ni0=imp["vs_neighbour_spread_intercept"], ni_k=imp["vs_neighbour_spread_slope_mw_per_eur"],
                            ni_max=imp["ni_max"], ex_max=imp["ex_max"])
    else:
        base = stack.Params(ni0=imp["ni0"], ni_k=imp["ni_k"], ni_max=imp["ni_max"], ex_max=imp["ex_max"])
    if start:
        base = replace(base, **{k: v for k, v in start.items() if k in FREE and k != "kappa_chp"})
    names = [n for n in FREE if n != "kappa_chp"] + (["ni0", "ni_k"] if mode == "nb" else [])
    best = (np.inf, None, None)
    tried = []
    for kap in kappas:
        case = subset_days(build_case(h, fl, parts, *TRAIN, kappa_chp=kap, anchor_mode=mode), every=2)  # every 2nd day
        y = h.price_de_lu.reindex(case.index).to_numpy()

        def to_params(z):
            vals = {n: float(np.clip(v, *BOUNDS[n])) for n, v in zip(names, z)}
            return replace(base, kappa_chp=kap, **vals)

        def obj(z):
            r = stack.run(case, to_params(z))
            return float(np.nanmean(np.abs(r.price.to_numpy() - y)))

        z0 = [getattr(base, n) for n in names]
        res = minimize(obj, z0, method="Nelder-Mead",
                       options={"maxiter": maxiter, "xatol": 1e-2, "fatol": 1e-3,
                                "initial_simplex": None})
        P = to_params(res.x)
        tried.append({"kappa_chp": kap, "mae": res.fun, **{n: getattr(P, n) for n in names}})
        log(f"kappa {kap}: train MAE {res.fun:.2f}  {[round(getattr(P, n), 3) for n in names]}")
        if res.fun < best[0]:
            best = (res.fun, P, kap)
    return best[1], {"train_mae": best[0], "grid": tried}
