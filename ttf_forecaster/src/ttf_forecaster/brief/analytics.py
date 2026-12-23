"""Analytics of the LNG morning brief. Pure functions of ``BriefData`` + ``configs/brief.yaml``; no I/O.

Conventions: dates are local (Europe/Amsterdam) naive days; curve frames are (trade date x delivery month start).
Price changes are always on a FIXED contract (the one that is prompt today), never across a roll.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.brief.data import BriefData
from ttf_forecaster.features.calendar import front_months, monthly_last_trade_dates
from ttf_forecaster.models import behaviour_states as bs

NO_HOL = np.array([], dtype="datetime64[D]")
LAGS = {"1d": 1, "1w": 5, "1m": 21}


# ---------------------------------------------------------------------------------------------------------------
# Contracts and continuous series
# ---------------------------------------------------------------------------------------------------------------

def last_trade_dates(hub: str, months: pd.DatetimeIndex, contracts: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Local last trading date per delivery month: vendor dates where stored, else the configured exchange rule."""
    rule = (cfg.get("expiry") or {}).get(hub)
    if rule is None:
        c = contracts.loc[contracts["hub"] == hub] if len(contracts) else None
        return monthly_last_trade_dates(months, hub=hub, contracts=c if c is not None and len(c) else None,
                                        bdays_before=2, holidays=NO_HOL)
    if rule["rule"] == "day_of_prior_month":
        d = (months - pd.offsets.MonthBegin(1)) + pd.Timedelta(days=int(rule["day"]) - 1)
        d = pd.DatetimeIndex([x if x.weekday() < 5 else x - pd.offsets.BDay(1) for x in d])
    elif rule["rule"] == "last_bday_two_months_prior":
        d = pd.DatetimeIndex([(m - pd.offsets.MonthBegin(1)) - pd.offsets.BDay(1) for m in months])
    else:
        raise ValueError(f"unknown expiry rule {rule}")
    return pd.Series(d, index=months)


def prompt_months(hub: str, wide: pd.DataFrame, contracts: pd.DataFrame, cfg: dict[str, Any],
                  roll_offset: int = -1) -> pd.Series:
    """Delivery month that is prompt on each date (``roll_offset=-1``: still trading that day)."""
    months = pd.date_range(wide.columns.min(), wide.columns.max() + pd.offsets.MonthBegin(3), freq="MS")
    ltd = last_trade_dates(hub, months, contracts, cfg)
    fm = front_months(pd.DatetimeIndex(wide.index), ltd, roll_offset_bdays=roll_offset, holidays=NO_HOL)
    return pd.Series(fm, index=wide.index)


def nearby(wide: pd.DataFrame, front: pd.Series, k: int = 1) -> pd.Series:
    """Level of the k-th nearby (k=1 prompt) on each date."""
    cols = wide.columns
    out = np.full(len(wide), np.nan)
    for i, (d, m) in enumerate(front.items()):
        tgt = m + pd.DateOffset(months=k - 1)
        if tgt in cols:
            out[i] = wide.at[d, tgt]
    return pd.Series(out, index=wide.index)


def fixed_change(wide: pd.DataFrame, month: pd.Timestamp, lag: int) -> float:
    """Change of ONE contract over ``lag`` sessions (NaN if it did not settle then)."""
    if month not in wide.columns:
        return np.nan
    s = wide[month].dropna()
    return float(s.iloc[-1] - s.iloc[-1 - lag]) if len(s) > lag else np.nan


def strip(wide: pd.DataFrame, months: list[pd.Timestamp]) -> pd.Series:
    """Hours-agnostic arithmetic mean of a strip of months (NaN when any month is missing)."""
    have = [m for m in months if m in wide.columns]
    if len(have) < len(months):
        return pd.Series(np.nan, index=wide.index)
    return wide[have].mean(axis=1, skipna=False)


def seasons(as_of_date: pd.Timestamp) -> dict[str, list[pd.Timestamp]]:
    """Next quarter, next summer (Apr-Sep), next full winter (Oct-Mar) and next calendar year after ``as_of_date``."""
    m0 = as_of_date.to_period("M").to_timestamp() + pd.offsets.MonthBegin(1)
    q = (m0 - pd.offsets.MonthBegin(1)).quarter
    qs = pd.Timestamp(m0.year, 3 * q + 1, 1) if q < 4 else pd.Timestamp(m0.year + 1, 1, 1)
    sy = m0.year if m0.month <= 4 else m0.year + 1
    wy = m0.year if m0.month <= 10 else m0.year + 1
    cy = m0.year + 1
    rng = lambda s, n: list(pd.date_range(s, periods=n, freq="MS"))  # noqa: E731
    qlab = f"Q{qs.quarter}-{str(qs.year)[2:]}"
    return {qlab: rng(qs, 3), f"Sum-{str(sy)[2:]}": rng(pd.Timestamp(sy, 4, 1), 6),
            f"Win-{str(wy)[2:]}": rng(pd.Timestamp(wy, 10, 1), 6), f"Cal-{str(cy)[2:]}": rng(pd.Timestamp(cy, 1, 1), 12)}


def mlabel(m: pd.Timestamp) -> str:
    return m.strftime("%b-%y")


# ---------------------------------------------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------------------------------------------

FX_CARRY_ROWS = 3


def _fx(b: BriefData, sid: str, index: pd.Index) -> pd.Series:
    s = b.obs.get(sid, pd.Series(dtype=float)).dropna()
    if s.empty:
        return pd.Series(np.nan, index=index, dtype=float)
    return s.reindex(s.index.union(index)).ffill(limit=FX_CARRY_ROWS).reindex(index)


def fx_series(b: BriefData, index: pd.Index) -> tuple[pd.Series, pd.Series]:
    """EURUSD and EURGBP on ``index``, the last print carried forward up to ``FX_CARRY_ROWS`` dates.

    The store publishes FX the next business day at 19:00 (registry rule), so the latest settle day has no FX print
    yet. Without the carry, every converted price of that day was NaN and the board silently fell back to the day
    before: $/MMBtu levels one day stale and day-on-day changes over a different pair of days than the native price
    (found 2026-11-20: TTF +3.61 EUR/MWh d/d shown as -1.52 $/MMBtu). The carried rate moves the converted level by
    the day's FX move only (typically < 0.5 %)."""
    return _fx(b, "fx.eurusd.spot_usd_per_eur", index), _fx(b, "fx.eurgbp.spot_gbp_per_eur", index)


def to_usd_mmbtu(values: pd.Series | pd.DataFrame, unit: str, eurusd: pd.Series, eurgbp: pd.Series,
                 cfg: dict[str, Any]) -> pd.Series | pd.DataFrame:
    k = cfg["conversions"]
    ax = 0 if isinstance(values, pd.DataFrame) else None
    if unit == "USD/MMBtu":
        return values
    if unit == "EUR/MWh":
        f = eurusd / k["mmbtu_per_mwh"]
    elif unit == "GBp/therm":
        f = (eurusd / eurgbp) / 100.0 / k["mmbtu_per_therm"]
    elif unit == "USD/bbl":
        f = 1.0 / k["mmbtu_per_bbl"]
    else:
        raise ValueError(f"no $/MMBtu conversion for {unit}")
    return values.mul(f, axis=ax) if ax is not None else values * f


def to_eur_mwh(values: pd.Series | pd.DataFrame, unit: str, eurusd: pd.Series, eurgbp: pd.Series,
               cfg: dict[str, Any]) -> pd.Series | pd.DataFrame:
    """Any gas/oil price quote in EUR/MWh (day-by-day FX). Brent is converted on its energy content (oil-equivalent)."""
    if unit == "EUR/MWh":
        return values
    usd = to_usd_mmbtu(values, unit, eurusd, eurgbp, cfg)
    f = cfg["conversions"]["mmbtu_per_mwh"] / eurusd
    return usd.mul(f, axis=0) if isinstance(usd, pd.DataFrame) else usd * f


def conv(key: str | float | None, cfg: dict[str, Any]) -> float:
    """Factor from a stored unit to the brief's unit. Keys: ``mcm`` (mcm -> GWh), ``t`` (t LNG -> GWh), ``t_twh``
    (t LNG -> TWh), ``m3k`` (thousand m3 LNG -> GWh), ``k`` (thousands); a number is used as is."""
    k = cfg["conversions"]
    if key is None:
        return 1.0
    if isinstance(key, (int, float)):
        return float(key)
    return {"mcm": k["gwh_per_mcm"], "t": k["lng_mwh_per_t"] / 1e3, "t_twh": k["lng_mwh_per_t"] / 1e6,
            "m3k": 1e3 * k["lng_t_per_m3"] * k["lng_mwh_per_t"] / 1e3, "k": 1e-3}[key]


# ---------------------------------------------------------------------------------------------------------------
# Price board, spreads
# ---------------------------------------------------------------------------------------------------------------

def percentile_rank(s: pd.Series, value: float, window: int = 252) -> float:
    h = s.dropna().iloc[-window:]
    return float((h < value).mean() * 100) if len(h) > 20 and np.isfinite(value) else np.nan


def zscore_change(s: pd.Series, lag: int, window: int = 252) -> float:
    """Latest ``lag``-session change of ``s`` in units of its trailing stdev of ``lag``-changes."""
    s = s.dropna()
    d = s.diff(lag)
    sd = d.iloc[-window - 1:-1].std()
    return float(d.iloc[-1] / sd) if len(d) > lag + 20 and sd > 0 else np.nan


@dataclass
class Prompt:
    hub: str
    month: pd.Timestamp
    level: pd.Series     # continuous prompt level (native units)
    usd: pd.Series       # continuous prompt level in $/MMBtu (Brent on energy content)


def prompts(b: BriefData, cfg: dict[str, Any]) -> dict[str, Prompt]:
    out = {}
    for hub in cfg["hubs"]:
        w = b.curves.get(hub)
        if w is None or w.empty:
            continue
        fm = prompt_months(hub, w, b.contracts, cfg)
        lvl = nearby(w, fm)
        unit = b.units[hub]
        eurusd, eurgbp = fx_series(b, w.index)
        usd = to_usd_mmbtu(lvl, unit, eurusd, eurgbp, cfg)
        out[hub] = Prompt(hub, fm.iloc[-1], lvl, usd)
    return out


def price_board(b: BriefData, cfg: dict[str, Any], pr: dict[str, Prompt]) -> pd.DataFrame:
    rows = []
    for hub, label in cfg["hubs"].items():
        if hub not in pr:
            continue
        p, w = pr[hub], b.curves[hub]
        unit = b.units[hub]
        eurusd, eurgbp = fx_series(b, w.index)
        we = to_eur_mwh(w, unit, eurusd, eurgbp, cfg)  # every hub in EUR/MWh, converted day by day
        wu = to_usd_mmbtu(w, unit, eurusd, eurgbp, cfg)  # and in $/MMBtu (headlines), also day by day
        lvl_e = to_eur_mwh(p.level, unit, eurusd, eurgbp, cfg)
        native = float(w[p.month].dropna().iloc[-1])
        last = float(we[p.month].dropna().iloc[-1])
        nat_unit = {"USD/MMBtu": "$/MMBtu", "GBp/therm": "p/th", "USD/bbl": "$/bbl"}.get(unit, unit)
        r = {"hub": label, "contract": mlabel(p.month), "last": last,
             "usd_mmbtu": float(p.usd.dropna().iloc[-1]) if p.usd.notna().any() else np.nan,
             "native": f"{native:,.3f} {nat_unit}" if unit != "EUR/MWh" else "", "native_value": native}
        for k, lag in LAGS.items():
            r[f"chg_{k}"] = fixed_change(we, p.month, lag)
            r[f"chg_{k}_usd"] = fixed_change(wu, p.month, lag)
        r["pct_1y"] = percentile_rank(lvl_e, last)
        r["z_1w"] = zscore_change(lvl_e, 5)
        r["pct_1y_usd"] = percentile_rank(p.usd, r["usd_mmbtu"])
        r["z_1w_usd"] = zscore_change(p.usd, 5)
        rows.append(r)
    ttf = b.curves["TTF"]
    fx_d, _ = fx_series(b, ttf.index)
    eurusd = float(b.obs["fx.eurusd.spot_usd_per_eur"].dropna().iloc[-1])
    for name, months in seasons(ttf.index[-1]).items():
        s = strip(ttf, months).dropna()
        if s.empty:
            continue
        su = (s * fx_d.reindex(s.index) / cfg["conversions"]["mmbtu_per_mwh"]).dropna()
        chg = lambda x, lag: float(x.iloc[-1] - x.iloc[-1 - lag]) if len(x) > lag else np.nan  # noqa: E731
        rows.append({"hub": f"TTF {name}", "contract": name, "native": "", "last": float(s.iloc[-1]),
                     "usd_mmbtu": float(s.iloc[-1]) * eurusd / cfg["conversions"]["mmbtu_per_mwh"],
                     **{f"chg_{k}": chg(s, lag) for k, lag in LAGS.items()},
                     **{f"chg_{k}_usd": chg(su, lag) for k, lag in LAGS.items()},
                     "pct_1y": percentile_rank(s, float(s.iloc[-1])), "z_1w": zscore_change(s, 5),
                     "pct_1y_usd": percentile_rank(su, float(su.iloc[-1])) if len(su) else np.nan,
                     "z_1w_usd": zscore_change(su, 5)})
    return pd.DataFrame(rows)


def spreads(b: BriefData, cfg: dict[str, Any], pr: dict[str, Prompt]) -> pd.DataFrame:
    """Daily history of the spreads a desk watches (columns), on prompt levels."""
    ttf = b.curves["TTF"]
    idx = ttf.index
    eurusd, _ = fx_series(b, idx)
    ttf_usd = pr["TTF"].usd
    out = pd.DataFrame(index=idx)
    if "JKM" in pr:
        # JKM prompt delivers one month later than TTF prompt for half of each month; compare SAME delivery month.
        jkm = b.curves["JKM"].reindex(idx).ffill(limit=3)
        fm = prompt_months("JKM", b.curves["JKM"], b.contracts, cfg).reindex(idx).ffill()
        ttf_same = pd.Series([ttf.at[d, m] if m in ttf.columns else np.nan for d, m in fm.items()], index=idx)
        jk = pd.Series([jkm.at[d, m] if m in jkm.columns else np.nan for d, m in fm.items()], index=idx)
        out["JKM-TTF $/MMBtu"] = jk - ttf_same * eurusd / cfg["conversions"]["mmbtu_per_mwh"]
    if "HH" in pr:
        out["TTF-HH $/MMBtu"] = ttf_usd - pr["HH"].usd.reindex(idx).ffill(limit=3)
    if "NBP" in pr:
        out["NBP-TTF $/MMBtu"] = pr["NBP"].usd.reindex(idx).ffill(limit=3) - ttf_usd
    for hub in ("THE", "PEG", "PSV", "PVB"):
        if hub in pr:
            out[f"{hub}-TTF EUR/MWh"] = pr[hub].level.reindex(idx).ffill(limit=3) - pr["TTF"].level
    fm = prompt_months("TTF", ttf, b.contracts, cfg)
    out["TTF M1-M2 EUR/MWh"] = nearby(ttf, fm, 1) - nearby(ttf, fm, 2)
    ss = seasons(idx[-1])
    sum_k = next(k for k in ss if k.startswith("Sum"))
    win_k = next(k for k in ss if k.startswith("Win"))
    out[f"TTF {sum_k} - {win_k} EUR/MWh"] = strip(ttf, ss[sum_k]) - strip(ttf, ss[win_k])
    if "Brent" in pr and "JKM" in pr:
        out["JKM slope to Brent %"] = 100 * pr["JKM"].level.reindex(idx).ffill(limit=3) / pr["Brent"].level.reindex(idx).ffill(limit=3)
    return out


def spread_table(sp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in sp.columns:
        s = sp[c].dropna()
        if s.empty:
            continue
        v = float(s.iloc[-1])
        unit = next((u for u in ("$/MMBtu", "EUR/MWh", "%") if c.endswith(u)), "")
        rows.append({"spread": c[: len(c) - len(unit)].strip() if unit else c, "unit": unit, "last": v, "chg_1w": float(s.iloc[-1] - s.iloc[-6]) if len(s) > 5 else np.nan,
                     "avg_1y": float(s.iloc[-252:].mean()), "pct_1y": percentile_rank(s, v), "z_1w": zscore_change(s, 5)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Inter-basin arbitrage and US cargo economics
# ---------------------------------------------------------------------------------------------------------------

def latest(w: pd.DataFrame, d: pd.Timestamp, m: pd.Timestamp) -> float:
    """Latest settle of month ``m`` published on or before ``d`` (hubs settle/publish on different days)."""
    if m not in w.columns:
        return np.nan
    s = w.loc[:d, m].dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def freight_cost(rate_usd_d: float | pd.Series, route: dict[str, Any], cfg: dict[str, Any]) -> float | pd.Series:
    return rate_usd_d * route["round_trip_days"] / cfg["freight"]["delivered_mmbtu"] + route["other_costs_usd_mmbtu"]


def arb_strip(b: BriefData, cfg: dict[str, Any], n_months: int = 12) -> pd.DataFrame:
    """Per delivery month: Europe vs Asia netbacks from the US Gulf at today's front freight, and the US cargo margin
    over the short-run cost (``hh_multiplier`` x HH). ASSUMED freight model (configs/brief.yaml)."""
    ttf, jkm, hh = b.curves["TTF"], b.curves.get("JKM"), b.curves.get("HH")
    if jkm is None or hh is None:
        return pd.DataFrame()
    d = ttf.index[-1]
    eurusd = float(b.obs["fx.eurusd.spot_usd_per_eur"].dropna().iloc[-1])
    routes = cfg["freight"]["routes"]
    fr = {k: float(b.obs[r["series"]].dropna().iloc[-1]) for k, r in routes.items() if r["series"] in b.obs}
    c_eu = freight_cost(fr.get("usg_nwe", np.nan), routes["usg_nwe"], cfg) + cfg["freight"]["regas_usd_mmbtu"]
    c_as = freight_cost(fr.get("usg_nasia", np.nan), routes["usg_nasia"], cfg)
    jm = prompt_months("JKM", jkm, b.contracts, cfg).iloc[-1]
    rows = []
    for m in pd.date_range(jm, periods=n_months, freq="MS"):
        t = latest(ttf, d, m) * eurusd / cfg["conversions"]["mmbtu_per_mwh"]
        j, h = latest(jkm, d, m), latest(hh, d, m)
        ne, na = t - c_eu, j - c_as
        best = np.nanmax([ne, na]) if np.isfinite([ne, na]).any() else np.nan
        rows.append({"month": m, "ttf_usd": t, "jkm": j, "hh": h, "netback_eu": ne, "netback_asia": na,
                     "asia_minus_eu": na - ne, "us_cost": cfg["us_fob"]["hh_multiplier"] * h + cfg["us_fob"]["variable_usd_mmbtu"],
                     "us_margin": best - (cfg["us_fob"]["hh_multiplier"] * h + cfg["us_fob"]["variable_usd_mmbtu"])})
    out = pd.DataFrame(rows)
    out.attrs.update({"cost_eu": c_eu, "cost_asia": c_as, "freight": fr})
    return out


def arb_history(b: BriefData, cfg: dict[str, Any], sp: pd.DataFrame) -> pd.DataFrame:
    """Daily history of the prompt Asia-minus-Europe netback and the freight differential behind it."""
    routes = cfg["freight"]["routes"]
    idx = sp.index
    fr = {k: b.obs.get(r["series"], pd.Series(dtype=float)).reindex(idx, method="ffill") for k, r in routes.items()}
    c_eu = freight_cost(fr["usg_nwe"], routes["usg_nwe"], cfg) + cfg["freight"]["regas_usd_mmbtu"]
    c_as = freight_cost(fr["usg_nasia"], routes["usg_nasia"], cfg)
    out = pd.DataFrame({"JKM-TTF": sp.get("JKM-TTF $/MMBtu"), "freight diff (Asia-EU)": c_as - c_eu}, index=idx)
    out["Asia-EU netback"] = out["JKM-TTF"] - out["freight diff (Asia-EU)"]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------------------------------------------

def _mmdd(idx: pd.DatetimeIndex) -> pd.Index:
    return pd.Index(idx.strftime("%m-%d"))


def storage_pct(b: BriefData, geo: str) -> pd.Series:
    inv = b.obs.get(f"storage.{geo}.inventory_twh")
    wgv = b.obs.get(f"storage.{geo}.working_gas_volume_twh")
    if inv is None or wgv is None:
        return pd.Series(dtype=float)
    return (100 * inv / wgv.ffill()).dropna()


def seasonal_frame(s: pd.Series, years: int = 5) -> tuple[pd.DataFrame, int]:
    """(MM-DD x year) values for the current gas-storage year and the ``years`` before (calendar years)."""
    s = s.dropna()
    cy = s.index[-1].year
    df = pd.DataFrame({"v": s.values, "y": s.index.year, "k": _mmdd(s.index)}, index=s.index)
    df = df.loc[df["y"] >= cy - years]
    wide = df.pivot_table(index="k", columns="y", values="v", aggfunc="last").sort_index()
    wide = wide.drop(index="02-29", errors="ignore")
    return wide, cy


def storage_view(b: BriefData, cfg: dict[str, Any]) -> dict[str, Any]:
    pct = storage_pct(b, "eu")
    inv = b.obs["storage.eu.inventory_twh"].dropna()
    wgv = float(b.obs["storage.eu.working_gas_volume_twh"].dropna().iloc[-1])
    wide, cy = seasonal_frame(pct)
    prev = [y for y in wide.columns if y < cy][-5:]
    last_d = pct.index[-1]
    k = last_d.strftime("%m-%d")
    cur = float(pct.iloc[-1])
    avg5 = float(wide.loc[k, prev].mean())
    ly = float(wide.loc[k, cy - 1]) if (cy - 1) in wide.columns else np.nan
    net = (b.obs.get("storage.eu.injection_gwhd", pd.Series(dtype=float)) -
           b.obs.get("storage.eu.withdrawal_gwhd", pd.Series(dtype=float))).dropna()
    net7 = float(net.iloc[-7:].mean()) if len(net) else np.nan
    nw, _ = seasonal_frame(net.rolling(7, min_periods=5).mean())
    net7_5y = float(nw.loc[k, [y for y in prev if y in nw.columns]].mean()) if k in nw.index else np.nan
    # Projection to winter end: today's inventory plus each prior year's realised daily change over the same dates.
    end = pd.Timestamp(f"{last_d.year + (1 if last_d.month > 3 else 0)}-{cfg['storage']['winter_end']}")
    paths = {}
    for y in prev:
        off = last_d.year - y
        a, z = last_d - pd.DateOffset(years=off), end - pd.DateOffset(years=off)
        hist = inv.loc[a:z]
        if len(hist) < 0.9 * (z - a).days:
            continue
        chg = hist.diff().fillna(0.0).cumsum()
        chg.index = chg.index + pd.DateOffset(years=off)
        paths[y] = 100 * (float(inv.iloc[-1]) + chg) / wgv
    proj = pd.DataFrame(paths)
    countries = []
    for g in cfg["storage"]["countries"]:
        p = storage_pct(b, g)
        if p.empty:
            continue
        w, c = seasonal_frame(p)
        kk = p.index[-1].strftime("%m-%d")
        pv = [y for y in w.columns if y < c][-5:]
        countries.append({"country": g.upper(), "pct_full": float(p.iloc[-1]),
                          "chg_1w_pp": float(p.iloc[-1] - p.iloc[-8]) if len(p) > 7 else np.nan,
                          "vs_5y_pp": float(p.iloc[-1] - w.loc[kk, pv].mean()) if kk in w.index else np.nan,
                          "vs_ly_pp": float(p.iloc[-1] - w.loc[kk, c - 1]) if kk in w.index and (c - 1) in w.columns else np.nan,
                          "twh": float(b.obs[f"storage.{g}.inventory_twh"].dropna().iloc[-1])})
    return {"pct": pct, "wide": wide, "cy": cy, "prev": prev, "date": last_d, "cur": cur, "avg5": avg5, "ly": ly,
            "inv_twh": float(inv.iloc[-1]), "wgv_twh": wgv, "net7": net7, "net7_5y": net7_5y, "net": net,
            "proj": proj, "end": end, "countries": pd.DataFrame(countries)}


# ---------------------------------------------------------------------------------------------------------------
# Flows, LNG, freight: generic "level vs recent vs last year" rows
# ---------------------------------------------------------------------------------------------------------------

def despike(s: pd.Series, k: float = 4.0, window: int = 15) -> pd.Series:
    """Drop isolated bad prints: a positive series' point above ``k`` x its centred rolling median (e.g. the
    2026-10-05 EU send-out print of 103,637 GWh/d, STATUS open data checks)."""
    s = s.dropna()
    med = s.rolling(window, center=True, min_periods=3).median()
    bad = (med > 0) & (s > k * med)
    return s.loc[~bad]


def obs_series(b: BriefData, sid: str) -> pd.Series:
    s = b.obs.get(sid)
    return despike(s) if s is not None else pd.Series(dtype=float)


def level_row(b: BriefData, sid: str, label: str, unit: str, agg: int = 7, scale: float = 1.0) -> dict[str, Any] | None:
    return series_row(obs_series(b, sid) * scale, label, unit, agg)


def series_row(s: pd.Series, label: str, unit: str, agg: int = 7) -> dict[str, Any] | None:
    s = s.dropna()
    if s.empty:
        return None
    last_d = s.index[-1]
    cur = float(s.iloc[-agg:].mean())
    prior30 = float(s.iloc[-30 - agg:-agg].mean()) if len(s) > 30 + agg else np.nan
    ly = s.loc[last_d - pd.DateOffset(years=1) - pd.Timedelta(days=agg - 1): last_d - pd.DateOffset(years=1)]
    lyv = float(ly.mean()) if len(ly) else np.nan
    return {"series": label, "unit": unit, "last_date": last_d.date(), "last": float(s.iloc[-1]),
            f"avg_{agg}d": cur, "vs_prior_30d": cur - prior30, "vs_last_year": cur - lyv,
            "vs_ly_pct": 100 * (cur / lyv - 1) if np.isfinite(lyv) and lyv > 0 else np.nan}


def table(b: BriefData, spec: list[tuple], cfg: dict[str, Any], agg: int = 7) -> pd.DataFrame:
    """Rows ``(series_id, label, unit, conversion key)``; every row of one spec list shares one unit."""
    rows = [level_row(b, sid, lab, unit, agg, conv(rest[0] if rest else None, cfg)) for sid, lab, unit, *rest in spec]
    return pd.DataFrame([r for r in rows if r])


def spec_series(b: BriefData, spec: list[tuple], cfg: dict[str, Any], n: int | None = None) -> dict[str, pd.Series]:
    """{label: series in the spec's unit} for charts."""
    return {lab: obs_series(b, sid) * conv(rest[0] if rest else None, cfg) for sid, lab, _, *rest in spec[:n]}


GWHD = "GWh/d"
SUPPLY = [("flow.no.exit_total_mcmd", "Norway exits, total", GWHD, "mcm"),
          ("flow.no.exit_to_de_mcmd", "Norway to DE", GWHD, "mcm"),
          ("flow.no.exit_to_uk_mcmd", "Norway to UK", GWHD, "mcm"),
          ("flow.no.exit_to_others_mcmd", "Norway to BE/FR/other", GWHD, "mcm"),
          ("lng.eu.sendout_gwhd", "EU LNG send-out", GWHD),
          ("prod.nl.gas_production_mcmd", "NL production", GWHD, "mcm"),
          ("flow.ru.to_ce_europe_mcmd", "Russia to CE (TurkStream etc.)", GWHD, "mcm"),
          ("flow.ru.to_se_europe_mcmd", "Russia to SE Europe", GWHD, "mcm"),
          ("flow.gb.bacton_iuk_to_be_mcmd", "IUK Bacton to BE", GWHD, "mcm")]
STOCKS = [("lng.eu.terminal_inventory_1000m3", "EU LNG tank inventory", "GWh", "m3k"),
          ("lng.global.afloat_20d_volume_t", "LNG afloat > 20 days (floating storage proxy)", "GWh", "t"),
          ("lng.global.afloat_30d_volume_t", "LNG afloat > 30 days", "GWh", "t")]
GLOBAL_LNG = [("lng.global.exports_t_per_d", "Global exports", GWHD, "t"),
              ("lng.us.exports_t_per_d", "US exports", GWHD, "t"),
              ("lng.qatar.exports_t_per_d", "Qatar exports", GWHD, "t"),
              ("lng.global.imports_t_per_d", "Global imports", GWHD, "t"),
              ("lng.nwe.imports_t_per_d", "NW Europe imports", GWHD, "t"),
              ("lng.nasia.imports_t_per_d", "North Asia imports", GWHD, "t"),
              ("lng.china.imports_t_per_d", "China imports", GWHD, "t"),
              ("lng.japan.imports_t_per_d", "Japan imports", GWHD, "t"),
              ("lng.korea.imports_t_per_d", "South Korea imports", GWHD, "t"),
              ("lng.taiwan.imports_t_per_d", "Taiwan imports", GWHD, "t"),
              ("lng.india.imports_t_per_d", "India imports", GWHD, "t"),
              ("lng.amer_to_nwe.flow_t_per_d", "Americas to NWE", GWHD, "t"),
              ("lng.amer_to_nasia.flow_t_per_d", "Americas to N Asia", GWHD, "t"),
              ("lng.amer_to_med.flow_t_per_d", "Americas to Med", GWHD, "t")]
TRANSITS = [("lng.panama.laden_transits_count", "Panama laden transits", "vessels/d"),
            ("lng.suez.laden_transits_count", "Suez laden transits", "vessels/d"),
            ("lng.cape.laden_transits_count", "Cape laden transits", "vessels/d")]
FREIGHT = [("freight.blng1_aus_jpn.front_future_usd_per_d", "BLNG1 Aus-Japan", "k$/d", "k"),
           ("freight.blng2_usg_cont.front_future_usd_per_d", "BLNG2 USG-Continent", "k$/d", "k"),
           ("freight.blng3_usg_jpn.front_future_usd_per_d", "BLNG3 USG-Japan", "k$/d", "k")]
DEMAND = [("gas.gb.power_station_mcmd", "GB gas for power", GWHD, "mcm"),
          ("gas.it.power_burn_gwhd", "IT gas for power", GWHD),
          ("gas.es.power_burn_gwhd", "ES gas for power", GWHD),
          ("demand.fr.total_gwhd", "FR total demand", GWHD),
          ("demand.fr.ldz_gwhd", "FR LDZ demand", GWHD),
          ("demand.nl.industry_h_mcmd", "NL industry (H-gas)", GWHD, "mcm")]


def lng_imports_by_region(b: BriefData, cfg: dict[str, Any], window: int = 30) -> pd.DataFrame:
    """Cargoes and energy (TWh, from tonnes at ``lng_mwh_per_t``) landed by region over the last ``window`` days vs a year ago."""
    rows = []
    f = conv("t_twh", cfg)
    for reg in ("nwe", "iberia", "med", "nordic_baltic", "turkey"):
        ton, cnt = b.obs.get(f"lng.region.{reg}.imports_tonnes"), b.obs.get(f"lng.region.{reg}.imports_cargoes_count")
        if ton is None:
            continue
        end = ton.dropna().index[-1]  # the obs index runs ahead (climatology normals): stop at the last arrival day
        ton, cnt = ton.loc[:end].fillna(0.0), (cnt.loc[:end].fillna(0.0) if cnt is not None else None)
        a = end - pd.Timedelta(days=window - 1)
        ly_a, ly_e = end - pd.DateOffset(years=1) - pd.Timedelta(days=window - 1), end - pd.DateOffset(years=1)
        rows.append({"region": reg.replace("_", "/").upper(),
                     "cargoes_30d": float(cnt.loc[a:end].sum()) if cnt is not None else np.nan,
                     "cargoes_30d_ly": float(cnt.loc[ly_a:ly_e].sum()) if cnt is not None else np.nan,
                     "twh_30d": float(ton.loc[a:end].sum()) * f, "twh_30d_ly": float(ton.loc[ly_a:ly_e].sum()) * f})
    return pd.DataFrame(rows)


def latest_two_runs(fc: pd.DataFrame, sid: str, model: str | None = None, member: str | None = None,
                    min_gap_h: float = 20.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latest run of ``sid`` and the latest run at least ``min_gap_h`` hours older (day-over-day revision)."""
    g = fc.loc[fc["series_id"] == sid]
    if model is not None:
        g = g.loc[g["model"] == model]
    if member is not None:
        g = g.loc[g["member"] == member]
    if g.empty:
        return g, g
    runs = g.groupby("issue_time")["value"].count()
    runs = runs[runs > 0.5 * runs.max()].index.sort_values()  # drop partial runs
    if not len(runs):
        return g.iloc[:0], g.iloc[:0]
    last = runs[-1]
    older = [r for r in runs if (last - r) >= pd.Timedelta(hours=min_gap_h)]
    prev = g.loc[g["issue_time"] == older[-1]] if older else g.iloc[:0]
    return g.loc[g["issue_time"] == last], prev


def daily(run: pd.DataFrame, how: str = "mean") -> pd.Series:
    """Daily aggregate of one run; days with under 80 % of the usual number of points (first/last partial days of an
    hourly run) are dropped so a partial day never looks like a demand or wind collapse."""
    if run.empty:
        return pd.Series(dtype=float)
    d = run.dropna(subset=["value"])
    d = d.assign(day=d["valid_time"].dt.tz_convert("Europe/Amsterdam").dt.tz_localize(None).dt.normalize())
    g = d.groupby("day")["value"]
    n = g.count()
    return g.agg(how).loc[n >= 0.8 * n.median()]


def gassco_outages(b: BriefData, cfg: dict[str, Any], days: int = 14) -> pd.DataFrame:
    """Planned / unplanned Norwegian reductions over the next ``days`` days, GWh/d (the sheet is in mcm/d)."""
    out = {}
    for kind in ("planned", "unplanned"):
        run, _ = latest_two_runs(b.forecasts, f"outage.no.gassco_{kind}_mcmd")
        s = daily(run)
        today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
        out[kind] = s.loc[today: today + pd.Timedelta(days=days - 1)] * conv("mcm", cfg)
    return pd.DataFrame(out)


def arrivals(b: BriefData, cfg: dict[str, Any], windows: tuple[int, ...] = (7, 14, 30)) -> pd.DataFrame:
    """Laden vessels declaring a European port, by declared-ETA window, in the latest and the previous fleet snapshot
    (COMDTY:SHIP). Snapshot regions: NWE, and EU = the rest of Europe (disjoint). Declared destinations change; this is
    the visible pipeline, not a forecast of arrivals."""
    f = b.fleet
    if f.empty:
        return pd.DataFrame()
    snaps = sorted(f["snapshot_time"].unique())
    rows = []
    for label, regs in (("Europe (NWE + rest)", {"NWE", "EU"}), ("NWE", {"NWE"})):
        for w in windows:
            r = {"region": label, "window": f"{w}d"}
            for tag, snap in (("now", snaps[-1]), ("prev", snaps[-2] if len(snaps) > 1 else None)):
                if snap is None:
                    r[f"cargoes_{tag}"], r[f"gwh_{tag}"] = np.nan, np.nan
                    continue
                s = f.loc[(f["snapshot_time"] == snap) & (f["laden"] == True)]  # noqa: E712
                sel = s.loc[s["declared_destination_region"].isin(regs) & s["declared_eta"].notna()
                            & (s["declared_eta"] <= snap + pd.Timedelta(days=w))]
                r[f"cargoes_{tag}"], r[f"gwh_{tag}"] = float(len(sel)), float(sel["cargo_volume"].sum()) * conv("t", cfg)
            rows.append(r)
    s = f.loc[(f["snapshot_time"] == snaps[-1]) & (f["laden"] == True)]  # noqa: E712
    out = pd.DataFrame(rows)
    out.attrs.update({"snapshot": pd.Timestamp(snaps[-1]), "prev": pd.Timestamp(snaps[-2]) if len(snaps) > 1 else None,
                      "laden": len(s), "undeclared_share": float(s["declared_destination_region"].isna().mean()) if len(s) else np.nan})
    return out


def diversions(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    return table(b, [("lng.diversions.eu.into_count_14d", "Diverted INTO Europe, last 14d", "cargoes"),
                     ("lng.diversions.eu.away_count_14d", "Diverted AWAY from Europe, last 14d", "cargoes")], cfg, agg=1)


# ---------------------------------------------------------------------------------------------------------------
# Weather, EFOR demand and renewables
# ---------------------------------------------------------------------------------------------------------------

def normals(b: BriefData, geo: str, which: str = "10y") -> pd.Series:
    n = b.obs.get(f"weather.{geo}.hdd18_normals_{which}_degc_day")
    if n is None:
        return pd.Series(dtype=float)
    n = n.dropna()
    return pd.Series(n.values, index=_mmdd(n.index)).groupby(level=0).last()


def hdd_view(b: BriefData, cfg: dict[str, Any], geo: str) -> dict[str, Any]:
    w = cfg["weather"]
    sid = f"weather.{geo}.hdd18_degc_day"
    run, prev = latest_two_runs(b.forecasts, sid, model=w["model"])
    today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    horizon = pd.date_range(today, periods=int(w["horizon_days"]), freq="D")
    f, p = daily(run).reindex(horizon), daily(prev).reindex(horizon)
    lo = daily(latest_two_runs(b.forecasts, sid, model="ECMWF_ENSEMBLE_MIN")[0]).reindex(horizon)
    hi = daily(latest_two_runs(b.forecasts, sid, model="ECMWF_ENSEMBLE_MAX")[0]).reindex(horizon)
    nm = normals(b, geo, w["normal"])
    norm = pd.Series(nm.reindex(_mmdd(horizon)).values, index=horizon)
    obs = b.obs.get(f"weather.{geo}.hdd18_obs_degc_day", pd.Series(dtype=float)).dropna().iloc[-21:]
    obs_norm = pd.Series(nm.reindex(_mmdd(obs.index)).values, index=obs.index) if len(obs) else obs
    wk1, wk2 = horizon[:7], horizon[7:14]
    both = f.notna() & p.notna()
    return {"forecast": f, "prev": p, "lo": lo, "hi": hi, "normal": norm, "obs": obs, "obs_normal": obs_norm,
            "issue": run["issue_time"].iloc[0] if len(run) else None, "prev_issue": prev["issue_time"].iloc[0] if len(prev) else None,
            "anom_wk1": float((f - norm).loc[wk1].sum()), "anom_wk2": float((f - norm).loc[wk2].sum(min_count=1)),
            "revision": float((f - p)[both].sum()) if both.any() else np.nan, "rev_days": int(both.sum())}


def hdd_table(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for geo in [cfg["weather"]["region"], *cfg["weather"]["countries"]]:
        v = hdd_view(b, cfg, geo)
        if v["issue"] is None:
            continue
        rows.append({"area": geo.upper(), "hdd_next7": float(v["forecast"].iloc[:7].sum()),
                     "anom_wk1": v["anom_wk1"], "anom_wk2": v["anom_wk2"], "revision_dod": v["revision"],
                     "issue": v["issue"].strftime("%d %b")})
    return pd.DataFrame(rows)


def _efor_daily(b: BriefData, cfg: dict[str, Any], sid: str, scale: float = 1.0) -> tuple[pd.Series, pd.Series, Any]:
    e = cfg["efor"]
    for model, member in ((e["model"], e["member"]), (e["model"], "deterministic"), ("EFOR_GFS", e["member"]),
                          ("EFOR_GFS", "deterministic")):  # not every series is served for every model/member
        run, prev = latest_two_runs(b.forecasts, sid, model=model, member=member)
        if len(run):
            return daily(run) * scale, daily(prev) * scale, run["issue_time"].iloc[0]
    return pd.Series(dtype=float), pd.Series(dtype=float), None


def efor_view(b: BriefData, cfg: dict[str, Any], days: int = 14) -> dict[str, Any]:
    today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    horizon = pd.date_range(today, periods=days, freq="D")
    out: dict[str, Any] = {"horizon": horizon}
    gas, gas_p, issues = {}, {}, set()
    for c in cfg["efor"]["gas_demand"]:
        s, p, iss = _efor_daily(b, cfg, f"efor.{c}.gas_rescom_bbg_mcmd", conv("mcm", cfg))
        if s.empty:
            continue
        gas[c.upper()], gas_p[c.upper()] = s.reindex(horizon), p.reindex(horizon)
        issues.add(iss)
    gdf = pd.DataFrame(gas)
    out["gas"], out["gas_prev"] = gdf.loc[gdf.notna().all(axis=1)], pd.DataFrame(gas_p)
    wind, wind_p = {}, {}
    sids = set(b.forecasts["series_id"].unique())
    for c in cfg["efor"]["wind"]:
        sid = next((s for s in sorted(sids) if s.startswith(f"efor.{c}.wind_gen_")), None)
        if sid is None:
            continue
        s, p, _ = _efor_daily(b, cfg, sid, 1e-3)
        wind[c.upper()], wind_p[c.upper()] = s.reindex(horizon), p.reindex(horizon)
    out["wind"], out["wind_prev"] = pd.DataFrame(wind), pd.DataFrame(wind_p)
    res = {}
    for c in cfg["efor"]["residual_load"]:
        ld = next((s for s in sorted(sids) if s.startswith(f"efor.{c}.load_")), None)
        wd = next((s for s in sorted(sids) if s.startswith(f"efor.{c}.wind_gen_")), None)
        sd = next((s for s in sorted(sids) if s.startswith(f"efor.{c}.solar_gen_")), None)
        if not (ld and wd):
            continue
        load = _efor_daily(b, cfg, ld, 1e-3)[0].reindex(horizon)
        ren = _efor_daily(b, cfg, wd, 1e-3)[0].reindex(horizon)
        if sd:
            ren = ren + _efor_daily(b, cfg, sd, 1e-3)[0].reindex(horizon).fillna(0.0)
        res[c.upper()] = load - ren
    out["residual"] = pd.DataFrame(res)
    out["issue"] = max((i for i in issues if i is not None), default=None)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Power and fuel switching
# ---------------------------------------------------------------------------------------------------------------

def fuel_switching(b: BriefData, cfg: dict[str, Any], pr: dict[str, Prompt]) -> pd.DataFrame:
    p = cfg["power"]
    idx = b.curves["TTF"].index
    eurusd, _ = fx_series(b, idx)
    gas = pr["TTF"].level
    # Inputs publish on different days (API2/EUA/FX can trail TTF by a session): carry each forward up to 3 sessions so the
    # latest row is complete; ``attrs["asof"]`` records the date each input really comes from.
    raw = {"coal": b.obs.get("price.coal_api2.m1_usd_t", pd.Series(dtype=float)),
           "eua": b.obs.get("price.eua.front_eur_t", pd.Series(dtype=float)),
           "power": b.obs.get(p["base_power_series"], pd.Series(dtype=float))}
    asof = {k: (s.dropna().index.max() if s.notna().any() else None) for k, s in raw.items()}
    eurusd = eurusd.ffill(limit=3)
    coal = raw["coal"].reindex(idx).ffill(limit=3) / eurusd / cfg["conversions"]["coal_mwh_per_t"]
    eua = raw["eua"].reindex(idx).ffill(limit=3)
    powr = raw["power"].reindex(idx).ffill(limit=3)
    eg, ec = p["gas_efficiency"], p["coal_efficiency"]
    gas_cost = gas / eg + eua * p["gas_t_co2_per_mwh_th"] / eg
    coal_cost = coal / ec + eua * p["coal_t_co2_per_mwh_th"] / ec
    out = pd.DataFrame({"TTF": gas, "coal_eur_mwh_th": coal, "EUA": eua, "power_base_m1": powr,
                        "clean_spark": powr - gas_cost, "clean_dark": powr - coal_cost,
                        "switch_price": eg * coal_cost - eua * p["gas_t_co2_per_mwh_th"]}, index=idx)
    out.attrs["asof"] = {"TTF": idx[-1], **asof}
    return out


def switching_table(b: BriefData, cfg: dict[str, Any], pr: dict[str, Prompt], fs: pd.DataFrame
                    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fuel switching in two single-unit tables, (thermal EUR/MWh of fuel, electric EUR/MWh of power), plus the raw
    exchange quotes. Each line at its own latest print; inputs carried forward up to 3 sessions in ``fs``."""
    p = cfg["power"]
    eg, ec = p["gas_efficiency"], p["coal_efficiency"]
    der = fs.dropna(subset=["TTF"])

    def row(label: str, unit: str, s: pd.Series, source: str, nd: int = 2) -> dict[str, Any] | None:
        s = s.dropna()
        if s.empty:
            return None
        return {"item": label, "unit": unit, "value": float(s.iloc[-1]), "as_of": s.index[-1].strftime("%a %d %b"),
                "chg_1d": float(s.iloc[-1] - s.iloc[-2]) if len(s) > 1 else np.nan,
                "chg_1w": float(s.iloc[-1] - s.iloc[-6]) if len(s) > 5 else np.nan, "source": source, "_nd": nd}

    coal_obs = b.obs.get("price.coal_api2.m1_usd_t", pd.Series(dtype=float)).dropna()
    eua_obs = b.obs.get("price.eua.front_eur_t", pd.Series(dtype=float)).dropna()
    th = [row(f"TTF {mlabel(pr['TTF'].month)} (prompt)", "EUR/MWh", pr["TTF"].level, "ICE Endex settle"),
          row("API2 coal M1", "EUR/MWh", fs["coal_eur_mwh_th"].reindex(coal_obs.index.intersection(fs.index)),
              f"XA1 $/t / EURUSD / {cfg['conversions']['coal_mwh_per_t']} MWh/t"),
          row("Carbon cost, gas", "EUR/MWh", eua_obs * p["gas_t_co2_per_mwh_th"], f"EUA x {p['gas_t_co2_per_mwh_th']} t/MWh"),
          row("Carbon cost, coal", "EUR/MWh", eua_obs * p["coal_t_co2_per_mwh_th"], f"EUA x {p['coal_t_co2_per_mwh_th']} t/MWh"),
          row("Coal-to-gas switch price", "EUR/MWh", der["switch_price"], "derived"),
          row("TTF minus switch price", "EUR/MWh", der["TTF"] - der["switch_price"], "derived")]
    el = [row("German base power M1", "EUR/MWh", b.obs.get(p["base_power_series"], pd.Series(dtype=float)), "EEX FPA2 settle"),
          row(f"Gas plant cost ({eg:.0%}, fuel + CO2)", "EUR/MWh",
              der["TTF"] / eg + der["EUA"] * p["gas_t_co2_per_mwh_th"] / eg, "derived"),
          row(f"Coal plant cost ({ec:.0%}, fuel + CO2)", "EUR/MWh",
              der["coal_eur_mwh_th"] / ec + der["EUA"] * p["coal_t_co2_per_mwh_th"] / ec, "derived"),
          row("Clean spark spread", "EUR/MWh", der["clean_spark"], "power - gas plant cost"),
          row("Clean dark spread", "EUR/MWh", der["clean_dark"], "power - coal plant cost")]
    qt = [row("API2", "$/t", coal_obs, "ICE XA1"), row("EUA", "EUR/t", eua_obs, "ICE MO1"),
          row("EURUSD", "USD/EUR", b.obs.get("fx.eurusd.spot_usd_per_eur", pd.Series(dtype=float)), "Bloomberg", 4)]
    mk = lambda rows: pd.DataFrame([r for r in rows if r])  # noqa: E731
    return mk(th), mk(el), mk(qt)


def to_delivery_day(s: pd.Series) -> pd.Series:
    """Re-date a day-ahead index from auction day to delivery day.

    Bloomberg dates the daily day-ahead indices by AUCTION day, so the store's day D holds delivery D+1. Checked
    2026-11-20 for every market in ``power_da`` (D-080): DE, FR, NL and BE equal SMARD's delivery-day means exactly
    after a one-day shift (correlation 1.000, vs 0.63-0.77 unshifted); PL correlates 0.98 (PLN vs SMARD's EUR); and in
    all nine series (also IT, ES, Nordpool, GB) the cheapest store day is Saturday, i.e. Sunday delivery.
    """
    if s is None or s.empty:
        return pd.Series(dtype=float) if s is None else s
    out = s.copy()
    out.index = out.index + pd.Timedelta(days=1)
    return out


def power_da(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    """Day-ahead base prices by delivery day, all in EUR/MWh (GB converted from GBP at the auction day's EURGBP)."""
    rows = []
    _, eurgbp = fx_series(b, b.obs.index)
    for c in cfg["power_da"]:
        if c == "gb":
            s = obs_series(b, "price.power_gb.da_gbp_mwh")
            s = s / eurgbp.ffill().reindex(s.index)
        else:
            s = obs_series(b, f"price.power_{c}.da_eur_mwh")
        r = series_row(to_delivery_day(s), c.upper(), "EUR/MWh", agg=7)
        if r:
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Risk: realised / implied / HAR vol, cone, behaviour state
# ---------------------------------------------------------------------------------------------------------------

def front_fixed_returns(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    """Research front (roll 5 bdays before expiry): level, within-contract log return, days to expiry, M1-M2."""
    w = b.curves["TTF"]
    fm = prompt_months("TTF", w, b.contracts, cfg, roll_offset=5)
    pm = prompt_months("TTF", w, b.contracts, cfg, roll_offset=-1)
    months = pd.date_range(w.columns.min(), w.columns.max() + pd.offsets.MonthBegin(3), freq="MS")
    ltd = last_trade_dates("TTF", months, b.contracts, cfg)
    lvl = nearby(w, fm, 1)
    held = fm.shift(1)
    ret = pd.Series(np.nan, index=w.index)
    for i in range(1, len(w)):
        m = held.iloc[i]
        if m in w.columns:
            ret.iloc[i] = np.log(w.iat[i, w.columns.get_loc(m)]) - np.log(w.iat[i - 1, w.columns.get_loc(m)])
    bd = lambda a, z: np.busday_count(a.values.astype("datetime64[D]"), z.values.astype("datetime64[D]"))  # noqa: E731
    days = pd.Series(w.index, index=w.index)
    return pd.DataFrame({"level": lvl, "ret": ret, "front": fm,
                         "bdays_front": bd(days, pd.Series(ltd.reindex(fm).values, index=w.index)),
                         "bdays_prompt": bd(days, pd.Series(ltd.reindex(pm).values, index=w.index)),
                         "m1_m2": lvl - nearby(w, fm, 2)}, index=w.index)


def realised_vol(ret: pd.Series, n: int) -> pd.Series:
    return ret.rolling(n, min_periods=int(0.8 * n)).std() * np.sqrt(252)


def har_forecast(ret: pd.Series, h: int = 20, years: int = 5) -> tuple[float, pd.Series]:
    """HAR(1,5,22) in logs (OLS) on the last ``years``: forecast of annualised realised vol over the next ``h``
    sessions. The price-only benchmark that no fundamentals model beat (H5, D-061)."""
    r = ret.dropna()
    rv1 = (r.abs() * np.sqrt(252)).clip(lower=1e-4)
    rv5, rv22 = realised_vol(r, 5), realised_vol(r, 22)
    fut = r[::-1].rolling(h, min_periods=h).std()[::-1].shift(-1) * np.sqrt(252)
    x = np.log(pd.DataFrame({"rv1": rv1, "rv5": rv5, "rv22": rv22})).replace(-np.inf, np.nan)
    df = x.assign(y=np.log(fut)).dropna().iloc[-252 * years:]
    a = np.column_stack([np.ones(len(df)), df[["rv1", "rv5", "rv22"]].to_numpy()])
    beta, *_ = np.linalg.lstsq(a, df["y"].to_numpy(), rcond=None)
    resid_var = float(np.var(df["y"].to_numpy() - a @ beta))
    xl = x.dropna()
    fc_hist = pd.Series(np.exp(np.column_stack([np.ones(len(xl)), xl.to_numpy()]) @ beta + resid_var / 2), index=xl.index)
    return float(fc_hist.iloc[-1]), fc_hist


def vol_view(b: BriefData, cfg: dict[str, Any]) -> dict[str, Any]:
    f = front_fixed_returns(b, cfg)
    rv20, rv60 = realised_vol(f["ret"], 20), realised_vol(f["ret"], 60)
    har, har_hist = har_forecast(f["ret"])
    iv = b.obs.get("vol.ttf.m1_atm_implied_pct", pd.Series(dtype=float)).dropna()
    lvl = float(f["level"].dropna().iloc[-1])
    sig = har
    cone = {h: (lvl * np.exp(-z * sig * np.sqrt(h / 252)), lvl * np.exp(z * sig * np.sqrt(h / 252)))
            for h in (5, 20) for z in (1.0,)}
    cone2 = {h: (lvl * np.exp(-2 * sig * np.sqrt(h / 252)), lvl * np.exp(2 * sig * np.sqrt(h / 252))) for h in (5, 20)}
    return {"front": f, "rv20": rv20, "rv60": rv60, "har": har, "har_hist": har_hist, "iv": iv, "level": lvl,
            "front_month": f["front"].iloc[-1], "cone1": cone, "cone2": cone2}


def behaviour_view(front: pd.DataFrame) -> dict[str, Any]:
    """Chill/normal/hot states (D-070) recomputed on today's store: refit each 1 Jan/1 Jul on prior data, filtered."""
    x = pd.DataFrame({"price__rvol_5d": realised_vol(front["ret"], 5).where(front["ret"].rolling(5).count() >= 4),
                      "price__rvol_60d": realised_vol(front["ret"], 60), "price__ret_1d": front["ret"],
                      "calendar__bdays_to_front_expiry": front["bdays_front"].astype(float),
                      "calendar__bdays_to_prompt_expiry": front["bdays_prompt"].astype(float),
                      "curve__m1_m2": front["m1_m2"]})
    x.index = pd.DatetimeIndex(x.index).tz_localize("Europe/Amsterdam").tz_convert("UTC")
    p, fits = bs.pit_states(x, first_fit=str(x.index[0].tz_convert("Europe/Amsterdam").year + 2) + "-01-01")
    from ttf_forecaster.pipelines.behaviour_tests import markov_event_probability  # noqa: PLC0415
    last = p.iloc[[-1]]
    fit = fits[last["fit_date"].iloc[0]]
    p.index = p.index.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    return {"p": p, "state": bs.STATES[int(last["state"].iloc[0])], "probs": last[[f"p_{s}" for s in bs.STATES]].iloc[0],
            "days_in_state": int(last["days_in_state"].iloc[0]), "durations": fit.expected_durations,
            "p_hot_5": float(markov_event_probability(last, fits, h=5).iloc[0]),
            "transmat": fit.transmat}


# ---------------------------------------------------------------------------------------------------------------
# Positioning
# ---------------------------------------------------------------------------------------------------------------

def open_interest(b: BriefData) -> dict[str, float]:
    if b.oi.empty:
        return {}
    tot = b.oi.sum(axis=1, min_count=1).dropna()
    vol = b.volume.sum(axis=1, min_count=1).dropna() if not b.volume.empty else pd.Series(dtype=float)
    return {"oi_total": float(tot.iloc[-1]), "oi_chg_1w": float(tot.iloc[-1] - tot.iloc[-6]) if len(tot) > 5 else np.nan,
            "oi_pct_1y": percentile_rank(tot, float(tot.iloc[-1])),
            "vol_5d": float(vol.iloc[-5:].mean()) if len(vol) else np.nan,
            "vol_60d": float(vol.iloc[-60:].mean()) if len(vol) else np.nan, "oi_series": tot}



# ---------------------------------------------------------------------------------------------------------------
# Inflation and fixed income (configs/sources/bloomberg_macro.yaml). Yields and rates in %, changes in basis points.
# ---------------------------------------------------------------------------------------------------------------

ASIA_IMPORTS = ["lng.china.imports_t_per_d", "lng.japan.imports_t_per_d", "lng.korea.imports_t_per_d",
                "lng.taiwan.imports_t_per_d", "lng.india.imports_t_per_d"]
COUNTRIES = {"US": "us", "Euro area (Bund)": "de", "Japan": "jp"}
YIELD_IDS = {"us": "rates.us.govt_{}y_pct", "de": "rates.de.bund_{}y_pct", "jp": "rates.jp.jgb_{}y_pct"}
POLICY_IDS = {"us": ("rates.us.fed_funds_upper_pct", "Fed funds (upper)"), "de": ("rates.ea.ecb_deposit_pct", "ECB deposit"),
              "jp": ("rates.jp.boj_policy_pct", "BoJ policy")}
INFL_GEO = {"us": "us", "de": "ea", "jp": "jp"}
TENORS = (2, 10, 30)
CHG_DAYS = {"1d": 1, "1w": 7, "1m": 30, "1y": 365}


def _at_or_before(s: pd.Series, d: pd.Timestamp) -> float:
    s = s.loc[:d].dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def _bp_changes(s: pd.Series) -> dict[str, float]:
    s = s.dropna()
    end = s.index[-1]
    out = {}
    for k, n in CHG_DAYS.items():
        ref = s.iloc[-2] if k == "1d" and len(s) > 1 else _at_or_before(s, end - pd.Timedelta(days=n))
        out[f"chg_{k}_bp"] = 100 * (float(s.iloc[-1]) - ref)
    return out


def yields(b: BriefData) -> dict[str, pd.DataFrame]:
    """{country label: daily frame with columns 2Y, 10Y, 30Y and policy rate}, in %."""
    out = {}
    for lab, g in COUNTRIES.items():
        cols = {f"{n}Y": b.obs.get(YIELD_IDS[g].format(n), pd.Series(dtype=float)) for n in TENORS}
        pid, plab = POLICY_IDS[g]
        cols[plab] = b.obs.get(pid, pd.Series(dtype=float))
        df = pd.DataFrame(cols)
        out[lab] = df.loc[df.notna().any(axis=1)]
    return out


def yields_table(b: BriefData) -> pd.DataFrame:
    rows = []
    for lab, g in COUNTRIES.items():
        for n in TENORS:
            s = b.obs.get(YIELD_IDS[g].format(n), pd.Series(dtype=float)).dropna()
            if s.empty:
                continue
            rows.append({"market": lab, "tenor": f"{n}Y", "last": float(s.iloc[-1]), "as_of": s.index[-1].strftime("%d %b"),
                         **_bp_changes(s), "pct_1y": percentile_rank(s, float(s.iloc[-1]))})
    return pd.DataFrame(rows)


def slopes_table(b: BriefData) -> pd.DataFrame:
    rows = []
    for lab, g in COUNTRIES.items():
        y = {n: b.obs.get(YIELD_IDS[g].format(n), pd.Series(dtype=float)) for n in TENORS}
        for name, (a, z) in (("2s10s", (2, 10)), ("10s30s", (10, 30))):
            s = (100 * (y[z] - y[a])).dropna()
            if s.empty:
                continue
            ch = {k: float(s.iloc[-1] - (s.iloc[-2] if k == "1d" else _at_or_before(s, s.index[-1] - pd.Timedelta(days=n))))
                  for k, n in CHG_DAYS.items()}
            rows.append({"market": lab, "slope": name, "last_bp": float(s.iloc[-1]),
                         **{f"chg_{k}_bp": v for k, v in ch.items()}, "pct_1y": percentile_rank(s, float(s.iloc[-1]))})
    return pd.DataFrame(rows)


def policy_table(b: BriefData) -> pd.DataFrame:
    rows = []
    for lab, g in COUNTRIES.items():
        pid, plab = POLICY_IDS[g]
        s = b.obs.get(pid, pd.Series(dtype=float)).dropna()
        if s.empty:
            continue
        chg = s.diff().loc[lambda x: x != 0]
        rows.append({"market": lab.replace(" (Bund)", ""), "rate": plab, "last": float(s.iloc[-1]),
                     "last_move": f"{chg.iloc[-1] * 100:+.0f} bp on {chg.index[-1]:%d %b %Y}" if len(chg) else "",
                     "chg_1y_bp": 100 * (float(s.iloc[-1]) - _at_or_before(s, s.index[-1] - pd.Timedelta(days=365)))})
    return pd.DataFrame(rows)


def _infl(b: BriefData, geo: str, what: str) -> pd.Series:
    return b.obs.get(f"infl.{geo}.{what}", pd.Series(dtype=float)).dropna()


def consensus_years(b: BriefData, geo: str) -> dict[int, pd.Series]:
    out = {}
    for c in b.obs.columns:
        if c.startswith(f"infl.{geo}.consensus_cy") and b.obs[c].notna().any():
            out[int(c.split("consensus_cy")[1][:4])] = b.obs[c].dropna()
    return dict(sorted(out.items()))


def inflation_table(b: BriefData) -> pd.DataFrame:
    """Realised vs expected inflation per economy, all in % (YoY; swaps and breakevens annualised)."""
    rows = []
    for lab, g in COUNTRIES.items():
        geo = INFL_GEO[g]
        cpi, core = _infl(b, geo, "cpi_yoy_pct" if geo != "ea" else "hicp_yoy_pct"), \
            _infl(b, geo, "core_cpi_yoy_pct" if geo != "ea" else "core_hicp_yoy_pct")
        r = {"market": lab.replace(" (Bund)", ""), "cpi": float(cpi.iloc[-1]) if len(cpi) else np.nan,
             "core": float(core.iloc[-1]) if len(core) else np.nan,
             "ref_month": cpi.index[-1].strftime("%b %Y") if len(cpi) else ""}
        for y, s in consensus_years(b, geo).items():
            r[f"cons_{y}"] = float(s.iloc[-1])
            r[f"cons_{y}_chg_1m"] = float(s.iloc[-1]) - _at_or_before(s, s.index[-1] - pd.Timedelta(days=30))
        for key, sid in (("swap_1y", "swap_zc_1y_pct"), ("swap_2y", "swap_zc_2y_pct"), ("fwd_5y5y", "swap_5y5y_pct"),
                         ("be_10y", "breakeven_10y_pct")):
            s = _infl(b, geo, sid)
            r[key] = float(s.iloc[-1]) if len(s) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def implied_inflation(b: BriefData) -> pd.DataFrame:
    """Daily market-implied inflation (%) for the history chart."""
    m = {"US 1Y swap": "infl.us.swap_zc_1y_pct", "US 10Y breakeven": "infl.us.breakeven_10y_pct",
         "US 5y5y swap": "infl.us.swap_5y5y_pct", "EUR 1Y swap": "infl.ea.swap_zc_1y_pct",
         "EUR 5y5y swap": "infl.ea.swap_5y5y_pct", "Japan 10Y breakeven": "infl.jp.breakeven_10y_pct"}
    return pd.DataFrame({k: b.obs.get(v, pd.Series(dtype=float)) for k, v in m.items()}).dropna(how="all")


def inflation_paths(b: BriefData) -> dict[str, dict[str, Any]]:
    """Per economy: monthly CPI and core history and the latest consensus by calendar year (for the forecast chart)."""
    out = {}
    for lab, g in COUNTRIES.items():
        geo = INFL_GEO[g]
        out[lab.replace(" (Bund)", "")] = {
            "cpi": _infl(b, geo, "cpi_yoy_pct" if geo != "ea" else "hicp_yoy_pct"),
            "core": _infl(b, geo, "core_cpi_yoy_pct" if geo != "ea" else "core_hicp_yoy_pct"),
            "consensus": {y: float(s.iloc[-1]) for y, s in consensus_years(b, geo).items()},
            "consensus_hist": consensus_years(b, geo),
            "swap_1y": _infl(b, geo, "swap_zc_1y_pct")}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Positioning: Commitments of Traders (configs/sources/bloomberg_cot.yaml). Weekly, futures + options combined.
# ---------------------------------------------------------------------------------------------------------------

COT_MARKETS = {
    "TTF": {"key": "ttf", "suffix": "mwh", "native": "TWh", "scale": 1e-6, "price": "TTF",
            "cats": {"mm": "Investment funds", "pm": "Commercial undertakings", "sd": "Investment firms / credit inst.",
                     "or": "Other financials", "eu": "EU ETS operators"}},
    "Brent": {"key": "brent", "suffix": "contracts", "native": "contracts", "scale": 1.0, "price": "Brent",
              "cats": {"mm": "Managed money", "pm": "Producer / merchant", "sd": "Swap dealers", "or": "Other reportables",
                       "nr": "Non-reportables"}},
    "Henry Hub": {"key": "hh", "suffix": "contracts", "native": "contracts", "scale": 1.0, "price": "HH",
                  "cats": {"mm": "Managed money", "pm": "Producer / merchant", "sd": "Swap dealers", "or": "Other reportables"}},
}
COT_Z_WINDOW = 156  # reports (3 years)


def cot_frame(b: BriefData, market: str) -> pd.DataFrame:
    """Weekly positions of one market in its native unit: ``<cat>_net``, ``mm_long``, ``mm_short``, ``oi``.
    TTF has no open-interest series: OI = the sum of the category longs (as IntradayPrice_forecaster D-021)."""
    m = COT_MARKETS[market]
    k, sfx = m["key"], m["suffix"]
    get = lambda name: b.obs.get(f"cot.{k}.{name}_{sfx}", pd.Series(dtype=float))  # noqa: E731
    cols = {f"{c}_net": get(f"{c}_net") for c in m["cats"]}
    cols.update({"mm_long": get("mm_long"), "mm_short": get("mm_short")})
    df = pd.DataFrame(cols)
    if k == "ttf":
        longs = pd.DataFrame({c: get(f"{c}_long") for c in m["cats"]})
        longs["mm"] = cols["mm_long"]
        df["oi"] = longs.sum(axis=1, min_count=3)
    else:
        df["oi"] = get("oi")
    return df.dropna(subset=["mm_net", "oi"]).loc[lambda d: d["oi"] > 0]


def cot_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Every position column as % of open interest."""
    return df.drop(columns="oi").div(df["oi"], axis=0) * 100


def cot_summary(b: BriefData) -> pd.DataFrame:
    """Cross-market positioning, all in % of open interest (changes in percentage points)."""
    rows = []
    for mk, m in COT_MARKETS.items():
        df = cot_frame(b, mk)
        if len(df) < 10:
            continue
        p = cot_pct(df)
        net = p["mm_net"]
        hist = net.iloc[-COT_Z_WINDOW - 1:-1]
        z = (net.iloc[-1] - hist.mean()) / hist.std() if len(hist) > 52 and hist.std() > 0 else np.nan
        rows.append({"market": mk, "report": df.index[-1].strftime("%a %d %b"), "fund_label": m["cats"]["mm"],
                     "mm_net_pct": float(net.iloc[-1]), "chg_1w_pp": float(net.iloc[-1] - net.iloc[-2]),
                     "chg_4w_pp": float(net.iloc[-1] - net.iloc[-5]) if len(net) > 4 else np.nan,
                     "z_3y": float(z), "pct_3y": percentile_rank(net, float(net.iloc[-1]), COT_Z_WINDOW),
                     "mm_long_pct": float(p["mm_long"].iloc[-1]), "mm_short_pct": float(p["mm_short"].iloc[-1]),
                     "pm_net_pct": float(p["pm_net"].iloc[-1])})
    return pd.DataFrame(rows)


def cot_native(b: BriefData, market: str) -> pd.DataFrame:
    """Latest report of one market by category, in its native unit (contracts; TTF in TWh), with weekly changes."""
    m = COT_MARKETS[market]
    df = cot_frame(b, market)
    if df.empty:
        return pd.DataFrame()
    s = m["scale"]
    rows = []
    for c, lab in m["cats"].items():
        col = df[f"{c}_net"]
        rows.append({"category": lab, "net": float(col.iloc[-1]) * s, "chg_1w": float(col.iloc[-1] - col.iloc[-2]) * s,
                     "chg_4w": float(col.iloc[-1] - col.iloc[-5]) * s if len(col) > 4 else np.nan,
                     "pct_oi": 100 * float(col.iloc[-1] / df["oi"].iloc[-1])})
    rows.append({"category": "Open interest" + (" (sum of longs)" if m["key"] == "ttf" else ""),
                 "net": float(df["oi"].iloc[-1]) * s, "chg_1w": float(df["oi"].iloc[-1] - df["oi"].iloc[-2]) * s,
                 "chg_4w": float(df["oi"].iloc[-1] - df["oi"].iloc[-5]) * s if len(df) > 4 else np.nan, "pct_oi": 100.0})
    out = pd.DataFrame(rows)
    out.attrs.update({"report": df.index[-1], "unit": m["native"]})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Options activity (configs/sources/bloomberg_options.yaml): aggregate call / put volume and open interest, lots.
# ---------------------------------------------------------------------------------------------------------------

OPT_MARKETS = {"TTF": "ttf", "Brent": "brent"}


def options_frame(b: BriefData, market: str) -> pd.DataFrame:
    k = OPT_MARKETS[market]
    get = lambda n: b.obs.get(f"opt.{k}.{n}_lots", pd.Series(dtype=float))  # noqa: E731
    df = pd.DataFrame({"calls": get("call_volume"), "puts": get("put_volume"), "call_oi": get("call_oi"),
                       "put_oi": get("put_oi")}).dropna(subset=["calls", "puts"], how="all")
    df = df.loc[(df["calls"].fillna(0) + df["puts"].fillna(0)) > 0]  # non-trading days carry no volume
    df["total"] = df["calls"].fillna(0) + df["puts"].fillna(0)
    return df


def options_table(b: BriefData) -> pd.DataFrame:
    """Last session per market: volumes in lots, ratios unitless (puts / calls)."""
    rows = []
    for mk in OPT_MARKETS:
        df = options_frame(b, mk)
        if len(df) < 25:
            continue
        last = df.iloc[-1]
        avg20 = float(df["total"].iloc[-21:-1].mean())
        roll20 = df["total"].rolling(20, min_periods=15).mean()
        pc20 = df["puts"].rolling(20, min_periods=15).sum() / df["calls"].rolling(20, min_periods=15).sum()
        rows.append({"market": mk, "day": df.index[-1].strftime("%a %d %b"), "calls": float(last["calls"]),
                     "puts": float(last["puts"]), "total": float(last["total"]), "avg20": avg20,
                     "vs_avg20_pct": 100 * (float(last["total"]) / avg20 - 1) if avg20 > 0 else np.nan,
                     "pct_1y": percentile_rank(roll20, float(roll20.iloc[-1])),
                     "pc_day": float(last["puts"] / last["calls"]) if last["calls"] else np.nan,
                     "pc_20d": float(pc20.iloc[-1]),
                     "pc_oi": float(last["put_oi"] / last["call_oi"]) if pd.notna(last["call_oi"]) and last["call_oi"] else np.nan,
                     "oi_total": float(last["call_oi"] + last["put_oi"]) if pd.notna(last["call_oi"]) else np.nan})
    return pd.DataFrame(rows)


# ---- Platts JKM MOC counterparty flow (same views as Data/lng_report/platts.py: plot_net_history / plot_net_heatmap)
def moc_net_matrix(tape: pd.DataFrame, products: dict[str, str]) -> pd.DataFrame:
    """Counterparty x session NET lots (+bought / -sold) on the JKM outrights, every session of the tape as a column (0 when
    a name did not trade: a flat day is a zero net, not missing). Rows ranked by gross lots, so two-way names stay visible."""
    d = tape.loc[tape["product"].isin(products)]
    day = d["update_time"].dt.normalize()
    side = pd.concat([pd.DataFrame({"cp": d["buyer_mnemonic"], "day": day, "net": d["order_quantity"]}),
                      pd.DataFrame({"cp": d["seller_mnemonic"], "day": day, "net": -d["order_quantity"]})])
    piv = side.pivot_table(index="cp", columns="day", values="net", aggfunc="sum", fill_value=0)
    piv = piv.reindex(columns=sorted(tape["update_time"].dt.normalize().unique()), fill_value=0)
    gross = side["net"].abs().groupby(side["cp"]).sum()
    piv.index.name, piv.columns.name = "counterparty", "session"
    return piv.reindex(gross.sort_values(ascending=False).index)


def moc_flow(b: BriefData, cfg: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Cumulative net position of the most active names over the last ``history_sessions`` (the rest summed as OTHER, so
    the lines balance to zero) and the per-session net grid of the last ``heatmap_sessions``, ordered by window net."""
    c = cfg["moc"]
    if b.moc.empty:
        return {}
    days = b.moc["update_time"].dt.normalize()
    keep = sorted(days.unique())[-int(c["history_sessions"]):]
    tape = b.moc.loc[days.isin(keep)]
    piv = moc_net_matrix(tape, src["products"])
    if piv.empty:
        return {}
    n = int(c["history_top_n"])
    hist = piv.head(n).copy()
    if len(piv) > n:
        hist.loc["OTHER"] = piv.iloc[n:].sum()
    heat = piv.iloc[:, -int(c["heatmap_sessions"]):]
    heat = heat.loc[heat.abs().sum(axis=1).nlargest(int(c["heatmap_top_n"])).index]
    heat = heat.loc[heat.sum(axis=1).sort_values(ascending=False).index]
    return {"history": hist.cumsum(axis=1), "heatmap": heat, "sessions": piv.shape[1],
            "lots_per_cargo": float(src["cargo_mmbtu"]) / float(src["lot_mmbtu"]),
            "last": pd.Timestamp(tape["update_time"].max())}
