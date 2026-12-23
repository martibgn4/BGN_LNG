"""Freight features for the tanker-route forecasts (family: FREIGHT).

Timing rule. Every feature family returned by ``build_families`` is already lagged one business
day (``shift(1)`` on the business-day calendar), so the value on row t uses only data published
by t-1. Daily series are forward-filled at most 3 business days. Weekly and monthly series are
aligned to their publication date first and only then forward-filled:

  EIA weekly (dated by week-end Friday)   published the following Wednesday  -> +3 bd here
  FZ* oil on water / floating storage     known 3 bd after its date          -> +3 bd
  OPEC and China monthly (dated month-end) known 15 bd after month end       -> +15 bd

Data hygiene. Rows after 2026-12-11 are dropped (the 2026-12-14 freight prints are broken).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_cache"
CUT = pd.Timestamp("2026-12-11")
FFILL_DAILY = 3
OWN_NAMES = ["own_d1", "own_d5", "own_d21", "own_gap63"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Raw prices, low-frequency series and the business-day calendar, cut at CUT."""
    p = pd.read_parquet(DATA / "raw_prices.parquet").loc[:CUT]
    lf = pd.read_parquet(DATA / "raw_lowfreq.parquet").loc[:CUT]
    return p, lf, p.index


def daily(p: pd.DataFrame, col: str) -> pd.Series:
    """Daily series, forward-filled at most FFILL_DAILY business days."""
    return p[col].ffill(limit=FFILL_DAILY)


def _log(x: pd.Series) -> pd.Series:
    return np.log(x.where(x > 0))


def _chg(x: pd.Series, n: int) -> pd.Series:
    return _log(x) - _log(x).shift(n)


def _publish(obs: pd.Series, lag_bd: int, cal: pd.DatetimeIndex) -> pd.Series:
    """Observations dated d become known on d + lag_bd; forward-filled on the calendar."""
    obs = obs.dropna()
    pub = pd.Series(obs.values, index=obs.index + BDay(lag_bd))
    pub = pub[~pub.index.duplicated(keep="last")].sort_index()
    grid = pub.index.union(cal)
    return pub.reindex(grid).ffill().reindex(cal)


def _lowfreq(lf: pd.DataFrame, col: str, lag_bd: int, cal, transform=None) -> pd.Series:
    obs = lf[col].dropna()
    if transform is not None:
        obs = transform(obs)
    return _publish(obs.dropna(), lag_bd, cal)


# --- curve shape ------------------------------------------------------------------------------

def curve(p: pd.DataFrame, route: str, cal) -> pd.DataFrame:
    """Log(m2/m1), log(q1/m1), log(y1/m1) for one FFA route (quarter and year legs as quoted)."""
    m1 = daily(p, f"fr_{route}_m1")
    out = pd.DataFrame(index=cal)
    out[f"{route}_cm2"] = _log(daily(p, f"fr_{route}_m2")) - _log(m1)
    out[f"{route}_cq1"] = _log(daily(p, f"fr_{route}_q1")) - _log(m1)
    out[f"{route}_cy1"] = _log(daily(p, f"fr_{route}_y1")) - _log(m1)
    return out


# --- other freight ----------------------------------------------------------------------------

def freight_changes(p: pd.DataFrame, names: list[tuple[str, str]], cal) -> pd.DataFrame:
    """5- and 21-day log changes of other freight series. names: (label, column)."""
    out = pd.DataFrame(index=cal)
    for label, col in names:
        x = daily(p, col)
        out[f"{label}_d5"] = _chg(x, 5)
        out[f"{label}_d21"] = _chg(x, 21)
    return out


FREIGHT_SERIES = {
    "bdti": ("bdti", "fr_bdti"),
    "bcti": ("bcti", "fr_bcti"),
    "td7": ("td7", "fr_td7_m1"),
    "td3c": ("td3c", "fr_td3c_m1"),
    "td20": ("td20", "fr_td20_m1"),
}


# --- tanker equities --------------------------------------------------------------------------

EQUITY_NAMES = ["eq_fro", "eq_dht", "eq_tnk", "eq_nat", "eq_cmbt"]


def equities(p: pd.DataFrame, cal) -> pd.DataFrame:
    """5/21-day log returns of five tanker names (INSW excluded, see findings) and their EW basket."""
    out = pd.DataFrame(index=cal)
    r5, r21 = {}, {}
    for c in EQUITY_NAMES:
        x = daily(p, c)
        out[f"{c}_d5"] = _chg(x, 5)
        out[f"{c}_d21"] = _chg(x, 21)
        r5[c] = out[f"{c}_d5"]
        r21[c] = out[f"{c}_d21"]
    out["eqb_d5"] = pd.concat(r5, axis=1).mean(axis=1)
    out["eqb_d21"] = pd.concat(r21, axis=1).mean(axis=1)
    return out


# --- crude market -----------------------------------------------------------------------------

def crude(p: pd.DataFrame, cal) -> pd.DataFrame:
    """Brent M1-M3 structure, Brent level change, Brent-Dubai EFS swap M2, OVX."""
    b1, b2, b3 = (daily(p, f"px_brent_m{k}") for k in (1, 2, 3))
    out = pd.DataFrame(index=cal)
    out["brent_cm2"] = _log(b2) - _log(b1)
    out["brent_cm3"] = _log(b3) - _log(b1)
    out["brent_d5"] = _chg(b1, 5)
    out["brent_d21"] = _chg(b1, 21)
    efs = daily(p, "px_efs_swap_m2")
    out["efs2_lvl"] = efs
    out["efs2_d5"] = efs - efs.shift(5)
    ovx = daily(p, "mac_ovx")
    out["ovx_lvl"] = _log(ovx)
    out["ovx_d5"] = _chg(ovx, 5)
    return out


def dubai(p: pd.DataFrame, cal) -> pd.DataFrame:
    """Dubai swap M1 log changes (available from 2017-06)."""
    x = daily(p, "px_dubai_swap_m1")
    return pd.DataFrame({"dubai_d5": _chg(x, 5), "dubai_d21": _chg(x, 21)}, index=cal)


# --- bunkers ----------------------------------------------------------------------------------

def bunkers(p: pd.DataFrame, cal) -> pd.DataFrame:
    """21-day log change of VLSFO Singapore, Fujairah, Rotterdam and their EW average."""
    out = pd.DataFrame(index=cal)
    cols = {"sing": "bk_vlsfo_sing_clearlynx", "fuj": "bk_vlsfo_fujairah",
            "rtm": "bk_vlsfo_rotterdam"}
    for k, c in cols.items():
        out[f"vlsfo_{k}_d21"] = _chg(daily(p, c), 21)
    out["vlsfo_avg_d21"] = out[[f"vlsfo_{k}_d21" for k in cols]].mean(axis=1)
    return out


# --- flows and stocks -------------------------------------------------------------------------

def flows(lf: pd.DataFrame, cal) -> dict[str, pd.DataFrame]:
    """Weekly FZ* stocks (+3 bd), EIA crude exports 4-week average (+3 bd), OPEC monthly (+15 bd)."""
    ow_cols = {
        "ow_glob_wat": "ow_global_on_water",
        "ow_glob_flt": "ow_global_floating",
        "ow_me_flt": "ow_mideast_floating",
        "ow_asia_flt": "ow_asia_floating",
        "ow_eu_flt": "ow_europe_floating",
    }
    f_ow = pd.DataFrame(index=cal)
    for k, c in ow_cols.items():
        lvl = _lowfreq(lf, c, 3, cal, transform=lambda s: np.log(s.where(s > 0)))
        # four-week change measured on the weekly observation grid, then published
        f_ow[f"{k}_lvl"] = lvl
        f_ow[f"{k}_w4"] = _lowfreq(
            lf, c, 3, cal, transform=lambda s: np.log(s.where(s > 0)).diff(4))
    f_eia = pd.DataFrame(index=cal)
    f_eia["exp4w_lvl"] = _lowfreq(lf, "eia_crude_exports_4w", 3, cal,
                                  transform=lambda s: np.log(s.where(s > 0)))
    f_eia["exp4w_w4"] = _lowfreq(lf, "eia_crude_exports_4w", 3, cal,
                                 transform=lambda s: s.diff(4))
    f_opec = pd.DataFrame(index=cal)
    f_opec["opec_m1"] = _lowfreq(lf, "opec_total_prod", 15, cal,
                                 transform=lambda s: np.log(s.where(s > 0)).diff(1))
    f_opec["opec_m3"] = _lowfreq(lf, "opec_total_prod", 15, cal,
                                 transform=lambda s: np.log(s.where(s > 0)).diff(3))
    f_opec["saudi_m1"] = _lowfreq(lf, "opec_saudi_prod", 15, cal,
                                  transform=lambda s: np.log(s.where(s > 0)).diff(1))
    return {"f_ow": f_ow, "f_eia": f_eia, "f_opec": f_opec}


# --- roll detection ---------------------------------------------------------------------------

def roll_dates(p: pd.DataFrame, route: str, cal) -> pd.DatetimeIndex:
    """Dates d+1 on which the generic M1 jumps onto the old M2 (m1(d+1) ~ m2(d)).

    Rule: |log(m1[d+1]/m2[d])| < 0.003, the M1-M2 gap at d is > 1%, and M1 moved > 0.5% on d+1
    (so a flat stale print is not called a roll). Uses unfilled prices.
    """
    m1 = p[f"fr_{route}_m1"].reindex(cal)
    m2 = p[f"fr_{route}_m2"].reindex(cal)
    nxt = m1.shift(-1)
    gap = np.log(m2 / m1)
    jump_to_m2 = np.log(nxt / m2).abs()
    jump_stay = np.log(nxt / m1).abs()
    hit = (jump_to_m2 < 0.003) & (gap.abs() > 0.01) & (jump_stay > 0.005)
    hit &= nxt.notna() & m2.notna() & m1.notna()
    return cal[np.where(hit.to_numpy())[0] + 1] if hit.any() else pd.DatetimeIndex([])


def window_mask(cal: pd.DatetimeIndex, events: pd.DatetimeIndex, h: int) -> pd.Series:
    """1.0 where no event falls in (t, t+h] (business days), NaN where one does."""
    flag = np.zeros(len(cal))
    pos = cal.get_indexer(events)
    flag[pos[pos >= 0]] = 1.0
    cs = np.cumsum(flag)
    n = len(cal)
    i = np.arange(n)
    j = np.minimum(i + h, n - 1)
    spans = (cs[j] - cs[i]) > 0
    return pd.Series(np.where(spans, np.nan, 1.0), index=cal)


def forward_roll_down(p: pd.DataFrame, route: str, h: int, cal) -> pd.Series:
    """Expectations-hypothesis benchmark: (h/21) * log(m2/m1) at the origin."""
    m1 = daily(p, f"fr_{route}_m1")
    m2 = daily(p, f"fr_{route}_m2")
    return (h / 21.0) * (_log(m2) - _log(m1))


# --- assembly ---------------------------------------------------------------------------------

def build_families(p: pd.DataFrame, lf: pd.DataFrame, cal) -> dict[str, pd.DataFrame]:
    """Every feature family on the calendar, already lagged one business day."""
    fam: dict[str, pd.DataFrame] = {}
    fam["curve_td7"] = curve(p, "td7", cal)
    fam["curve_td20"] = curve(p, "td20", cal)
    fam["curve_td3c"] = curve(p, "td3c", cal)   # only usable from 2024-10 (M2 start)
    fam["eq"] = equities(p, cal)
    fam["crude"] = crude(p, cal)
    fam["dubai"] = dubai(p, cal)
    fam["bunkers"] = bunkers(p, cal)
    fam.update(flows(lf, cal))
    fam = {k: v.shift(1) for k, v in fam.items()}   # one-business-day lag on every feature
    return fam


def freight_family(p: pd.DataFrame, cal, names: list[str]) -> pd.DataFrame:
    """Other freight changes for the listed series keys (see FREIGHT_SERIES), lagged one day."""
    spec = [FREIGHT_SERIES[n] for n in names]
    return freight_changes(p, spec, cal).shift(1)
