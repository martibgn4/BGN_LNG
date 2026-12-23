"""Feature matrix for one instrument on one panel.

Every feature at row t uses only bars ending at or before t, on the contracts
held at t (fixed-contract access, see data/panel.py). tests/test_leakage.py
checks this by truncating the data at t and recomputing.

Families:
  own      changes of the instrument over several lookbacks, normalised by
           trailing volatility; session return; overnight gap; level z-scores
           (mean-reversion state); VWAP deviation; volume and range
  cross    recent returns of every outright (lead-lag across tenors and markets)
  calendar time of day, day of week, minutes to settlement, minutes since the
           EIA gas / EIA oil / API releases, days to front expiry
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipf import instruments as I
from ipf.data.panel import Panel
from ipf.instruments import Instrument

# Local settlement windows (start of window) and scheduled releases.
SETTLE = {"TTF": ("Europe/London", 16, 0), "HH": ("America/New_York", 14, 28),
          "Brent": ("Europe/London", 19, 28)}
RELEASES = {  # name: (tz, weekday, hour, minute)
    "eia_gas": ("America/New_York", 3, 10, 30),
    "eia_oil": ("America/New_York", 2, 10, 30),
    "api_oil": ("America/New_York", 1, 16, 30),
}


def asof_rows(P: Panel, minutes: int) -> np.ndarray:
    """Last grid row at or before t - minutes (-1 if none)."""
    target = P.index - pd.Timedelta(minutes=minutes)
    return P.index.searchsorted(target, side="right") - 1


def change(P: Panel, ins: Instrument, minutes: int, v_now: np.ndarray | None = None) -> np.ndarray:
    origin = np.arange(P.T)
    v_now = ins.value(P) if v_now is None else v_now
    return v_now - ins.value_at(P, asof_rows(P, minutes), origin)


def _session_first_rows(P: Panel, ins: Instrument) -> tuple[np.ndarray, np.ndarray]:
    """Row of the first core-session bar of today, and the last core bar of the
    previous session, for each t (-1 if not available yet)."""
    c = P.comms[ins.legs[0][0]]
    core = ins.in_core(P)
    rows = np.arange(P.T)
    td = pd.Series(c.trade_date)
    first_by_td = pd.Series(rows[core]).groupby(td[core].to_numpy()).min()
    first = td.map(first_by_td).to_numpy(dtype=float)
    first = np.where(np.isfinite(first) & (first <= rows), first, -1).astype(int)
    last_core = pd.Series(np.where(core, rows, np.nan)).ffill().to_numpy()
    prev_last = np.full(P.T, -1)
    ok = first > 0
    pl = last_core[first[ok] - 1]
    prev_last[ok] = np.where(np.isfinite(pl), pl, -1).astype(int)
    return first, prev_last


def own_features(P: Panel, ins: Instrument) -> pd.DataFrame:
    b = P.bar_min
    v = ins.value(P)
    origin = np.arange(P.T)
    f = {}
    d1 = change(P, ins, b, v)
    fresh = ins.fresh(P)
    d1_fresh = pd.Series(np.where(fresh, d1, np.nan))
    n_day = int(round(24 * 60 / b * 0.45))          # ~ one core session of bars
    rv_s = d1_fresh.rolling(12, min_periods=6).std().to_numpy()
    rv_l = d1_fresh.rolling(5 * n_day, min_periods=n_day).std().to_numpy()
    f["rv_short"] = rv_s
    f["rv_long"] = rv_l
    f["rv_ratio"] = rv_s / rv_l
    scale = np.where(np.isfinite(rv_l) & (rv_l > 0), rv_l, np.nan)
    for m in sorted({b, 2 * b, 3 * b, 60, 120, 240}):
        f[f"d_{m}m"] = change(P, ins, m, v) / scale
    first, prev_last = _session_first_rows(P, ins)
    f["sess_ret"] = (v - ins.value_at(P, first, origin)) / scale
    f["gap"] = (ins.value_at(P, first, origin) - ins.value_at(P, prev_last, origin)) / scale
    vs = pd.Series(np.where(fresh, v, np.nan)).ffill()
    for n, tag in [(n_day, "1d"), (5 * n_day, "5d")]:
        mu = vs.rolling(n, min_periods=n // 3).mean().to_numpy()
        sd = vs.rolling(n, min_periods=n // 3).std().to_numpy()
        f[f"z_{tag}"] = (v - mu) / sd

    # Leg microstructure: VWAP deviation, relative volume, bar range.
    vwap_dev = []
    for k, (cname, slot) in enumerate(ins.legs[:2]):
        c = P.comms[cname]
        px = c.price[:, slot]
        pv = np.nan_to_num(c.vwap[:, slot] * c.volume[:, slot])
        vol = c.volume[:, slot]
        td = pd.Series(c.trade_date)
        cum_pv = pd.Series(pv).groupby(td).cumsum().to_numpy()
        cum_v = pd.Series(vol).groupby(td).cumsum().to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            sess_vwap = cum_pv / cum_v
            vwap_dev.append(np.log(px / sess_vwap))
            lv = np.log1p(vol)
            f[f"relvol_leg{k}"] = lv - pd.Series(lv).rolling(5 * n_day, min_periods=n_day).mean().to_numpy()
            f[f"range_leg{k}"] = (c.high[:, slot] - c.low[:, slot]) / px
    f["vwap_dev"] = vwap_dev[0] - (vwap_dev[1] if ins.kind != "outright" and len(vwap_dev) > 1 else 0)
    f["fresh_all"] = fresh.astype(float)
    return pd.DataFrame(f, index=P.index)


def cross_features(P: Panel) -> pd.DataFrame:
    """Recent log returns of every outright, scaled by its trailing vol."""
    f = {}
    for ins in I.all_instruments(("outright",)):
        v = ins.value(P)
        d1 = change(P, ins, P.bar_min, v)
        sd = pd.Series(np.where(ins.fresh(P), d1, np.nan)).rolling(500, min_periods=100).std().to_numpy()
        for m in sorted({P.bar_min, 60}):
            f[f"x_{ins.name}_{m}m"] = change(P, ins, m, v) / sd
    return pd.DataFrame(f, index=P.index)


def calendar_features(P: Panel, ins: Instrument) -> pd.DataFrame:
    f = {}
    lead = P.comms[ins.legs[0][0]]
    loc = P.index.tz_convert(lead.tz)
    mod = loc.hour * 60 + loc.minute
    f["tod_sin"] = np.sin(2 * np.pi * mod / 1440)
    f["tod_cos"] = np.cos(2 * np.pi * mod / 1440)
    f["dow"] = loc.dayofweek.to_numpy().astype(float)
    for c in ins.commodities:
        tz, h, m = SETTLE[c]
        lc = P.index.tz_convert(tz)
        f[f"min_to_settle_{c}"] = np.clip((h * 60 + m) - (lc.hour * 60 + lc.minute), -240, 600)
    for name, (tz, wd, h, m) in RELEASES.items():
        lc = P.index.tz_convert(tz)
        since = (lc.hour * 60 + lc.minute) - (h * 60 + m)
        f[f"since_{name}"] = np.where((lc.dayofweek == wd) & (since >= 0), np.minimum(since, 240), 240)
        f[f"to_{name}"] = np.where((lc.dayofweek == wd) & (since < 0), np.maximum(since, -240), -240)
    nxt = []
    rb = pd.DatetimeIndex(lead.roll_bars).sort_values()
    pos = rb.searchsorted(P.index, side="right")
    days = np.full(P.T, np.nan)
    ok = pos < len(rb)
    days[ok] = (rb[pos[ok]] - P.index[ok]).total_seconds() / 86400
    f["days_to_roll"] = np.minimum(days, 40)
    return pd.DataFrame(f, index=P.index)


def build(P: Panel, ins: Instrument, cross: pd.DataFrame | None = None) -> pd.DataFrame:
    cross = cross_features(P) if cross is None else cross
    X = pd.concat([own_features(P, ins), cross, calendar_features(P, ins)], axis=1)
    return X.replace([np.inf, -np.inf], np.nan)
