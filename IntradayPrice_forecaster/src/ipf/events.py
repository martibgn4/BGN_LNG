"""Event-window studies: does the reaction to a scheduled event predict what follows?

For each event day there is an anchor time T0. On the contracts held at T0:
    pre   = change over [T0 - 60m, T0]           (positioning / pre-event drift)
    r0    = change over [T0, T0 + react]         (initial reaction)
    r1    = change over [T0 + react + lag, T0 + react + lag + w]   (response)
lag = one bar, so r1 is executable after seeing r0. Each event day is one
observation, so days are independent and the t-statistics are plain.

Events (local times):
  eia_gas      Thu 10:30 ET (EIA storage)           HH, TTF, TTF/HH
  eia_oil      Wed 10:30 ET (EIA petroleum)         Brent, HH/Brent
  api_oil      Tue 16:30 ET (API, Brent evening)    Brent
  ttf_settle   15:00 London -> 16:00 settle window  TTF outrights and spreads
  ttf_open     07:00 London, with the HH/Brent move while TTF was closed
  hh_open      08:00 ET, with the TTF/Brent moves overnight
  ng_settle    13:30 ET -> 14:30 settle             HH
  brent_settle 18:30 London -> 19:30 settle         Brent
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ipf import config, instruments as I
from ipf.data.panel import Panel

EVENTS = {
    # name: (tz, weekday or None, "HH:MM", react_min)
    "eia_gas": ("America/New_York", 3, "10:30", None),
    "eia_oil": ("America/New_York", 2, "10:30", None),
    "api_oil": ("America/New_York", 1, "16:30", None),
    "ttf_settle": ("Europe/London", None, "15:00", 60),
    "ttf_open": ("Europe/London", None, "07:00", None),
    "hh_open": ("America/New_York", None, "08:00", None),
    "ng_settle": ("America/New_York", None, "13:30", 60),
    "brent_settle": ("Europe/London", None, "18:30", 60),
}

TARGETS = {
    "eia_gas": ["HH_M1", "HH_M2", "HH_M1M2", "TTF_M1", "TTF_HH_M1"],
    "eia_oil": ["Brent_M1", "Brent_M2", "Brent_M1M2", "HH_Brent_M1"],
    "api_oil": ["Brent_M1", "Brent_M1M2"],
    "ttf_settle": ["TTF_M1", "TTF_M2", "TTF_M1M2", "TTF_M2M3"],
    "ttf_open": ["TTF_M1", "TTF_M2", "TTF_M1M2"],
    "hh_open": ["HH_M1", "HH_M1M2"],
    "ng_settle": ["HH_M1", "HH_M1M2"],
    "brent_settle": ["Brent_M1", "Brent_M1M2"],
}


def anchors(P: Panel, event: str) -> pd.DatetimeIndex:
    tz, wd, hm, _ = EVENTS[event]
    days = pd.DatetimeIndex(P.index.tz_convert(tz).normalize().unique())
    if wd is not None:
        days = days[days.dayofweek == wd]
    else:
        days = days[days.dayofweek < 5]
    h, m = map(int, hm.split(":"))
    t = days + pd.Timedelta(hours=h, minutes=m)
    # bar-end index: the anchor value is the close of the bar ending at T0
    return pd.DatetimeIndex(t.tz_convert("UTC"))


def _val(P, ins, times, origin_rows):
    rows = P.index.get_indexer(times)
    # tolerate a missing exact bar by taking the last bar at or before the time
    miss = rows < 0
    if miss.any():
        alt = P.index.searchsorted(times[miss], side="right") - 1
        rows[miss] = alt
    return ins.value_at(P, rows, origin_rows), rows


def event_table(P: Panel, event: str, ins_name: str, react: int | None = None, w: int = 60,
                holdout: bool = False) -> pd.DataFrame:
    ins = I.get(ins_name)
    b = P.bar_min
    react = react or EVENTS[event][3] or b
    from ipf.evaluation import splits
    T0 = anchors(P, event)
    h0 = splits.holdout_start()
    T0 = T0[T0 >= h0] if holdout else T0[T0 < h0]          # holdout locked unless asked
    o = P.index.get_indexer(T0)
    keep = o >= 0
    T0, o = T0[keep], o[keep]
    if not len(o):
        return pd.DataFrame()
    v0, _ = _val(P, ins, T0, o)
    vpre, _ = _val(P, ins, T0 - pd.Timedelta(minutes=60), o)
    v1, r1rows = _val(P, ins, T0 + pd.Timedelta(minutes=react), o)
    v2, _ = _val(P, ins, T0 + pd.Timedelta(minutes=react + b), o)
    v3, r3rows = _val(P, ins, T0 + pd.Timedelta(minutes=react + b + w), o)
    _, r2rows = _val(P, ins, T0 + pd.Timedelta(minutes=react + b), o)
    fresh = ins.fresh(P)
    cl = lambda r: np.clip(r, 0, None)
    df = pd.DataFrame({"T0": T0, "pre": v0 - vpre, "r0": v1 - v0, "r1": v3 - v2})
    # Cross-market signal: the other markets' moves while this one was closed
    # (from its previous core close to T0), for the open events.
    from ipf.features.build import _session_first_rows
    _, prev_last = _session_first_rows(P, ins)
    for other in ("TTF_M1", "HH_M1", "Brent_M1"):
        oi = I.get(other)
        if oi.legs[0][0] in ins.commodities:
            continue
        df[f"x_{other}"] = oi.value_at(P, o, o) - oi.value_at(P, prev_last[o], o)
    # Every leg printed at each window boundary (no stale marks); same trade date.
    td = P.comms[ins.legs[0][0]].trade_date
    ok = (r3rows >= 0) & (td[cl(r3rows)] == td[o])
    for r in (o, r1rows, r2rows, r3rows):
        ok &= fresh[cl(r)]
    ok &= np.isfinite(df.r0.to_numpy()) & np.isfinite(df.r1.to_numpy())
    return df[ok].reset_index(drop=True)


def _wins(x: np.ndarray, k: float = 3.0) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-12
    return np.clip(x, med - k * mad, med + k * mad)


def summarise(df: pd.DataFrame, signal: str = "r0") -> dict:
    if len(df) < 8:
        return {"n": len(df)}
    r0, r1, pre = _wins(df[signal].to_numpy()), _wins(df.r1.to_numpy()), _wins(df.pre.to_numpy())
    sd1 = r1.std()
    out = {"n": len(df), "corr_r0_r1": np.corrcoef(r0, r1)[0, 1],
           "t_corr": np.corrcoef(r0, r1)[0, 1] * np.sqrt(len(df) - 2) / np.sqrt(max(1 - np.corrcoef(r0, r1)[0, 1] ** 2, 1e-9)),
           "mean_r1_over_sd": r1.mean() / sd1, "t_mean_r1": r1.mean() / sd1 * np.sqrt(len(df)),
           "corr_pre_r0": np.corrcoef(pre, r0)[0, 1] if pre.std() > 0 else np.nan,
           "cont_hit": float(np.mean(np.sign(r0[r0 != 0]) == np.sign(r1[r0 != 0]))) if (r0 != 0).any() else np.nan}
    pos = np.sign(r0) * r1
    out["cont_pnl_over_sd"] = pos.mean() / sd1
    out["t_cont"] = pos.mean() / pos.std() * np.sqrt(len(pos)) if pos.std() > 0 else np.nan
    out["p_cont_2s"] = 2 * (1 - stats.t.cdf(abs(out["t_cont"]), df=len(pos) - 1)) if np.isfinite(out["t_cont"]) else np.nan
    sp = stats.spearmanr(df[signal], df.r1)
    out["spearman"], out["p_spearman"] = float(sp.statistic), float(sp.pvalue)
    return out


def study(P: Panel, react_grid=(None,), w_grid=(30, 60)) -> pd.DataFrame:
    se = pd.Timestamp(config.experiment_cfg()["search_end"][P.name], tz="UTC")
    rows = []
    for ev, names in TARGETS.items():
        for n in names:
            for react in react_grid:
                for w in w_grid:
                    df = event_table(P, ev, n, react, w)
                    if df.empty:
                        continue
                    sigs = ["r0"] + [c for c in df.columns if c.startswith("x_")] if ev.endswith("_open") else ["r0"]
                    for sig in sigs:
                        for part, sub in (("search", df[df.T0 < se]), ("confirm", df[df.T0 >= se]),
                                          ("all", df)):
                            rows.append({"panel": P.name, "event": ev, "instrument": n, "signal": sig,
                                         "react": react or EVENTS[ev][3] or P.bar_min, "w": w, "part": part,
                                         **summarise(sub, sig)})
    return pd.DataFrame(rows)
