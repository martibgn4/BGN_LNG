"""Exploratory feature families ("v2"). Each family is a function (P, ins) -> DataFrame,
causal by construction (rolling windows end at t; fixed-contract returns).

  curve     curve-factor residuals: tenor return minus beta x curve level factor,
            cumulated (stat-arb across the curve); spread change minus beta x flat price
  xresid    cross-market residual: own front return minus beta x other markets,
            cumulated over 1-4 h ("TTF moved more than Brent/HH explain")
  flow      order-flow proxies: signed volume, close vs bar VWAP, average trade size,
            signed large-trade flow
  back      back-of-curve lead: deferred-strip returns minus front return
  levels    round-number distance, distance to session high/low and previous close,
            breakout flags
  dist      realised skew/kurtosis, jump size, vol-of-vol, bars since a 3-sigma move,
            zero-change stickiness, curve activity breadth
  closed    moves of the other markets while this market was closed, and since its open
  fm        foundation-model forecasts as features (stacking): median change, sd ratio, skew
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipf import config, instruments as I
from ipf.data.panel import Panel
from ipf.features.build import _session_first_rows, asof_rows
from ipf.instruments import Instrument

ROUND_STEP = {"TTF": 1.0, "HH": 0.1, "Brent": 1.0}


def slot_ret(P: Panel, c: str, s: int) -> np.ndarray:
    """One-bar fixed-contract log return of commodity c, slot s."""
    rows = np.arange(P.T)
    prev = asof_rows(P, P.bar_min)
    return np.log(P.fixed(c, s, rows, rows)) - np.log(P.fixed(c, s, prev, rows))


def _roll_beta(y: pd.Series, x: pd.Series, n: int) -> pd.Series:
    cov = (x * y).rolling(n, min_periods=n // 4).mean() - x.rolling(n, min_periods=n // 4).mean() * y.rolling(n, min_periods=n // 4).mean()
    var = x.rolling(n, min_periods=n // 4).var()
    return cov / var


def _cum(s: pd.Series, k: int) -> np.ndarray:
    return s.rolling(k, min_periods=1).sum().to_numpy()


def _scale(s: pd.Series, n: int = 500) -> pd.Series:
    return s.rolling(n, min_periods=50).std()


def curve(P: Panel, ins: Instrument) -> pd.DataFrame:
    c, s = ins.legs[0]
    R = pd.DataFrame({k: slot_ret(P, c, k) for k in range(1, 7)}).fillna(0.0)
    lvl = R.mean(axis=1)
    f = {}
    tenors = [s] if ins.kind != "calendar" else [ins.legs[0][1], ins.legs[1][1]]
    for k in tenors:
        b = _roll_beta(R[k], lvl, 1000).shift(1)
        e = R[k] - b * lvl
        sc = _scale(e)
        for w in (3, 6, 12):
            f[f"curve_res{k}_{w}"] = _cum(e, w) / sc.to_numpy()
    if ins.kind == "calendar":
        a, b2 = ins.legs[0][1], ins.legs[1][1]
        spread_r = R[a] - R[b2]
        beta = _roll_beta(spread_r, R[a], 1000).shift(1)
        e = spread_r - beta * R[a]
        sc = _scale(e)
        for w in (3, 6, 12, 24):
            f[f"spr_vs_flat_{w}"] = _cum(e, w) / sc.to_numpy()
        f["spr_flat_beta"] = beta.to_numpy()
    return pd.DataFrame(f, index=P.index)


def xresid(P: Panel, ins: Instrument) -> pd.DataFrame:
    fronts = {c: pd.Series(slot_ret(P, c, 1)).fillna(0.0) for c in ("TTF", "HH", "Brent")}
    f = {}
    for c in ins.commodities:
        y = fronts[c]
        others = [o for o in fronts if o != c]
        e = y.copy()
        for o in others:
            b = _roll_beta(y, fronts[o], 2000).shift(1).fillna(0.0)
            e = e - b * fronts[o]
        sc = _scale(e)
        for w_min in (60, 120, 240):
            w = max(1, w_min // P.bar_min)
            f[f"xres_{c}_{w_min}m"] = _cum(e, w) / sc.to_numpy()
    return pd.DataFrame(f, index=P.index)


def flow(P: Panel, ins: Instrument) -> pd.DataFrame:
    f = {}
    for k, (c, s) in enumerate(ins.legs[:2]):
        cm = P.comms[c]
        vol = pd.Series(cm.volume[:, s])
        px, op = cm.price[:, s], cm.open[:, s]
        sign = np.sign(np.nan_to_num(px - op))              # intrabar tick-rule proxy
        vmean = vol.rolling(500, min_periods=50).mean()
        sv = pd.Series(sign * vol / vmean)
        for w in (1, 3, 6):
            f[f"sflow{k}_{w}"] = sv.rolling(w, min_periods=1).sum().to_numpy()
        rv = pd.Series(np.log(px)).diff().rolling(200, min_periods=30).std().to_numpy()
        f[f"close_vs_vwap{k}"] = (np.log(px) - np.log(cm.vwap[:, s])) / rv
        with np.errstate(invalid="ignore", divide="ignore"):
            size = pd.Series(np.where(cm.ntrades[:, s] > 0, cm.volume[:, s] / cm.ntrades[:, s], np.nan))
        rel = size / size.rolling(500, min_periods=50).median()
        f[f"tradesize{k}"] = rel.to_numpy()
        f[f"big_signed{k}"] = (pd.Series(sign) * (rel - 1)).rolling(3, min_periods=1).sum().to_numpy()
        f[f"vol_burst{k}"] = (vol / vol.rolling(12, min_periods=3).median()).to_numpy()
    return pd.DataFrame(f, index=P.index)


def back(P: Panel, ins: Instrument) -> pd.DataFrame:
    c, s = ins.legs[0]
    R = pd.DataFrame({k: slot_ret(P, c, k) for k in range(1, 13)})
    front = R[s].fillna(0.0)
    f = {}
    for lo, hi in ((4, 8), (9, 12)):
        strip = R[list(range(lo, hi + 1))].mean(axis=1, skipna=True).fillna(0.0)
        d = strip - front
        sc = _scale(d)
        for w in (1, 3, 6):
            f[f"back{lo}_{hi}_{w}"] = _cum(d, w) / sc.to_numpy()
    return pd.DataFrame(f, index=P.index)


def levels(P: Panel, ins: Instrument) -> pd.DataFrame:
    c, s = ins.legs[0]
    cm = P.comms[c]
    px = pd.Series(cm.price[:, s])
    f = {}
    step = ROUND_STEP[c]
    frac = (px / step) % 1.0
    f["round_dist"] = (frac - 0.5).to_numpy()          # -0.5 just above a round number, +0.5 just below
    f["round_near"] = (np.minimum(frac, 1 - frac)).to_numpy()
    td = pd.Series(cm.trade_date)
    hi = pd.Series(cm.high[:, s]).groupby(td).cummax()
    lo = pd.Series(cm.low[:, s]).groupby(td).cummin()
    rv = np.log(px).diff().rolling(500, min_periods=50).std()
    f["dist_hi"] = ((np.log(hi) - np.log(px)) / rv).to_numpy()
    f["dist_lo"] = ((np.log(px) - np.log(lo)) / rv).to_numpy()
    f["new_hi"] = (pd.Series(cm.high[:, s]) >= hi).astype(float).to_numpy()
    f["new_lo"] = (pd.Series(cm.low[:, s]) <= lo).astype(float).to_numpy()
    _, prev_last = _session_first_rows(P, ins)
    rows = np.arange(P.T)
    prev_close = np.log(P.fixed(c, s, prev_last, rows))
    f["dist_prev_close"] = ((np.log(px) - prev_close) / rv).to_numpy()
    return pd.DataFrame(f, index=P.index)


def dist(P: Panel, ins: Instrument) -> pd.DataFrame:
    rows = np.arange(P.T)
    prev = asof_rows(P, P.bar_min)
    d = pd.Series(ins.value_at(P, rows, rows) - ins.value_at(P, prev, rows))
    d = d.where(ins.fresh(P))
    f = {}
    dn = d.dropna()                      # pandas 3: rolling skew/kurt are NaN if any NaN in window
    f["skew24"] = dn.rolling(24, min_periods=12).skew().reindex(d.index).ffill().to_numpy()
    f["kurt24"] = dn.rolling(24, min_periods=12).kurt().reindex(d.index).ffill().to_numpy()
    sd = d.rolling(500, min_periods=50).std()
    f["jump"] = (d.abs().rolling(6, min_periods=1).max() / sd).to_numpy()
    rv = d.rolling(12, min_periods=6).std()
    f["volofvol"] = (rv.rolling(48, min_periods=12).std() / sd).to_numpy()
    big = (d.abs() > 3 * sd).astype(float)
    last_big = pd.Series(np.where(big > 0, rows, np.nan)).ffill()
    f["bars_since_3sd"] = np.minimum(rows - last_big.to_numpy(), 500)
    f["sticky"] = (d == 0).astype(float).rolling(24, min_periods=6).mean().to_numpy()
    c = ins.legs[0][0]
    breadth = P.comms[c].fresh[:, 1:13].sum(axis=1).astype(float)
    f["breadth"] = breadth
    f["breadth_chg"] = breadth - pd.Series(breadth).rolling(48, min_periods=6).mean().to_numpy()
    return pd.DataFrame(f, index=P.index)


def closed(P: Panel, ins: Instrument) -> pd.DataFrame:
    """Other markets' moves while ``ins`` was out of session, and since its open."""
    first, prev_last = _session_first_rows(P, ins)
    rows = np.arange(P.T)
    f = {}
    for o in ("TTF_M1", "HH_M1", "Brent_M1"):
        oi = I.get(o)
        if oi.legs[0][0] in ins.commodities:
            continue
        v_now = oi.value_at(P, rows, rows)
        v_open = oi.value_at(P, first, rows)
        v_prev = oi.value_at(P, prev_last, rows)
        sd = pd.Series(v_now).diff().rolling(500, min_periods=50).std().to_numpy()
        f[f"closed_{o}"] = (v_open - v_prev) / sd
        f[f"since_open_{o}"] = (v_now - v_open) / sd
    return pd.DataFrame(f, index=P.index)


def fm(P: Panel, ins: Instrument, model: str = "timestral_209M") -> pd.DataFrame:
    from ipf.models import foundation as F
    if not F.cache_path(P.name, model, ins.name).exists():
        return pd.DataFrame(index=P.index)
    hz = config.experiment_cfg()["panels"][P.name]["horizons_min"]
    fr = F.fm_frame(P.name, model, ins.name, P.bar_min, hz).reindex(P.index)
    rows = np.arange(P.T)
    prev = asof_rows(P, P.bar_min)
    d = pd.Series(ins.value_at(P, rows, rows) - ins.value_at(P, prev, rows)).where(ins.fresh(P))
    sd = d.rolling(500, min_periods=50).std().to_numpy()
    out = {}
    for h in hz:
        hb = np.sqrt(h / P.bar_min)
        out[f"fm_ret_h{h}"] = fr[f"ret_exec_h{h}"].to_numpy() / (sd * hb)
        out[f"fm_sdratio_h{h}"] = fr[f"sd_h{h}"].to_numpy() / (sd * hb)
        out[f"fm_skew_h{h}"] = fr[f"skew_h{h}"].to_numpy()
    return pd.DataFrame(out, index=P.index)


FAMILIES = {"curve": curve, "xresid": xresid, "flow": flow, "back": back, "levels": levels,
            "dist": dist, "closed": closed, "fm": fm}


def build_extra(P: Panel, ins: Instrument, families: list[str]) -> pd.DataFrame:
    parts = [FAMILIES[f](P, ins) for f in families]
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=P.index)
    return X.replace([np.inf, -np.inf], np.nan)


def event(P: Panel, ins: Instrument) -> pd.DataFrame:
    """Event-reaction features: after each scheduled event's reaction window has
    closed, the reaction (scaled), and minutes since it closed, for 90 minutes.
    Uses only data up to t (the reaction ends before t)."""
    from ipf import events as E
    rows = np.arange(P.T)
    prev = asof_rows(P, P.bar_min)
    d = pd.Series(ins.value_at(P, rows, rows) - ins.value_at(P, prev, rows)).where(ins.fresh(P))
    sd = d.rolling(500, min_periods=50).std().to_numpy()
    f = {}
    for ev in ("eia_gas", "eia_oil", "api_oil", "ttf_settle", "ttf_open", "hh_open", "ng_settle", "brent_settle"):
        react = E.EVENTS[ev][3] or P.bar_min
        T0 = E.anchors(P, ev)
        a = P.index.get_indexer(T0)
        e = P.index.get_indexer(T0 + pd.Timedelta(minutes=react))
        ok = (a >= 0) & (e >= 0)
        a, e = a[ok], e[ok]
        sig = np.full(P.T, 0.0)
        since = np.full(P.T, 999.0)
        end_t = P.index[e]
        for ai, ei, et in zip(a, e, end_t):
            win = (P.index >= et) & (P.index <= et + pd.Timedelta(minutes=90))
            idx = np.flatnonzero(win)
            if not len(idx):
                continue
            r0 = ins.value_at(P, np.full(len(idx), ei), idx) - ins.value_at(P, np.full(len(idx), ai), idx)
            sig[idx] = np.nan_to_num(r0 / (sd[idx] * np.sqrt(react / P.bar_min)))
            since[idx] = (P.index[idx] - et).total_seconds() / 60
        f[f"ev_{ev}_r0"] = sig
        f[f"ev_{ev}_since"] = since
    return pd.DataFrame(f, index=P.index)


FAMILIES["event"] = event
