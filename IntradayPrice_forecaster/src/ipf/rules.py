"""Technical-indicator trading rules and causal market regimes (D-019).

Series. Observations are core-session bars where every leg printed. The bar change
d_k = value(obs_k) - value(obs_{k-1}) is taken on the contracts held at obs_k, so
nothing crosses a roll, and X = cumsum(d) is a roll-adjusted series. All
indicators are trailing functions of X (close-only variants, see D-019); an event
at observation k uses data up to and including bar k.

Trades. An event at bar k is filled at the next clock bar (one bar of latency).
Exits: "opp" (next opposite event, stop and reverse), or a fixed horizon, capped at
the session end. Flat overnight. P&L is in target units (log return, spread
change, log-ratio change) on the contracts held at the fill, net of the
round-trip cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipf import config, instruments as I
from ipf.data.panel import Panel

# name -> list of parameter tuples (D-019; do not change without a new decision)
GRID = {
    "rsi_rev": [(14,), (7,)],
    "rsi_mom": [(14,), (7,)],
    "macd": [(12, 26, 9), (6, 13, 5)],
    "ma": [(5, 20), (10, 40)],
    "stoch": [(14, 3), (7, 3)],
    "adx": [(14, 20), (14, 25)],
    "boll_fade": [(20, 2.0), (20, 2.5)],
    "boll_break": [(20, 2.0), (20, 2.5)],
    "kelt_fade": [(20, 1.5), (20, 2.0)],
    "kelt_break": [(20, 1.5), (20, 2.0)],
    "donchian": [(20,), (40,)],
    "orb": [(30,), (60,)],
    "vwap": [()],
}
EXITS = ("opp", "h30", "h60")


# ---------------------------------------------------------------- series
def observations(P: Panel, ins: I.Instrument) -> pd.DataFrame:
    """One row per observation: grid row, trade date, bar change d, X = cumsum(d)."""
    obs = np.flatnonzero(ins.in_core(P) & ins.fresh(P))
    v_now = ins.value_at(P, obs, obs)
    prev = np.r_[-1, obs[:-1]]
    v_prev = ins.value_at(P, prev, obs)
    d = np.nan_to_num(v_now - v_prev)          # first obs / unknown contract -> 0
    td = P.comms[ins.legs[0][0]].trade_date[obs]
    return pd.DataFrame({"row": obs, "td": td, "d": d, "x": np.cumsum(d)})


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _cross_up(a: pd.Series, b) -> np.ndarray:
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return ((a > b) & (a.shift(1) <= b.shift(1))).to_numpy()


def _cross_dn(a: pd.Series, b) -> np.ndarray:
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    return ((a < b) & (a.shift(1) >= b.shift(1))).to_numpy()


def _rsi(d: pd.Series, n: int) -> pd.Series:
    up, dn = _wilder(d.clip(lower=0), n), _wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _session_vwap(P: Panel, ins: I.Instrument, ob: pd.DataFrame) -> pd.Series:
    c, s = ins.legs[0]
    C = P.comms[c]
    r = ob.row.to_numpy()
    vol = C.volume[r, s]
    val = np.nan_to_num(C.vwap[r, s]) * vol
    g = ob.td.to_numpy()
    cv = pd.Series(val).groupby(g).cumsum().to_numpy()
    cq = pd.Series(vol).groupby(g).cumsum().to_numpy()
    return pd.Series(np.log(cv / np.where(cq > 0, cq, np.nan)))


def events(P: Panel, ins: I.Instrument, ob: pd.DataFrame, rule: str, prm: tuple) -> np.ndarray:
    """+1 / -1 at observations where the rule fires, else 0."""
    x, d = ob.x.reset_index(drop=True), ob.d.reset_index(drop=True)
    L = np.zeros(len(x), bool)
    S = np.zeros(len(x), bool)
    if rule in ("rsi_rev", "rsi_mom"):
        r = _rsi(d, prm[0])
        if rule == "rsi_rev":
            L, S = _cross_up(r, 30.0), _cross_dn(r, 70.0)
        else:
            L, S = _cross_up(r, 50.0), _cross_dn(r, 50.0)
    elif rule == "macd":
        f, s_, sg = prm
        m = x.ewm(span=f, adjust=False, min_periods=s_).mean() - x.ewm(span=s_, adjust=False, min_periods=s_).mean()
        sig = m.ewm(span=sg, adjust=False, min_periods=sg).mean()
        L, S = _cross_up(m, sig), _cross_dn(m, sig)
    elif rule == "ma":
        f, s_ = prm
        a, b = x.rolling(f).mean(), x.rolling(s_).mean()
        L, S = _cross_up(a, b), _cross_dn(a, b)
    elif rule == "stoch":
        n, k = prm
        lo, hi = x.rolling(n).min(), x.rolling(n).max()
        K = 100 * (x - lo) / (hi - lo).replace(0, np.nan)
        D = K.rolling(k).mean()
        L = _cross_up(K, D) & (D < 20).to_numpy()
        S = _cross_dn(K, D) & (D > 80).to_numpy()
    elif rule == "adx":
        n, thr = prm
        tr = _wilder(d.abs(), n).replace(0, np.nan)
        pdi = 100 * _wilder(d.clip(lower=0), n) / tr
        mdi = 100 * _wilder((-d).clip(lower=0), n) / tr
        dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
        adx = _wilder(dx, n)
        state = pd.Series(np.where(adx > thr, np.sign(pdi - mdi), 0.0)).fillna(0.0)
        ch = (state != state.shift(1)) & (state != 0)
        L, S = (ch & (state > 0)).to_numpy(), (ch & (state < 0)).to_numpy()
    elif rule in ("boll_fade", "boll_break", "kelt_fade", "kelt_break"):
        n, k = prm
        if rule.startswith("boll"):
            mid, w = x.rolling(n).mean(), x.rolling(n).std()
        else:
            mid, w = x.ewm(span=n, adjust=False, min_periods=n).mean(), _wilder(d.abs(), 10)
        up_x, dn_x = _cross_up(x, mid + k * w), _cross_dn(x, mid - k * w)
        if rule.endswith("fade"):
            L, S = dn_x, up_x
        else:
            L, S = up_x, dn_x
    elif rule == "donchian":
        n = prm[0]
        hi, lo = x.shift(1).rolling(n).max(), x.shift(1).rolling(n).min()
        bh, bl = (x > hi), (x < lo)
        L = (bh & ~bh.shift(1, fill_value=False)).to_numpy()
        S = (bl & ~bl.shift(1, fill_value=False)).to_numpy()
    elif rule == "orb":
        m = prm[0]
        tz = P.comms[ins.legs[0][0]].tz
        start = P.comms[ins.legs[0][0]].core_session[0]
        h0, m0 = map(int, start.split(":"))
        loc = P.index[ob.row.to_numpy()].tz_convert(tz)
        mins = loc.hour * 60 + loc.minute - (h0 * 60 + m0)        # bar-end minutes into the session
        in_or = pd.Series(np.asarray(mins <= m))
        g = ob.td.to_numpy()
        xo = x.where(in_or)
        orh = xo.groupby(g).cummax().groupby(g).ffill()
        orl = xo.groupby(g).cummin().groupby(g).ffill()
        after = ~in_or
        bh, bl = after & (x > orh), after & (x < orl)
        first_h = bh & (bh.astype(int).groupby(g).cumsum() == 1)
        first_l = bl & (bl.astype(int).groupby(g).cumsum() == 1)
        L, S = first_h.to_numpy(), first_l.to_numpy()
    elif rule == "vwap":
        if ins.kind != "outright":
            raise ValueError("vwap rule is for outrights only")
        lp = pd.Series(np.log(P.comms[ins.legs[0][0]].price[ob.row.to_numpy(), ins.legs[0][1]]))
        vw = _session_vwap(P, ins, ob)
        same = pd.Series(ob.td.to_numpy()) == pd.Series(ob.td.to_numpy()).shift(1)
        L, S = _cross_up(lp, vw) & same.to_numpy(), _cross_dn(lp, vw) & same.to_numpy()
    else:
        raise ValueError(rule)
    e = np.where(L, 1, 0) - np.where(S, 1, 0)
    return e.astype(int)


# ---------------------------------------------------------------- trades
def cost_per_trade(P: Panel, ins: I.Instrument) -> np.ndarray:
    costs = config.experiment_cfg()["costs_roundtrip"]
    c, s = ins.legs[0]
    if ins.kind == "outright":
        return costs[c] / P.comms[c].price[:, s]
    if ins.kind == "calendar":
        return np.full(P.T, 2 * costs[c])
    return np.full(P.T, costs["ratio_bps"] / 1e4)


def session_last_core(P: Panel, ins: I.Instrument) -> np.ndarray:
    """For each row, the last core row of that row's trade date (-1 outside core)."""
    core = ins.in_core(P)
    td = pd.Series(P.comms[ins.legs[0][0]].trade_date)
    rows = pd.Series(np.where(core, np.arange(P.T), -1))
    last = rows.groupby(td.to_numpy()).transform("max").to_numpy()
    return np.where(core, last, -1)


def simulate(P: Panel, ins: I.Instrument, ob: pd.DataFrame, ev: np.ndarray, exit_: str,
             last_core: np.ndarray, cost: np.ndarray) -> pd.DataFrame:
    """Non-overlapping trades for one rule. Returns one row per trade."""
    core = ins.in_core(P)
    fresh = ins.fresh(P)
    td = P.comms[ins.legs[0][0]].trade_date
    k_ev = np.flatnonzero(ev)
    if not len(k_ev):
        return pd.DataFrame(columns=["fill", "exit", "side", "td", "gross", "net"])
    sig_rows = ob.row.to_numpy()[k_ev]
    fills = P.shift_rows(P.bar_min, sig_rows)
    fr = np.where(fills >= 0, fills, 0)
    ok = (fills >= 0) & core[fr] & fresh[fr] & (td[fr] == td[sig_rows]) & (fr < last_core[fr])
    sides = ev[k_ev][ok]
    fills = fills[ok]
    out = []
    i, n = 0, len(fills)
    busy_until = -1
    while i < n:
        f, sd = fills[i], sides[i]
        if f < busy_until:
            i += 1
            continue
        lc = last_core[f]
        if exit_ == "opp":
            j = i + 1
            while j < n and sides[j] == sd and fills[j] <= lc:
                j += 1
            x = fills[j] if (j < n and fills[j] <= lc) else lc
            nxt = j
        else:
            h = int(exit_[1:])
            t_exit = P.index[f] + pd.Timedelta(minutes=h)
            x = min(int(P.index.searchsorted(t_exit, side="right") - 1), lc)
            nxt = i + 1
        if x > f:
            o = np.array([f])
            v0 = ins.value_at(P, o, o)[0]
            v1 = ins.value_at(P, np.array([x]), o)[0]
            g = sd * (v1 - v0)
            if np.isfinite(g):
                out.append((f, x, sd, td[f], g, g - cost[f]))
        busy_until = x if exit_ != "opp" else x      # opp: the reversal fills at x, allowed (f >= x)
        i = nxt if exit_ == "opp" else i + 1
    return pd.DataFrame(out, columns=["fill", "exit", "side", "td", "gross", "net"])


def buy_hold(P: Panel, ins: I.Instrument, ob: pd.DataFrame, last_core: np.ndarray, cost: np.ndarray) -> pd.DataFrame:
    """Long from the fill after each session's first observation to the session's last core bar."""
    first = ob.groupby("td").row.min()
    ev = np.zeros(len(ob), int)
    ev[ob.reset_index(drop=True).index[ob.row.isin(first.to_numpy()).to_numpy()]] = 1
    return simulate(P, ins, ob, ev, "opp", last_core, cost)


# ---------------------------------------------------------------- regimes
def daily_stats(P: Panel, ins: I.Instrument) -> pd.DataFrame:
    """Per trade date: realised vol and total change, from the observation series."""
    ob = observations(P, ins)
    g = ob.groupby("td").d
    return pd.DataFrame({"rv": np.sqrt(g.apply(lambda s: np.sum(s.to_numpy()[1:] ** 2))), "ret": g.sum()})


def _expanding_pct(s: pd.Series, min_hist: int = 20) -> pd.Series:
    """Percentile rank of s_D among s_{D'}, D' < D (strictly earlier values)."""
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        hist = vals[:i]
        hist = hist[np.isfinite(hist)]
        if np.isfinite(vals[i]) and len(hist) >= min_hist:
            out[i] = np.mean(hist < vals[i]) + 0.5 * np.mean(hist == vals[i])
    return pd.Series(out, index=s.index)


def _terciles(p: pd.Series, labels: tuple[str, str, str]) -> pd.Series:
    lab = pd.Series(pd.NA, index=p.index, dtype="object")
    lab[p < 1 / 3] = labels[0]
    lab[(p >= 1 / 3) & (p <= 2 / 3)] = labels[1]
    lab[p > 2 / 3] = labels[2]
    return lab


def regimes(daily: pd.DataFrame) -> pd.DataFrame:
    """Causal regime labels per trade date (D-019): uses only trade dates before D."""
    s_vol = daily.rv.rolling(5).mean().shift(1)
    z = daily.ret.rolling(5).sum().shift(1) / (daily.ret.rolling(60, min_periods=20).std().shift(1) * np.sqrt(5))
    return pd.DataFrame({"vol_regime": _terciles(_expanding_pct(s_vol), ("cold", "normal", "hot")),
                         "trend_regime": _terciles(_expanding_pct(z), ("down", "flat", "up")),
                         "s_vol": s_vol, "z_trend": z})
