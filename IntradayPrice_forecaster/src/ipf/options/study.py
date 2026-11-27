"""Do our volatility forecasts beat option-implied volatility? And can delta-hedged
ATM straddles be timed with them?

Data: data_cache/options/*.parquet from scripts/pull_options.py (exchange settles of
the near-ATM call and put of the front two option months), and the intraday p30
panel for realised volatility.

Steps
  1. Daily realised variance of each option's own underlying contract: the sum of
     squared 30-min log returns over the exchange trade date, overnight gap included.
     The contract month is matched to a panel slot by its settle.
  2. Walk-forward daily vol forecasts (monthly expanding refits, known data only):
       har   log RV over the next H days on log RV over the last 1, 5 and 22 days,
             plus weekday and EIA-Thursday dummies; one model per market
       lgbm  the same target, pooled across markets
  3. Information test (Mincer-Zarnowitz / encompassing): regress realised log vol over
     the next 5 trading days on log IV and on the forecast. A significant forecast
     coefficient means information beyond the market's price.
  4. Strategies on the front ATM straddle (switching to the second month when the
     front has fewer than 5 business days left), delta-hedged at each settle:
       short_always   sell every day (the variance risk premium benchmark)
       vrp_timing     sell if IV > forecast x (1 + band), buy if IV < forecast x (1 - band)
       short_timed    sell only if IV > forecast x (1 + band)
       long_timed     buy only if IV < forecast x (1 - band)
     The position is held in the same option until the signal changes, the option
     has fewer than 5 business days left, or the moneyness exceeds 5%. Costs are
     charged in vol points times vega on every open and close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ipf import config, instruments as I
from ipf.data.panel import Panel
from ipf.features.build import asof_rows
from ipf.options import black

MC = "FGHJKMNQUVXZ"
COMM = {"HH": "HH", "Brent": "Brent", "TTF": "TTF"}
# half-spread per side in vol points (assumption; ATM settles, not quotes)
COST_VOLPTS = {"HH": 1.0, "Brent": 0.5, "TTF": 1.0}


def load_options() -> tuple[pd.DataFrame, dict, dict]:
    d = config.cache_dir() / "options"
    daily = pd.read_parquet(d / "options_daily.parquet")
    hist, fut = {}, {}
    for m in daily.market.unique():
        h = pd.read_parquet(d / f"option_histories_{m}.parquet")
        hist[m] = h.pivot_table(index="date", columns="ticker", values="px_settle")
        f = pd.read_parquet(d / f"futures_settles_{m}.parquet").set_index("date")
        fut[m] = f
    for m in hist:
        hist[m].index = pd.to_datetime(hist[m].index)
        fut[m].index = pd.to_datetime(fut[m].index)
    daily["T"] = [np.busday_count(a.date(), b.date()) / 252 for a, b in zip(daily.date, daily.expiry)]
    # ATM straddle implied vol: solve on the call (parity holds exactly on settles)
    daily["iv"] = black.implied_vol(daily.call, daily.fut_settle, daily.strike, daily["T"],
                                    np.array(["C"] * len(daily)))
    miss = daily.iv.isna()
    daily.loc[miss, "iv"] = black.implied_vol(daily.put[miss], daily.fut_settle[miss], daily.strike[miss],
                                              daily["T"][miss], np.array(["P"] * miss.sum()))
    return daily, hist, fut


# ------------------------------------------------------------------ realised vol
def daily_rv(P: Panel, market: str, fut: pd.DataFrame) -> pd.DataFrame:
    """Realised variance per trade date for every futures month in ``fut``."""
    c = COMM[market]
    cm = P.comms[c]
    rows = np.arange(P.T)
    prev = asof_rows(P, P.bar_min)
    td = pd.Series(cm.trade_date, index=P.index)
    out = []
    # last traded close per trade date and slot, to map contract months to slots
    lastpx = {s: pd.Series(cm.price[:, s], index=P.index).groupby(td.to_numpy()).last() for s in range(1, 9)}
    r2 = {}
    for s in range(1, 9):
        r = np.log(P.fixed(c, s, rows, rows)) - np.log(P.fixed(c, s, prev, rows))
        r2[s] = pd.Series(np.nan_to_num(r) ** 2, index=P.index).groupby(td.to_numpy()).sum()
    for col in fut.columns:
        st = fut[col].dropna()
        for d, F in st.items():
            day = d.date()
            best, bs = np.inf, None
            for s in range(1, 9):
                lp = lastpx[s].get(day, np.nan)
                if np.isfinite(lp) and abs(lp / F - 1) < best:
                    best, bs = abs(lp / F - 1), s
            if bs is not None and best < 0.02:
                out.append({"date": pd.Timestamp(day), "future": col, "slot": bs, "rv": r2[bs].get(day, np.nan),
                            "match_err": best})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ forecasts
def har_frame(rv: pd.Series, market: str, H: int) -> pd.DataFrame:
    """rv: daily realised variance of the held front contract (index: dates)."""
    lv = np.log(np.sqrt(rv.clip(lower=1e-10) * 252))
    df = pd.DataFrame({"lv1": lv, "lv5": lv.rolling(5).mean(), "lv22": lv.rolling(22, min_periods=10).mean()})
    fwd = np.sqrt(rv.rolling(H).mean().shift(-H) * 252)          # realised vol over the next H days
    df["y"] = np.log(fwd)
    dow = rv.index.dayofweek
    df["fri"] = (dow == 4).astype(float)                           # next day spans the weekend
    df["wed"] = (dow == 2).astype(float)                           # next day is EIA Thursday (HH)
    df["market"] = market
    return df


def walk_forward(frames: dict[str, pd.DataFrame], H: int) -> pd.DataFrame:
    import lightgbm as lgb
    allf = pd.concat(frames.values())
    feats = ["lv1", "lv5", "lv22", "fri", "wed"]
    months = pd.date_range(allf.index.min() + pd.Timedelta(days=60), allf.index.max(), freq="MS")
    preds = []
    for i, m0 in enumerate(months):
        m1 = months[i + 1] if i + 1 < len(months) else allf.index.max() + pd.Timedelta(days=1)
        cut = m0 - pd.offsets.BDay(H)                # train targets end before the test month
        out_m = []
        tr_all = []
        for mk, f in frames.items():
            tr = f[(f.index < cut)].dropna()
            te = f[(f.index >= m0) & (f.index < m1)].dropna(subset=feats)
            if len(tr) < 30 or te.empty:
                continue
            X = sm.add_constant(tr[feats])
            b = sm.OLS(tr.y, X).fit().params
            p = te[["market"]].copy()
            p["har"] = sm.add_constant(te[feats], has_constant="add") @ b
            p["y"] = te.y
            out_m.append(p)
            t2 = tr.copy()
            tr_all.append(t2)
        if not out_m:
            continue
        T = pd.concat(tr_all)
        T["mk"] = T.market.astype("category").cat.codes
        mdl = lgb.train(dict(objective="l2", num_leaves=4, min_data_in_leaf=20, learning_rate=0.05,
                             verbose=-1, seed=7), lgb.Dataset(T[feats + ["mk"]], T.y), num_boost_round=150)
        cats = dict(zip(T.market.astype("category").cat.categories, range(99)))
        for p in out_m:
            te = frames[p.market.iloc[0]].loc[p.index]
            Xp = te[feats].copy()
            Xp["mk"] = cats.get(p.market.iloc[0], 0)
            p["lgbm"] = mdl.predict(Xp)
        preds += out_m
    return pd.concat(preds)


def information_test(df: pd.DataFrame) -> pd.DataFrame:
    """y = a + b*log(iv) + c*forecast; HAC (Newey-West, H lags) standard errors."""
    rows = []
    for mk, g in df.groupby("market"):
        g = g.dropna(subset=["y", "liv", "har"])
        for spec in (["liv"], ["har"], ["liv", "har"], ["liv", "lgbm"]):
            X = sm.add_constant(g[spec])
            r = sm.OLS(g.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            rows.append({"market": mk, "spec": "+".join(spec), "n": len(g), "r2": r.rsquared,
                         **{f"b_{k}": r.params[k] for k in spec}, **{f"t_{k}": r.tvalues[k] for k in spec}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ strategies
def simulate(market: str, daily: pd.DataFrame, hist: pd.DataFrame, futs: pd.DataFrame,
             fc: pd.Series, rule: str, band: float = 0.10, min_bdays: int = 5) -> pd.DataFrame:
    """Daily delta-hedged straddle P&L (price units per 1 straddle) for one rule."""
    d = daily[daily.market == market].sort_values(["date", "rank"])
    days = sorted(d.date.unique())
    cost_vp = COST_VOLPTS[market] / 100
    pos = 0
    held = None             # dict(call, put, future, strike, expiry)
    rows = []
    for i, day in enumerate(days[:-1]):
        nxt = days[i + 1]
        today = d[d.date == day]
        front = today[today["rank"] == 1]
        if front.empty:
            continue
        pick = front.iloc[0]
        if np.busday_count(day.date(), pick.expiry.date()) < min_bdays and (today["rank"] == 2).any():
            pick = today[today["rank"] == 2].iloc[0]
        iv = pick.iv
        f = fc.get(day, np.nan)
        if rule == "short_always":
            sig = -1
        elif not (np.isfinite(iv) and np.isfinite(f)):
            sig = 0
        elif rule == "vrp_timing":
            sig = -1 if iv > f * (1 + band) else (1 if iv < f * (1 - band) else 0)
        elif rule == "short_timed":
            sig = -1 if iv > f * (1 + band) else 0
        elif rule == "long_timed":
            sig = 1 if iv < f * (1 - band) else 0
        else:
            raise ValueError(rule)
        cost = 0.0
        # roll / re-strike / flip
        def mny(h):
            F = futs.at[day, h["future"]] if day in futs.index else np.nan
            return abs(F / h["strike"] - 1)
        need_new = held is None or sig != pos or \
            np.busday_count(day.date(), held["expiry"].date()) < min_bdays or mny(held) > 0.05
        if need_new:
            if held is not None and pos != 0:
                cost += cost_vp * held_vega(held, day, futs, hist)
            held = None
            if sig != 0:
                held = {"call": pick.call_ticker, "put": pick.put_ticker, "future": pick.future,
                        "strike": pick.strike, "expiry": pick.expiry}
                cost += cost_vp * held_vega(held, day, futs, hist)
            pos = sig
        if held is None or pos == 0:
            rows.append({"date": day, "pos": 0, "pnl": 0.0, "cost": cost, "vega": 0.0})
            continue
        c0, p0 = hist.at[day, held["call"]], hist.at[day, held["put"]]
        c1, p1 = hist.at[nxt, held["call"]] if nxt in hist.index else np.nan, \
            hist.at[nxt, held["put"]] if nxt in hist.index else np.nan
        F0, F1 = futs.at[day, held["future"]], futs.at[nxt, held["future"]]
        T0 = np.busday_count(day.date(), held["expiry"].date()) / 252
        v0 = black.implied_vol(c0, F0, held["strike"], T0, np.array("C"))
        dlt = black.delta(F0, held["strike"], T0, v0, "C") + black.delta(F0, held["strike"], T0, v0, "P")
        pnl = (c1 + p1) - (c0 + p0) - dlt * (F1 - F0)
        rows.append({"date": day, "pos": pos, "pnl": pos * float(pnl), "cost": cost,
                     "vega": float(black.vega(F0, held["strike"], T0, v0)) * 2, "F": F0})
    out = pd.DataFrame(rows)
    # Never let a missing value drop a day silently: a missing cost is a bug
    # (held_vega covers every case), and a missing P&L (no settle that day) is
    # counted and set to zero.
    assert out.cost.notna().all(), "missing cost"
    out["pnl_missing"] = out.pnl.isna()
    out["pnl"] = out.pnl.fillna(0.0)
    return out


def held_vega(h, day, futs, hist) -> float:
    """Straddle vega at ``day``, used to charge costs. Zero once the option has
    expired (it settles, there is no trade). If the implied vol cannot be solved,
    try the put's IV, then the vol-free ATM approximation 2 * phi(0) * F * sqrt(T)."""
    T = np.busday_count(day.date(), h["expiry"].date()) / 252
    if T <= 0:
        return 0.0
    try:
        F = futs.at[day, h["future"]]
        c, p = hist.at[day, h["call"]], hist.at[day, h["put"]]
    except KeyError:
        return 0.0
    v = black.implied_vol(c, F, h["strike"], T, np.array("C"))
    if not np.isfinite(v):
        v = black.implied_vol(p, F, h["strike"], T, np.array("P"))
    if np.isfinite(v) and v > 0:
        return float(2 * black.vega(F, h["strike"], T, v))
    return float(2 * 0.3989 * F * np.sqrt(T))          # ATM straddle vega, vol-free
