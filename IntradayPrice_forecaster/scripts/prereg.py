"""Pre-registered tests on data after the paper start (D-017). Written before any of that data existed.

    .\\.venv\\Scripts\\python.exe scripts\\prereg.py status     # sample sizes only, no outcomes
    .\\.venv\\Scripts\\python.exe scripts\\prereg.py baseline   # the same statistics on pre-paper data
    .\\.venv\\Scripts\\python.exe scripts\\prereg.py score      # outcomes, only for tests whose n is reached
    .\\.venv\\Scripts\\python.exe scripts\\prereg.py vol        # V1 paper tracking (monitoring, not a gate)

Confirmatory tests P1 and E1: one-sided, Holm across the two at 5%, each scored once, on exactly its
pre-registered n (the first n events from the paper start). P2 is descriptive only (D-017).
  P1  last day of the HH weekly. Sell the front GKW ATM straddle at Thursday's settle, hold to the
      Friday expiry; delta-hedge once with the LNS future at Thursday's settle. Net = P&L minus
      1 vol point x straddle vega at entry (expiry costs nothing). H1: mean net > 0.
  P2  EIA day. Sell the front GKW ATM straddle at Wednesday's settle, buy it back at Thursday's
      settle, delta-hedged as P1. Net = P&L minus 1 vol point x vega at entry and at exit.
      H1: mean net > 0. (This replaces the "EIA-in-life" dummy of D-016, which was confounded
      with one day to expiry; see D-017.)
  E1  API Brent reversal, the rule frozen in D-013 on the p30 panel: reaction r0 = Brent M1 log
      change 16:30-17:00 ET on Tuesdays, trade -sign(r0) from 17:30 to 18:00 ET, 2 bp round trip.
      H1: mean net > 0.
Inputs: rerun scripts/pull_weekly_options.py and extend the 10-minute bar files, then delete the
data_cache/p*_*.parquet panel caches so they rebuild. Nothing here pulls from Bloomberg.
"""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy import stats

from ipf import config
from ipf.evaluation import splits
from ipf.options import black

COST_VP = 0.01          # 1 vol point per side, as in D-016
# D-017: 80% power at the pre-paper mean and sd, one-sided level 0.05/2 (Holm, two tests).
# P2 would need ~650 weeks, so it is descriptive: reported after 52 weeks, never a pass/fail.
N_TARGET = {"P1": 111, "P2": 52, "E1": 82}
CONFIRMATORY = ("P1", "E1")


def weekly_inputs():
    d = config.cache_dir() / "options"
    w = pd.read_parquet(d / "weekly_GKW_daily.parquet")
    h = pd.read_parquet(d / "weekly_GKW_option_histories.parquet")
    hist = h.pivot_table(index="date", columns="ticker", values="px_settle")
    hist.index = pd.to_datetime(hist.index)
    fut = pd.read_parquet(d / "weekly_GKW_futures.parquet").set_index("date")
    fut.index = pd.to_datetime(fut.index)
    return w, hist, fut


def _straddle(F, K, T, px_c):
    """IV from the call (put if needed is not required at the money), delta and vega of the straddle."""
    v = float(black.implied_vol(px_c, F, K, T, np.array("C")))
    if not np.isfinite(v):
        v = np.nan
    dl = float(black.delta(F, K, T, v, "C") + black.delta(F, K, T, v, "P")) if np.isfinite(v) else 0.0
    # vol-free ATM vega if the solve fails (as in study.held_vega)
    vg = float(black.vega(F, K, T, v)) * 2 if np.isfinite(v) else 2 * 0.3989 * F * np.sqrt(T)
    return v, dl, vg


def weekly_trades(entry_dow: int) -> pd.DataFrame:
    """One short straddle per week: entry at the settle of ``entry_dow``, exit at the next trade date."""
    w, hist, fut = weekly_inputs()
    days = pd.DatetimeIndex(sorted(w.date.unique()))
    rows = []
    for i, day in enumerate(days[:-1]):
        if day.dayofweek != entry_dow:
            continue
        nxt = days[i + 1]
        fr = w[(w.date == day) & (w["rank"] == 1)]
        if fr.empty:
            continue
        r = fr.iloc[0]
        if nxt > r.expiry or nxt.isocalendar().week != day.isocalendar().week:
            continue        # holiday weeks: the exit must be in the same week, at or before expiry
        if entry_dow == 3 and nxt != r.expiry:
            continue        # P1 is the last day only
        try:
            c0, p0 = hist.at[day, r.call_ticker], hist.at[day, r.put_ticker]
            c1, p1 = hist.at[nxt, r.call_ticker], hist.at[nxt, r.put_ticker]
            F0, F1 = fut.at[day, r.future], fut.at[nxt, r.future]
        except KeyError:
            continue
        if not np.all(np.isfinite([c0, p0, c1, p1, F0, F1])):
            continue
        T0 = np.busday_count(day.date(), r.expiry.date()) / 252
        T1 = np.busday_count(nxt.date(), r.expiry.date()) / 252
        v0, dl, vg0 = _straddle(F0, r.strike, T0, c0)
        vg1 = _straddle(F1, r.strike, T1, c1)[2] if T1 > 0 else 0.0
        gross = -((c1 + p1) - (c0 + p0) - dl * (F1 - F0))
        cost = COST_VP * (vg0 + vg1)
        rows.append({"date": day, "exit": nxt, "strike": r.strike, "F0": F0, "iv": v0,
                     "gross": gross, "cost": cost, "net": gross - cost})
    return pd.DataFrame(rows)


def e1_trades() -> pd.DataFrame:
    from ipf import events
    from ipf.search import panel
    P = panel("p30")
    parts = [events.event_table(P, "api_oil", "Brent_M1", 30, 30, holdout=hz) for hz in (False, True)]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df["date"] = df.T0
    df["gross"] = -np.sign(df.r0) * df.r1
    df["net"] = df.gross - 0.0002
    return df


def split(df: pd.DataFrame, after: bool) -> pd.DataFrame:
    p0 = splits.paper_start()
    d = pd.to_datetime(df.date)
    d = d.dt.tz_localize("UTC") if d.dt.tz is None else d
    return df[(d >= p0) if after else (d < p0)]


def stats_of(x: pd.Series) -> dict:
    n = len(x)
    t = x.mean() / x.std() * np.sqrt(n) if n > 2 and x.std() > 0 else np.nan
    return {"n": n, "mean_net": x.mean(), "sd": x.std(), "t": t,
            "p_one_sided": 1 - stats.t.cdf(t, n - 1) if np.isfinite(t) else np.nan}


def tests() -> dict:
    return {"P1": lambda: weekly_trades(3), "P2": lambda: weekly_trades(2), "E1": e1_trades}


def main(mode: str):
    out = config.output_dir() / "prereg"
    out.mkdir(exist_ok=True)
    if mode == "vol":
        from ipf import vol
        from ipf.search import panel
        rows = []
        for pn in ("p30", "p10"):
            last = panel(pn).index.max()
            if last < splits.paper_start() + pd.Timedelta(days=5):
                print(f"{pn}: bars end {last}; under a week of paper data, nothing to score yet.")
                continue
            s, p = vol.run(pn, stage="paper", fm_models=())
            s["panel"] = pn
            rows.append(s)
            p.to_parquet(out / f"V1_paper_preds_{pn}.parquet")
        if not rows:
            return
        v = pd.concat(rows)
        v.to_csv(out / "V1_paper.csv", index=False)
        x = v[(v.model.isin(["lgbm_pool", "har"])) & (v.bench == "tod")]
        print(x.groupby(["panel", "model"]).agg(cells=("r2_vs_bench", "size"), median_gain=("r2_vs_bench", "median"),
                                                 frac_pos=("r2_vs_bench", lambda r: (r > 0).mean()),
                                                 n_obs=("n", "sum")).round(4).to_string())
        return
    res = []
    for name, f in tests().items():
        df = f()
        after = split(df, after=True)
        if mode == "status":
            res.append({"test": name, "n_new": len(after), "n_target": N_TARGET[name],
                        "last": pd.to_datetime(after.date).max() if len(after) else None})
        elif mode == "baseline":
            before = split(df, after=False)
            before.to_csv(out / f"{name}_baseline_trades.csv", index=False)
            res.append({"test": name, **stats_of(before.net),
                        "n_req_0.05": ((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * before.net.std() / before.net.mean()) ** 2,
                        "n_req_holm": ((stats.norm.ppf(1 - 0.05 / 2) + stats.norm.ppf(0.8)) * before.net.std() / before.net.mean()) ** 2})
        elif mode == "score":
            if len(after) < N_TARGET[name]:
                res.append({"test": name, "n_new": len(after), "n_target": N_TARGET[name], "result": "not yet"})
                continue
            after = after.iloc[:N_TARGET[name]]          # exactly the pre-registered n, in date order
            after.to_csv(out / f"{name}_paper_trades.csv", index=False)
            res.append({"test": name, **stats_of(after.net)})
        else:
            raise SystemExit(__doc__)
    r = pd.DataFrame(res)
    if mode == "score" and "p_one_sided" in r:
        done = r.p_one_sided.notna() & r.test.isin(CONFIRMATORY)
        r = r.copy()
        # Holm over the confirmatory tests; a test not yet scored counts as not rejected
        conf = r.test.isin(CONFIRMATORY).to_numpy()
        ps = r.p_one_sided.where(done, 1.0).to_numpy()[conf]
        order, rej = np.argsort(ps), np.zeros(len(ps), bool)
        for k, i in enumerate(order):
            if ps[i] <= 0.05 / (len(ps) - k):
                rej[i] = True
            else:
                break
        hp = np.zeros(len(r), bool)
        hp[np.flatnonzero(conf)] = rej
        r["holm_pass"] = np.where(done, hp & (r.mean_net > 0), None)
    print(r.round(5).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "status")
