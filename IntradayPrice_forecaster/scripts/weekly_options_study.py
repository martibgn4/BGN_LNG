"""HH weekly options (GKW, European, Friday expiry): forecasts vs implied vol, and straddle tests."""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from ipf import config
from ipf.options import black, study as S

pd.set_option("display.width", 250)
root = sys.argv[1] if len(sys.argv) > 1 else "GKW"
d_dir = config.cache_dir() / "options"
out = config.output_dir() / "options"
w = pd.read_parquet(d_dir / f"weekly_{root}_daily.parquet")
h = pd.read_parquet(d_dir / f"weekly_{root}_option_histories.parquet")
hist = h.pivot_table(index="date", columns="ticker", values="px_settle"); hist.index = pd.to_datetime(hist.index)
fut = pd.read_parquet(d_dir / f"weekly_{root}_futures.parquet").set_index("date"); fut.index = pd.to_datetime(fut.index)
w["bdays"] = [np.busday_count(a.date(), b.date()) for a, b in zip(w.date, w.expiry)]
w["T"] = w.bdays / 252
w["iv"] = black.implied_vol(w.call, w.fut_settle, w.strike, w["T"], np.array(["C"] * len(w)))
m = w.iv.isna()
w.loc[m, "iv"] = black.implied_vol(w.put[m], w.fut_settle[m], w.strike[m], w["T"][m], np.array(["P"] * m.sum()))
w["parity_err"] = (w.call - w.put) - (w.fut_settle - w.strike)
print("parity |err| median", w.parity_err.abs().median(), " IV median by rank:", w.groupby("rank").iv.median().round(3).to_dict())

# realised variance per trade date per futures contract (from the monthly study run)
rv = pd.read_parquet(out / "rv_HH.parquet")
rvp = rv.pivot_table(index="date", columns="future", values="rv")
fr = w[w["rank"] == 1].set_index("date")
# realised vol from the next trade date through expiry, on the weekly's own underlying
dates = rvp.index
def rv_to_expiry(r):
    # OPT_UNDL_TICKER returns the LNS chain object; its settles equal the NG future's exactly
    col = r.future.replace("LNS", "NG", 1)
    if col not in rvp.columns:
        return np.nan
    sel = rvp[col][(dates > r.name) & (dates <= r.expiry)]
    return np.sqrt(sel.mean() * 252) if sel.notna().sum() >= max(1, r.bdays // 2) else np.nan
fr["rv_exp"] = fr.apply(rv_to_expiry, axis=1)

# HAR forecasts for H = 1..5, walk-forward, on the front-month realised series
front_rv = rv.merge(pd.read_parquet(d_dir / "options_daily.parquet").query("market=='HH' and rank==1")[["date", "future"]],
                    on=["date", "future"]).set_index("date").rv.sort_index()
fc = {}
for H in range(1, 6):
    p = S.walk_forward({"HH": S.har_frame(front_rv.dropna(), "HH", H)}, H)
    fc[H] = p
def pick(r, col):
    H = int(np.clip(r.bdays, 1, 5))
    p = fc[H]
    return np.exp(p[col].get(r.name, np.nan)) if r.name in p.index else np.nan
fr["har"] = fr.apply(lambda r: pick(r, "har"), axis=1)
fr["lgbm"] = fr.apply(lambda r: pick(r, "lgbm"), axis=1)
fr["dow"] = fr.index.dayofweek
fr["eia_in_life"] = [any(pd.bdate_range(a + pd.Timedelta(days=1), b).dayofweek == 3) for a, b in zip(fr.index, fr.expiry)]
fr.to_parquet(out / f"weekly_{root}_front.parquet")

g = fr.dropna(subset=["rv_exp", "iv", "har"])
g = g[(g.rv_exp > 0)]
y, liv, lh = np.log(g.rv_exp), np.log(g.iv), np.log(g.har)
print(f"\n== Information test, front weekly (n={len(g)}): log realised vol to expiry")
for name, X in (("iv", pd.DataFrame({"liv": liv})), ("har", pd.DataFrame({"lhar": lh})),
                ("iv+har", pd.DataFrame({"liv": liv, "lhar": lh})),
                ("iv+har+eia", pd.DataFrame({"liv": liv, "lhar": lh, "eia": g.eia_in_life.astype(float)}))):
    r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    print(f"  {name:12s} r2 {r.rsquared:.3f}  " + "  ".join(f"{k} {r.params[k]:+.3f} (t {r.tvalues[k]:+.2f})" for k in X.columns))
print("  log-vol MSE: IV", round(np.mean((y - liv) ** 2), 4), " HAR", round(np.mean((y - lh) ** 2), 4),
      " LGBM", round(np.mean((y - np.log(g.lgbm)) ** 2), 4))
print("  mean IV - realised (vol pts):", round((g.iv - g.rv_exp).mean() * 100, 1),
      "| EIA in life:", round((g.iv - g.rv_exp)[g.eia_in_life].mean() * 100, 1),
      "| no EIA:", round((g.iv - g.rv_exp)[~g.eia_in_life].mean() * 100, 1))

# strategies (same engine as the monthlies; front weekly, held to expiry; min_bdays=1)
w2 = w.copy(); w2["market"] = "HH"
res = []
for model in ("har", "lgbm"):
    fcs = fr[model]
    for rule in ("short_always", "vrp_timing", "short_timed", "long_timed"):
        if rule == "short_always" and model == "lgbm":
            continue
        sim = S.simulate("HH", w2, hist, fut, fcs, rule, band=0.10, min_bdays=1)
        sim["net"] = sim.pnl - sim.cost
        sim["dow"] = pd.to_datetime(sim.date).dt.dayofweek
        sim.to_parquet(out / f"weekly_sim_{model}_{rule}.parquet")
        dd = sim.set_index("date"); half = dd.index[len(dd) // 2]
        sh = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
        res.append({"model": "-" if rule == "short_always" else model, "rule": rule, "days_active": int((sim.pos != 0).sum()),
                    "gross": sim.pnl.sum(), "costs": sim.cost.sum(), "net": sim.net.sum(), "sharpe_net": sh(sim.net),
                    "sharpe_H1": sh(dd.net[dd.index < half]), "sharpe_H2": sh(dd.net[dd.index >= half]),
                    "t_net": sim.net.mean() / sim.net.std() * np.sqrt(len(sim)) if sim.net.std() > 0 else np.nan})
        if rule == "short_always":
            byd = sim[sim.pos != 0].groupby("dow").pnl.agg(["mean", "count", lambda x: x.mean() / x.std() * np.sqrt(len(x))])
            byd.columns = ["mean_pnl", "n", "t"]
            print("\n== Short front-weekly straddle, gross daily P&L by weekday of the *start* day ($/MMBtu per straddle)")
            print(byd.rename(index=dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]))).round(4).to_string())
r = pd.DataFrame(res)
r.to_csv(out / f"weekly_{root}_strategies.csv", index=False)
print("\n== Delta-hedged front-weekly ATM straddle strategies (per 1 straddle, $/MMBtu)")
print(r.round(3).to_string(index=False))
