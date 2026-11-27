"""COT signals vs 1-day / 1-week front-month returns (D-021). Reads data_cache/cot (scripts/pull_cot.py).

    .\\.venv\\Scripts\\python.exe scripts\\cot_study.py [extra_lag_days]

Writes output/cot/: search.csv, confirm.csv, panels_<market>.parquet.
"""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ipf import config, cot as C

extra = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = config.output_dir() / "cot"
out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
cot, fut = C.load()


def ols(y, x, lags=2):
    m = np.isfinite(y) & np.isfinite(x)
    r = sm.OLS(y[m], sm.add_constant(x[m])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return r.params[1], r.tvalues[1], int(m.sum()), stats.spearmanr(x[m], y[m]).statistic


# roll check: the largest fixed-contract daily move should be a real market event, not a roll
for mk in C.MARKETS:
    r, rd = C.front_returns(fut, mk)
    print(f"{mk}: {len(rd)} roll days detected; max |daily return| {r.abs().max():.3f} on {r.abs().idxmax().date()}")

S, rows = {}, []
for mk in C.MARKETS:
    p = C.panel(cot, fut, mk, extra)
    p.to_parquet(out / f"panels_{mk}{'_lag' + str(extra) if extra else ''}.parquet")
    S[mk] = p
    for sig in C.SIGNALS:
        for tgt in ("T0", "T1", "T5"):
            for per in ("search", "confirm"):
                q = p[p.period == per]
                b, t, n, ic = ols(q[tgt].to_numpy(), q[sig].to_numpy())
                rows.append({"market": mk, "signal": sig, "target": tgt, "period": per, "n": n,
                             "beta_bp_per_sd": b * 1e4, "t": t, "ic": ic})
res = pd.DataFrame(rows)
res.to_csv(out / f"tests{'_lag' + str(extra) if extra else ''}.csv", index=False)
print(f"\nreports: " + ", ".join(f"{k} {len(v)} ({(v.period == 'search').sum()} search, {(v.period == 'confirm').sum()} confirm)" for k, v in S.items()))

srch = res[(res.period == "search") & res.target.isin(["T1", "T5"])]
print(f"\n== Search: 36 tests, |t| >= 2 in {int((srch.t.abs() >= 2).sum())} (chance ~1.8)")
print(srch.pivot_table(index=["market", "signal"], columns="target", values=["t", "beta_bp_per_sd", "ic"]).round(2).to_string())

passes = srch[srch.t.abs() >= 2]
conf = res[res.period == "confirm"].set_index(["market", "signal", "target"])
rows = []
for _, r in passes.iterrows():
    c = conf.loc[(r.market, r.signal, r.target)]
    p = S[r.market]
    # expanding-window OOS forecasts over the confirmation period, refit at each report
    q = p[p.period != "unused"].dropna(subset=[r.signal, r.target])
    pred, ys = [], []
    for i, (ix, row) in enumerate(q.iterrows()):
        if row.period != "confirm":
            continue
        tr = q[(q.entry < row.entry - pd.Timedelta(days=7))]       # targets fully realised before this entry
        bb = np.polyfit(tr[r.signal], tr[r.target], 1)
        pred.append(np.polyval(bb, row[r.signal])); ys.append(row[r.target])
    pred, ys = np.array(pred), np.array(ys)
    r2 = 1 - np.sum((ys - pred) ** 2) / np.sum(ys ** 2)
    p_one = 1 - stats.norm.cdf(np.sign(r.t) * c.t)
    rows.append({"market": r.market, "signal": r.signal, "target": r.target, "t_search": r.t, "beta_search": r.beta_bp_per_sd,
                 "n_conf": c.n, "beta_conf": c.beta_bp_per_sd, "t_conf": c.t, "ic_conf": c.ic, "p_one_sided": p_one, "oos_r2_vs_zero": r2})
cf = pd.DataFrame(rows)
if len(cf):
    o = np.argsort(cf.p_one_sided.to_numpy()); m = len(cf); holm = np.zeros(m, bool)
    for k, i in enumerate(o):
        if cf.p_one_sided.iloc[i] <= 0.05 / (m - k):
            holm[i] = True
        else:
            break
    cf["holm"] = holm
    cf["pass"] = cf.holm & (cf.oos_r2_vs_zero > 0)
cf.to_csv(out / f"confirm{'_lag' + str(extra) if extra else ''}.csv", index=False)
print("\n== Confirmation of search passes (scored once)")
print(cf.round(3).to_string(index=False) if len(cf) else "  none")
t0 = res[(res.target == "T0")]
print("\n== T0 (release reaction, descriptive): |t|>=2 cells")
print(t0[t0.t.abs() >= 2].round(2).to_string(index=False))
