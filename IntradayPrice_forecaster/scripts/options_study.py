"""Options study: forecasts vs implied vol, and straddle strategies (see ipf/options/study.py)."""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from ipf import config
from ipf.data.panel import build_panel
from ipf.options import study as S

pd.set_option("display.width", 250)
H = 5
out = config.output_dir() / "options"
out.mkdir(exist_ok=True)
daily, hist, fut = S.load_options()
P = build_panel("p30")
frames, front_rv = {}, {}
for mk in daily.market.unique():
    rv = S.daily_rv(P, mk, fut[mk])
    rv.to_parquet(out / f"rv_{mk}.parquet")
    fr = daily[(daily.market == mk) & (daily["rank"] == 1)][["date", "future"]]
    s = fr.merge(rv, on=["date", "future"], how="left").set_index("date").rv
    print(mk, "front RV matched:", round(s.notna().mean(), 3), " median match err", round(rv.match_err.median(), 5))
    front_rv[mk] = s
    frames[mk] = S.har_frame(s.dropna(), mk, H)
pr = S.walk_forward(frames, H)
iv = daily[daily["rank"] == 1].set_index(["date", "market"]).iv
pr = pr.reset_index().rename(columns={"index": "date"})
pr["liv"] = np.log(iv.reindex(pd.MultiIndex.from_arrays([pr.date, pr.market])).to_numpy())
pr.to_parquet(out / "forecasts.parquet")
it = S.information_test(pr)
print("\n== Information test: log realised vol (next 5d) on log IV and forecasts (HAC t-stats)")
print(it.round(3).to_string(index=False))
# forecast accuracy: who predicts realised vol better, IV or the models?
acc = pr.dropna(subset=["y", "liv"]).groupby("market").apply(lambda g: pd.Series({
    "n": len(g), "mse_iv": np.mean((g.y - g.liv) ** 2), "mse_har": np.mean((g.y - g.har) ** 2),
    "mse_lgbm": np.mean((g.y - g.lgbm) ** 2), "mean_iv_minus_rv": np.mean(np.exp(g.liv) - np.exp(g.y))}), include_groups=False)
print("\n== Forecast accuracy (log vol MSE) and the average implied-minus-realised spread")
print(acc.round(4).to_string())
# strategies
res = []
for mk in daily.market.unique():
    g = pr[pr.market == mk].set_index("date")
    for model in ("har", "lgbm"):
        fc = np.exp(g[model])
        for rule in ("short_always", "vrp_timing", "short_timed", "long_timed"):
            if rule == "short_always" and model == "lgbm":
                continue
            sim = S.simulate(mk, daily, hist[mk], fut[mk], fc, rule)
            sim["net"] = sim.pnl - sim.cost
            sim.to_parquet(out / f"sim_{mk}_{model}_{rule}.parquet")
            act = sim[sim.pos != 0]
            dd = sim.set_index("date")
            half = dd.index[len(dd) // 2]
            sh = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
            pvp = (act.pnl / act.vega * 100).mean() if len(act) else np.nan   # vol points per day
            res.append({"market": mk, "model": "-" if rule == "short_always" else model, "rule": rule,
                        "days_active": len(act), "gross": sim.pnl.sum(), "costs": sim.cost.sum(), "net": sim.net.sum(),
                        "sharpe_net": sh(sim.net), "sharpe_H1": sh(dd.net[dd.index < half]),
                        "sharpe_H2": sh(dd.net[dd.index >= half]), "volpts_per_day": pvp,
                        "t_net": sim.net.mean() / sim.net.std() * np.sqrt(len(sim)) if sim.net.std() > 0 else np.nan})
r = pd.DataFrame(res)
r.to_csv(out / "strategies.csv", index=False)
print("\n== Delta-hedged ATM straddle strategies (P&L per 1 straddle, price units, settle-to-settle)")
print(r.round(3).to_string(index=False))
