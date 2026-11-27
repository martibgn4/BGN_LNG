"""Score the frozen candidates (D-013) on the locked holdout, 2026-09-01 -> 2026-10-21.

Run ONLY after sign-off:  $env:IPF_HOLDOUT_SIGNED_OFF="yes"; python scripts/holdout.py
Each candidate is fitted on all development data and scored once. Do not change
a candidate after seeing its holdout result.
"""
import os, sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

if os.environ.get("IPF_HOLDOUT_SIGNED_OFF") != "yes":
    raise SystemExit("Holdout is locked (see docs/modelling_log.md D-013).")

from ipf import config, events, vol
from ipf.search import panel

out = config.output_dir() / "holdout"
out.mkdir(exist_ok=True)

# V1: pooled LightGBM volatility model vs the time-of-day benchmark.
vrows = []
for pn in ("p30", "p10"):
    s, p = vol.run(pn, stage="holdout", fm_models=())
    s["panel"] = pn
    vrows.append(s)
v = pd.concat(vrows)
v.to_csv(out / "V1_vol.csv", index=False)
x = v[(v.model == "lgbm_pool") & (v.bench == "tod")]
print("V1 vol, lgbm_pool vs tod: median R2 gain", round(x.r2_vs_bench.median(), 4),
      " cells>0", round((x.r2_vs_bench > 0).mean(), 2), " PASS" if (x.r2_vs_bench.median() > 0 and (x.r2_vs_bench > 0).mean() >= 2 / 3) else " FAIL")

# E1-E3: event rules, one observation per event day, net of cost.
RULES = [  # name, panel, event, instrument, react, w, direction (+1 continue, -1 reverse),
    #          round-trip cost in the target's units (log return for outrights, price for spreads)
    ("E1_api_brent_reversal", "p30", "api_oil", "Brent_M1", 30, 30, -1, 0.0002),
    ("E2_ngsettle_hh_spread_momentum", "p10", "ng_settle", "HH_M1M2", 60, 60, +1, 0.006),
    ("E3_eiaoil_brent_spread_reversal", "p30", "eia_oil", "Brent_M1M2", 30, 60, -1, 0.04),
]
erows = []
for name, pn, ev, ins, react, w, sgn, cost in RULES:
    P = panel(pn)
    df = events.event_table(P, ev, ins, react, w, holdout=True)
    if df.empty:
        erows.append({"rule": name, "n": 0})
        continue
    r0, r1 = df.r0.to_numpy(), df.r1.to_numpy()
    pos = sgn * np.sign(r0)
    pnl = pos * r1 - np.abs(pos) * cost
    erows.append({"rule": name, "n": len(df), "spearman": pd.Series(r0).corr(pd.Series(r1), method="spearman"),
                  "hit": float(np.mean(pnl > 0)), "mean_net_pnl": float(pnl.mean()),
                  "t": float(pnl.mean() / pnl.std() * np.sqrt(len(pnl))) if pnl.std() > 0 else np.nan,
                  "pass": bool(pnl.mean() > 0 and np.sign(pd.Series(r0).corr(pd.Series(r1), method="spearman")) == sgn)})
e = pd.DataFrame(erows)
e.to_csv(out / "E_events.csv", index=False)
print(e.round(4).to_string(index=False))
