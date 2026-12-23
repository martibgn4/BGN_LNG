"""What the vol forecasts are worth for sizing and stops (D-018). Dev data only; uses the saved
walk-forward predictions in output/vol (scripts/run_vol.py).

A position sized to risk budget B over the next h is B / sigma_hat. Its realised risk is
B * q with q = RV / sigma_hat. A forecast is useful for sizing if q stays near 1:
  * sd(log q): the spread of realised risk around the budget (= RMSE of log RV);
  * P(q > 1.5), P(q > 2): how often realised risk overruns the budget by 50% / 100%;
  * P(q < 0.67): how often the risk budget is wasted (position too small by 1.5x).
The models forecast E[log RV]; the level forecast is exp(pred + b), with b the mean log
residual per model, instrument and horizon on the search folds, applied to the confirm folds
(so no look-ahead). The "_c" columns re-centre log q at its own median on the confirm folds: they
compare the shape of the error (tails) at equal level, and use confirm data for that one constant.
Breaks are by instrument kind and by hour (ET).
"""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from ipf import config, instruments as I

MODELS = ["rw", "tod", "har", "lgbm_pool"]
out = config.output_dir() / "vol"


def kind(n):
    return I.get(n).kind


rows, byh = [], []
for pn in ("p30", "p10"):
    s = pd.read_parquet(out / f"vol_preds_{pn}_search.parquet")
    c = pd.read_parquet(out / f"vol_preds_{pn}_confirm.parquet")
    for m in MODELS:
        b = (s.y - s[m]).groupby([s.instrument, s.h]).mean().rename("b")
        cc = c.join(b, on=["instrument", "h"])
        lq = cc.y - (cc[m] + cc.b)
        cc = cc.assign(lq=lq, kind=cc.instrument.map(kind))
        cc = cc[np.isfinite(cc.lq)]
        for keys, g in [(("all",), cc)] + [((k,), g) for k, g in cc.groupby("kind")]:
            q = np.exp(g.lq)
            rows.append({"panel": pn, "model": m, "group": keys[0], "n": len(g), "sd_log_q": g.lq.std(),
                         "p_q_gt_1.5": (q > 1.5).mean(), "p_q_gt_2": (q > 2).mean(), "p_q_lt_0.67": (q < 2 / 3).mean(),
                         "median_q": q.median(),
                         "p_q_gt_2_c": (np.exp(g.lq - g.lq.median()) > 2).mean(),
                         "p_q_lt_0.67_c": (np.exp(g.lq - g.lq.median()) < 2 / 3).mean()})
        loc = cc.index.tz_convert("America/New_York")
        for hr, g in cc.groupby(loc.hour):
            byh.append({"panel": pn, "model": m, "hour_ET": hr, "n": len(g), "p_q_gt_2": (np.exp(g.lq) > 2).mean()})
r = pd.DataFrame(rows)
r.to_csv(out / "sizing_summary.csv", index=False)
pd.DataFrame(byh).to_csv(out / "sizing_by_hour.csv", index=False)
pd.set_option("display.width", 200)
for pn in ("p30", "p10"):
    print(f"\n== {pn}, confirm folds")
    x = r[r.panel == pn].pivot_table(index=["group", "model"], values=["sd_log_q", "p_q_gt_1.5", "p_q_gt_2", "p_q_lt_0.67", "median_q", "n", "p_q_gt_2_c", "p_q_lt_0.67_c"])
    x = x.reindex(columns=["n", "sd_log_q", "p_q_gt_1.5", "p_q_gt_2", "p_q_lt_0.67", "median_q", "p_q_gt_2_c", "p_q_lt_0.67_c"])
    print(x.reindex(MODELS, level=1).round(3).to_string())
