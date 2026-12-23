"""Task B: estimate data-derived parts, calibrate on 2024-2025, backtest 2024, 2025, 2026 YTD.
Run from power_stack/:  python -m scripts.run_backtest [gas|nb] [tag]
mode gas = German gas anchor for the import curve; nb = neighbour forward index anchor (neighbour block).
Outputs are suffixed with the tag (default: the mode), e.g. calibration_nb.json.
"""
import json
import sys
from dataclasses import asdict

import pandas as pd

from src import calibrate as c, fuels, stack

mode = sys.argv[1] if len(sys.argv) > 1 else "gas"
tag = sys.argv[2] if len(sys.argv) > 2 else mode
OUT = c.OUT
OUT.mkdir(parents=True, exist_ok=True)
h = c.load_hourly()
fl = fuels.daily_fuels()
parts = c.estimate_data_parts(h, fl)
imp = c.fit_imports(h, fl)
print("mode", mode, "imports", imp, flush=True)
prev = json.load(open(OUT / "calibration.json"))["params"] if (OUT / "calibration.json").exists() else None
P, info = c.calibrate(h, fl, parts, imp, log=lambda s: print(s, flush=True), mode=mode, start=prev)
last = h.dropna(subset=["load_actual", "gen_solar"]).day.max().strftime("%Y-%m-%d")
case = c.build_case(h, fl, parts, "2024-01-01", last, kappa_chp=P.kappa_chp, anchor_mode=mode)
r = stack.run(case, P)
r["actual"] = h.price_de_lu.reindex(r.index)
r["load"], r["wind"], r["solar"], r["mr_other"] = case.load, case.wind, case.solar, case.mr
r["resid_load"] = r.load - r.wind - r.solar - r.mr_other
if case.anchor is not None:
    r["anchor"] = case.anchor
r.to_parquet(OUT / f"backtest_hourly_{tag}.parquet")
m = c.metrics(r.actual, r.price, r.resid_load)
for k, v in m.items():
    v.to_csv(OUT / f"backtest_metrics_{k}_{tag}.csv")
json.dump({"mode": mode, "params": asdict(P), "calibration": info, "data_parts": parts, "imports": imp,
           "train": c.TRAIN, "test_start": c.TEST_START, "last_day": last},
          open(OUT / f"calibration_{tag}.json", "w"), indent=1, default=str)
print(m["year"].round(3).to_string(), flush=True)
print("DONE", flush=True)
