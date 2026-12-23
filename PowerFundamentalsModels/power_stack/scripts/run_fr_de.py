"""Task E (stretch): FR-DE Q+1 spread under French nuclear availability scenarios.

Two-zone 'lite' (stated): France is not modelled as a stack. Instead:
1. The FR-DE daily spread responds to French nuclear unavailability with slope BETA_SPREAD (EUR/MWh per GW),
   estimated by OLS with year-month fixed effects on Bloomberg REMIT (BSRCH, LOCATION=FR, 'Nuclear',
   unavailable MW) vs SMARD FR and DE-LU daily prices, 19 Nov 2025 - 16 Nov 2026 (360 days). Point 1.05,
   robust s.e. 0.78. Nuclear OUTPUT is not used: it modulates with price, and that gave the wrong sign.
2. Germany responds through the neighbour block: the French price change moves the neighbour index by
   W_FR x dFR (France 1.5/11: itself + half of the Belgian proxy), which shifts Germany's import curve.
   dFR = dDE + dSpread, so the two are solved by fixed-point iteration.
Run from power_stack/:  python -m scripts.run_fr_de [calibration tag, default v2_nb]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import calibrate as cal
from src import forward as fw
from src import neighbours
from src.units import BERLIN
from scripts.run_forward import ASOF, settlement

BETA_SPREAD, BETA_SE = 1.046, 0.777
W_FR = neighbours.WEIGHTS["fr"] / sum(neighbours.WEIGHTS.values())
SCEN = {"plan -2 GW": -2.0, "REMIT plan": 0.0, "plan +4 GW (Q1-26 outturn vs plan)": 4.0, "plan +8 GW": 8.0}


def main(tag: str = "v2_nb"):
    out_dir = cal.OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = fw.load_calibration(tag)
    assert calib.get("mode") == "nb", "needs the neighbour-anchored calibration"
    h = cal.load_hourly()
    panel = fw.weather_panel()
    hrs = fw.delivery_hours("2027-01-01", "2027-04-01")
    months = ["2027-01", "2027-02", "2027-03"]
    o = pd.read_parquet(cal.ROOT / "data" / "raw" / "bloomberg" / "outages_fr_bsrch_asof_20261118.parquet")
    o = o.set_index("Applicable Date"); o.index = pd.to_datetime(o.index)
    plan_unav = float(o.loc["2027-01-01":"2027-03-31", "Nuclear"].mean() / 1000)
    fr_q = settlement("fr_base_q", "2027Q1", ASOF)
    de_q = settlement("de_base_q", "2027Q1", ASOF)
    def de_fv_with(shift_eur: float) -> float:
        px = fw.run_weather_years(ASOF, hrs, calib, h, panel,
                                  overrides={"anchor_shift": {m: shift_eur for m in months}})
        return float(px.mean().mean())

    base_de = de_fv_with(0.0)                                   # REMIT plan case
    rows = []
    for name, du in SCEN.items():
        dsp = BETA_SPREAD * du
        dde, de_fv = 0.0, base_de
        if du != 0.0:
            for _ in range(4):                                  # fixed point: dDE = f(W_FR * (dDE + dSpread))
                de_fv = de_fv_with(W_FR * (dde + dsp))
                new = de_fv - base_de
                done = abs(new - dde) < 0.05
                dde = new
                if done:
                    break
        rows.append({"scenario": name, "fr_nuclear_unavailable_gw": plan_unav + du, "d_unavailable_gw": du,
                     "de_q1_fv": de_fv, "d_de": dde, "d_spread": dsp, "d_fr": dde + dsp,
                     "spread_mkt_plus_d": fr_q - de_q + dsp,
                     "spread_lo": fr_q - de_q + (BETA_SPREAD - BETA_SE) * du,
                     "spread_hi": fr_q - de_q + (BETA_SPREAD + BETA_SE) * du,
                     "fr_q1_implied": fr_q + dde + dsp, "de_q1_mkt_plus_d": de_q + dde})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.attrs = {"fr_q1_settle": fr_q, "de_q1_settle": de_q, "plan_unav_gw": plan_unav}
    df.to_csv(out_dir / "fr_de_q1_scenarios.csv", index=False)
    pd.Series({"fr_q1_settle": fr_q, "de_q1_settle": de_q, "plan_unav_gw": plan_unav, "beta_spread": BETA_SPREAD,
               "beta_se": BETA_SE, "w_fr": W_FR}).to_csv(out_dir / "fr_de_q1_meta.csv")
    print(df.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2_nb")
