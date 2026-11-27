"""Tasks C (figures 3, 4-right, 5) and D: forward runs under 11 weather years.

Run from power_stack/:  python -m scripts.run_forward [all|fv|sens|capture|history|attrib] [calibration tag]
Results go to data/derived/forward_*.{parquet,csv}, or data/derived/<tag>/ when a calibration tag is given
(e.g. v2_nb uses data/derived/calibration_v2_nb.json).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from src import calibrate as cal
from src import fleet, forward as fw, fuels, stack
from src.units import BERLIN

TAG = sys.argv[2] if len(sys.argv) > 2 else None
OUT = cal.OUT if TAG is None else cal.OUT / TAG
OUT.mkdir(parents=True, exist_ok=True)
ASOF = pd.Timestamp("2026-11-17")          # latest complete settlement day
PREV = pd.Timestamp("2026-11-16")
WY = fw.WEATHER_YEARS


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def products(asof: pd.Timestamp) -> dict:
    """Front month, front two quarters, Cal+1 relative to asof (local delivery periods)."""
    m1 = asof.to_period("M") + 1
    q1 = asof.to_period("Q") + 1
    y1 = asof.to_period("Y") + 1
    return {"M+1": (m1.start_time, (m1 + 1).start_time, str(m1)),
            "Q+1": (q1.start_time, (q1 + 1).start_time, str(q1)),
            "Q+2": ((q1 + 1).start_time, (q1 + 2).start_time, str(q1 + 1)),
            "Cal+1": (y1.start_time, (y1 + 1).start_time, str(y1))}


def settlement(series: str, period: str, asof: pd.Timestamp) -> float | None:
    f = pd.read_parquet(fuels.bb.RAW / "futures_settlements.parquet")
    f = f[(f.series == series) & (f.period.astype(str) == period) & (f.date <= asof)].dropna(subset=["px_settle"])
    return None if f.empty else float(f.sort_values("date").px_settle.iloc[-1])


SERIES = {("M+1", "base"): "de_base_m", ("M+1", "peak"): "de_peak_m", ("Q+1", "base"): "de_base_q",
          ("Q+1", "peak"): "de_peak_q", ("Q+2", "base"): "de_base_q", ("Q+2", "peak"): "de_peak_q",
          ("Cal+1", "base"): "de_base_y", ("Cal+1", "peak"): "de_peak_y"}


def product_values(prices: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """prices: hours x weather years. Returns one row per product x load type with FV stats and settlement."""
    rows = []
    pk = fw.is_peak(prices.index)
    for name, (a, b, per) in products(asof).items():
        loc = prices.index.tz_convert(BERLIN).tz_localize(None)
        sel = (loc >= a) & (loc < b)
        for lt, mask in (("base", sel), ("peak", sel & pk)):
            v = prices[mask].mean()
            s = settlement(SERIES[(name, lt)], per, asof)
            rows.append({"asof": asof.date(), "product": name, "period": per, "load": lt,
                         "fv_mean": v.mean(), "fv_median": v.median(), "fv_p10": v.quantile(0.1),
                         "fv_p90": v.quantile(0.9), "settle": s, "gap_settle_minus_fv": None if s is None else s - v.mean()})
    return pd.DataFrame(rows)


def hours_for(asof):
    pr = products(asof)
    a = min(v[0] for v in pr.values())
    b = max(v[1] for v in pr.values())
    return fw.delivery_hours(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"))


def main(what: str):
    calib = fw.load_calibration(TAG)
    h = cal.load_hourly()
    panel = fw.weather_panel()

    if what in ("all", "fv"):
        log("FV at", ASOF)
        hrs = hours_for(ASOF)
        px = fw.run_weather_years(ASOF, hrs, calib, h, panel)
        px.columns = [str(c) for c in px.columns]
        px.to_parquet(OUT / "forward_prices_asof.parquet")
        pv = product_values(px, ASOF)
        pv.to_csv(OUT / "forward_fv_vs_settle.csv", index=False)
        log(pv.round(2).to_string())

    if what in ("all", "sens"):
        log("gas/carbon sensitivity, Cal-27")
        hrs = fw.delivery_hours("2027-01-01", "2028-01-01")
        months = list(pd.period_range("2027-01", "2027-12", freq="M"))
        base_fc = fw.fuel_curve(ASOF, months)
        rows = []
        for eua in (70.0, round(float(base_fc.eua.mean()), 2), 110.0):
            for ttf in (20, 30, 40, 50, 60, 70, 80, 90):
                fc = base_fc.copy()
                fc["ttf"] = fc.ttf - fc.ttf.mean() + ttf         # keep the forward month shape
                fc["gas"] = fc.ttf + fuels.GAS_ADDON_HHV
                fc["eua"] = eua
                px = fw.run_weather_years(ASOF, hrs, calib, h, panel, overrides={"fuel": fc})
                rows.append({"eua": eua, "ttf_cal": ttf, "cal_base": px.mean().mean(),
                             "cal_peak": px[fw.is_peak(px.index)].mean().mean()})
                log(rows[-1])
        pd.DataFrame(rows).to_csv(OUT / "forward_sensitivity.csv", index=False)

    if what in ("all", "capture"):
        log("capture rate vs solar capacity, Cal-27")
        hrs = fw.delivery_hours("2027-01-01", "2028-01-01")
        from src import capacity
        cap = capacity.hourly_capacity(hrs)
        base_gw = cap.solar.mean() / 1000
        rows = []
        for add in (-20, 0, 20, 40, 60):
            P = stack.Params(**calib["params"])
            res = []
            for wy in WY:
                case = fw.build_forward_case(ASOF, hrs, wy, calib, h, panel,
                                             overrides={"cap_scale_solar": (base_gw + add) / base_gw})
                r = stack.run(case, P)
                res.append(((r.price * case.solar).sum() / case.solar.sum(), r.price.mean(), (r.price < 0).sum()))
            res = np.array(res)
            rows.append({"solar_gw_avg": base_gw + add, "capture_price": res[:, 0].mean(), "base": res[:, 1].mean(),
                         "capture_rate": (res[:, 0] / res[:, 1]).mean(), "neg_hours": res[:, 2].mean()})
            log(rows[-1])
        pd.DataFrame(rows).to_csv(OUT / "forward_capture_vs_solar.csv", index=False)

    if what in ("all", "history"):
        log("gap history")
        dates = pd.date_range(ASOF - pd.Timedelta(days=364), ASOF, freq="14D")
        allrows = []
        for d in dates:
            d = pd.Timestamp(d)
            px = fw.run_weather_years(d, hours_for(d), calib, h, panel)
            pv = product_values(px, d)
            allrows.append(pv)
            log(d.date(), pv[["product", "load", "fv_mean", "settle"]].round(1).values.tolist())
            pd.concat(allrows).to_csv(OUT / "forward_gap_history.csv", index=False)

    if what in ("all", "attrib"):
        log("attribution", PREV.date(), "->", ASOF.date())
        hrs = hours_for(ASOF)
        months = sorted(set(hrs.tz_convert(BERLIN).tz_localize(None).to_period("M")))
        f0, f1 = fw.fuel_curve(PREV, months), fw.fuel_curve(ASOF, months)
        o0 = pd.read_parquet(fuels.bb.RAW / "outages_de_bsrch_asof_20261116.parquet").set_index("Applicable Date")
        o1 = pd.read_parquet(fuels.bb.RAW / "outages_de_bsrch_asof_20261117.parquet").set_index("Applicable Date")
        cols = {"lignite": "Lignite", "coal": "Coal", "gas": "Natural Gas"}
        capf = fw.fleet_for(pd.Timestamp("2027-07-01"))[0].groupby("fuel").net_mw.sum()
        du = {}
        for f, c in cols.items():
            d0 = o0[c].groupby(pd.to_datetime(o0.index).to_period("M")).mean()
            d1 = o1[c].groupby(pd.to_datetime(o1.index).to_period("M")).mean()
            du[f] = {str(m): float(-(d1.get(m, 0) - d0.get(m, 0)) / capf[f]) for m in months}
        L0, L1 = fw.trailing_load(h, PREV), fw.trailing_load(h, ASOF)
        groups = ["fuels", "carbon", "outages", "demand"]
        nb_mode = calib.get("mode") == "nb"
        if nb_mode:
            from src import neighbours
            n0, n1 = neighbours.index_price(PREV, months), neighbours.index_price(ASOF, months)
            groups.append("neighbours")

        def state(S):
            fc = f0.copy()
            if "fuels" in S:
                for c in ("ttf", "gas", "coal", "oil", "api2_usd_t", "eurusd"):
                    fc[c] = f1[c]
            if "carbon" in S:
                fc["eua"] = f1["eua"]
            ov = {"fuel": fc, "load_level": L1 if "demand" in S else L0}
            if "outages" in S:
                ov["avail_delta"] = du
            if nb_mode:
                ov["nb_index"] = n1 if "neighbours" in S else n0
            return ov

        vals = {}
        for k in range(len(groups) + 1):
            for S in itertools.combinations(groups, k):
                px = fw.run_weather_years(ASOF, hrs, calib, h, panel, overrides=state(set(S)))
                pv = product_values(px, ASOF).set_index(["product", "load"]).fv_mean
                vals[frozenset(S)] = pv
                log("subset", S, pv.round(3).to_dict())
        n = len(groups)
        shap = {}
        for g in groups:
            tot = 0
            for k in range(n):
                for S in itertools.combinations([x for x in groups if x != g], k):
                    w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                    tot = tot + w * (vals[frozenset(S) | {g}] - vals[frozenset(S)])
            shap[g] = tot
        shap["weather/renewables"] = vals[frozenset()] * 0     # unchanged between the two dates
        df = pd.DataFrame(shap)
        df["total_change"] = vals[frozenset(groups)] - vals[frozenset()]
        df["fv_prev"], df["fv_now"] = vals[frozenset()], vals[frozenset(groups)]
        df.to_csv(OUT / "forward_attribution.csv")
        log(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
