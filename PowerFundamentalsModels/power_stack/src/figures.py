"""All figures (brief Task C plus Figure 0). Each title states the finding; every figure carries a
source and as-of footnote. Run from power_stack/:  python -m src.figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import calibrate as cal
from . import forward as fw
from . import fuels, stack
from .units import BERLIN

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DER = cal.OUT
ASOF = "2026-11-17"
INK, MUTED = "#1c1b19", "#6b6964"
COL = {"Must-run": "#8c8c8c", "Wind & solar": "#3a9e5c", "Lignite": "#7a5230", "Hard coal": "#3d3d3d",
       "CCGT": "#e08a1e", "Gas CHP turbine": "#f2b766", "Gas steam": "#d9a066", "Gas engine": "#c98a3a",
       "OCGT": "#c6461f", "Oil": "#7b2d8b", "Imports": "#2b6cb0", "Demand response": "#b7b7b7",
       "Thermal must-run": "#a7a7a7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
SRC_BT = "Sources: SMARD (Bundesnetzagentur) hourly prices, load, generation; Bloomberg TTF/API2/EUA/EURUSD; BNetzA Kraftwerksliste 05.11.2026."
SRC_FW = "Sources: Bloomberg EEX/ICE settlements; SMARD weather years 2015-2025; BNetzA Kraftwerksliste and Zu-/Rueckbau 05.11.2026; model calibrated 2024-25."


def foot(fig, text, asof=ASOF):
    fig.text(0.01, 0.005, f"{text}  As of {asof}.", fontsize=6.8, color=MUTED, ha="left", va="bottom", wrap=True)


def bt():
    r = pd.read_parquet(DER / "backtest_hourly.parquet")
    return r


# ------------------------------------------------------------------ Figure 0
def fig0():
    r = bt().dropna(subset=["actual"])
    test = r.index >= pd.Timestamp(cal.TEST_START, tz=BERLIN)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    a1.scatter(r.actual[~test], r.price[~test], s=2, alpha=0.25, color="#2b6cb0", label="2024-25 (calibration)", edgecolors="none")
    a1.scatter(r.actual[test], r.price[test], s=2, alpha=0.35, color="#e08a1e", label="2026 YTD (out of sample)", edgecolors="none")
    a1.plot([-150, 500], [-150, 500], color=INK, lw=0.8)
    a1.set_xlim(-150, 500); a1.set_ylim(-150, 500)
    a1.set_xlabel("Actual DE-LU day-ahead (EUR/MWh)"); a1.set_ylabel("Model (EUR/MWh)")
    a1.legend(frameon=False, fontsize=8, markerscale=5, loc="upper left")
    m = r[["actual", "price"]].groupby(r.index.tz_convert(BERLIN).tz_localize(None).to_period("M")).mean()
    x = m.index.to_timestamp()
    a2.plot(x, m.actual, color=INK, lw=2, label="Actual monthly mean")
    a2.plot(x, m.price, color="#2b6cb0", lw=2, ls="--", label="Model monthly mean")
    a2.axvspan(pd.Timestamp(cal.TEST_START), x.max() + pd.Timedelta(days=31), color="#f6e7cf", zorder=0)
    a2.text(pd.Timestamp(cal.TEST_START) + pd.Timedelta(days=10), m.values.max() * 0.97, "out of sample", fontsize=8, color=MUTED)
    a2.set_ylabel("EUR/MWh"); a2.legend(frameon=False, fontsize=8)
    e = r.price - r.actual
    mae_tr, mae_te = e[~test].abs().mean(), e[test].abs().mean()
    h2 = r[(r.index >= pd.Timestamp("2026-05-01", tz=BERLIN))]
    b2 = (h2.price - h2.actual).mean()
    fig.suptitle(f"Model tracks 2024-25 (hourly MAE {mae_tr:.0f}) but under-prices 2026 from May by {-b2:.0f} EUR/MWh on average (MAE {mae_te:.0f} YTD)",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94)); foot(fig, SRC_BT)
    fig.savefig(FIG / "0_model_vs_actual.png"); plt.close(fig)
    return {"mae_train": mae_tr, "mae_test": mae_te}


# ------------------------------------------------------------------ Figure 1
def _steps_for_hour(case: stack.Case, units: pd.DataFrame, i: int, P: stack.Params, parts: dict, fuel: pd.Series,
                    kappa: float):
    """(price, MW, label) steps for hour i. Net exports at the floor are drawn as extra demand."""
    m = case.index[i].tz_convert(BERLIN).month
    av = {f: parts["avail"][f][str(m)] for f in parts["avail"]}
    mr = {f: parts["mr"][f][str(m)] * (kappa if f == "gas" else 1.0) for f in parts["mr"]}
    cap = units.net_mw.to_numpy() * units.fuel.map(av).fillna(0.9).to_numpy()
    mr_tot = 0
    for f, v in mr.items():
        sel = (units.fuel == f).to_numpy(); tot = cap[sel].sum(); v = min(v, tot)
        if tot > 0:
            cap[sel] *= 1 - v / tot
        mr_tot += v
    c = stack.srmc(units, fuel)
    steps = [(-60.0, case.mr[i], "Must-run"), (THERMAL := stack.THERMAL_MR_BID, mr_tot, "Thermal must-run")]
    w, s = case.wind[i], case.solar[i]
    inflex = P.phi_inflex_solar * s + P.phi_inflex_wind * w
    merch = P.phi_merch * (w + s)
    steps += [(-60.0, inflex, "Wind & solar"), (P.b_sub, w + s - inflex - merch, "Wind & solar"), (0.0, merch, "Wind & solar")]
    df = pd.DataFrame({"p": c, "q": cap, "t": units.tech.to_numpy()}).sort_values("p")
    df["bucket"] = (df.p // 2) * 2
    for (b, t), g in df.groupby(["bucket", "t"], sort=False):
        steps.append((g.p.mean(), g.q.sum(), t))
    cref = case.cref[case.day_idx[i]]
    grid = np.arange(-60, 400, 1.0)
    ni = np.clip(P.ni0 + P.ni_k * (grid - cref), -P.ex_max, P.ni_max)
    base_exp = -ni[0]                                   # exports at the lowest drawn price
    for k in range(1, len(grid)):
        dq = ni[k] - ni[k - 1]
        if dq > 0:
            steps.append((grid[k], dq, "Imports"))
    for p, q in stack.DR_STEPS:
        steps.append((p, q, "Demand response"))
    steps = sorted([x for x in steps if x[1] > 0], key=lambda x: x[0])
    return steps, base_exp


def fig1():
    calib = fw.load_calibration()
    P = stack.Params(**calib["params"]); parts = calib["data_parts"]
    h = cal.load_hourly(); fl = fuels.daily_fuels()
    loc = h.index.tz_convert(BERLIN)
    x = h[(loc.year >= 2025)].dropna(subset=["load_actual", "price_de_lu", "wind", "solar"])
    lx = x.index.tz_convert(BERLIN)
    spring = x[(lx.month.isin([4, 5])) & (lx.dayofweek >= 5) & (lx.hour == 12)]
    hs = ((spring.wind + spring.solar) / spring.load_actual).idxmax()
    jan = x[(lx.month == 1) & (lx.dayofweek < 5) & (lx.hour.isin([17, 18]))]
    hj = (jan.wind + jan.solar).idxmin()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    out = {}
    for ax, ts in zip(axes, (hs, hj)):
        day = h.loc[ts, "day"]
        case = cal.build_case(h, fl, parts, day.strftime("%Y-%m-%d"), day.strftime("%Y-%m-%d"), kappa_chp=P.kappa_chp)
        r = stack.run(case, P)
        i = int(np.where(case.index == ts)[0][0])
        units = cal.fleet.fleet_on(day)
        steps, base_exp = _steps_for_hour(case, units, i, P, parts, fl.loc[day], P.kappa_chp)
        xpos, seen = 0.0, set()
        for p, q, t in steps:
            hgt, bot = (6.0, -3.0) if abs(p) < 3 else (max(p, -60), 0.0)   # make ~0 bids visible as a band
            ax.bar(xpos / 1000, hgt, bottom=bot, width=q / 1000, align="edge", color=COL.get(t, "#999"),
                   edgecolor="none", label=t if t not in seen else None)
            seen.add(t); xpos += q
        dem = (case.load[i] + r.storage_net.iloc[i] + base_exp) / 1000
        ax.axvline(dem, color=INK, lw=1.4)
        ax.axhline(r.price.iloc[i], color="#2b6cb0", lw=1, ls="--")
        ax.axhline(h.loc[ts, "price_de_lu"], color="#c6461f", lw=1, ls=":")
        lt = ts.tz_convert(BERLIN)
        ax.set_title(f"{lt:%a %d %b %Y %H:%M} local: load {case.load[i]/1000:.0f} GW, wind+solar "
                     f"{(case.wind[i]+case.solar[i])/1000:.0f} GW", fontsize=9.5, loc="left", color=INK)
        ax.text(0.02, 0.97, f"model {r.price.iloc[i]:.0f} EUR/MWh (dashed)\nactual {h.loc[ts, 'price_de_lu']:.0f} EUR/MWh (dotted)\n"
                f"TTF {fl.loc[day].ttf:.0f}, EUA {fl.loc[day].eua:.0f}, coal {fl.loc[day].coal:.0f} EUR/MWh_th",
                transform=ax.transAxes, va="top", fontsize=8, color=INK)
        ax.set_xlabel("Cumulative supply incl. net exports drawn as demand (GW)")
        ax.set_ylim(-70, 330)
        out[str(lt)] = {"model": float(r.price.iloc[i]), "actual": float(h.loc[ts, "price_de_lu"])}
    axes[0].set_ylabel("Offer price (EUR/MWh)")
    hd, lb = [], []
    for a in axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in lb:
                hd.append(hh); lb.append(ll)
    fig.legend(hd, lb, loc="lower center", ncol=7, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("Two real hours, one fleet: a windy spring noon clears on renewable bids, a still January evening on gas",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 0.94)); foot(fig, SRC_BT)
    fig.savefig(FIG / "1_merit_order.png"); plt.close(fig)
    return out


# ------------------------------------------------------------------ Figure 2
def fig2():
    r = bt().dropna(subset=["actual"])
    loc = r.index.tz_convert(BERLIN)
    y = r[loc.year == 2025]
    ly = y.index.tz_convert(BERLIN)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for months, col, lab in (((12, 1, 2), "#2b6cb0", "Winter (Dec-Feb)"), ((6, 7, 8), "#e08a1e", "Summer (Jun-Aug)"),
                             ((3, 4, 5, 9, 10, 11), "#9a9a9a", "Spring and autumn")):
        s = y[ly.month.isin(months)]
        ax.scatter(s.resid_load / 1000, s.actual, s=3, alpha=0.3, color=col, label=lab, edgecolors="none")
    bins = np.arange(-40, 70, 4)
    g = y.groupby(pd.cut(y.resid_load / 1000, bins), observed=True)
    ax.plot([b.mid for b in g.price.median().index], g.price.median().values, color=INK, lw=2.2, label="Model, median by bin")
    ax.plot([b.mid for b in g.actual.median().index], g.actual.median().values, color="#c6461f", lw=1.6, ls="--",
            label="Actual, median by bin")
    ax.set_xlabel("Residual load = load - wind - solar - must-run (biomass, hydro, other) (GW)")
    ax.set_ylabel("Day-ahead price (EUR/MWh)")
    ax.set_ylim(-150, 400)
    neg = (y.actual < 0).sum()
    share = (y[y.actual < 0].resid_load < 5000).mean()
    ax.set_title(f"2025: price rises with residual load; {share:.0%} of the {neg} negative hours had residual load < 5 GW",
                 loc="left", fontsize=11.5, color=INK)
    ax.legend(frameon=False, fontsize=8, markerscale=4, loc="upper left")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); foot(fig, SRC_BT)
    fig.savefig(FIG / "2_price_vs_residual_load.png"); plt.close(fig)


# ------------------------------------------------------------------ Figure 3
def fig3():
    s = pd.read_csv(DER / "forward_sensitivity.csv")
    fc = fw.fuel_curve(pd.Timestamp(ASOF), list(pd.period_range("2027-01", "2027-12", freq="M")))
    ttf_now, eua_now, coal_now = fc.ttf.mean(), fc.eua.mean(), fc.coal.mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    out = {}
    for (eua, g), col in zip(s.groupby("eua"), ("#9ac1e6", "#2b6cb0", "#123a63")):
        a1.plot(g.ttf_cal, g.cal_base, marker="o", ms=4, color=col, label=f"EUA {eua:.0f} EUR/t")
        lo = g[g.ttf_cal.between(20, 50)]
        out[f"slope_20_50_eua{eua:.0f}"] = np.polyfit(lo.ttf_cal, lo.cal_base, 1)[0]
        hi = g[g.ttf_cal.between(60, 80)]
        out[f"slope_60_80_eua{eua:.0f}"] = np.polyfit(hi.ttf_cal, hi.cal_base, 1)[0]
    mid = sorted(s.eua.unique())[1]
    e = s[s.ttf_cal.isin([30, 70])].pivot(index="ttf_cal", columns="eua", values="cal_base")
    out["deua_at_ttf30"] = (e.loc[30, 110] - e.loc[30, 70]) / 40
    out["deua_at_ttf70"] = (e.loc[70, 110] - e.loc[70, 70]) / 40
    out["cal_at_ttf30_eua85_interp"] = float(np.interp(85, [70, mid, 110], [e.loc[30, 70], e.loc[30, mid], e.loc[30, 110]]))
    a1.axvline(ttf_now, color=MUTED, ls=":", lw=1); a1.text(ttf_now + 1, a1.get_ylim()[0] + 5, f"TTF Cal-27\n{ttf_now:.0f}", fontsize=8, color=MUTED)
    st = pd.read_csv(DER / "forward_fv_vs_settle.csv")
    cs = st[(st["product"] == "Cal+1") & (st["load"] == "base")].settle.iloc[0]
    a1.axhline(cs, color="#c6461f", ls="--", lw=1); a1.text(21, cs + 2, f"EEX Cal-27 base {cs:.1f}", fontsize=8, color="#c6461f")
    a1.set_xlabel("TTF Cal-27 (EUR/MWh, monthly shape kept)"); a1.set_ylabel("Model Cal-27 baseload (EUR/MWh)")
    a1.set_title(f"Cal-27 base vs gas and carbon: ~{out[f'slope_60_80_eua{mid:.0f}']:.2f} per EUR/MWh TTF near today",
                 loc="left", fontsize=10.5, color=INK)
    a1.legend(frameon=False, fontsize=8)
    euas = np.linspace(0, 200, 201)
    gas_lhv = (ttf_now + fuels.GAS_ADDON_HHV) / 0.9
    lines = {"CCGT 55%": gas_lhv / 0.55 + 0.202 / 0.55 * euas + 2.5, "Old CCGT 48%": gas_lhv / 0.48 + 0.202 / 0.48 * euas + 2.5,
             "Hard coal 40%": coal_now / 0.40 + 0.338 / 0.40 * euas + 3.5, "Lignite 38%": 3.0 / 0.38 + 0.40 / 0.38 * euas + 3.5}
    for (k, v), col in zip(lines.items(), ("#e08a1e", "#f2b766", "#3d3d3d", "#7a5230")):
        a2.plot(euas, v, color=col, lw=2, label=k)
    sw = (gas_lhv / 0.55 + 2.5 - coal_now / 0.40 - 3.5) / (0.338 / 0.40 - 0.202 / 0.55)
    sw_l = (gas_lhv / 0.55 + 2.5 - 3.0 / 0.38 - 3.5) / (0.40 / 0.38 - 0.202 / 0.55)
    out.update({"switch_coal_gas": sw, "switch_lignite_gas": sw_l, "ttf_now": ttf_now, "eua_now": eua_now, "coal_now": coal_now})
    for v, lab, yy in ((sw, "coal-gas", 60), (sw_l, "lignite-gas", 10)):
        if 0 <= v <= 200:
            a2.axvline(v, color=MUTED, ls="--", lw=1)
            a2.text(v - 2, yy, f"{lab}\n{v:.0f} EUR/t", fontsize=8, color=MUTED, ha="right")
    a2.axvline(eua_now, color="#2b6cb0", ls=":", lw=1)
    a2.set_xlabel("EUA (EUR/t)"); a2.set_ylabel("SRMC (EUR/MWh_el)")
    a2.set_title(f"Coal beats a 55% CCGT until EUA ~{sw:.0f} (TTF {ttf_now:.0f}, coal {coal_now:.1f} EUR/MWh_th)",
                 loc="left", fontsize=10.5, color=INK)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); foot(fig, SRC_FW)
    fig.savefig(FIG / "3_gas_carbon_sensitivity.png"); plt.close(fig)
    return out


# ------------------------------------------------------------------ Figure 4
def fig4():
    q = pd.read_parquet(ROOT / "data" / "raw" / "smard" / "smard_quarterhour_from_2025-09-29.parquet")
    loc = q.index.tz_convert(BERLIN)
    wk = loc.dayofweek < 5
    tod = loc.hour + loc.minute / 60
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6))
    out = {}
    for (a, b), col, lab in ((("2025-12-01", "2026-03-01"), "#2b6cb0", "Winter weekday Dec 25-Feb 26"),
                             (("2026-06-01", "2026-09-01"), "#e08a1e", "Summer weekday Jun-Aug 26")):
        sel = wk & (loc >= pd.Timestamp(a, tz=BERLIN)) & (loc < pd.Timestamp(b, tz=BERLIN))
        prof = q.price_de_lu[sel].groupby(tod[sel]).mean()
        a1.plot(prof.index, prof.values, color=col, lw=1.8, label=lab)
        out[lab] = {"12:00-13:00": float(prof[(prof.index >= 12) & (prof.index < 13)].mean()),
                    "02:00-03:00": float(prof[(prof.index >= 2) & (prof.index < 3)].mean()),
                    "19:00-20:00": float(prof[(prof.index >= 19) & (prof.index < 20)].mean())}
    a1.axvspan(8, 20, color="#eeeeee", zorder=0); a1.set_xlabel("Local time (15-min)"); a1.set_ylabel("Mean price (EUR/MWh)")
    a1.set_title("15-min shape: the summer midday trough", loc="left", fontsize=10.5, color=INK); a1.legend(frameon=False, fontsize=8)
    h = cal.load_hourly()
    lh = h.index.tz_convert(BERLIN).tz_localize(None).to_period("M")
    g = h.dropna(subset=["price_de_lu"]).copy()
    lg = g.index.tz_convert(BERLIN).tz_localize(None).to_period("M")
    g["wind"] = g.gen_wind_onshore + g.gen_wind_offshore
    cap = pd.DataFrame({k: (g.price_de_lu * g[c]).groupby(lg).sum() / g[c].groupby(lg).sum() / g.price_de_lu.groupby(lg).mean()
                        for k, c in (("solar", "gen_solar"), ("wind", "wind"))})
    cap = cap[cap.index <= pd.Period(ASOF[:7], "M")]
    a2.plot(cap.index.to_timestamp(), cap.solar, color="#e0b21e", lw=2, label="Solar")
    a2.plot(cap.index.to_timestamp(), cap.wind, color="#3a9e5c", lw=2, label="Wind")
    a2.axhline(1, color=MUTED, lw=0.8)
    a2.set_ylabel("Capture rate (capture price / baseload)"); a2.legend(frameon=False, fontsize=8)
    import matplotlib.dates as mdates
    a2.xaxis.set_major_locator(mdates.YearLocator()); a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    yr = cap.groupby(cap.index.year).mean()
    out["capture_by_year"] = yr.round(3).to_dict()
    a2.set_title(f"Actual capture: solar {yr.solar.iloc[0]:.2f} (2023) -> {yr.solar.iloc[-1]:.2f} (2026 YTD)",
                 loc="left", fontsize=10.5, color=INK)
    c = pd.read_csv(DER / "forward_capture_vs_solar.csv")
    a3.plot(c.solar_gw_avg, c.capture_rate, color="#e0b21e", lw=2, marker="o")
    for _, rr in c.iterrows():
        a3.text(rr.solar_gw_avg, rr.capture_rate + 0.02, f"{rr.capture_rate:.2f}", ha="center", fontsize=8)
    a3.set_ylim(0, 1); a3.set_xlabel("Average installed solar in 2027 (GW, SMARD basis)"); a3.set_ylabel("Model solar capture rate, Cal-27")
    a3.set_title("Cannibalisation: model capture rate vs solar build-out", loc="left", fontsize=10.5, color=INK)
    out["model_capture"] = c.round(3).to_dict("records")
    fig.suptitle("Shape and capture: actual 15-min profiles, actual capture rates, model cannibalisation",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93)); foot(fig, SRC_BT + " Model panel: " + SRC_FW.removeprefix("Sources: "))
    fig.savefig(FIG / "4_shape_and_capture.png"); plt.close(fig)
    return out


# ------------------------------------------------------------------ Figure 5
def fig5():
    px = pd.read_parquet(DER / "forward_prices_asof.parquet")
    loc = px.index.tz_convert(BERLIN).tz_localize(None)
    px = px[(loc >= pd.Timestamp("2027-01-01")) & (loc < pd.Timestamp("2028-01-01"))]
    loc = px.index.tz_convert(BERLIN).tz_localize(None)
    mon = px.groupby(loc.month).mean()
    med, lo, hi = mon.median(1), mon.quantile(0.1, axis=1), mon.quantile(0.9, axis=1)
    cal_y = px.mean()
    from scripts.run_forward import settlement
    fig, ax = plt.subplots(figsize=(10, 4.8))
    m = np.arange(1, 13)
    ax.errorbar(m, med, yerr=[med - lo, hi - med], fmt="o", color="#2b6cb0", ecolor="#9ac1e6", elinewidth=7, capsize=0, ms=6,
                label="Model median, 10th-90th pct across 11 weather years (2015-2025)")
    ms = [settlement("de_base_m", f"2027-{k:02d}", pd.Timestamp(ASOF)) for k in m]
    ax.plot([k for k, v in zip(m, ms) if v], [v for v in ms if v], "s", color="#c6461f", ms=6, label="EEX month settlement")
    for qn, months in enumerate(((1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12))):
        s = settlement("de_base_q", f"2027Q{qn + 1}", pd.Timestamp(ASOF))
        if s:
            ax.hlines(s, months[0] - 0.4, months[-1] + 0.4, color="#c6461f", lw=1.6, ls="--",
                      label="EEX quarter settlement" if qn == 0 else None)
    ys = settlement("de_base_y", "2027", pd.Timestamp(ASOF))
    ax.set_xticks(m, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Monthly baseload, 2027 (EUR/MWh)")
    ax.set_title(f"Weather moves Cal-27 base {cal_y.quantile(0.1):.0f}-{cal_y.quantile(0.9):.0f} EUR/MWh (p10-p90); "
                 f"EEX Cal-27 settles {ys:.1f}", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); foot(fig, SRC_FW)
    fig.savefig(FIG / "5_weather_years.png"); plt.close(fig)
    jul = px[loc.month == 7].mean()
    return {"cal_p10": cal_y.quantile(0.1), "cal_p50": cal_y.median(), "cal_p90": cal_y.quantile(0.9), "cal_mean": cal_y.mean(),
            "jul_p10": jul.quantile(0.1), "jul_p90": jul.quantile(0.9), "cal_settle": ys,
            "months": pd.DataFrame({"p10": lo, "median": med, "p90": hi, "eex_month": ms}, index=m).round(1).to_dict("index")}


def fig_gap_history():
    g = pd.read_csv(DER / "forward_gap_history.csv", parse_dates=["asof"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, lt in zip(axes, ("base", "peak")):
        for (pname, col) in zip(("M+1", "Q+1", "Q+2", "Cal+1"), ("#c6461f", "#e08a1e", "#9a9a9a", "#2b6cb0")):
            x = g[(g["product"] == pname) & (g["load"] == lt)]
            ax.plot(x["asof"], x["gap_settle_minus_fv"], marker="o", ms=3, color=col, label=pname)
        ax.axhline(0, color=INK, lw=0.8); ax.set_title(f"{lt.capitalize()}: EEX settlement minus model fair value", loc="left", fontsize=10.5)
        ax.set_ylabel("EUR/MWh"); ax.legend(frameon=False, fontsize=8)
    c = g[(g["product"] == "Cal+1") & (g["load"] == "base")].sort_values("asof")
    first, last = c.gap_settle_minus_fv.iloc[:4].mean(), c.gap_settle_minus_fv.iloc[-1]
    always = (c.gap_settle_minus_fv > 0).all()
    fig.suptitle(f"Cal+1 base: EEX above model fair value {'on every date' if always else 'on most dates'}, gap "
                 f"~{first:.0f} -> {last:.0f} EUR/MWh; front products swing both ways "
                 f"(re-run each date with forwards known then)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93)); foot(fig, SRC_FW)
    fig.savefig(FIG / "6_gap_history.png"); plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    res = {"fig0": fig0(), "fig1": fig1()}
    fig2()
    for name, fn in (("fig3", fig3), ("fig4", fig4), ("fig5", fig5)):
        try:
            res[name] = fn()
        except FileNotFoundError as e:
            print("skip", name, e)
    for fn in (fig_gap_history, fig7_fr_de):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
    json.dump(res, open(DER / "figure_numbers.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:4000])



def fig7_fr_de():
    """Task E: FR-DE Q1-27 spread under French nuclear availability scenarios."""
    s = pd.read_csv(DER / "fr_de_q1_scenarios.csv")
    meta = pd.read_csv(DER / "fr_de_q1_meta.csv", index_col=0).iloc[:, 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    x = s.fr_nuclear_unavailable_gw
    a1.fill_between(x, s.spread_lo, s.spread_hi, color="#9ac1e6", alpha=0.6, label="+-1 s.e. of the REMIT slope")
    a1.plot(x, s.spread_mkt_plus_d, color="#2b6cb0", marker="o", lw=2, label="EEX spread + scenario shift")
    a1.axhline(meta.fr_q1_settle - meta.de_q1_settle, color=MUTED, ls="--", lw=1)
    a1.axvline(meta.plan_unav_gw, color=MUTED, ls=":", lw=1)
    a1.text(meta.plan_unav_gw + 0.2, a1.get_ylim()[0] + 1, f"REMIT plan\n{meta.plan_unav_gw:.1f} GW", fontsize=8, color=MUTED)
    a1.set_xlabel("French nuclear unavailable, Q1-27 average (GW)"); a1.set_ylabel("FR - DE Q1-27 base (EUR/MWh)")
    a1.set_title(f"FR-DE Q1-27 spread moves ~{meta.beta_spread:.1f} EUR/MWh per GW of French nuclear out",
                 loc="left", fontsize=10.5, color=INK)
    a1.legend(frameon=False, fontsize=8)
    a2.bar(np.arange(len(s)), s.d_de, color="#2b6cb0", label="Germany (model, via neighbour index)")
    a2.bar(np.arange(len(s)), s.d_spread, bottom=s.d_de, color="#e08a1e", label="FR-DE spread (REMIT slope)")
    a2.set_xticks(np.arange(len(s)), [f"{v:+.0f} GW" for v in s.d_unavailable_gw])
    a2.set_ylabel("Change vs REMIT plan (EUR/MWh)"); a2.axhline(0, color=INK, lw=0.8)
    a2.set_title("French Q1-27 price change = German change + spread change", loc="left", fontsize=10.5, color=INK)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    foot(fig, "Sources: Bloomberg REMIT (BSRCH FR nuclear, as of 18 Nov 2026), EEX FR/DE Q1-27 settlements; SMARD FR, DE-LU prices; "
              "slope from 360 days with month fixed effects (1 year of REMIT history only).")
    fig.savefig(FIG / "7_fr_de_nuclear_scenarios.png"); plt.close(fig)


if __name__ == "__main__":
    main()
