"""Extra explanatory figures for the PDF report (figures/report/r*.png).

They only read cached data and the backtest/calibration outputs in data/derived/; nothing is re-run.
Run from power_stack/:  python -m scripts.report_figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import calibrate as cal
from src import capacity, fleet, neighbours
from src.units import BERLIN

ROOT = cal.ROOT
DER = ROOT / "data" / "derived"
OUT = ROOT / "figures" / "report"
ASOF = "2026-11-17"

INK, INK2, MUTED, GRID_C = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
V1_C, GAS_C, NB_C = MUTED, BLUE, ORANGE
SRC_SMARD = "SMARD (Bundesnetzagentur) hourly prices, load, generation"
SRC_BBG = "Bloomberg TTF/API2/EUA/EURUSD settlements"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "normal",
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID_C,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "lines.linewidth": 2.0, "axes.axisbelow": True,
})


def _finish(fig, title: str, source: str, name: str):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, f"Sources: {source}.  As of {ASOF}.", fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def r1_fleet_capacity():
    s = fleet.summary(pd.Timestamp(ASOF)).sort_values("gw")
    cap = capacity.monthly_capacity("2027-12").loc["2023-01":"2027-12"] / 1000
    idx = pd.PeriodIndex(cap.index, freq="M").to_timestamp()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    a.barh(s.index, s.gw, color=BLUE, height=0.62)
    for y, (gw, lo, hi) in enumerate(zip(s.gw, s.eff_min, s.eff_max)):
        a.text(gw + 0.2, y, f"{gw:.1f} GW  (eff. {lo:.2f}-{hi:.2f})", va="center", fontsize=8.5, color=INK2)
    a.set_xlim(0, s.gw.max() * 1.75)
    a.set_xlabel("Capacity in the market, 17 Nov 2026 (GW net)")
    a.grid(axis="y", visible=False)
    a.set_title(f"Thermal fleet in the market: {s.gw.sum():.1f} GW", loc="left")
    b = ax[1]
    last_actual = pd.Timestamp("2026-10-01")
    for col, lab, c in (("solar", "Solar", YELLOW), ("wind_on", "Wind onshore", AQUA), ("wind_off", "Wind offshore", BLUE)):
        y = cap[col].to_numpy()
        m = idx <= last_actual
        b.plot(idx[m], y[m], color=c, label=lab)
        b.plot(idx[~m | (idx == last_actual)], y[~m | (idx == last_actual)], color=c, ls=(0, (3, 2)))
        b.text(idx[-1] + pd.Timedelta(days=20), y[-1], f"{lab}\n{y[-1]:.0f} GW", va="center", fontsize=8.5, color=INK2)
    b.axvspan(last_actual, idx[-1], color="#f3f2ee", zorder=0)
    b.text(last_actual + pd.Timedelta(days=15), 45, "extrapolated at\nthe trailing-\n12-month pace", fontsize=8, color=MUTED, va="top")
    b.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=330))
    b.set_ylabel("Installed capacity (GW, SMARD basis)")
    pace = (cap.solar.iloc[-1] - cap.solar.loc["2026-10"]) / 14
    b.set_title(f"Renewable capacity by month (solar +{pace:.1f} GW per month ahead)", loc="left")
    _finish(fig, "The fleet the model dispatches, and the renewable build-out it assumes",
            "BNetzA Kraftwerksliste (MaStR 05.11.2026); SMARD installed capacity (1 Jan values); "
            "BNetzA EE-Statistik monthly additions to Oct 2026", "r1_fleet_capacity.png")


def r2_availability_mustrun():
    v1 = json.load(open(DER / "v1" / "calibration.json"))["data_parts"]
    v2 = json.load(open(DER / "calibration_v2_gas.json"))["data_parts"]
    months = np.arange(1, 13)
    ml = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    for a, f, name in ((ax[0], "lignite", "Lignite"), (ax[1], "coal", "Hard coal")):
        y1 = [v1["avail"][f][str(m)] for m in months]
        y2 = [v2["avail"][f][str(m)] for m in months]
        a.axvspan(3.5, 9.5, color="#f3f2ee", zorder=0)
        a.plot(months, y1, color=V1_C, ls=(0, (3, 2)), marker="o", ms=4, label="v1: peak output x REMIT shape")
        a.plot(months, y2, color=GAS_C, marker="o", ms=4, label="v2: output when clearly in the money")
        a.set_ylim(0.35, 1.0)
        a.set_xticks(months, ml)
        a.set_ylabel("Available share of market capacity")
        a.set_title(f"{name}: summer availability cut by {np.mean(y1[3:9]) - np.mean(y2[3:9]):.2f}", loc="left")
        a.text(6.5, 0.38, "Apr-Sep", ha="center", fontsize=8, color=MUTED)
    ax[0].legend(loc="lower left", fontsize=8, bbox_to_anchor=(0, 0.06))
    a = ax[2]
    for f, lab, c in (("lignite", "Lignite", "#7a5230"), ("coal", "Hard coal", INK2), ("gas", "Gas (heat-led CHP)", ORANGE)):
        y = np.array([v2["mr"][f][str(m)] for m in months]) / 1000
        a.plot(months, y, color=c, marker="o", ms=4, label=lab)
    a.set_xticks(months, ml)
    a.set_ylim(0, 6.5)
    a.set_ylabel("Thermal must-run (GW, before CHP scale)")
    a.set_title("Thermal must-run (low-price hours)", loc="left")
    a.legend(loc="lower left", fontsize=8)
    _finish(fig, "Availability and must-run by calendar month, estimated from 2024-25 data",
            f"{SRC_SMARD}; Bloomberg REMIT (BSRCH); {SRC_BBG}; BNetzA Kraftwerksliste", "r2_availability_mustrun.png")


def r3_backtest_errors():
    files = {"v1": (DER / "v1", ""), "v2_gas": (DER, "_v2_gas"), "v2_nb": (DER, "_v2_nb")}
    style = {"v1": dict(color=V1_C, ls=(0, (3, 2))), "v2_gas": dict(color=GAS_C), "v2_nb": dict(color=NB_C)}
    label = {"v1": "v1 (first version)", "v2_gas": "v2_gas (current)", "v2_nb": "v2_nb (neighbour anchor)"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1, 1.5]})
    for k, (d, suf) in files.items():
        hr = pd.read_csv(d / f"backtest_metrics_hour{suf}.csv")
        ax[0].plot(hr.local_hour_start, hr.bias, label=label[k], **style[k])
        mo = pd.read_csv(d / f"backtest_metrics_month{suf}.csv")
        ax[1].plot(pd.PeriodIndex(mo.local_month, freq="M").to_timestamp(), mo.bias, label=label[k], **style[k])
    for a in ax:
        a.axhline(0, color=INK2, lw=0.8)
    ax[0].axvspan(17, 21, color="#f3f2ee", zorder=0)
    ax[0].text(19, 14, "evening\nramp", ha="center", fontsize=8, color=MUTED)
    ax[0].set_xticks(range(0, 24, 3))
    ax[0].set_xlabel("Local hour (start), all days 2024 - Nov 2026")
    ax[0].set_ylabel("Bias, model - actual (EUR/MWh)")
    ax[0].set_title("Bias by hour: midday too high, evenings too low", loc="left")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].axvspan(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30"), color="#f3f2ee", zorder=0)
    ax[1].text(pd.Timestamp("2026-01-15"), 16, "out of sample", fontsize=8.5, color=MUTED)
    ax[1].set_ylabel("Monthly mean bias (EUR/MWh)")
    ax[1].set_title("Bias by month: the 2026 miss, and what the availability fix removed", loc="left")
    _finish(fig, "Where the backtest errors sit (calibration 2024-25, test Jan-Nov 2026)",
            f"{SRC_SMARD}; {SRC_BBG}; model backtests v1, v2_gas, v2_nb", "r3_backtest_errors.png")


def r4_residual_buckets():
    m = pd.read_csv(DER / "backtest_metrics_resid_gw_v2_gas.csv")
    labels = [s.replace("(", "").replace("]", "").replace(", ", " to ") for s in m.residual_load_gw]
    x = np.arange(len(m))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    a = ax[0]
    a.bar(x, m.bias, color=[BLUE if b >= 0 else ORANGE for b in m.bias], width=0.62)
    for xi, b in zip(x, m.bias):
        a.text(xi, b + (0.6 if b >= 0 else -0.6), f"{b:+.1f}", ha="center", va="bottom" if b >= 0 else "top", fontsize=8, color=INK2)
    a.set_ylim(m.bias.min() - 4, m.bias.max() + 4)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
    a.set_xlabel("Residual load bucket (GW)")
    a.set_ylabel("Bias, model - actual (EUR/MWh)")
    a.set_title("Bias by residual load: scarcity hours under-priced", loc="left")
    a.grid(axis="x", visible=False)
    b = ax[1]
    w = 0.36
    k = 3
    b.bar(x[:k] - w / 2, m.neg_actual[:k] * 100, width=w, color=INK2, label="Actual")
    b.bar(x[:k] + w / 2, m.neg_model[:k] * 100, width=w, color=BLUE, label="Model (v2_gas)")
    for xi, va_, vm in zip(x[:k], m.neg_actual[:k] * 100, m.neg_model[:k] * 100):
        b.text(xi - w / 2, va_ + 1, f"{va_:.0f}%", ha="center", va="bottom", fontsize=8, color=INK2)
        b.text(xi + w / 2, vm + 1, f"{vm:.0f}%", ha="center", va="bottom", fontsize=8, color=INK2)
    b.set_xticks(x[:k], labels[:k], fontsize=8.5)
    b.set_xlabel("Residual load bucket (GW)")
    b.set_ylabel("Share of hours with a negative price (%)")
    b.set_title("Negative prices: the model makes too few", loc="left")
    b.legend(fontsize=8)
    b.grid(axis="x", visible=False)
    b.set_xlim(-0.6, k - 0.4)
    b.set_ylim(0, 90)
    _finish(fig, "Errors by residual load (load - wind - solar - other must-run), v2_gas, 2024 - Nov 2026",
            f"{SRC_SMARD}; model backtest v2_gas", "r4_residual_buckets.png")


def r5_neighbour_index():
    h = cal.load_hourly()
    loc = h.index.tz_convert(BERLIN)
    per = pd.PeriodIndex(loc.tz_localize(None), freq="M")
    real = h.groupby(per)[["price_neighbours_avg", "price_de_lu"]].mean()
    months = [p for p in real.index if pd.Period("2024-01", "M") <= p <= pd.Period("2026-10", "M")]
    ex = neighbours.ex_ante_monthly(months)
    real = real.loc[months]
    t = pd.PeriodIndex(months, freq="M").to_timestamp()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    a.plot(t, real.price_neighbours_avg, color=INK, label="Realised neighbour average (SMARD, 11 zones)")
    a.plot(t, ex.reindex(months).to_numpy(), color=ORANGE, marker="o", ms=3.5, label="Neighbour forward index, day before the month")
    a.plot(t, real.price_de_lu, color=BLUE, lw=1.4, ls=(0, (3, 2)), label="Realised DE-LU")
    a.set_ylabel("EUR/MWh")
    a.legend(fontsize=8, loc="upper left")
    a.set_title("Neighbour forwards vs what the neighbours then cleared", loc="left")
    b = ax[1]
    err = ex.reindex(months).to_numpy() - real.price_neighbours_avg.to_numpy()
    yrs = np.array([p.year for p in months])
    for i, y in enumerate((2024, 2025, 2026)):
        e = err[yrs == y]
        b.bar(i, e.mean(), color=ORANGE if e.mean() < 0 else BLUE, width=0.55)
        b.text(i, e.mean() / 2, f"{e.mean():+.1f}", ha="center", va="center", fontsize=10, color="white")
    b.axhline(0, color=INK2, lw=0.8)
    b.set_xticks([0, 1, 2], ["2024", "2025", "2026 (Jan-Oct)"])
    b.set_ylabel("Forward index - realised (EUR/MWh)")
    b.set_title("Mean forward error by year", loc="left")
    b.grid(axis="x", visible=False)
    print("forward error by year:", {y: round(float(err[yrs == y].mean()), 2) for y in (2024, 2025, 2026)},
          "all:", round(float(err.mean()), 2))
    _finish(fig, "The neighbour forwards under-forecast 2026 too, so anchoring on them cannot fix Germany's 2026 miss",
            "Bloomberg EEX/PXE neighbour power forwards (base, settled the day before each month); SMARD day-ahead prices",
            "r5_neighbour_index.png")


if __name__ == "__main__":
    r1_fleet_capacity()
    r2_availability_mustrun()
    r3_backtest_errors()
    r4_residual_buckets()
    r5_neighbour_index()
