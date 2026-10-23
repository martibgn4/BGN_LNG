"""Charts of the LNG morning brief (matplotlib, Agg). Each function returns a Figure; ``to_png_b64`` embeds it."""
from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f2933", "#7b8794", "#e4e7eb"
C = {"ttf": "#0b5394", "jkm": "#c0392b", "hh": "#27ae60", "nbp": "#8e44ad", "brent": "#2c3e50", "accent": "#e67e22",
     "band": "#cfd8e3", "ly": "#95a5a6", "pos": "#2e7d32", "neg": "#c62828"}
STATE_COL = {"chill": "#cfe3f5", "normal": "#eef0f2", "hot": "#f7cfca"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "figure.dpi": 110})


def to_png_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fmt_dates(ax: plt.Axes, fmt: str = "%b-%y") -> None:
    lo, hi = ax.get_xlim()
    span = hi - lo
    if span > 60 and "%d" not in fmt:  # monthly ticks, thinned so labels never collide
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=max(1, int(round(span / 30.4 / 7)))))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _labels(ax: plt.Axes, y: str, x: str = "Date") -> None:
    """Every chart names both axes with their unit."""
    ax.set_ylabel(y, fontsize=8)
    ax.set_xlabel(x, fontsize=8)


def _last(ax: plt.Axes, s: pd.Series, color: str, fmt: str = "{:.2f}") -> None:
    s = s.dropna()
    if len(s):
        ax.annotate(fmt.format(s.iloc[-1]), (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=color, fontsize=8, va="center", fontweight="bold")


def global_prices(pr: dict[str, Any], days: int = 365) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [2, 1]})
    for hub, col in (("TTF", C["ttf"]), ("JKM", C["jkm"]), ("NBP", C["nbp"]), ("HH", C["hh"])):
        if hub in pr:
            s = pr[hub].usd.dropna().iloc[-days:]
            a1.plot(s.index, s.values, color=col, lw=1.4, label=hub)
            _last(a1, s, col)
    a1.set_title("Prompt gas prices (1y)")
    a1.legend(loc="upper left", ncol=4)
    _labels(a1, "Price ($/MMBtu)", "Trade date")
    _fmt_dates(a1)
    if "Brent" in pr and "JKM" in pr:
        sl = (100 * pr["JKM"].level / pr["Brent"].level.reindex(pr["JKM"].level.index)).dropna().iloc[-days:]
        a2.plot(sl.index, sl.values, color=C["brent"], lw=1.3)
        _last(a2, sl, C["brent"], "{:.1f}%")
        a2.set_title("JKM slope to Brent")
        _labels(a2, "JKM / Brent (%, $/MMBtu per $/bbl)", "Trade date")
        _fmt_dates(a2)
    fig.tight_layout()
    return fig


def forward_curves(curves: dict[str, pd.DataFrame], to_usd: dict[str, pd.Series], n: int = 18) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    w = curves["TTF"]
    d0 = w.index[-1]
    for lag, ls, lab in ((0, "-", "today"), (5, "--", "1w ago"), (21, ":", "1m ago")):
        if len(w) > lag:
            row = w.iloc[-1 - lag].dropna()
            row = row.loc[row.index > d0].iloc[:n]
            a1.plot(row.index, row.values, ls=ls, color=C["ttf"], lw=1.6 if lag == 0 else 1.1, label=f"{lab} ({w.index[-1 - lag]:%d %b})")
    a1.set_title("TTF forward curve")
    a1.legend()
    _labels(a1, "Settle (EUR/MWh)", "Delivery month")
    _fmt_dates(a1)
    for hub, col in (("TTF", C["ttf"]), ("JKM", C["jkm"]), ("NBP", C["nbp"]), ("HH", C["hh"])):
        if hub in to_usd:
            row = to_usd[hub].dropna()
            row = row.loc[row.index > d0].iloc[:n]
            a2.plot(row.index, row.values, color=col, lw=1.4, marker="o", ms=2.5, label=hub)
    a2.set_title("Forward curves, latest settle")
    a2.legend(ncol=4)
    _labels(a2, "Settle ($/MMBtu)", "Delivery month")
    _fmt_dates(a2)
    fig.tight_layout()
    return fig


def spreads_chart(sp: pd.DataFrame, cols: list[str], days: int = 365) -> plt.Figure:
    k = len(cols)
    fig, axes = plt.subplots(1, k, figsize=(11, 2.8))
    for ax, c in zip(np.atleast_1d(axes), cols):
        s = sp[c].dropna().iloc[-days:]
        ax.plot(s.index, s.values, color=C["ttf"], lw=1.2)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.axhline(s.mean(), color=C["accent"], lw=0.8, ls="--")
        _last(ax, s, C["ttf"])
        unit = next((u for u in ("$/MMBtu", "EUR/MWh", "%") if c.endswith(u)), "")
        ax.set_title(c[: len(c) - len(unit)].strip() if unit else c, fontsize=9)
        _labels(ax, f"Spread ({unit})" if unit else "Spread", "Trade date")
        _fmt_dates(ax, "%b")
    fig.tight_layout()
    return fig


def arb_chart(strip: pd.DataFrame, hist: pd.DataFrame, days: int = 365) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    if len(strip):
        x = np.arange(len(strip))
        d = strip["asia_minus_eu"].to_numpy()
        a1.bar(x, d, color=np.where(d > 0, C["jkm"], C["ttf"]), alpha=0.85)
        for xi, di in zip(x, d):
            a1.annotate(f"{di:+.2f}", (xi, di), xytext=(0, 3 if di >= 0 else -9), textcoords="offset points",
                        ha="center", fontsize=7)
        a1.axhline(0, color=MUTED, lw=0.7)
        a1.set_xticks(x, [m.strftime("%b-%y") for m in strip["month"]], rotation=45, fontsize=7)
        a1.set_title("US Gulf cargo: N Asia minus NWE netback by delivery month\n"
                     "red = Asia pays more, blue = Europe pays more", fontsize=9)
        _labels(a1, "Netback difference ($/MMBtu)", "Delivery month")
    h = hist.dropna(subset=["JKM-TTF"]).iloc[-days:]
    a2.plot(h.index, h["JKM-TTF"], color=C["jkm"], lw=1.2, label="JKM - TTF (same month)")
    a2.plot(h.index, h["freight diff (Asia-EU)"], color=MUTED, lw=1.0, ls="--", label="freight Asia - EU")
    a2.fill_between(h.index, h["Asia-EU netback"], 0, where=h["Asia-EU netback"] > 0, color=C["jkm"], alpha=0.15,
                    label="Asia pays more")
    a2.fill_between(h.index, h["Asia-EU netback"], 0, where=h["Asia-EU netback"] <= 0, color=C["ttf"], alpha=0.15,
                    label="Europe pays more")
    a2.axhline(0, color=MUTED, lw=0.7)
    a2.set_title("Prompt arbitrage: JKM-TTF vs freight differential")
    _labels(a2, "$/MMBtu", "Trade date")
    a2.legend(fontsize=7, loc="upper left")
    _fmt_dates(a2)
    fig.tight_layout()
    return fig


def storage_chart(st: dict[str, Any], target: float) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 2]})
    wide, cy, prev = st["wide"], st["cy"], st["prev"]
    # Gas-storage year axis Apr -> Mar so the winter projection is continuous.
    order = [f"{m:02d}-{d:02d}" for m in list(range(4, 13)) + [1, 2, 3] for d in range(1, 32)]
    order = [k for k in order if k in wide.index]
    x = np.arange(len(order))
    w = wide.reindex(order)
    gy0 = cy if st["date"].month >= 4 else cy - 1  # current gas year starts 1 Apr gy0

    def gas_year(y: int) -> pd.Series:
        a = w[y].loc[[k for k in order if int(k[:2]) >= 4]] if y in w.columns else pd.Series(dtype=float)
        b = w[y + 1].loc[[k for k in order if int(k[:2]) < 4]] if (y + 1) in w.columns else pd.Series(dtype=float)
        return pd.concat([a, b]).reindex(order)

    hist = pd.DataFrame({y: gas_year(y) for y in range(gy0 - 5, gy0)})
    a1.fill_between(x, hist.min(axis=1), hist.max(axis=1), color=C["band"], alpha=0.8, label="5y range")
    a1.plot(x, hist.mean(axis=1), color=MUTED, lw=1, ls="--", label="5y average")
    a1.plot(x, gas_year(gy0 - 1), color=C["ly"], lw=1.1, label=f"{gy0 - 1}/{str(gy0)[2:]}")
    cur = gas_year(gy0)
    a1.plot(x, cur, color=C["ttf"], lw=2, label=f"{gy0}/{str(gy0 + 1)[2:]}")
    proj = st["proj"]
    if len(proj):
        pk = pd.Index(proj.index.strftime("%m-%d"))
        px = [order.index(k) for k in pk if k in order]
        sel = [k in order for k in pk]
        pp = proj.loc[sel]
        a1.fill_between(px, pp.min(axis=1), pp.max(axis=1), color=C["accent"], alpha=0.18, label="projection (5y paths)")
        a1.plot(px, pp.mean(axis=1), color=C["accent"], lw=1.4, ls="--")
    a1.axhline(target, color=C["neg"], lw=0.7, ls=":")
    ticks = [order.index(k) for k in order if k.endswith("-01")]
    a1.set_xticks(ticks, [pd.Timestamp(f"2001-{order[t]}").strftime("%b") for t in ticks])
    a1.set_ylim(0, 105)
    a1.set_title("EU storage fill (gas year Apr-Mar)")
    _labels(a1, "Fill (% of working gas volume)", "Month of gas year")
    a1.legend(fontsize=7, loc="lower right")
    net = st["net"].rolling(7, min_periods=5).mean().dropna().iloc[-365:]
    a2.bar(net.index, net.values, width=1.0, color=np.where(net.values >= 0, C["pos"], C["neg"]), alpha=0.7)
    a2.set_title("EU net injection, 7-day average (1y)")
    _labels(a2, "Injection - withdrawal (GWh/d)", "Gas day")
    _fmt_dates(a2, "%b")
    fig.tight_layout()
    return fig


def lines_vs_last_year(series: dict[str, pd.Series], title: str, unit: str, days: int = 365, ncols: int = 3,
                       extra: dict[str, pd.Series] | None = None) -> plt.Figure:
    k = len(series)
    rows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(rows, ncols, figsize=(11, 2.5 * rows), squeeze=False)
    for ax, (lab, s) in zip(axes.ravel(), series.items()):
        s = s.dropna()
        cur = s.iloc[-days:]
        ly = s.loc[cur.index[0] - pd.DateOffset(years=1): cur.index[-1] - pd.DateOffset(years=1)]
        ly.index = ly.index + pd.DateOffset(years=1)
        ax.plot(ly.index, ly.rolling(7, min_periods=3).mean(), color=C["ly"], lw=1, label="last year (7d)")
        ax.plot(cur.index, cur.values, color=C["band"], lw=0.6)
        ax.plot(cur.index, cur.rolling(7, min_periods=3).mean(), color=C["ttf"], lw=1.4, label="7d avg")
        if extra and lab in extra:
            e = extra[lab]
            ax.plot(e.index, e.values, color=C["accent"], lw=1.4, ls="--", label="planned/forecast")
        ax.set_title(lab, fontsize=9)
        _labels(ax, unit, "Date")
        _fmt_dates(ax, "%b")
    for ax in axes.ravel()[k:]:
        ax.set_visible(False)
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle(f"{title} (all panels in {unit})", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def hdd_chart(views: dict[str, dict[str, Any]]) -> plt.Figure:
    fig, axes = plt.subplots(1, len(views), figsize=(11, 3.0), squeeze=False)
    for ax, (geo, v) in zip(axes.ravel(), views.items()):
        ax.plot(v["obs"].index, v["obs"].values, color=INK, lw=1.2, label="observed")
        ax.plot(v["obs_normal"].index, v["obs_normal"].values, color=MUTED, lw=1, ls="--")
        ax.fill_between(v["forecast"].index, v["lo"], v["hi"], color=C["band"], alpha=0.8, label="ENS min-max")
        ax.plot(v["forecast"].index, v["forecast"].values, color=C["ttf"], lw=1.6, label="ENS mean (latest)")
        ax.plot(v["prev"].index, v["prev"].values, color=C["accent"], lw=1.0, ls=":", label="previous run")
        ax.plot(v["normal"].index, v["normal"].values, color=MUTED, lw=1, ls="--", label="10y normal")
        ax.set_title(f"{geo.upper()} heating degree days, ECMWF ensemble", fontsize=9)
        _labels(ax, "HDD, base 18 °C (°C·day)", "Day")
        _fmt_dates(ax, "%d-%b")
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    axes.ravel()[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


def efor_chart(e: dict[str, Any]) -> plt.Figure:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11, 3.0))
    g, gp = e["gas"], e["gas_prev"]
    if len(g):
        a1.stackplot(g.index, g.fillna(0).T.values, labels=g.columns, alpha=0.85)
        full = g.notna().all(axis=1) & gp.reindex(g.index).notna().all(axis=1)
        a1.plot(g.index[full], gp.reindex(g.index).loc[full].sum(axis=1), color=INK, lw=1.2, ls=":", label="prev run total")
        a1.set_title("EFOR res/com gas demand by country", fontsize=9)
        _labels(a1, "Gas demand (GWh/d)", "Forecast day")
        a1.legend(fontsize=6, ncol=3, loc="lower left")
    wd, wp = e["wind"], e["wind_prev"]
    if len(wd):
        a2.plot(wd.index, wd.sum(axis=1, min_count=1), color=C["ttf"], lw=1.6, label="latest")
        a2.plot(wp.index, wp.sum(axis=1, min_count=1), color=C["accent"], lw=1, ls=":", label="previous run")
        a2.set_title(f"EFOR wind generation, {'+'.join(wd.columns)}", fontsize=8)
        _labels(a2, "Daily mean output (GW)", "Forecast day")
        a2.legend(fontsize=7)
    r = e["residual"]
    for c in r.columns:
        a3.plot(r.index, r[c], lw=1.4, label=c)
    a3.axhline(0, color=MUTED, lw=0.7)
    a3.set_title("Residual load (load - wind - solar)", fontsize=9)
    _labels(a3, "Daily mean (GW)", "Forecast day")
    a3.legend(fontsize=7)
    for ax in (a1, a2, a3):
        _fmt_dates(ax, "%d-%b")
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.tight_layout()
    return fig


def switching_chart(fs: pd.DataFrame, days: int = 730) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2))
    f = fs.iloc[-days:]
    a1.plot(f.index, f["TTF"], color=C["ttf"], lw=1.4, label="TTF prompt")
    a1.plot(f.index, f["switch_price"], color=C["brent"], lw=1.2, ls="--", label="coal-to-gas switch price")
    a1.fill_between(f.index, f["TTF"], f["switch_price"], where=f["TTF"] > f["switch_price"], color=C["neg"], alpha=0.1)
    a1.set_title("TTF vs coal-to-gas switch price (2y)")
    _labels(a1, "Gas price (EUR/MWh thermal)", "Trade date")
    a1.legend(fontsize=7)
    _fmt_dates(a1)
    a2.plot(f.index, f["clean_spark"], color=C["ttf"], lw=1.3, label="clean spark (DE base M1)")
    a2.plot(f.index, f["clean_dark"], color=C["brent"], lw=1.3, label="clean dark (DE base M1)")
    a2.axhline(0, color=MUTED, lw=0.7)
    a2.set_title("German clean spark vs clean dark spread (base M1)")
    _labels(a2, "Margin (EUR/MWh electric)", "Trade date")
    a2.legend(fontsize=7)
    _fmt_dates(a2)
    fig.tight_layout()
    return fig


def vol_chart(v: dict[str, Any], bv: dict[str, Any], days: int = 180) -> plt.Figure:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    lvl = v["front"]["level"].dropna().iloc[-days:]
    p = bv["p"].reindex(lvl.index)
    states = p["state"].ffill()
    run = (states != states.shift()).cumsum()
    idx = list(lvl.index) + [lvl.index[-1] + pd.Timedelta(days=1)]
    for _, g in states.groupby(run):
        s = g.iloc[0]
        if pd.notna(s):
            end = idx[idx.index(g.index[-1]) + 1]
            a1.axvspan(g.index[0], end, color=STATE_COL[["chill", "normal", "hot"][int(s)]], lw=0)
    a1.plot(lvl.index, lvl.values, color=C["ttf"], lw=1.4)
    d0 = lvl.index[-1]
    for h, col in ((5, C["accent"]), (20, C["jkm"])):
        lo1, hi1 = v["cone1"][h]
        lo2, hi2 = v["cone2"][h]
        t = d0 + pd.offsets.BDay(h)
        a1.plot([d0, t], [lvl.iloc[-1], hi1], color=col, lw=0.9)
        a1.plot([d0, t], [lvl.iloc[-1], lo1], color=col, lw=0.9)
        a1.plot([d0, t], [lvl.iloc[-1], hi2], color=col, lw=0.6, ls=":")
        a1.plot([d0, t], [lvl.iloc[-1], lo2], color=col, lw=0.6, ls=":")
        a1.annotate(f"{h}d 1σ {lo1:.0f}-{hi1:.0f}", (t, hi1), fontsize=7, color=col, xytext=(2, 2), textcoords="offset points")
    a1.set_title("TTF front (research roll) with behaviour state and HAR vol cone\n"
                 "blue = chill, grey = normal, red = hot", fontsize=9)
    _labels(a1, "Settle (EUR/MWh)", "Trade date")
    _fmt_dates(a1, "%b")
    rv = v["rv20"].dropna().iloc[-365:]
    a2.plot(rv.index, 100 * rv.values, color=C["ttf"], lw=1.2, label="realised 20d")
    hh = v["har_hist"].iloc[-365:]
    a2.plot(hh.index, 100 * hh.values, color=C["accent"], lw=1.0, ls="--", label="HAR forecast (next 20d)")
    iv = v["iv"].iloc[-365:]
    if len(iv):
        a2.plot(iv.index, iv.values, color=C["jkm"], lw=1.2, label="implied ATM M1")
    a2.set_title("TTF front volatility (1y)")
    _labels(a2, "Volatility (% annualised)", "Trade date")
    a2.legend(fontsize=7)
    _fmt_dates(a2, "%b")
    fig.tight_layout()
    return fig


def bars(df: pd.DataFrame, label: str, value: str, title: str, unit: str, fmt: str = "{:.0f}") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    d = df.sort_values(value)
    cols = [C["pos"] if v >= 0 else C["neg"] for v in d[value]]
    ax.barh(d[label], d[value], color=cols, alpha=0.8)
    for y, v in enumerate(d[value]):
        ax.annotate(fmt.format(v), (v, y), xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=7)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_title(title, fontsize=9)
    _labels(ax, "Market", unit)
    fig.tight_layout()
    return fig
