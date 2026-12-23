"""Interactive charts of the LNG morning brief (Plotly). Each function returns a Figure; ``to_html`` embeds it.

Hover shows exact values, drag zooms, double-click resets, clicking a legend entry toggles a series. Every axis carries a
name and unit (units policy, configs/brief.yaml).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

INK, MUTED, GRID = "#1f2933", "#7b8794", "#e4e7eb"
C = {"ttf": "#0b5394", "jkm": "#c0392b", "hh": "#27ae60", "nbp": "#8e44ad", "brent": "#2c3e50", "accent": "#e67e22",
     "band": "rgba(160,176,196,0.35)", "ly": "#95a5a6", "pos": "#2e7d32", "neg": "#c62828"}
STATE_COL = {"chill": "rgba(120,170,220,0.22)", "normal": "rgba(200,205,210,0.20)", "hot": "rgba(230,110,100,0.22)"}
PALETTE = ["#0b5394", "#e67e22", "#27ae60", "#c0392b", "#8e44ad", "#16a085", "#7f8c8d", "#d4ac0d", "#2c3e50"]
CONFIG = {"displaylogo": False, "responsive": True,
          "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {"format": "png", "scale": 2}}


def to_html(fig: go.Figure) -> str:
    """Figure as an HTML div; plotly.js is embedded once in the page head (report.py)."""
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG, default_width="100%")


def _base(fig: go.Figure, height: int = 340, title: str | None = None, hovermode: str = "x unified") -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin={"l": 60, "r": 20, "t": 60 if title else 40, "b": 50},
                      font={"family": "Segoe UI, Helvetica, Arial", "size": 11, "color": INK},
                      hovermode=hovermode, legend={"orientation": "h", "y": -0.22, "x": 0, "font": {"size": 10}},
                      title={"text": title, "x": 0.01, "font": {"size": 13}} if title else None)
    fig.update_annotations(font_size=12)  # subplot titles
    fig.update_xaxes(gridcolor=GRID, showline=True, linecolor=GRID, title_font={"size": 10})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font={"size": 10})
    return fig


def _line(fig: go.Figure, s: pd.Series, name: str, color: str, row: int = 1, col: int = 1, dash: str | None = None,
          width: float = 1.6, fmt: str = ".2f", unit: str = "", show: bool = True, group: str | None = None) -> None:
    s = s.dropna()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", legendgroup=group or name, showlegend=show,
                             line={"color": color, "dash": dash, "width": width},
                             hovertemplate=f"%{{y:{fmt}}} {unit}<extra>{name}</extra>"), row=row, col=col)


def _axes(fig: go.Figure, y: str, x: str = "Date", row: int = 1, col: int = 1) -> None:
    fig.update_yaxes(title_text=y, row=row, col=col)
    fig.update_xaxes(title_text=x, row=row, col=col)


def _hline(fig: go.Figure, y: float, row: int = 1, col: int = 1, color: str = MUTED, dash: str = "solid") -> None:
    fig.add_hline(y=y, line={"color": color, "width": 1, "dash": dash}, row=row, col=col, exclude_empty_subplots=False)


def global_prices(pr: dict[str, Any], days: int = 365) -> go.Figure:
    fig = make_subplots(1, 2, column_widths=[0.66, 0.34], horizontal_spacing=0.08,
                        subplot_titles=("Prompt gas prices (1y)", "JKM slope to Brent"))
    for hub, col in (("TTF", C["ttf"]), ("JKM", C["jkm"]), ("NBP", C["nbp"]), ("HH", C["hh"])):
        if hub in pr:
            _line(fig, pr[hub].usd.iloc[-days:], hub, col, unit="$/MMBtu")
    _axes(fig, "Price ($/MMBtu)", "Trade date")
    if "Brent" in pr and "JKM" in pr:
        sl = 100 * pr["JKM"].level / pr["Brent"].level.reindex(pr["JKM"].level.index)
        _line(fig, sl.iloc[-days:], "JKM / Brent", C["brent"], col=2, fmt=".1f", unit="%")
        _axes(fig, "JKM / Brent (%, $/MMBtu per $/bbl)", "Trade date", col=2)
    return _base(fig)


def forward_curves(curves: dict[str, pd.DataFrame], to_usd: dict[str, pd.Series], n: int = 18) -> go.Figure:
    fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=("TTF forward curve", "Forward curves, latest settle"))
    w = curves["TTF"]
    d0 = w.index[-1]
    for lag, dash, lab in ((0, None, "today"), (5, "dash", "1w ago"), (21, "dot", "1m ago")):
        if len(w) > lag:
            row = w.iloc[-1 - lag].dropna()
            row = row.loc[row.index > d0].iloc[:n]
            _line(fig, row, f"TTF {lab} ({w.index[-1 - lag]:%d %b})", C["ttf"], dash=dash, unit="EUR/MWh",
                  width=2 if lag == 0 else 1.2)
    _axes(fig, "Settle (EUR/MWh)", "Delivery month")
    for hub, col in (("TTF", C["ttf"]), ("JKM", C["jkm"]), ("NBP", C["nbp"]), ("HH", C["hh"])):
        if hub in to_usd:
            row = to_usd[hub].dropna()
            row = row.loc[row.index > d0].iloc[:n]
            fig.add_trace(go.Scatter(x=row.index, y=row.values, name=f"{hub} ($/MMBtu)", mode="lines+markers",
                                     line={"color": col, "width": 1.6}, marker={"size": 4},
                                     hovertemplate=f"%{{y:.2f}} $/MMBtu<extra>{hub}</extra>"), row=1, col=2)
    _axes(fig, "Settle ($/MMBtu)", "Delivery month", col=2)
    return _base(fig, hovermode="x")


def _unit_of(c: str) -> str:
    return next((u for u in ("$/MMBtu", "EUR/MWh", "%") if c.endswith(u)), "")


def spreads_chart(sp: pd.DataFrame, cols: list[str], days: int = 365) -> go.Figure:
    titles = [c[: len(c) - len(_unit_of(c))].strip() if _unit_of(c) else c for c in cols]
    fig = make_subplots(1, len(cols), horizontal_spacing=0.06, subplot_titles=titles)
    for i, c in enumerate(cols, start=1):
        s = sp[c].dropna().iloc[-days:]
        u = _unit_of(c)
        _line(fig, s, titles[i - 1], C["ttf"], col=i, unit=u, show=False, width=1.3)
        _hline(fig, 0, col=i)
        _hline(fig, float(s.mean()), col=i, color=C["accent"], dash="dash")
        _axes(fig, f"Spread ({u})", "Trade date", col=i)
    fig.add_annotation(text="dashed orange = 1-year average", xref="paper", yref="paper", x=1, y=-0.28, showarrow=False,
                       font={"size": 10, "color": MUTED}, xanchor="right")
    return _base(fig, 320)


def arb_chart(strip: pd.DataFrame, hist: pd.DataFrame, days: int = 365) -> go.Figure:
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=("US Gulf cargo: N Asia minus NWE netback (red = Asia pays more)",
                                        "Prompt arbitrage: JKM-TTF vs freight differential"))
    if len(strip):
        d = strip["asia_minus_eu"]
        fig.add_trace(go.Bar(x=strip["month"].dt.strftime("%b-%y"), y=d, name="Asia − NWE netback", showlegend=False,
                             marker_color=np.where(d > 0, C["jkm"], C["ttf"]), text=[f"{x:+.2f}" for x in d],
                             textposition="outside", customdata=np.stack([strip["netback_eu"], strip["netback_asia"]], axis=1),
                             hovertemplate="Asia − NWE %{y:+.2f} $/MMBtu<br>NWE %{customdata[0]:.2f} · N Asia "
                                           "%{customdata[1]:.2f}<extra>%{x}</extra>"), row=1, col=1)
        _hline(fig, 0)
        _axes(fig, "Netback difference ($/MMBtu)", "Delivery month")
    h = hist.dropna(subset=["JKM-TTF"]).iloc[-days:]
    nb = h["Asia-EU netback"]
    fig.add_trace(go.Scatter(x=h.index, y=nb.clip(lower=0), name="Asia pays more (netback)", fill="tozeroy", mode="none",
                             fillcolor="rgba(192,57,43,0.18)", hoverinfo="skip"), row=1, col=2)
    fig.add_trace(go.Scatter(x=h.index, y=nb.clip(upper=0), name="Europe pays more (netback)", fill="tozeroy", mode="none",
                             fillcolor="rgba(11,83,148,0.18)", hoverinfo="skip"), row=1, col=2)
    _line(fig, h["JKM-TTF"], "JKM − TTF (same month)", C["jkm"], col=2, unit="$/MMBtu", width=1.3)
    _line(fig, h["freight diff (Asia-EU)"], "Freight Asia − EU", MUTED, col=2, dash="dash", unit="$/MMBtu", width=1.1)
    _line(fig, nb, "Asia − EU netback", C["accent"], col=2, unit="$/MMBtu", width=0.8, dash="dot")
    _hline(fig, 0, col=2)
    _axes(fig, "$/MMBtu", "Trade date", col=2)
    return _base(fig, 360)


def storage_chart(st: dict[str, Any], target: float) -> go.Figure:
    fig = make_subplots(1, 2, column_widths=[0.6, 0.4], horizontal_spacing=0.08,
                        subplot_titles=("EU storage fill (gas year Apr–Mar)", "EU net injection, 7-day average (1y)"))
    wide, cy = st["wide"], st["cy"]
    order = [f"{m:02d}-{d:02d}" for m in list(range(4, 13)) + [1, 2, 3] for d in range(1, 32)]
    order = [k for k in order if k in wide.index]
    w = wide.reindex(order)
    gy0 = cy if st["date"].month >= 4 else cy - 1
    x = [pd.Timestamp(f"{2001 if int(k[:2]) >= 4 else 2002}-{k}") for k in order]  # dummy gas-year dates for the axis

    def gas_year(y: int) -> pd.Series:
        a = w[y].loc[[k for k in order if int(k[:2]) >= 4]] if y in w.columns else pd.Series(dtype=float)
        b = w[y + 1].loc[[k for k in order if int(k[:2]) < 4]] if (y + 1) in w.columns else pd.Series(dtype=float)
        return pd.Series(pd.concat([a, b]).reindex(order).values, index=x)

    hist = pd.DataFrame({y: gas_year(y) for y in range(gy0 - 5, gy0)})
    fig.add_trace(go.Scatter(x=x, y=hist.max(axis=1), mode="lines", line={"width": 0}, showlegend=False,
                             hovertemplate="5y max %{y:.1f}%<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=hist.min(axis=1), mode="lines", line={"width": 0}, fill="tonexty",
                             fillcolor=C["band"], name="5y range", hovertemplate="5y min %{y:.1f}%<extra></extra>"), row=1, col=1)
    _line(fig, hist.mean(axis=1), "5y average", MUTED, dash="dash", fmt=".1f", unit="%", width=1.2)
    _line(fig, gas_year(gy0 - 1), f"{gy0 - 1}/{str(gy0)[2:]}", C["ly"], fmt=".1f", unit="%", width=1.2)
    _line(fig, gas_year(gy0), f"{gy0}/{str(gy0 + 1)[2:]}", C["ttf"], fmt=".1f", unit="%", width=2.4)
    proj = st["proj"]
    if len(proj):
        keys = proj.index.strftime("%m-%d")
        keep = [k in order for k in keys]
        px = [x[order.index(k)] for k, ok in zip(keys, keep) if ok]
        pp = proj.loc[keep]
        fig.add_trace(go.Scatter(x=px, y=pp.max(axis=1).values, mode="lines", line={"width": 0}, showlegend=False,
                                 hovertemplate="projection max %{y:.1f}%<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=px, y=pp.min(axis=1).values, mode="lines", line={"width": 0}, fill="tonexty",
                                 fillcolor="rgba(230,126,34,0.22)", name="projection (last 5 winters)",
                                 hovertemplate="projection min %{y:.1f}%<extra></extra>"), row=1, col=1)
        _line(fig, pd.Series(pp.mean(axis=1).values, index=px), "projection mean", C["accent"], dash="dash",
              fmt=".1f", unit="%")
    _hline(fig, target, color=C["neg"], dash="dot")
    fig.update_xaxes(tickformat="%b", dtick="M1", row=1, col=1)
    fig.update_yaxes(range=[0, 105], row=1, col=1)
    _axes(fig, "Fill (% of working gas volume)", "Month of gas year")
    net = st["net"].rolling(7, min_periods=5).mean().dropna().iloc[-365:]
    fig.add_trace(go.Bar(x=net.index, y=net.values, name="Net injection (7d avg)", showlegend=False,
                         marker_color=np.where(net.values >= 0, C["pos"], C["neg"]),
                         hovertemplate="%{y:,.0f} GWh/d<extra>net injection</extra>"), row=1, col=2)
    _axes(fig, "Injection − withdrawal (GWh/d)", "Gas day", col=2)
    return _base(fig, 380)


def lines_vs_last_year(series: dict[str, pd.Series], title: str, unit: str, days: int = 365, ncols: int = 3,
                       extra: dict[str, pd.Series] | None = None) -> go.Figure:
    k = len(series)
    rows = int(np.ceil(k / ncols))
    fig = make_subplots(rows, ncols, subplot_titles=list(series), horizontal_spacing=0.07, vertical_spacing=0.2 / max(rows, 1) + 0.08)
    for i, (lab, s) in enumerate(series.items()):
        r, c = i // ncols + 1, i % ncols + 1
        s = s.dropna()
        cur = s.iloc[-days:]
        ly = s.loc[cur.index[0] - pd.DateOffset(years=1): cur.index[-1] - pd.DateOffset(years=1)]
        ly.index = ly.index + pd.DateOffset(years=1)
        first = i == 0
        _line(fig, cur, "daily", "rgba(11,83,148,0.25)", r, c, unit=unit, fmt=",.0f", width=0.8, show=first, group="daily")
        _line(fig, ly.rolling(7, min_periods=3).mean(), "last year (7d avg)", C["ly"], r, c, unit=unit, fmt=",.0f",
              width=1.2, show=first, group="ly")
        _line(fig, cur.rolling(7, min_periods=3).mean(), "7d avg", C["ttf"], r, c, unit=unit, fmt=",.0f", show=first, group="avg")
        if extra and lab in extra:
            _line(fig, extra[lab], "maintenance-adjusted path", C["accent"], r, c, dash="dash", unit=unit, fmt=",.0f",
                  group="extra")
        _axes(fig, unit, "Date", r, c)
    return _base(fig, 300 * rows + 40, f"{title} (all panels in {unit})")


def hdd_chart(views: dict[str, dict[str, Any]]) -> go.Figure:
    fig = make_subplots(1, len(views), horizontal_spacing=0.05,
                        subplot_titles=[f"{g.upper()} HDD, ECMWF ensemble" for g in views])
    for i, (geo, v) in enumerate(views.items(), start=1):
        first = i == 1
        fig.add_trace(go.Scatter(x=v["forecast"].index, y=v["hi"], mode="lines", line={"width": 0}, showlegend=False,
                                 legendgroup="band", hovertemplate="ENS max %{y:.1f}<extra></extra>"), row=1, col=i)
        fig.add_trace(go.Scatter(x=v["forecast"].index, y=v["lo"], mode="lines", line={"width": 0}, fill="tonexty",
                                 fillcolor=C["band"], name="ENS min–max", legendgroup="band", showlegend=first,
                                 hovertemplate="ENS min %{y:.1f}<extra></extra>"), row=1, col=i)
        _line(fig, v["obs"], "observed", INK, col=i, fmt=".1f", unit="°C·day", show=first, group="obs", width=1.3)
        _line(fig, pd.concat([v["obs_normal"], v["normal"]]).sort_index(), "10y normal", MUTED, col=i, dash="dash",
              fmt=".1f", unit="°C·day", show=first, group="normal", width=1.1)
        _line(fig, v["forecast"], "ENS mean, latest run", C["ttf"], col=i, fmt=".1f", unit="°C·day", show=first, group="fc")
        _line(fig, v["prev"], "previous run", C["accent"], col=i, dash="dot", fmt=".1f", unit="°C·day", show=first,
              group="prev", width=1.2)
        _axes(fig, "HDD, base 18 °C (°C·day)" if i == 1 else "°C·day", "Day", col=i)
    return _base(fig, 340)


def efor_chart(e: dict[str, Any]) -> go.Figure:
    fig = make_subplots(1, 3, horizontal_spacing=0.07,
                        subplot_titles=("EFOR res/com gas demand by country", "EFOR wind generation (sum)",
                                        "Residual load (load − wind − solar)"))
    g, gp = e["gas"], e["gas_prev"]
    for j, c in enumerate(g.columns):
        fig.add_trace(go.Scatter(x=g.index, y=g[c], name=c, stackgroup="gas", mode="lines",
                                 line={"width": 0.5, "color": PALETTE[j % len(PALETTE)]}, legendgroup="gas",
                                 hovertemplate=f"%{{y:,.0f}} GWh/d<extra>{c}</extra>"), row=1, col=1)
    if len(g):
        full = g.notna().all(axis=1) & gp.reindex(g.index).notna().all(axis=1)
        _line(fig, gp.reindex(g.index).loc[full].sum(axis=1), "previous run, total", INK, dash="dot", fmt=",.0f",
              unit="GWh/d", width=1.3)
    _axes(fig, "Gas demand (GWh/d)", "Forecast day")
    wd, wp = e["wind"], e["wind_prev"]
    if len(wd):
        _line(fig, wd.sum(axis=1, min_count=1), f"wind latest ({'+'.join(wd.columns)})", C["ttf"], col=2, fmt=".1f", unit="GW")
        _line(fig, wp.sum(axis=1, min_count=1), "wind previous run", C["accent"], col=2, dash="dot", fmt=".1f", unit="GW")
    _axes(fig, "Daily mean output (GW)", "Forecast day", col=2)
    r = e["residual"]
    for j, c in enumerate(r.columns):
        _line(fig, r[c], f"residual {c}", PALETTE[(j + 3) % len(PALETTE)], col=3, fmt=".1f", unit="GW")
    _hline(fig, 0, col=3)
    _axes(fig, "Daily mean (GW)", "Forecast day", col=3)
    return _base(fig, 380)


def switching_chart(fs: pd.DataFrame, days: int = 730) -> go.Figure:
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=("TTF vs coal-to-gas switch price (2y)", "German clean spark vs clean dark (base M1)"))
    f = fs.iloc[-days:]
    _line(fig, f["TTF"], "TTF prompt", C["ttf"], unit="EUR/MWh")
    _line(fig, f["switch_price"], "coal-to-gas switch price", C["brent"], dash="dash", unit="EUR/MWh")
    _axes(fig, "Gas price (EUR/MWh thermal)", "Trade date")
    _line(fig, f["clean_spark"], "clean spark", C["accent"], col=2, unit="EUR/MWh")
    _line(fig, f["clean_dark"], "clean dark", C["nbp"], col=2, unit="EUR/MWh")
    _hline(fig, 0, col=2)
    _axes(fig, "Margin (EUR/MWh electric)", "Trade date", col=2)
    return _base(fig, 340)


def vol_chart(v: dict[str, Any], bv: dict[str, Any], days: int = 180) -> go.Figure:
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=("TTF front with behaviour state (blue chill · grey normal · red hot) and HAR cone",
                                        "TTF front volatility (1y)"))
    lvl = v["front"]["level"].dropna().iloc[-days:]
    p = bv["p"].reindex(lvl.index)
    states = p["state"].ffill()
    run = (states != states.shift()).cumsum()
    idx = list(lvl.index) + [lvl.index[-1] + pd.Timedelta(days=1)]
    for _, g in states.groupby(run):
        s = g.iloc[0]
        if pd.notna(s):
            fig.add_vrect(x0=g.index[0], x1=idx[idx.index(g.index[-1]) + 1], fillcolor=STATE_COL[["chill", "normal", "hot"][int(s)]],
                          line_width=0, layer="below", row=1, col=1, exclude_empty_subplots=False)
    state_txt = p["state"].map(lambda s: ["chill", "normal", "hot"][int(s)] if pd.notna(s) else "")
    fig.add_trace(go.Scatter(x=lvl.index, y=lvl.values, name="TTF front", mode="lines", line={"color": C["ttf"], "width": 1.8},
                             customdata=state_txt.values,
                             hovertemplate="%{y:.2f} EUR/MWh · state %{customdata}<extra>TTF front</extra>"), row=1, col=1)
    d0, l0 = lvl.index[-1], float(lvl.iloc[-1])
    for h, col in ((5, C["accent"]), (20, C["jkm"])):
        t = d0 + pd.offsets.BDay(h)
        for z, (lo, hi) in (("1σ", v["cone1"][h]), ("2σ", v["cone2"][h])):
            for y, lab in ((hi, "up"), (lo, "down")):
                fig.add_trace(go.Scatter(x=[d0, t], y=[l0, y], mode="lines", showlegend=(lab == "up" and z == "1σ"),
                                         name=f"{h}-day cone", legendgroup=f"cone{h}",
                                         line={"color": col, "width": 1.2 if z == "1σ" else 0.8, "dash": None if z == "1σ" else "dot"},
                                         hovertemplate=f"{h}d {z} %{{y:.1f}} EUR/MWh<extra></extra>"), row=1, col=1)
    _axes(fig, "Settle (EUR/MWh)", "Trade date")
    _line(fig, 100 * v["rv20"].iloc[-365:], "realised 20d", C["ttf"], col=2, fmt=".0f", unit="%")
    _line(fig, 100 * v["har_hist"].iloc[-365:], "HAR forecast (next 20d)", C["accent"], col=2, dash="dash", fmt=".0f", unit="%")
    if len(v["iv"]):
        _line(fig, v["iv"].iloc[-365:], "implied ATM M1", C["jkm"], col=2, fmt=".0f", unit="%")
    _axes(fig, "Volatility (% annualised)", "Trade date", col=2)
    return _base(fig, 380)


def bars(df: pd.DataFrame, label: str, value: str, title: str, unit: str, fmt: str = ".0f") -> go.Figure:
    d = df.sort_values(value)
    fig = go.Figure(go.Bar(x=d[value], y=d[label], orientation="h", marker_color=np.where(d[value] >= 0, C["pos"], C["neg"]),
                           text=[f"{x:{fmt}}" for x in d[value]], textposition="outside",
                           hovertemplate=f"%{{x:{fmt}}} {unit}<extra>%{{y}}</extra>"))
    fig.update_xaxes(title_text=unit)
    fig.update_yaxes(title_text="Market")
    return _base(fig, 300, title, hovermode="closest")


# ---- Inflation and fixed income -----------------------------------------------------------------------------------

TENOR_COL = {"2Y": C["accent"], "10Y": C["ttf"], "30Y": C["nbp"]}


def yields_chart(yd: dict[str, pd.DataFrame], years: int = 3) -> go.Figure:
    fig = make_subplots(1, len(yd), horizontal_spacing=0.06, subplot_titles=[f"{k}: yields and policy rate" for k in yd])
    for i, (lab, df) in enumerate(yd.items(), start=1):
        d = df.loc[df.index >= df.index.max() - pd.DateOffset(years=years)]
        for c in d.columns:
            if c in TENOR_COL:
                _line(fig, d[c], c, TENOR_COL[c], col=i, unit="%", show=i == 1, group=c, width=1.4)
            else:
                s = d[c].dropna()
                fig.add_trace(go.Scatter(x=s.index, y=s.values, name="policy rate", legendgroup="policy", showlegend=i == 1,
                                         mode="lines", line={"color": INK, "dash": "dash", "width": 1.3, "shape": "hv"},
                                         hovertemplate=f"%{{y:.2f}} %<extra>{c}</extra>"), row=1, col=i)
        _axes(fig, "Yield (%)", "Date", col=i)
    return _base(fig, 360)


def curve_chart(yd: dict[str, pd.DataFrame]) -> go.Figure:
    fig = make_subplots(1, len(yd), horizontal_spacing=0.06, subplot_titles=[f"{k}: government curve" for k in yd])
    for i, (lab, df) in enumerate(yd.items(), start=1):
        y = df[[c for c in df.columns if c in TENOR_COL]].dropna(how="all")
        if y.empty:
            continue
        end = y.index[-1]
        for lag, name, col, dash in ((0, "latest", C["ttf"], None), (30, "1 month ago", C["accent"], "dash"),
                                     (365, "1 year ago", MUTED, "dot")):
            row = y.loc[:end - pd.Timedelta(days=lag)].ffill().iloc[-1]
            fig.add_trace(go.Scatter(x=list(row.index), y=row.values, name=name, legendgroup=name, showlegend=i == 1,
                                     mode="lines+markers", line={"color": col, "dash": dash, "width": 1.8}, marker={"size": 6},
                                     hovertemplate=f"%{{x}} %{{y:.2f}} %<extra>{name}</extra>"), row=1, col=i)
        _axes(fig, "Yield (%)", "Tenor", col=i)
    return _base(fig, 320, hovermode="closest")


def inflation_chart(paths: dict[str, dict[str, Any]], start: str = "2021-01-01") -> go.Figure:
    fig = make_subplots(1, len(paths), horizontal_spacing=0.06,
                        subplot_titles=[f"{k}: CPI, core and forecasts" for k in paths])
    swap_shown = False
    for i, (lab, p) in enumerate(paths.items(), start=1):
        first = i == 1
        _line(fig, p["cpi"].loc[start:], "headline CPI YoY", C["jkm"], col=i, unit="%", fmt=".1f", show=first, group="cpi")
        _line(fig, p["core"].loc[start:], "core CPI YoY", C["ttf"], col=i, unit="%", fmt=".1f", show=first, group="core")
        for j, (y, v) in enumerate(p["consensus"].items()):
            fig.add_trace(go.Scatter(x=[pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31)], y=[v, v], mode="lines+markers",
                                     name="consensus (calendar-year avg)", legendgroup="cons", showlegend=first and j == 0,
                                     line={"color": C["accent"], "width": 3}, marker={"size": 5},
                                     hovertemplate=f"{y} consensus %{{y:.1f}} %<extra></extra>"), row=1, col=i)
        sw = p["swap_1y"]
        if len(sw):
            d0, v = sw.index[-1], float(sw.iloc[-1])
            fig.add_trace(go.Scatter(x=[d0, d0 + pd.DateOffset(years=1)], y=[v, v], mode="lines",
                                     name="market: 1Y inflation swap", legendgroup="swap", showlegend=not swap_shown,
                                     line={"color": C["hh"], "width": 2, "dash": "dot"},
                                     hovertemplate="1Y swap %{y:.2f} %<extra></extra>"), row=1, col=i)
            swap_shown = True
        fig.add_hline(y=2.0, line={"color": MUTED, "width": 1, "dash": "dash"}, row=1, col=i, exclude_empty_subplots=False)
        _axes(fig, "Inflation (% YoY)", "Month", col=i)
    fig.add_annotation(text="grey dashed = 2% target", xref="paper", yref="paper", x=1, y=-0.28, showarrow=False,
                       font={"size": 10, "color": MUTED}, xanchor="right")
    return _base(fig, 380)


def implied_inflation_chart(df: pd.DataFrame, years: int = 3) -> go.Figure:
    fig = make_subplots(1, 1, subplot_titles=("Market-implied inflation",))
    d = df.loc[df.index >= df.index.max() - pd.DateOffset(years=years)]
    for j, c in enumerate(d.columns):
        _line(fig, d[c], c, PALETTE[j % len(PALETTE)], unit="%", width=1.3)
    _hline(fig, 2.0, dash="dash")
    _axes(fig, "Implied inflation (% per year)", "Date")
    return _base(fig, 340)


def consensus_revisions_chart(paths: dict[str, dict[str, Any]]) -> go.Figure:
    fig = make_subplots(1, len(paths), horizontal_spacing=0.06,
                        subplot_titles=[f"{k}: consensus CPI forecast over time" for k in paths])
    for i, (lab, p) in enumerate(paths.items(), start=1):
        for j, (y, s) in enumerate(p["consensus_hist"].items()):
            _line(fig, s, f"forecast for {y}", PALETTE[j % len(PALETTE)], col=i, unit="%", fmt=".1f", show=i == 1,
                  group=str(y), width=1.5)
        _axes(fig, "Forecast CPI YoY (%)", "Survey date", col=i)
    return _base(fig, 340)


# ---- Positioning (COT) --------------------------------------------------------------------------------------------

PRICE_UNIT = {"TTF": "EUR/MWh", "Brent": "$/bbl", "Henry Hub": "$/MMBtu"}


def cot_net_chart(frames: dict[str, pd.DataFrame], prices: dict[str, pd.Series], fund_labels: dict[str, str],
                  years: int = 5) -> go.Figure:
    """Fund net position (% of OI, bars) with the prompt price (line, right axis), one panel per market."""
    fig = make_subplots(1, len(frames), horizontal_spacing=0.09, specs=[[{"secondary_y": True}] * len(frames)],
                        subplot_titles=[f"{k}: {fund_labels[k].lower()} net vs price" for k in frames])
    for i, (mk, p) in enumerate(frames.items(), start=1):
        net = p["mm_net"].loc[p.index >= p.index.max() - pd.DateOffset(years=years)]
        fig.add_trace(go.Bar(x=net.index, y=net.values, name="fund net (% OI)", legendgroup="net", showlegend=i == 1,
                             marker_color=np.where(net.values >= 0, C["pos"], C["neg"]), marker_line_width=0,
                             hovertemplate="%{y:.1f} % of OI<extra>fund net</extra>"), row=1, col=i, secondary_y=False)
        px = prices.get(mk, pd.Series(dtype=float)).dropna()
        px = px.loc[px.index >= net.index.min()]
        fig.add_trace(go.Scatter(x=px.index, y=px.values, name="prompt price (right axis)", legendgroup="px",
                                 showlegend=i == 1, mode="lines", line={"color": INK, "width": 1.2},
                                 hovertemplate=f"%{{y:.2f}} {PRICE_UNIT[mk]}<extra>prompt</extra>"),
                      row=1, col=i, secondary_y=True)
        fig.update_yaxes(title_text="Net position (% of open interest)", row=1, col=i, secondary_y=False)
        fig.update_yaxes(title_text=f"Prompt ({PRICE_UNIT[mk]})", row=1, col=i, secondary_y=True, showgrid=False)
        fig.update_xaxes(title_text="Report date", row=1, col=i)
    fig.update_layout(bargap=0)
    return _base(fig, 380)


COT_ROLES = {"mm": "Funds (managed money / investment funds)", "pm": "Commercials (producers / commercial undertakings)",
             "sd": "Dealers (swap dealers / investment firms, credit inst.)", "or": "Other financials / other reportables",
             "nr": "Non-reportables", "eu": "EU ETS operators"}


def cot_categories_chart(frames: dict[str, pd.DataFrame], cats: dict[str, dict[str, str]], years: int = 5) -> go.Figure:
    """Net positions by trader role; one legend entry per role (toggles it in every market), market names on hover."""
    fig = make_subplots(1, len(frames), horizontal_spacing=0.06,
                        subplot_titles=[f"{k}: net positions by trader category" for k in frames])
    shown: set[str] = set()
    for i, (mk, p) in enumerate(frames.items(), start=1):
        d = p.loc[p.index >= p.index.max() - pd.DateOffset(years=years)]
        for c, lab in cats[mk].items():
            col = f"{c}_net"
            if col not in d or d[col].abs().max() <= 0.05:
                continue
            s = d[col].dropna()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=COT_ROLES[c], legendgroup=c,
                                     showlegend=c not in shown, line={"color": PALETTE[list(COT_ROLES).index(c)], "width": 1.3},
                                     hovertemplate=f"%{{y:.1f}} % OI<extra>{mk}: {lab}</extra>"), row=1, col=i)
            shown.add(c)
        _hline(fig, 0, col=i)
        _axes(fig, "Net position (% of open interest)", "Report date", col=i)
    return _base(fig, 380)


def cot_gross_chart(frames: dict[str, pd.DataFrame], fund_labels: dict[str, str], years: int = 5) -> go.Figure:
    fig = make_subplots(1, len(frames), horizontal_spacing=0.06,
                        subplot_titles=[f"{k}: {fund_labels[k].lower()} gross long and short" for k in frames])
    for i, (mk, p) in enumerate(frames.items(), start=1):
        d = p.loc[p.index >= p.index.max() - pd.DateOffset(years=years)]
        _line(fig, d["mm_long"], "gross long", C["pos"], col=i, unit="% OI", fmt=".1f", show=i == 1, group="long")
        _line(fig, d["mm_short"], "gross short", C["neg"], col=i, unit="% OI", fmt=".1f", show=i == 1, group="short")
        _axes(fig, "Position (% of open interest)", "Report date", col=i)
    return _base(fig, 340)


# ---- Liquefaction capacity ----------------------------------------------------------------------------------------

def liquefaction_timeline_chart(by_country: pd.DataFrame, total_ann: pd.Series, total_pre: pd.Series, today: pd.Timestamp,
                                top: int = 8, nameplate: pd.Series | None = None) -> go.Figure:
    """AVAILABLE capacity by country (S&P estimated starts, route disruptions applied; stacked), with the nameplate total,
    the announced-date nameplate total and the total including pre-FID projects."""
    fig = make_subplots(1, 1, subplot_titles=("Global liquefaction capacity available to the market: operating + firm pipeline "
                                              "(S&P estimated start dates)",))
    order = by_country.max().sort_values(ascending=False).index  # by peak, so a disrupted exporter keeps its own band
    keep = list(order[:top])
    data = by_country[keep].copy()
    data["Other"] = by_country.drop(columns=keep).sum(axis=1)
    for j, c in enumerate(data.columns):
        fig.add_trace(go.Scatter(x=data.index, y=data[c], name=c, stackgroup="cap", mode="lines",
                                 line={"width": 0.5, "color": PALETTE[j % len(PALETTE)]},
                                 hovertemplate=f"%{{y:.1f}} mtpa<extra>{c}</extra>"))
    if nameplate is not None:
        _line(fig, nameplate, "nameplate total (no disruption)", C["neg"], dash="dash", unit="mtpa", fmt=".1f", width=1.6)
    _line(fig, total_ann, "nameplate, operator-announced dates", INK, dash="dash", unit="mtpa", fmt=".1f", width=1.4)
    _line(fig, total_pre, "nameplate incl. pre-FID (Proposed)", C["accent"], dash="dot", unit="mtpa", fmt=".1f", width=1.6)
    fig.add_vline(x=today, line={"color": MUTED, "width": 1, "dash": "dash"})
    _axes(fig, "Available capacity (mtpa); lines: nameplate", "Month")
    return _base(fig, 440)


def liquefaction_additions_chart(adds: pd.DataFrame) -> go.Figure:
    fig = make_subplots(1, 1, subplot_titles=("Capacity starting each year",))
    x = adds["year"]
    fig.add_trace(go.Bar(x=x, y=adds["firm_est"], name="firm, S&P estimated date", marker_color=C["ttf"],
                         hovertemplate="%{y:.1f} mtpa<extra>firm (S&P)</extra>"))
    fig.add_trace(go.Bar(x=x, y=adds["firm_ann"], name="firm, announced date", marker_color="rgba(11,83,148,0.35)",
                         hovertemplate="%{y:.1f} mtpa<extra>firm (announced)</extra>"))
    fig.add_trace(go.Bar(x=x, y=adds["pre_fid"], name="pre-FID (Proposed), S&P date", marker_color=C["accent"],
                         hovertemplate="%{y:.1f} mtpa<extra>pre-FID</extra>"))
    fig.update_layout(barmode="group")
    _axes(fig, "Capacity starting (mtpa)", "Year")
    return _base(fig, 360, hovermode="x")


def liquefaction_country_chart(tab: pd.DataFrame) -> go.Figure:
    t = tab.loc[~tab["country"].str.startswith(("Other", "World"))].sort_values("operating_2030")
    fig = make_subplots(1, 1, subplot_titles=("By country: operating now and firm additions to end-2030",))
    avail = t["available"].fillna(t["operating"]) if "available" in t else t["operating"]
    fig.add_trace(go.Bar(y=t["country"], x=avail, orientation="h", name="available now", marker_color=C["ttf"],
                         hovertemplate="%{x:.1f} mtpa<extra>available now</extra>"))
    fig.add_trace(go.Bar(y=t["country"], x=t["operating"] - avail, orientation="h", name="nameplate cut off (route disruption)",
                         marker_color=C["neg"], hovertemplate="%{x:.1f} mtpa<extra>cut off</extra>"))
    fig.add_trace(go.Bar(y=t["country"], x=t["operating_2030"] - t["operating"], orientation="h",
                         name="firm additions to end-2030", marker_color=C["pos"],
                         hovertemplate="+%{x:.1f} mtpa<extra>firm adds to 2030</extra>"))
    fig.update_layout(barmode="stack")
    _axes(fig, "Country", "Nameplate capacity (mtpa)")
    fig = _base(fig, 30 * len(t) + 140, hovermode="y unified")
    fig.update_layout(legend={"orientation": "h", "y": -40 / fig.layout.height - 0.04, "yanchor": "top", "x": 0.0},
                      margin={"b": 90})
    return fig


# ---- Options activity ---------------------------------------------------------------------------------------------

def options_volume_chart(frames: dict[str, pd.DataFrame], days: int = 365) -> go.Figure:
    """Daily call and put volume (stacked bars) with the 20-day average of calls + puts, per market."""
    fig = make_subplots(1, len(frames), horizontal_spacing=0.07,
                        subplot_titles=[f"{k}: options volume, calls + puts (1y)" for k in frames])
    for i, (mk, df) in enumerate(frames.items(), start=1):
        d = df.loc[df.index >= df.index.max() - pd.Timedelta(days=days)]
        first = i == 1
        fig.add_trace(go.Bar(x=d.index, y=d["calls"], name="calls", legendgroup="calls", showlegend=first,
                             marker_color=C["pos"], marker_line_width=0, hovertemplate="%{y:,.0f} lots<extra>calls</extra>"),
                      row=1, col=i)
        fig.add_trace(go.Bar(x=d.index, y=d["puts"], name="puts", legendgroup="puts", showlegend=first,
                             marker_color=C["neg"], marker_line_width=0, hovertemplate="%{y:,.0f} lots<extra>puts</extra>"),
                      row=1, col=i)
        _line(fig, df["total"].rolling(20, min_periods=15).mean().loc[d.index], "calls + puts, 20-day average", INK,
              col=i, unit="lots", fmt=",.0f", show=first, group="avg", width=1.6)
        _axes(fig, "Volume (lots per day)", "Trade date", col=i)
    fig.update_layout(barmode="stack", bargap=0)
    return _base(fig, 380)


def options_ratio_chart(frames: dict[str, pd.DataFrame], years: int = 3) -> go.Figure:
    """Put/call ratios: 20-day volume ratio and open-interest ratio, per market."""
    fig = make_subplots(1, len(frames), horizontal_spacing=0.07,
                        subplot_titles=[f"{k}: put/call ratio" for k in frames])
    for i, (mk, df) in enumerate(frames.items(), start=1):
        d = df.loc[df.index >= df.index.max() - pd.DateOffset(years=years)]
        pc = d["puts"].rolling(20, min_periods=15).sum() / d["calls"].rolling(20, min_periods=15).sum()
        _line(fig, pc, "volume, 20-day", C["accent"], col=i, unit="", fmt=".2f", show=i == 1, group="pcv")
        _line(fig, d["put_oi"] / d["call_oi"], "open interest", C["ttf"], col=i, unit="", fmt=".2f", show=i == 1, group="pcoi")
        _hline(fig, 1.0, col=i, dash="dash")
        _axes(fig, "Puts / calls (ratio)", "Trade date", col=i)
    return _base(fig, 340)


MOC_COLORS = ["#0b5394", "#e67e22", "#27ae60", "#c0392b", "#8e44ad", "#16a085", "#d4ac0d", "#2c3e50", "#e84393", "#6c5ce7",
              "#00897b", "#a0522d"]


def moc_history_chart(cum: pd.DataFrame, lots_per_cargo: float, sessions: int) -> go.Figure:
    """Cumulative net lots per counterparty over the window; right axis in cargo equivalents."""
    fig = go.Figure()
    x = list(cum.columns)
    for i, (name, row) in enumerate(cum.iterrows()):
        other = name == "OTHER"
        fig.add_trace(go.Scatter(
            x=x, y=row.values, name=str(name), mode="lines" if other else "lines+markers",
            line={"color": "#9aa0a6" if other else MOC_COLORS[i % len(MOC_COLORS)], "width": 1.4 if other else 1.7,
                  "dash": "dot" if other else None}, marker={"size": 4},
            customdata=row.values / lots_per_cargo,
            hovertemplate="%{y:,.0f} lots (%{customdata:.1f} cargoes)<extra>" + str(name) + "</extra>"))
    lo, hi = float(np.nanmin(cum.values)), float(np.nanmax(cum.values))
    pad = 0.06 * max(hi - lo, 1.0)
    rng = [min(lo, 0) - pad, max(hi, 0) + pad]
    _hline(fig, 0.0)
    fig.update_layout(yaxis={"title": "Cumulative net lots (+bought / −sold)", "range": rng},
                      yaxis2={"title": "Cargo equivalents", "overlaying": "y", "side": "right", "showgrid": False,
                              "range": [r / lots_per_cargo for r in rng], "title_font": {"size": 10}},
                      xaxis_title="MOC session")
    fig.add_trace(go.Scatter(x=[x[0]], y=[0], yaxis="y2", showlegend=False, hoverinfo="skip", marker={"opacity": 0}))
    _base(fig, 460, f"Platts JKM MOC: cumulative net position by counterparty, JKM outrights ({sessions} sessions, "
                    f"{pd.Timestamp(x[0]):%d %b} – {pd.Timestamp(x[-1]):%d %b %Y})")
    fig.update_layout(legend={"orientation": "v", "y": 0.5, "x": 1.08, "yanchor": "middle", "title": {"text": "Counterparty"}},
                      margin={"r": 170}, hovermode="x unified")
    return fig


def moc_heatmap_chart(heat: pd.DataFrame) -> go.Figure:
    """Counterparty x session net lots, blue = net bought, red = net sold; window total printed on the right."""
    lim = max(float(np.abs(heat.values).max()), 1.0)
    days = [pd.Timestamp(c).strftime("%d-%b") for c in heat.columns]
    names = [str(n) for n in heat.index]
    txt = [[f"{v:,.0f}" if v else "" for v in row] for row in heat.values]
    fig = go.Figure(go.Heatmap(
        z=heat.values, x=days, y=names, text=txt, texttemplate="%{text}", textfont={"size": 10},
        colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim, xgap=1, ygap=1,
        colorbar={"title": {"text": "Net lots<br>per session", "font": {"size": 10}}, "x": 1.1, "len": 0.85},
        hovertemplate="%{y}, %{x}: %{z:+,.0f} lots<extra></extra>"))
    for name, v in heat.sum(axis=1).items():
        fig.add_annotation(x=1.0, xref="paper", xanchor="left", y=str(name), yref="y", showarrow=False, text=f"  {v:+,.0f}",
                           font={"size": 11, "color": C["pos"] if v > 0 else C["neg"] if v < 0 else MUTED})
    _base(fig, int(26 * len(heat) + 150), f"Platts JKM MOC: net lots by counterparty, last {heat.shape[1]} sessions (right: window total)",
          hovermode="closest")
    fig.update_layout(margin={"r": 120})
    fig.update_xaxes(showgrid=False, title_text="MOC session")
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


# ---- Power mix generation (D-080) --------------------------------------------------------------------------------

FUEL_COL = {"Lignite": "#8d6e63", "Hard coal": "#4d4d4d", "Coal": "#4d4d4d", "Gas": "#e67e22", "Oil": "#7f8c8d",
            "Nuclear": "#8e44ad", "Biomass": "#6d8b3a", "Biomass, hydro, other RES": "#6d8b3a", "Hydro": "#2e86c1",
            "Pumped storage": "#85c1e9", "Wind": "#16a085", "Solar": "#d4ac0d", "Other conventional": "#b0b7bf"}
MKT_COL = {"DE": C["ttf"], "FR": C["jkm"]}


def power_prices_chart(da_hist: pd.DataFrame, fwd_hist: dict[str, dict[str, pd.Series]], days: int = 365) -> go.Figure:
    fig = make_subplots(1, 2, horizontal_spacing=0.08,
                        subplot_titles=("Day-ahead base, daily (EPEX)", "EEX base forwards: rolling M+1, Q+1, Cal+1"))
    for lab, col in (("DE base", C["ttf"]), ("FR base", C["jkm"])):
        if lab in da_hist:
            _line(fig, da_hist[lab].iloc[-days:], lab, col, unit="EUR/MWh", width=1.2, fmt=".1f")
    _axes(fig, "Price (EUR/MWh)", "Delivery day")
    for prod, col in (("de_base", C["ttf"]), ("fr_base", C["jkm"])):
        for slot, dash in (("M+1", "dot"), ("Q+1", "dash"), ("Cal+1", None)):
            s = (fwd_hist.get(prod) or {}).get(slot, pd.Series(dtype=float))
            if len(s):
                _line(fig, s.iloc[-days:], f"{prod[:2].upper()} {slot}", col, col=2, dash=dash, unit="EUR/MWh", fmt=".2f",
                      width=1.6 if slot == "Cal+1" else 1.1)
    _axes(fig, "Settle (EUR/MWh)", "Trade date", col=2)
    fig.add_annotation(text="rolling series jump at contract rolls; changes in the tables are on fixed contracts", xref="paper",
                       yref="paper", x=1, y=-0.3, showarrow=False, font={"size": 10, "color": MUTED}, xanchor="right")
    return _base(fig, 360)


def power_curve_chart(curves: dict[str, dict[str, pd.Series]]) -> go.Figure:
    """Forward curves by delivery period: months as points, quarters and years as horizontal bars over their period."""
    fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=("DE base forward curve (EEX)", "FR base forward curve (EEX)"))
    for i, prod in enumerate(("de_base", "fr_base"), start=1):
        for j, (lab, s) in enumerate((curves.get(prod) or {}).items()):
            dash, w = [(None, 2.0), ("dash", 1.2), ("dot", 1.2)][min(j, 2)]
            col = MKT_COL[prod[:2].upper()] if j == 0 else [C["accent"], MUTED][min(j - 1, 1)]
            m = s.xs("M", level="tenor") if "M" in s.index.get_level_values("tenor") else pd.Series(dtype=float)
            if len(m):
                x = m.index.get_level_values("delivery_start")
                fig.add_trace(go.Scatter(x=x, y=m.values, mode="lines+markers", name=f"months, {lab}", legendgroup=lab,
                                         showlegend=i == 1, line={"color": col, "dash": dash, "width": w}, marker={"size": 4},
                                         hovertemplate="%{x|%b-%y}: %{y:.2f} EUR/MWh<extra>month " + lab + "</extra>"), row=1, col=i)
            if j == 0:
                for ten, op in (("Q", 0.9), ("Y", 0.9)):
                    if ten not in s.index.get_level_values("tenor"):
                        continue
                    for (a, z), v in s.xs(ten, level="tenor").items():
                        name = (f"Q{pd.Timestamp(a).quarter}-{pd.Timestamp(a):%y}" if ten == "Q" else f"Cal-{pd.Timestamp(a):%y}")
                        fig.add_trace(go.Scatter(x=[a, pd.Timestamp(z) - pd.Timedelta(days=1)], y=[v, v], mode="lines",
                                                 line={"color": C["brent"] if ten == "Y" else C["nbp"], "width": 3 if ten == "Y" else 2},
                                                 opacity=op, name="quarters" if ten == "Q" else "calendar years",
                                                 legendgroup=ten, showlegend=i == 1 and (a == s.xs(ten, level="tenor").index[0][0]),
                                                 hovertemplate=f"{name}: %{{y:.2f}} EUR/MWh<extra></extra>"), row=1, col=i)
        _axes(fig, "Settle (EUR/MWh)" if i == 1 else "EUR/MWh", "Delivery period", col=i)
    return _base(fig, 360, hovermode="closest")


def attribution_chart(attr: dict[str, dict[str, Any]]) -> go.Figure:
    keys = [c for c in ("DE", "FR") if attr.get(c)]
    fig = make_subplots(1, max(len(keys), 1), horizontal_spacing=0.1,
                        subplot_titles=[f"{c} day-ahead base: {attr[c]['prev_day']:%a %d} → {attr[c]['day']:%a %d %b}" for c in keys])
    for i, c in enumerate(keys, start=1):
        a = attr[c]
        t = a["table"].dropna(subset=["contribution"])
        t = t.loc[t["contribution"].abs() > 1e-9]
        x = [f"{c} {a['prev_day']:%d %b}"] + [d.split(" (")[0] for d in t["driver"]] + [f"{c} {a['day']:%d %b}"]
        y = [a["price_prev"]] + t["contribution"].tolist() + [a["price"]]
        fig.add_trace(go.Waterfall(x=x, y=y, measure=["absolute"] + ["relative"] * len(t) + ["total"], showlegend=False,
                                   increasing={"marker": {"color": C["neg"]}}, decreasing={"marker": {"color": C["pos"]}},
                                   totals={"marker": {"color": MKT_COL[c]}}, connector={"line": {"color": GRID}},
                                   text=[f"{v:.1f}" if k in (0, len(y) - 1) else f"{v:+.1f}" for k, v in enumerate(y)],
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="%{x}: %{y:.1f} EUR/MWh<extra></extra>"), row=1, col=i)
        run = np.cumsum([a["price_prev"], *t["contribution"].tolist()])
        hi, lo = max(float(run.max()), a["price"]), min(float(run.min()), a["price"], 0.0)
        fig.update_yaxes(range=[lo * 1.15, hi * 1.18], row=1, col=i)
        _axes(fig, "EUR/MWh", "", col=i)
    fig.update_xaxes(tickangle=-20)
    return _base(fig, 380, hovermode="closest")


def hourly_profile_chart(h: dict[str, Any]) -> go.Figure:
    prof = h.get("profiles") or {}
    keys = list(prof)
    fig = make_subplots(1, max(len(keys), 1), horizontal_spacing=0.08,
                        subplot_titles=[f"{c} day-ahead, hourly (SMARD)" for c in keys])
    for i, c in enumerate(keys, start=1):
        for j, (lab, s) in enumerate(prof[c]["curves"].items()):
            col, dash, w = [(MKT_COL[c], None, 2.2), (C["accent"], "dash", 1.3), (MUTED, "dot", 1.3)][min(j, 2)]
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=f"{c} {lab}", line={"color": col, "dash": dash, "width": w},
                                     line_shape="hv", hovertemplate="%{x:.0f}:00  %{y:.1f} EUR/MWh<extra>" + f"{c} {lab}</extra>"),
                          row=1, col=i)
        _hline(fig, 0, col=i)
        _axes(fig, "Price (EUR/MWh)" if i == 1 else "EUR/MWh", "Hour of delivery (local time)", col=i)
        fig.update_xaxes(dtick=3, range=[0, 24], col=i)
    return _base(fig, 340, hovermode="x unified")


def hourly_mix_chart(h: dict[str, Any]) -> go.Figure:
    mix, price, load = h.get("mix", pd.DataFrame()), h.get("price", pd.Series(dtype=float)), h.get("load", pd.Series(dtype=float))
    fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                        subplot_titles=("German generation by fuel, hourly (SMARD)", "German day-ahead price, hourly"))
    for col in mix.columns:
        fig.add_trace(go.Scatter(x=mix.index, y=mix[col], name=col, stackgroup="g", mode="lines",
                                 line={"width": 0.4, "color": FUEL_COL.get(col, MUTED)},
                                 hovertemplate=f"%{{y:.1f}} GW<extra>{col}</extra>"), row=1, col=1)
    if len(load):
        fig.add_trace(go.Scatter(x=load.index, y=load.values, name="load", mode="lines", line={"color": INK, "width": 1.4, "dash": "dot"},
                                 hovertemplate="%{y:.1f} GW<extra>load</extra>"), row=1, col=1)
    if len(price):
        fig.add_trace(go.Scatter(x=price.index, y=price.values, name="DE day-ahead", mode="lines", line={"color": C["ttf"], "width": 1.4},
                                 line_shape="hv", hovertemplate="%{y:.1f} EUR/MWh<extra>DE day-ahead</extra>"), row=2, col=1)
        _hline(fig, 0, row=2)
    fig.update_yaxes(title_text="Output (GW)", row=1, col=1)
    fig.update_yaxes(title_text="EUR/MWh", row=2, col=1)
    fig.update_xaxes(title_text="Hour (local time)", row=2, col=1)
    return _base(fig, 520)


def renewables_chart(ren: dict[str, Any]) -> go.Figure:
    ser = ren.get("series") or {}
    names = list(ser)
    rows = int(np.ceil(len(names) / 2)) or 1
    fig = make_subplots(rows, 2, horizontal_spacing=0.07, vertical_spacing=0.16,
                        subplot_titles=[f"{n}: realised, EFOR forecast and {len(ren.get('years', []))}y normal" for n in names])
    for i, n in enumerate(names):
        r, c = i // 2 + 1, i % 2 + 1
        s = ser[n]
        first = i == 0
        fig.add_trace(go.Scatter(x=s["hi"].index, y=s["hi"].values, mode="lines", line={"width": 0}, showlegend=False,
                                 legendgroup="band", hovertemplate="normal max %{y:.1f} GW<extra></extra>"), row=r, col=c)
        fig.add_trace(go.Scatter(x=s["lo"].index, y=s["lo"].values, mode="lines", line={"width": 0}, fill="tonexty",
                                 fillcolor=C["band"], name="normal range (min–max year)", legendgroup="band", showlegend=first,
                                 hovertemplate="normal min %{y:.1f} GW<extra></extra>"), row=r, col=c)
        _line(fig, s["normal"], "normal (mean)", MUTED, r, c, dash="dash", unit="GW", fmt=".1f", width=1.1, show=first, group="norm")
        _line(fig, s["realised"], "realised (daily mean)", INK, r, c, unit="GW", fmt=".1f", width=1.4, show=first, group="real")
        _line(fig, s["fc"], "EFOR latest run", C["ttf"], r, c, unit="GW", fmt=".1f", width=2.0, show=first, group="fc")
        _line(fig, s["prev"], "EFOR previous run", C["accent"], r, c, dash="dot", unit="GW", fmt=".1f", width=1.2, show=first, group="prev")
        _axes(fig, "Daily mean output (GW)", "Day", r, c)
    return _base(fig, 330 * rows + 40)


def capacity_chart(ren: dict[str, Any]) -> go.Figure:
    ser = ren.get("series") or {}
    fig = make_subplots(1, 2, horizontal_spacing=0.08, subplot_titles=("Germany: installed capacity", "France: installed capacity"))
    for n, s in ser.items():
        i = 1 if n.startswith("DE") else 2
        col = FUEL_COL["Wind"] if "wind" in n else FUEL_COL["Solar"]
        pts = s["points"]
        fig.add_trace(go.Scatter(x=pts.index, y=pts.values, name=f"{n} (year-end)", mode="lines+markers", line={"color": col, "width": 2},
                                 marker={"size": 6}, hovertemplate="end-%{x|%Y}: %{y:.1f} GW<extra>" + n + "</extra>"), row=1, col=i)
        cap = s["cap"]
        ext = cap.loc[cap.index >= pts.index[-1]].iloc[::30]
        if len(ext):
            fig.add_trace(go.Scatter(x=ext.index, y=ext.values, name=f"{n} extrapolated", mode="lines",
                                     line={"color": col, "width": 1.5, "dash": "dash"},
                                     hovertemplate="%{x|%b %Y}: %{y:.1f} GW<extra>" + n + " extrapolated</extra>"), row=1, col=i)
        _axes(fig, "Installed capacity (GW)" if i == 1 else "GW", "Date", col=i)
    return _base(fig, 340)


def nuclear_chart(n: dict[str, Any]) -> go.Figure:
    fig = make_subplots(1, 2, column_widths=[0.62, 0.38], horizontal_spacing=0.08,
                        subplot_titles=("French nuclear: output, available capacity and REMIT plan",
                                        "Available capacity by month: plan vs last year"))
    ly = n["output_ly"]
    if len(ly):  # drawn first so it sits behind
        sh = ly.copy()
        sh.index = sh.index + pd.DateOffset(years=1)
        sh = sh.loc[sh.index >= n["output"].index.min() if len(n["output"]) else sh.index]
        _line(fig, sh.rolling(7, min_periods=3).mean(), "output a year earlier (7d avg)", "#c3c9cf", unit="GW", fmt=".1f", width=1.0)
    _line(fig, n["output"], "output (RTE, daily mean)", "#4d4d4d", unit="GW", fmt=".1f", width=1.2)
    _line(fig, n["avail_real"], "available, realised (cap − REMIT)", C["nbp"], unit="GW", fmt=".1f", width=1.4)
    _line(fig, n["avail_plan"], f"available, plan {n['issue']:%d %b}", "#2a78d6", unit="GW", fmt=".1f", width=2.2)
    if len(n["avail_plan_wk"]):
        _line(fig, n["avail_plan_wk"], f"plan {n['issue_wk']:%d %b}", C["accent"], dash="dot", unit="GW", fmt=".1f", width=1.4)
    _hline(fig, n["cap"], color=C["neg"], dash="dot")
    _axes(fig, "GW", "Day")
    m = n["monthly"]
    for col, lab, colr in (("avail_plan", "plan, latest", C["ttf"]), ("avail_plan_wk", "plan, a week earlier", C["accent"]),
                           ("avail_ly", "realised a year earlier", C["ly"])):
        fig.add_trace(go.Bar(x=m["month"], y=m[col], name=lab, marker_color=colr,
                             hovertemplate="%{x}: %{y:.1f} GW<extra>" + lab + "</extra>"), row=1, col=2)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    _axes(fig, "Available (GW)", "Month", col=2)
    return _base(fig, 380)


def thermal_chart(th: dict[str, Any]) -> go.Figure:
    fr = th.get("frames") or {}
    keys = [c for c in ("de", "fr") if c in fr]
    titles = {"de": "Germany: thermal unavailability (REMIT)", "fr": "France: non-nuclear unavailability (REMIT)"}
    fig = make_subplots(1, max(len(keys), 1), horizontal_spacing=0.08, subplot_titles=[titles[k] for k in keys])
    labels = {"lignite": "Lignite", "hard_coal": "Hard coal", "gas": "Gas", "oil": "Oil", "coal": "Coal", "hydro": "Hydro"}
    for i, k in enumerate(keys, start=1):
        real, pl = fr[k]["real"], fr[k]["plan"]
        cols = [c for c in real.columns.union(pl.columns) if c != "nuclear"]
        both = pd.concat([real, pl]).sort_index()
        both = both.loc[~both.index.duplicated(keep="last")]
        for c in cols:
            if c not in both:
                continue
            lab = labels.get(c, c)
            fig.add_trace(go.Scatter(x=both.index, y=both[c], name=lab, stackgroup=f"s{i}", mode="lines",
                                     line={"width": 0.5, "color": FUEL_COL.get(lab, MUTED)}, legendgroup=lab,
                                     hovertemplate=f"%{{y:.2f}} GW<extra>{lab}</extra>"), row=1, col=i)
        if len(pl):
            fig.add_vline(x=pl.index[0], line={"color": INK, "width": 1, "dash": "dot"}, row=1, col=i)
        _axes(fig, "Unavailable (GW)" if i == 1 else "GW", "Day (dotted line: today; plan after it)", col=i)
    seen = set()
    for t in fig.data:  # one legend entry per fuel
        t.showlegend = t.name not in seen
        seen.add(t.name)
    return _base(fig, 360)


def mix_chart(mix: dict[str, Any]) -> go.Figure:
    ser = mix.get("series") or {}
    keys = [c for c in ("de", "fr") if c in ser]
    fig = make_subplots(1, max(len(keys), 1), horizontal_spacing=0.07,
                        subplot_titles=[f"{'Germany' if k == 'de' else 'France'}: generation by fuel, daily mean" for k in keys])
    seen = set()
    for i, k in enumerate(keys, start=1):
        g, load = ser[k]["gen"], ser[k]["load"]
        for col in g.columns:
            fig.add_trace(go.Scatter(x=g.index, y=g[col], name=col, stackgroup=f"m{i}", mode="lines", legendgroup=col,
                                     showlegend=col not in seen, line={"width": 0.4, "color": FUEL_COL.get(col, MUTED)},
                                     hovertemplate=f"%{{y:.1f}} GW<extra>{col}</extra>"), row=1, col=i)
            seen.add(col)
        if load.notna().any():
            fig.add_trace(go.Scatter(x=load.index, y=load.values, name="load", mode="lines", legendgroup="load",
                                     showlegend="load" not in seen, line={"color": INK, "width": 1.4, "dash": "dot"},
                                     hovertemplate="%{y:.1f} GW<extra>load</extra>"), row=1, col=i)
            seen.add("load")
        _axes(fig, "Daily mean output (GW)" if i == 1 else "GW", "Day", col=i)
    return _base(fig, 380)
