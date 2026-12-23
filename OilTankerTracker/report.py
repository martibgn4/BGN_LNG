"""Daily HTML report, laid out for a trader: headline first, detail folded away.

Order: headline tiles and today's read -> prices -> arbitrage -> crude flows by
grade -> fixtures -> fleet -> map -> notes. Charts are Plotly, served from
``plotly.min.js`` next to the report (``write_assets``) with the CDN as fallback.

Report tables leave out ships under ``REPORT_MIN_DWT`` (coastal/bunker sized)
and ships AIS has not heard from in ``STALE_DAYS`` (shown as a count only).
Colours are the dark steps of the dataviz reference palette; up/down cells
carry a sign and an arrow, so colour never carries the meaning alone.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from OilTankerTracker import config as C

# --- Palette (dataviz reference palette, dark mode) -----------------------------------

PAGE, SURFACE, INK, INK2 = "#0b0b0b", "#191919", "#efefef", "#9c9c9c"
GRID, AXIS, BORDER = "#303030", "#474747", "rgba(255,255,255,0.10)"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
UP, DOWN = "#53c556", "#eb6263"
MUTED_MARK = "#5a5a5a"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

SHORT_TYPE = {"Crude Oil Tanker": "Crude", "Oil Products Tanker": "Products",
              "Chemical/Oil Products Tanker": "Chem/Products"}
# Fixed slot per product (identity), in palette order.
PRODUCT_COLORS = {"Crude/Condensates": SERIES[0], "Dirty Petroleum Products": SERIES[1],
                  "Clean Petroleum Products": SERIES[2]}
MINUS = "−"


# --- Small HTML pieces -----------------------------------------------------------------

def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def fmt_num(v, dp: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return ""
    s = f"{v:+,.{dp}f}" if signed else f"{v:,.{dp}f}"
    return s.replace("-", MINUS)


def ordinal(n) -> str:
    n = int(round(n))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def delta_html(v, dp: int = 2, unit: str = "") -> str:
    """Signed change with an arrow; green up, red down, grey flat."""
    if v is None or pd.isna(v):
        return '<span class="flat">n/a</span>'
    if round(v, dp) == 0:
        return f'<span class="flat">{fmt_num(0.0, dp)}{unit}</span>'
    cls, arrow = ("up", "▲") if v > 0 else ("down", "▼")
    return f'<span class="{cls}">{arrow} {fmt_num(v, dp, signed=True)}{unit}</span>'


def pct_bar(v) -> str:
    """Where a value sits in its last year: a small bar plus the percentile."""
    if v is None or pd.isna(v):
        return ""
    return f'<span class="pbar" title="{ordinal(v)} percentile of the last year"><i style="width:{v:.0f}%"></i></span> {v:.0f}'


def table(df: pd.DataFrame | None, dp=1, signed=(), pct=(), ints=(), dates=(), dp_cols=None,
          highlight=None, max_rows: int | None = None) -> str:
    """Render a frame as a compact table.

    dp: default decimals for floats; dp_cols: {col: decimals}; signed: change columns
    (arrow + colour); pct: percentile columns (bar); ints: integer columns; dates:
    columns shown as dd-Mon; highlight: {col: (op, threshold)} marks cells that pass.
    A first cell "Total" makes the row a total row."""
    if df is None or len(df) == 0:
        return '<p class="muted">None.</p>'
    df = df.copy()
    if max_rows:
        df = df.head(max_rows)
    dp_cols = dp_cols or {}
    highlight = highlight or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for _, row in df.iterrows():
        tds = []
        for c in df.columns:
            v = row[c]
            cls = []
            if c in signed:
                txt = delta_html(v, dp_cols.get(c, dp))
            elif c in pct:
                txt = pct_bar(v)
            elif c in dates or isinstance(v, pd.Timestamp):
                txt = "" if pd.isna(v) else pd.Timestamp(v).strftime("%d-%b")
            elif c in ints and not pd.isna(v):
                txt = f"{int(v):,}"
            elif isinstance(v, (float, np.floating)):
                txt = fmt_num(v, dp_cols.get(c, dp))
            elif isinstance(v, (int, np.integer)):
                txt = f"{v:,}"
            else:
                txt = "" if v is None or (not isinstance(v, str) and pd.isna(v)) else esc(v)
            if c in highlight and not pd.isna(v) and isinstance(v, (int, float, np.number)):
                op, thr = highlight[c]
                if (op == "<" and v < thr) or (op == ">" and v > thr):
                    cls.append("hl")
            if not isinstance(v, str) and c not in signed and c not in pct:
                cls.append("num")
            if isinstance(v, str) and c == df.columns[0]:
                cls.append("lbl")
            tds.append(f'<td class="{" ".join(cls)}">{txt}</td>' if cls else f"<td>{txt}</td>")
        first = row[df.columns[0]]
        rcls = ' class="total"' if isinstance(first, str) and first.startswith("Total") else ""
        body.append(f"<tr{rcls}>{''.join(tds)}</tr>")
    return f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def details(summary: str, inner: str, open_: bool = False) -> str:
    return f'<details{" open" if open_ else ""}><summary>{summary}</summary><div class="det">{inner}</div></details>'


def card(title: str, body: str, note: str = "", wide: bool = False) -> str:
    n = f'<p class="note">{note}</p>' if note else ""
    return f'<div class="card{" wide" if wide else ""}"><h3>{title}</h3>{n}{body}</div>'


def tile(label: str, value: str, delta: str = "", sub: str = "") -> str:
    return (f'<div class="tile"><div class="tl">{esc(label)}</div><div class="tv">{value}</div>'
            f'<div class="td">{delta}</div><div class="ts">{sub}</div></div>')


# --- Charts ------------------------------------------------------------------------------

def _layout(fig: go.Figure, height: int = 300, ytitle: str = "", legend: bool = True) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(family=FONT, color=INK2, size=11), margin=dict(l=48, r=90, t=10, b=30),
        hoverlabel=dict(bgcolor="#262626", bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        showlegend=legend, legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK2)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickcolor=AXIS, ticks="outside", ticklen=3)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, title=dict(text=ytitle, font=dict(size=11)))
    return fig


def _html(fig: go.Figure) -> str:
    return fig.to_html(include_plotlyjs=False, full_html=False,
                       config={"displaylogo": False, "responsive": True,
                               "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def _lines(series: dict[str, pd.Series], height=280, ytitle="$/bbl", zero=False) -> str:
    """Line chart, one axis, crosshair hover, each line named at its end."""
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        s = s.dropna()
        if s.empty:
            continue
        col = SERIES[i % len(SERIES)]
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines",
                                 line=dict(color=col, width=2),
                                 hovertemplate=f"{esc(name)}: %{{y:.2f}}<extra></extra>"))
        fig.add_annotation(x=s.index[-1], y=s.iloc[-1], text=f"{s.iloc[-1]:.2f}", showarrow=False,
                           xanchor="left", xshift=6, font=dict(color=INK, size=11))
    if zero:
        fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    _layout(fig, height, ytitle, legend=len(series) > 1)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(showspikes=True, spikecolor=AXIS, spikethickness=1, spikedash="solid")
    return _html(fig)


def _hbars(labels, values, highlight=None, height=None, unit="", dp=1, hover_extra=None, signed=False) -> str:
    """Horizontal ranked bars, one colour (slot 1); ``highlight`` labels in slot 2,
    the rest muted when a highlight is given. Values labelled at the bar end."""
    labels, values = list(labels), list(values)
    if highlight:
        colors = [SERIES[1] if lab in highlight else MUTED_MARK for lab in labels]
    else:
        colors = [SERIES[0]] * len(labels)
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h", marker=dict(color=colors, line=dict(color=SURFACE, width=2)),
        text=[fmt_num(v, dp, signed=signed) + unit for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=11),
        customdata=hover_extra, hovertemplate="%{y}: %{x:.2f}" + ("<br>%{customdata}" if hover_extra else "")
        + "<extra></extra>"))
    _layout(fig, height or max(160, 24 * len(labels) + 40), legend=False)
    fig.update_yaxes(autorange="reversed", gridcolor=SURFACE, tickfont=dict(color=INK))
    lo, hi = min(min(values), 0), max(max(values), 0)
    pad = 0.18 * (hi - lo or 1)  # room for the value labels at both ends
    fig.update_xaxes(gridcolor=GRID, showgrid=True, zeroline=True, zerolinecolor=AXIS, zerolinewidth=1,
                     range=[lo - (pad if lo < 0 else 0), hi + pad])
    fig.update_layout(margin=dict(l=10, r=60, t=10, b=30))
    return _html(fig)


def fleet_map(snap: pd.DataFrame) -> str:
    s = snap[(snap["dwt"] >= C.REPORT_MIN_DWT) & ~snap["stale"]]
    fig = go.Figure()
    ballast = s[~s["laden"]]
    fig.add_trace(go.Scattergeo(lat=ballast["lat"], lon=ballast["lon"], mode="markers",
                                marker=dict(size=3, color=MUTED_MARK), name=f"Ballast ({len(ballast):,})",
                                text=ballast["name"], hoverinfo="text"))
    laden = s[s["laden"]]
    for prod, g in laden.groupby(laden["cargo_product"].fillna("Laden, product not reported")):
        hover = (g["name"].fillna("") + " · " + g["vessel_class"].fillna("") + "<br>"
                 + g["depart_port_name"].fillna("?") + " → " + g["dest"].fillna("?") + "<br>"
                 + (g["cargo_t"] / 1e3).round(0).astype("Int64").astype(str) + " kt")
        fig.add_trace(go.Scattergeo(lat=g["lat"], lon=g["lon"], mode="markers",
                                    marker=dict(size=4, color=PRODUCT_COLORS.get(prod, SERIES[6]),
                                                line=dict(color=SURFACE, width=0.5)),
                                    name=f"{prod} ({len(g):,})", text=hover, hoverinfo="text"))
    fig.update_geos(showland=True, landcolor="#232323", showocean=True, oceancolor=SURFACE,
                    showlakes=True, lakecolor=SURFACE,
                    showcountries=True, countrycolor=GRID, coastlinecolor=AXIS,
                    projection_type="natural earth", bgcolor=SURFACE)
    fig.update_layout(paper_bgcolor=SURFACE, height=560, margin=dict(l=0, r=0, t=30, b=0),
                      font=dict(color=INK2, size=11, family=FONT),
                      legend=dict(orientation="h", y=1.0, x=0, yanchor="bottom"))
    return _html(fig)


# --- Data for the tables (fleet) -------------------------------------------------------------

def fleet_status(snap: pd.DataFrame) -> pd.DataFrame:
    big = snap[snap["dwt"] >= C.REPORT_MIN_DWT].copy()
    big["type"] = big["vessel_type_4"].map(SHORT_TYPE)
    state = pd.Series("Ballast at sea", index=big.index)
    state[big["laden"] & ~big["in_port"]] = "Laden at sea"
    state[big["laden"] & big["in_port"]] = "Laden in port"
    state[~big["laden"] & big["in_port"]] = "Ballast in port"
    state[big["cargo_status"].isna()] = "Status unknown"
    state[big["stale"]] = "No AIS > 3 d"
    t = pd.crosstab(big["type"], state.rename("state"), margins=True, margins_name="Total")
    t.columns.name = None
    order = [c for c in ["Laden at sea", "Laden in port", "Ballast at sea", "Ballast in port", "Status unknown",
                         "No AIS > 3 d", "Total"] if c in t.columns]
    return t[order].reset_index().rename(columns={"type": "Ship type"})


def oil_on_water(snap: pd.DataFrame, voy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Laden, fresh, >= min DWT. Mt by product x load region, and by destination region."""
    live = snap[(snap["dwt"] >= C.REPORT_MIN_DWT) & snap["laden"] & ~snap["stale"]].copy()
    open_v = voy[~voy["status"].str.startswith("completed")].drop_duplicates("imo", keep="last")
    live = live.merge(open_v[["imo", "load_region", "load_port"]], on="imo", how="left")
    live["origin"] = live["load_region"].fillna("Unknown origin")
    live["product"] = live["cargo_product"].fillna("Product not reported").replace(
        {"Crude/Condensates": "Crude", "Clean Petroleum Products": "Clean", "Dirty Petroleum Products": "Dirty",
         "Liquefied Petroleum Gas": "LPG"})
    live["mt"] = live["cargo_t"] / 1e6
    cols = [c for c in ["Crude", "Clean", "Dirty"] if c in set(live["product"])]
    by_origin = (live.pivot_table(index="origin", columns="product", values="mt", aggfunc="sum", fill_value=0)
                 .reindex(columns=cols).assign(Total=lambda x: x.sum(axis=1)).sort_values("Total", ascending=False))
    by_origin.loc["Total"] = by_origin.sum()
    counts = live.groupby("origin").size()
    by_origin["Ships"] = counts.reindex(by_origin.index).fillna(len(live)).astype(int)
    live["dest_r"] = live["dest_region"].fillna("Unknown / for orders")
    by_dest = (live.pivot_table(index="dest_r", columns="product", values="mt", aggfunc="sum", fill_value=0)
               .reindex(columns=cols).assign(Total=lambda x: x.sum(axis=1)).sort_values("Total", ascending=False))
    by_dest.loc["Total"] = by_dest.sum()
    return (by_origin.reset_index().rename(columns={"origin": "Load region (Mt)"}),
            by_dest.reset_index().rename(columns={"dest_r": "Declared destination (Mt)"}))


def recent_events(calls: pd.DataFrame, since: pd.Timestamp | None, snap: pd.DataFrame) -> pd.DataFrame:
    if since is None:
        return pd.DataFrame()
    ev = calls[calls["kind"].isin(["LOAD", "DISCHARGE", "STS_LOAD", "STS_DISCHARGE"])
               & (calls["depart_time"] > since)].copy()
    ev = ev.merge(snap[["imo", "name", "vessel_class", "dwt"]], on="imo", how="left")
    ev = ev[ev["dwt"].fillna(0) >= C.REPORT_MIN_DWT]
    ev["cargo_kt"] = ev["cargo_t"] / 1e3
    cols = ["kind", "name", "imo", "vessel_class", "port_name", "country", "arrival_time", "depart_time",
            "draft_before", "draft_after", "cargo_product", "cargo_kt", "confidence"]
    return ev[cols].sort_values(["kind", "cargo_kt"], ascending=[True, False])


def long_laden(snap: pd.DataFrame, voy: pd.DataFrame) -> pd.DataFrame:
    """Laden ships whose cargo left the load port (or, origin unknown, the last
    port) more than LONG_LADEN_DAYS ago: floating storage, slow steaming, unsold."""
    s = snap[(snap["dwt"] >= C.REPORT_MIN_DWT) & snap["laden"]].copy()
    open_v = voy[~voy["status"].str.startswith("completed")].drop_duplicates("imo", keep="last")
    s = s.merge(open_v[["imo", "load_port", "load_country", "load_departure"]], on="imo", how="left")
    since = s["load_departure"].fillna(s["depart_time"])
    s["days_laden"] = (s["snapshot_time"] - since).dt.total_seconds() / 86400
    s = s[(s["days_laden"] > C.LONG_LADEN_DAYS) & ~s["stale"]]
    s["cargo_kt"] = s["cargo_t"] / 1e3
    cols = ["name", "imo", "vessel_class", "flag", "load_port", "load_country", "depart_port_name",
            "days_laden", "nav_status", "lat", "lon", "dest", "cargo_product", "cargo_kt"]
    return s[cols].sort_values("days_laden", ascending=False)


# --- Data for the tables (fixtures) ------------------------------------------------------------

CLASSES = ["VLCC", "Suezmax", "Aframax"]


def fixing_activity(fix: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Fixtures by load region: last 7 days (by class), prior 7 days, weekly average before."""
    d = fix["fixture_date"]
    last = fix[d > today - pd.Timedelta(days=7)]
    prior = fix[(d <= today - pd.Timedelta(days=7)) & (d > today - pd.Timedelta(days=14))]
    older = fix[d <= today - pd.Timedelta(days=7)]
    weeks = max((today - pd.Timedelta(days=7) - older["fixture_date"].min()).days / 7, 1) if len(older) else 1
    t = pd.crosstab(last["origin"], last["size_class"]).reindex(columns=CLASSES, fill_value=0)
    t.insert(0, "Last 7 d", last.groupby("origin").size())
    t = t.reindex(t.index.union(prior["origin"].dropna().unique())).fillna(0).astype(int)
    t["Prior 7 d"] = prior.groupby("origin").size().reindex(t.index).fillna(0).astype(int)
    t[f"Avg / week before ({weeks:.0f} wk)"] = (older.groupby("origin").size() / weeks).reindex(t.index).fillna(0)
    t = t.sort_values("Last 7 d", ascending=False)
    t.loc["Total"] = t.sum()
    ints = [c for c in t.columns if not c.startswith("Avg")]
    t[ints] = t[ints].astype(int)
    return t.rename_axis("Load region").reset_index()


def loading_programme(fix: pd.DataFrame, today: pd.Timestamp, weeks: int = 5) -> pd.DataFrame:
    """Fixtures by load region x loading week (weeks start Monday), this week on."""
    start = today - pd.Timedelta(days=today.weekday())
    f = fix[(fix["loading_date"] >= start) & (fix["loading_date"] < start + pd.Timedelta(weeks=weeks))].copy()
    if f.empty:
        return pd.DataFrame()
    f["week"] = (f["loading_date"] - pd.to_timedelta(f["loading_date"].dt.weekday, unit="D")).dt.normalize()
    t = pd.crosstab(f["origin"], f["week"])
    t.columns = [f"w/c {w:%d-%b}" for w in t.columns]
    t["Total"] = t.sum(axis=1)
    t = t.sort_values("Total", ascending=False)
    t.loc["Total"] = t.sum()
    vl = f[f["size_class"] == "VLCC"].groupby("origin").size()
    t["of which VLCC"] = vl.reindex(t.index).fillna(0).astype(int)
    t.loc["Total", "of which VLCC"] = len(f[f["size_class"] == "VLCC"])
    return t.rename_axis("Load region").reset_index()


def routes(fix: pd.DataFrame, today: pd.Timestamp, days: int = 30, top: int = 25) -> pd.DataFrame:
    d = fix["fixture_date"]
    last = fix[d > today - pd.Timedelta(days=days)]
    prior = fix[(d <= today - pd.Timedelta(days=days)) & (d > today - pd.Timedelta(days=2 * days))]
    key = ["origin", "destination"]
    t = pd.crosstab([last["origin"], last["destination"]], last["size_class"]).reindex(columns=CLASSES, fill_value=0)
    t.insert(0, f"Last {days} d", last.groupby(key).size())
    t[f"Prior {days} d"] = prior.groupby(key).size().reindex(t.index).fillna(0).astype(int)
    t["Change"] = t[f"Last {days} d"] - t[f"Prior {days} d"]
    t = t.sort_values(f"Last {days} d", ascending=False).head(top)
    t = t.reset_index()
    t.insert(0, "Route", t["origin"] + " → " + t["destination"])
    return t.drop(columns=["origin", "destination"])


def charterers(fix: pd.DataFrame, today: pd.Timestamp, days: int = 30, top: int = 15) -> pd.DataFrame:
    last = fix[fix["fixture_date"] > today - pd.Timedelta(days=days)]
    if last.empty:
        return pd.DataFrame()
    g = last.groupby("charterer")
    route = (last["origin"] + " → " + last["destination"]).groupby(last["charterer"]).agg(
        lambda r: r.value_counts().index[0])
    t = pd.DataFrame({"Fixtures": g.size(), "VLCC": g["size_class"].apply(lambda c: (c == "VLCC").sum()),
                      "Main route": route}).sort_values("Fixtures", ascending=False).head(top)
    return t.rename_axis("Charterer").reset_index()


# --- Today's read ----------------------------------------------------------------------------

def _row(df: pd.DataFrame, col: str, label: str) -> pd.Series | None:
    if df is None or df.empty or col not in df:
        return None
    m = df[df[col] == label]
    return m.iloc[0] if len(m) else None


def headline(px, snap, voy, fix, lc, n_events: dict | None) -> list[str]:
    """Rule-based bullets: what moved, what is open, what is tight. Each one cites its numbers."""
    from OilTankerTracker import fixtures as F
    from OilTankerTracker import prices as P

    out: list[str] = []
    b = lambda v, dp=2: f"<b>{fmt_num(v, dp)}</b>"  # noqa: E731
    sg = lambda v, dp=2: fmt_num(v, dp, signed=True)  # noqa: E731
    if px is not None and len(px):
        board = P.board(px)
        lab = "Benchmark / spread ($/bbl)"
        dated, dub, efs = (_row(board, lab, x) for x in ("Dated Brent", "Dubai", "Brent-Dubai EFS M1"))
        if dated is not None and dub is not None:
            txt = (f"Dated Brent {b(dated['Last'])} ({sg(dated['1w'])} w/w), Dubai {b(dub['Last'])} "
                   f"({sg(dub['1w'])} w/w)")
            if efs is not None:
                txt += f", EFS {b(efs['Last'])} ({sg(efs['1w'])} w/w)"
            out.append(txt + ".")
        spreads = board[board[lab].isin(["Brent-Dubai EFS M1", "Dated vs front-line Brent", "WTI - Brent M1",
                                         "Murban - Dubai", "Dubai - Dated"])].dropna(subset=["1w"])
        if len(spreads):
            m = spreads.loc[spreads["1w"].abs().idxmax()]
            out.append(f"Biggest spread move this week: {esc(m[lab])} {sg(m['1w'])} to {b(m['Last'])} "
                       f"({ordinal(m['1y pctile'])} percentile of the year).")
        arbs = P.arb_table(px)
        if len(arbs):
            parts = []
            for _, r in arbs.iterrows():
                name = r.iloc[0].split(":")[0]
                state = "open" if r["Last"] > 0 else "shut"
                parts.append(f"{esc(name)} {state} at {b(r['Last'])} ({sg(r['1w'])} w/w)")
            out.append("Arbs: " + "; ".join(parts) + f" (as of {arbs['Date'].max():%d-%b}).")
        lc_china = P.landed_china(px)
        if len(lc_china) > 1:
            first = lc_china.iloc[0]
            wti = lc_china[lc_china["Crude"].str.startswith("WTI")]
            osp_tag = " (OSP-based term price)" if first["Basis"] == "formula" else ""
            txt = f"Cheapest landed China: {esc(first['Crude'].split(' (')[0])}{osp_tag} {b(first['Landed'])}"
            if len(wti) and wti.index[0] != 0:
                txt += f"; WTI {b(wti.iloc[0]['Landed'])} ({sg(wti.iloc[0]['Landed'] - first['Landed'])}, rank {wti.index[0] + 1})"
            out.append(txt + ".")
        osp = P.osp_table(px).dropna(subset=["Change"])
        if len(osp):
            al = _row(osp, "OSP ($/bbl differential)", "Arab Light to Asia vs Oman/Dubai")
            lo = osp.loc[osp["Change"].idxmin()]
            hi = osp.loc[osp["Change"].idxmax()]
            txt = f"OSPs ({pd.Period(osp['Month'].max()).strftime('%b-%y')} vs month before): "
            if al is not None:
                txt += f"Arab Light Asia {b(al['OSP'])} ({sg(al['Change'])} m/m); "
            txt += f"biggest cut {esc(lo.iloc[0])} {sg(lo['Change'])}"
            if hi["Change"] > 0:
                txt += f", biggest rise {esc(hi.iloc[0])} {sg(hi['Change'])}"
            out.append(txt + ".")
        fr = P.freight_table(px).dropna(subset=["1w $/t"])
        if len(fr):
            m = fr.loc[(fr["1w $/t"] / fr["$/t"]).abs().idxmax()]
            out.append(f"Freight: {esc(m['Route'])} {sg(m['1w $/t'])} $/t w/w to {b(m['$/t'])} $/t "
                       f"({fmt_num(m['$/bbl'])} $/bbl, {ordinal(m['1y pctile'])} percentile).")
    if fix is not None and len(fix):
        today = snap["snapshot_time"].iloc[0].tz_convert(None).normalize()
        fa = fixing_activity(fix, today)
        tot = _row(fa, "Load region", "Total")
        avg_col = [c for c in fa.columns if c.startswith("Avg")][0]
        if tot is not None:
            body = fa[fa["Load region"] != "Total"].copy()
            body["dev"] = body["Last 7 d"] - body[avg_col]
            m = body.loc[body["dev"].abs().idxmax()]
            out.append(f"Crude fixtures, last 7 days: {b(tot['Last 7 d'], 0)} vs {fmt_num(tot[avg_col], 0)}/week "
                       f"average; biggest gap {esc(m['Load region'])} {int(m['Last 7 d'])} vs "
                       f"{fmt_num(m[avg_col], 1)}.")
        tb = F.tonnage_balance(fix, snap)
        tb = tb[tb["fixtures_next"] >= 5]
        if len(tb):
            m = tb.loc[tb["ballasters_per_fixture"].idxmin()]
            out.append(f"Tightest tonnage: {esc(m['origin'])} {esc(m['size_class'])}, "
                       f"{b(m['ballasters_per_fixture'], 1)} unfixed ballasters per cargo loading in the next "
                       f"{C.TONNAGE_WINDOW_DAYS} days ({int(m['fixtures_next'])} fixed, "
                       f"{int(m['unfixed_ballasters'])} ships).")
    if lc is not None and len(lc):
        known = lc[~lc["grade"].str.startswith("Unknown") & ~lc["grade"].str.contains("STS")]
        if len(known):
            top = known.groupby("grade")["mb"].sum().sort_values(ascending=False).head(3)
            out.append(f"Crude on the water: {b(lc['mb'].sum(), 0)} mb on {len(lc):,} tankers; largest known "
                       f"grades " + ", ".join(f"{esc(g)} {v:,.0f} mb" for g, v in top.items()) + ".")
    ll = long_laden(snap, voy)
    ll = ll[ll["cargo_product"] == "Crude/Condensates"]
    if len(ll):
        out.append(f"{len(ll):,} crude tankers laden more than {C.LONG_LADEN_DAYS} days "
                   f"({ll['cargo_kt'].sum() * C.BBL_PER_T['Crude/Condensates'] / 1e3:,.0f} mb): floating storage "
                   f"or slow steaming candidates.")
    if n_events:
        out.append("Since the previous snapshot: " + ", ".join(f"{v} {k.lower().replace('_', ' ')}"
                                                              for k, v in n_events.items()) + ".")
    return out


def tiles(px, lc, fix, snap) -> str:
    from OilTankerTracker import prices as P

    ts = []
    if px is not None and len(px):
        board = P.board(px)
        lab = "Benchmark / spread ($/bbl)"
        for name, short in [("Dated Brent", "Dated Brent"), ("Dubai", "Dubai"),
                            ("Brent-Dubai EFS M1", "Brent-Dubai EFS"), ("WTI - Brent M1", "WTI − Brent")]:
            r = _row(board, lab, name)
            if r is not None:
                ts.append(tile(short, fmt_num(r["Last"]), delta_html(r["1d"]) + ' <span class="muted">d/d</span>',
                               f"{delta_html(r['1w'])} w/w · {r['Date']:%d-%b}"))
        arbs = P.arb_table(px)
        for _, r in arbs.head(2).iterrows():
            name = r.iloc[0].split(":")[0].replace("US Gulf to ", "Arb US→")
            state = '<span class="up">open</span>' if r["Last"] > 0 else '<span class="down">shut</span>'
            ts.append(tile(name, fmt_num(r["Last"]), f"{state} · {delta_html(r['1w'])} w/w",
                           f"{r['Date']:%d-%b} · $/bbl"))
        fr = P.freight_table(px)
        r = _row(fr, "Route", C.PRICE_TICKERS["td3c"][1])
        if r is not None:
            ts.append(tile("TD3C Gulf→China", fmt_num(r["$/bbl"]), delta_html(r["1w $/t"] / C.FREIGHT_BBL_PER_T["td3c"])
                           + " w/w", f"{fmt_num(r['$/t'], 1)} $/t · $/bbl"))
    if lc is not None and len(lc):
        ts.append(tile("Crude on water", fmt_num(lc["mb"].sum(), 0) + " mb", f"{len(lc):,} tankers",
                       "laden, AIS < 3 d"))
    if fix is not None and len(fix):
        today = snap["snapshot_time"].iloc[0].tz_convert(None).normalize()
        fa = fixing_activity(fix, today)
        tot = _row(fa, "Load region", "Total")
        if tot is not None:
            avg_col = [c for c in fa.columns if c.startswith("Avg")][0]
            ts.append(tile("Crude fixtures 7 d", f"{int(tot['Last 7 d'])}",
                           delta_html(tot["Last 7 d"] - tot[avg_col], 0) + " vs avg",
                           f"avg {fmt_num(tot[avg_col], 0)}/week"))
    return f'<div class="tiles">{"".join(ts)}</div>'


# --- Sections ---------------------------------------------------------------------------------

def prices_section(px: pd.DataFrame | None) -> str:
    from OilTankerTracker import prices as P

    if px is None or px.empty:
        return '<p class="muted">No prices stored: run without --no-prices.</p>'
    d = P.derived(px)
    since = px.index.max() - pd.Timedelta(days=365)
    spreads = {"Brent-Dubai EFS": px.get("efs"), "WTI − Brent": px.get("wti_brent"),
               "Dubai − Dated": d["dubai_dated"]}
    spreads = {k: v[v.index >= since] for k, v in spreads.items() if v is not None}
    board = P.board(px).rename(columns={"Benchmark / spread ($/bbl)": "$/bbl", "Date": "As of",
                                        "1y pctile": "1y range"})
    gd = P.grade_diffs(px).rename(columns={"vs": "Against", "Diff": "Diff $/bbl", "Date": "As of",
                                           "1y pctile": "1y range"})
    osp = P.osp_table(px).rename(columns={"OSP ($/bbl differential)": "OSP (diff, $/bbl)"})
    fr_start = px[[k for k in C.FREIGHT_BBL_PER_T if k in px]].dropna(how="all").index.min()
    fr_note = (f" Freight history starts {fr_start:%d-%b-%Y}, so 1y range covers only that."
               if pd.notna(fr_start) and fr_start > px.index.max() - pd.Timedelta(days=330) else "")
    fr = P.freight_table(px).rename(columns={"1w $/t": "1w", "1m $/t": "1m", "Date": "As of",
                                             "1y pctile": "1y range"})
    return f"""
<div class="grid2">
{card("Benchmarks and spreads", table(board, dp=2, signed=("1d", "1w", "1m"), pct=("1y range",)),
      "Bloomberg composites and futures. 1y range: where today sits in its last year (0 = low).")}
{card("Key spreads, last 12 months", _lines(spreads, height=300))}
</div>
<div class="grid2">
{card("Grade differentials", table(gd, dp=2, signed=("1w", "1m"), pct=("1y range",)),
      "<b>market</b> = assessed daily. <b>formula</b> = Bloomberg prices it as Oman/Dubai + the monthly OSP, "
      "so it moves only when the OSP does: the term price, not a spot discount.")}
{card("Official selling prices", table(osp, dp=2, signed=("Change",)),
      "Latest month vs the month before, with the 12-month range.")}
</div>
{card("Freight (Baltic spot FFA)", table(fr, dp=2, signed=("1w", "1m"), pct=("1y range",)),
      "$/bbl uses the route's usual crude: 7.3 bbl/t on TD3C, 7.6 on US routes, 7.5 otherwise." + fr_note)}
"""


def arbs_section(px: pd.DataFrame | None, fix: pd.DataFrame | None) -> str:
    from OilTankerTracker import prices as P

    if px is None or px.empty:
        return ""
    d = P.derived(px)
    arbs = {"US→Europe": d["arb_us_europe"], "US→China vs Dubai": d["arb_us_asia_vs_dubai"],
            "US→China vs Murban": d["arb_us_asia_vs_murban"]}
    start = min((s.dropna().index.min() for s in arbs.values() if s.notna().any()), default=px.index.max())
    arbs = {k: v[v.index >= start] for k, v in arbs.items()}
    lc = P.landed_china(px)
    lc = lc[~lc["Crude"].str.startswith("Dubai")].sort_values("vs Dubai landed")
    labels = [r["Crude"].split(" (")[0] + (" (OSP)" if r["Basis"] == "formula" else "") for _, r in lc.iterrows()]
    wk = P.weekly_arbs_vs_fixtures(px, fix)
    if len(wk):
        this_week = (px.index.max() - pd.Timedelta(days=px.index.max().weekday())).strftime("w/c %d-%b")
        wk.loc[wk["Fixture week"] == this_week, "Fixture week"] = this_week + " (so far)"
    return f"""
<div class="grid2">
{card("Arbitrage, $/bbl (above zero = US barrel lands cheaper)", _lines(arbs, height=300, zero=True),
      "FOB + Baltic spot freight, same day. No insurance, losses, port costs or quality adjustment.")}
{card("Landed China vs Dubai landed, $/bbl (below zero = cheaper than Dubai)",
      _hbars(labels, lc["vs Dubai landed"], highlight={l for l in labels if l.startswith("WTI")}, dp=2, signed=True,
             hover_extra=[f"landed {r.Landed:.2f} = FOB {r.FOB:.2f} + freight {r.Freight:.2f}" for r in lc.itertuples()]),
      "Gulf and Asian grades by TD3C, WTI Houston by TD22 (orange). (OSP) = Bloomberg prices it off the OSP: "
      "the term price, not a spot discount. Hover for the landed price.")}
</div>
{card("Arbs and EFS against the fixtures they should move", table(wk, dp=2, ints=[c for c in wk.columns if c not in ("Fixture week", "Arb US-Europe", "Arb US-China", "EFS")]),
      "Weekly average arb and crude fixtures fixed that week. East = China, Japan, Korea, India, SE Asia.")}
"""


def flows_section(snap, voy, calls, prev_time, fix, px, lc) -> str:
    from OilTankerTracker import grades as G

    by_grade = G.on_water_by_grade(lc, px)
    known = lc[~lc["grade"].str.startswith("Unknown")]
    top = known.groupby("grade")["mb"].sum().sort_values(ascending=False).head(15)
    share = known["mb"].sum() / max(lc["mb"].sum(), 1)
    loads = G.exports_by_grade(voy, snap["snapshot_time"].iloc[0])
    by_origin, by_dest = oil_on_water(snap, voy)
    events = recent_events(calls, prev_time, snap)
    note_events = ("First snapshot: load and discharge events start from the next run."
                   if prev_time is None else f"Since the previous snapshot ({prev_time:%d-%b %H:%M} UTC).")
    ev_tab = events.rename(columns={"kind": "Event", "name": "Ship", "imo": "IMO", "vessel_class": "Class",
                                    "port_name": "Port", "country": "Country", "arrival_time": "Arrived",
                                    "depart_time": "Left", "draft_before": "Draft % before",
                                    "draft_after": "Draft % after", "cargo_product": "Product",
                                    "cargo_kt": "kt", "confidence": "Confidence"})
    loads = loads.rename(columns={"Observed": "Seen loading"})
    return f"""
<div class="grid2">
{card("Crude on the water: largest known grades, mb", _hbars(top.index, top.values, dp=1, unit=" mb"),
      f"Grade read from the load terminal: known for {share:.0%} of {lc['mb'].sum():,.0f} mb. The rest last called at "
      "a bunker hub or STS area, or loaded before tracking started.")}
{card("Oil on the water by declared destination, Mt", table(by_dest, dp=1))}
</div>
{card("Crude on the water by grade and destination, mb", details("Show the full grade × destination table",
      f'<div class="scroll">{table(by_grade, dp=1, ints=("Ships",))}</div>'),
      "Unknown-grade rows show the load region from a matching crude fixture where there is one.")}
<div class="grid2">
{card("Oil on the water by load region, Mt", table(by_origin, dp=1, ints=("Ships",)),
      "Load region from the voyage history (Bloomberg's continental regions).")}
{card("Crude loads, last 30 days, by grade", details("Show",
      f'<div class="scroll">{table(loads, dp=1, ints=("Cargoes", "Seen loading"))}</div>'),
      "Undercounts until a month of history exists: most day-one loads are inferred from the last departure.")}
</div>
{card("Loads and discharges detected", details(f"{len(events):,} events. Show",
      f'<div class="scroll">{table(ev_tab, dp=0)}</div>', open_=0 < len(events) <= 15), note_events)}
"""


def fixtures_section(fix: pd.DataFrame, snap: pd.DataFrame, voy: pd.DataFrame, fx_summary) -> str:
    from OilTankerTracker import fixtures as F

    if fix is None or fix.empty:
        return '<p class="muted">No fixtures stored: set config.FIXTURE_BIKEYS and run without --no-fixtures.</p>'
    t_snap = snap["snapshot_time"].iloc[0].tz_convert(None)
    today = t_snap.normalize()
    new_txt = ""
    if isinstance(fx_summary, dict):
        new = sum(v.get("new", 0) for v in fx_summary.values() if isinstance(v, dict))
        new_txt = f" {new:,} new in today's pull."
    lb = F.laden_by_fixture(fix, snap, voy)
    lad = snap[snap["laden"].fillna(False) & ~snap["stale"].fillna(False)
               & (snap["vessel_type_4"] == "Crude Oil Tanker")]
    cov = lb["cargo_t"].sum() / max(lad["cargo_t"].sum(), 1)
    on_water = (lb.assign(mt=lb["cargo_t"] / 1e6)
                .pivot_table(index="origin", columns="destination", values="mt", aggfunc="sum", fill_value=0))
    if len(on_water):
        on_water["Total"] = on_water.sum(axis=1)
        on_water = on_water.sort_values("Total", ascending=False)
        on_water.loc["Total"] = on_water.sum()
        on_water = on_water.rename_axis("Load region (Mt)").reset_index()

    up = F.link_upcoming(fix, snap, t_snap)
    up_tab = up.assign(eta=up["eta"].dt.tz_convert(None) if "eta" in up else None)[
        ["loading_date", "ship_name", "imo", "size_class", "charterer", "origin", "destination", "now",
         "pos_region", "dest", "eta", "fixture_date"]].rename(columns={
            "loading_date": "Loads", "ship_name": "Ship", "imo": "IMO", "size_class": "Size",
            "charterer": "Charterer", "origin": "From", "destination": "To", "now": "Ship now",
            "pos_region": "Position", "dest": "Declared dest", "eta": "ETA", "fixture_date": "Fixed"})
    on_way = up["now"].isin(["ballast, heading to load region", "ballast, in load region"]).sum()
    tb = F.tonnage_balance(fix, snap).rename(columns={
        "origin": "Load region", "size_class": "Class", "fixtures_next": "Cargoes loading",
        "unfixed_ballasters": "Unfixed ballasters", "ballasters_per_fixture": "Ships per cargo"})
    mv = F.match_voyages(fix, voy)
    mv_tab = pd.DataFrame()
    if len(mv):
        mv_tab = mv.sort_values("loading_date", ascending=False)[
            ["loading_date", "ship_name", "size_class", "charterer", "origin", "destination", "load_port",
             "load_country", "load_t", "discharge_port", "discharge_country", "status", "declared_dest"]]
        mv_tab = mv_tab.assign(cargo_kt=mv.loc[mv_tab.index, "cargo_t"] / 1e3).rename(columns={
            "loading_date": "Laycan", "ship_name": "Ship", "size_class": "Size", "charterer": "Charterer",
            "origin": "From", "destination": "To", "load_port": "Loaded at", "load_country": "Country",
            "load_t": "Left", "discharge_port": "Discharged at", "discharge_country": "Disch. country",
            "status": "Voyage", "declared_dest": "Declared dest", "cargo_kt": "kt"})
    n_dup = int(fix["dup_suspect"].sum()) if "dup_suspect" in fix else 0
    fa = fixing_activity(fix, today)
    avg_col = [c for c in fa.columns if c.startswith("Avg")][0]
    fa["vs avg"] = fa["Last 7 d"] - fa[avg_col]
    fa = fa.rename(columns={avg_col: "Avg/wk before"})
    lp = loading_programme(fix, today).rename(columns={"of which VLCC": "VLCC"})
    tb = tb.sort_values(["Ships per cargo", "Cargoes loading"], ascending=[True, False])
    rt = routes(fix, today, top=15)
    return f"""
<p class="muted">{len(fix):,} Gibson crude fixtures stored (Bloomberg trade flows), fixed
{fix['fixture_date'].min():%d-%b-%Y} to {fix['fixture_date'].max():%d-%b-%Y}.{new_txt} Regions are the feed's
freight regions; there are no rates or ports.</p>
<div class="grid2">
{card("Fixing activity by load region", table(fa, dp=1, signed=("vs avg",), ints=("Last 7 d", "VLCC", "Suezmax", "Aframax", "Prior 7 d")),
      f"Avg/wk before = weekly average over the {avg_col.split('(')[-1].rstrip(')')} before the last 7 days.")}
{card("Loading programme: cargoes by loading week", table(lp, dp=0, ints=tuple(lp.columns[1:])))}
</div>
<div class="grid2">
{card(f"Tonnage balance, next {C.TONNAGE_WINDOW_DAYS} days", table(tb, dp=1, highlight={"Ships per cargo": ("<", 1.0)}),
      "Unfixed crude tankers in ballast heading to (or sitting in) the region vs cargoes loading there. "
      "Tightest first; highlighted: under one ship per cargo. Unfixed = not in this feed, so supply is an upper "
      "bound.")}
{card("Routes fixed, last 30 days", table(rt, dp=0, signed=("Change",)), "Change = vs the 30 days before.")}
</div>
<div class="grid2">
{card("Top charterers, last 30 days", table(charterers(fix, today, top=10), dp=0))}
{card("Laden crude tankers by fixture route, Mt", details("Show",
      f'<div class="scroll">{table(on_water, dp=1)}</div>'),
      f"{len(lb):,} of {len(lad):,} laden crude tankers carry a cargo in the feed: {lb['cargo_t'].sum() / 1e6:,.1f} Mt, "
      f"{cov:.0%} of laden crude. The rest is fixed privately, under COA or on own tonnage.")}
</div>
{card(f"Fixed tankers loading in the next {C.FIXTURE_LOOKAHEAD_DAYS} days", details(
      f"{len(up):,} cargoes, {on_way:,} with the ship in ballast in or heading to the load region. Show",
      f'<div class="scroll">{table(up_tab, dp=0, ints=("IMO",))}</div>'))}
{card("Fixtures matched to loads the tracker saw", details(f"{len(mv):,} matched. Show",
      f'<div class="scroll">{table(mv_tab, dp=0)}</div>'),
      "Load within 5 days before to 15 days after the laycan, in the fixture's region. Discharge fills in once seen."
      + (f" {n_dup} fixtures share ship and day with another (reported twice, or failed and replaced)." if n_dup else ""))}
"""


def fleet_section(snap, voy, changes) -> str:
    longl = long_laden(snap, voy)
    n_long_stale = len(long_laden(snap.assign(stale=False), voy)) - len(longl)
    big = snap[snap["dwt"] >= C.REPORT_MIN_DWT]
    ff = big[big["false_flag"]]
    vstat = voy["status"].value_counts().rename_axis("Voyage status").reset_index(name="Voyages")
    ll_tab = longl.rename(columns={"name": "Ship", "imo": "IMO", "vessel_class": "Class", "flag": "Flag",
                                   "load_port": "Load port", "load_country": "Load country",
                                   "depart_port_name": "Last port", "days_laden": "Days laden",
                                   "nav_status": "Nav status", "lat": "Lat", "lon": "Lon", "dest": "Declared dest",
                                   "cargo_product": "Product", "cargo_kt": "kt"})
    ch = changes.merge(snap[["imo", "dwt"]], on="imo", how="left").query("dwt >= @C.REPORT_MIN_DWT") \
        if len(changes) else pd.DataFrame()
    flags = ", ".join(f"{k} {v}" for k, v in ff["flag_country"].value_counts().items())
    return f"""
<div class="grid2">
{card("Fleet status (≥ 10k dwt)", table(fleet_status(snap), dp=0))}
{card(f"Laden more than {C.LONG_LADEN_DAYS} days", details(f"{len(longl):,} ships. Show",
      f'<div class="scroll">{table(ll_tab, dp=1, ints=("IMO", "kt"))}</div>'),
      f"Floating storage, slow steaming or unsold cargo, AIS in the last {C.STALE_DAYS} days ({n_long_stale:,} more "
      "are laden this long but silent). Days from the load port departure, or the last departure if unknown.")}
</div>
<div class="grid2">
{card("Flags Bloomberg marks as false", f"<p>{len(ff):,} ships, {int(ff['laden'].sum()):,} of them laden.</p>"
      + details("By flag", f"<p>{esc(flags)}</p>"))}
{card("Name, flag, owner and charterer changes in this snapshot", details(f"{len(ch):,} changes. Show",
      f'<div class="scroll">{table(ch, dp=0)}</div>'))}
</div>
{card("Voyages in the history", details("Show", table(vstat, dp=0)))}
"""


NOTES = f"""
<ul class="notes">
<li><b>Sources.</b> Fleet: Bloomberg BSRCH COMDTY:SHIP (positions, draft, cargo state and port calls; cargo
state and port calls refresh once a day). Fixtures: Bloomberg trade flows, Gibson. Prices: Bloomberg
composites, futures, OSPs and Baltic FFAs. Platts and Argus grade assessments are not entitled, so there
is no Urals, ESPO, CPC, Brazilian, West African or North Sea differential.</li>
<li><b>Load and discharge</b> are inferred from snapshot to snapshot: ballast → laden is a load, laden →
ballast a discharge; with no flag change, a draft move of {C.DRAFT_DELTA_PCT} points or more across
a port call counts as a part load or discharge. Day-one origins are
assumed from the last departure; history only exists from the first snapshot.</li>
<li><b>Volumes.</b> Mt = million tonnes from Bloomberg's cargo quantity (an estimate from draft); mb =
million barrels at {C.BBL_PER_T['Crude/Condensates']} bbl/t for crude. Tables leave out ships under
{C.REPORT_MIN_DWT:,} dwt and ships with no AIS for {C.STALE_DAYS} days.</li>
<li><b>Arbs</b> are indicative: same-day FOB + spot freight, no insurance, losses, port costs or quality
adjustment.</li>
<li>Full method: OilTankerTracker/README.md.</li>
</ul>"""

CSS = f"""
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ background:{PAGE}; color:{INK}; font-family:{FONT}; font-size:13px; margin:0; }}
header {{ position:sticky; top:0; z-index:10; background:{PAGE}; border-bottom:1px solid {GRID};
          padding:10px 20px 8px; display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 18px; }}
header h1 {{ font-size:18px; margin:0; font-weight:600; }}
header .stamp {{ color:{INK2}; }}
nav a {{ color:{INK2}; text-decoration:none; margin-right:14px; }}
nav a:hover {{ color:{INK}; }}
main {{ padding:8px 20px 40px; max-width:1680px; }}
section {{ scroll-margin-top:60px; }}
h2 {{ font-size:15px; font-weight:600; margin:26px 0 8px; color:{INK}; }}
h3 {{ font-size:13px; font-weight:600; margin:0 0 4px; color:{INK}; }}
.muted, .note {{ color:{INK2}; }}
.note {{ margin:0 0 8px; font-size:12px; line-height:1.4; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(140px, 1fr)); gap:10px; margin:12px 0; }}
.tile {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:10px 12px; }}
.tl {{ color:{INK2}; font-size:12px; }}
.tv {{ font-size:24px; font-weight:600; margin:2px 0; }}
.td {{ font-size:12px; }} .ts {{ color:{INK2}; font-size:11px; margin-top:2px; }}
.read {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:10px 16px; }}
.read li {{ margin:4px 0; line-height:1.45; }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(560px, 1fr)); gap:12px; }}
.card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:8px; padding:12px 14px; margin:0 0 12px;
         overflow-x:auto; }}
table.t {{ border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:12px; }}
table.t th {{ color:{INK2}; font-weight:500; text-align:right; padding:4px 8px; border-bottom:1px solid {AXIS};
              white-space:nowrap; position:sticky; top:0; background:{SURFACE}; }}
table.t td {{ padding:3px 7px; text-align:right; white-space:nowrap; border-bottom:1px solid {GRID}; }}
table.t th:first-child, table.t td:first-child {{ text-align:left; }}
table.t tr:hover td {{ background:#222; }}
table.t tr.total td {{ font-weight:600; border-top:1px solid {AXIS}; }}
td.hl {{ background:rgba(235,98,99,0.18); font-weight:600; }}
.up {{ color:{UP}; }} .down {{ color:{DOWN}; }} .flat {{ color:{INK2}; }}
.pbar {{ display:inline-block; width:44px; height:6px; background:{GRID}; border-radius:3px;
         vertical-align:middle; overflow:hidden; }}
.pbar i {{ display:block; height:100%; background:{INK2}; border-radius:3px; }}
.scroll {{ max-height:460px; overflow:auto; }}
details > summary {{ cursor:pointer; color:{SERIES[0]}; margin:2px 0 6px; }}
.notes li {{ color:{INK2}; margin:4px 0; line-height:1.45; }}
"""


def write_assets(report_dir: Path) -> None:
    """plotly.min.js beside the reports, so charts work offline and files stay small."""
    from plotly.offline import get_plotlyjs

    p = Path(report_dir) / "plotly.min.js"
    if not p.exists():
        p.write_text(get_plotlyjs(), encoding="utf-8")


def build(snap, calls, voy, changes, prev_time, summary, fix=None, px=None) -> str:
    from OilTankerTracker import grades as G
    from plotly.offline import get_plotlyjs_version

    t = snap["snapshot_time"].iloc[0]
    lc = G.laden_crude(snap, voy, fix)
    events = recent_events(calls, prev_time, snap)
    n_events = events["kind"].value_counts().to_dict() if len(events) else None
    bullets = headline(px, snap, voy, fix, lc, n_events)
    n_snaps = summary.get("n_snapshots", 1)
    nav = "".join(f'<a href="#{a}">{b}</a>' for a, b in [
        ("today", "Today"), ("prices", "Prices"), ("arbs", "Arbs"), ("flows", "Flows"),
        ("fixtures", "Fixtures"), ("fleet", "Fleet"), ("map", "Map"), ("notes", "Notes")])
    px_date = f" · prices to {px.index.max():%d-%b}" if px is not None and len(px) else ""
    cdn = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Oil tankers {t:%Y-%m-%d}</title>
<script src="plotly.min.js"></script>
<script>window.Plotly || document.write('<script src="{cdn}"><\\/script>')</script>
<style>{CSS}</style></head><body>
<header><h1>Oil tankers &amp; crude</h1>
<span class="stamp">{t:%a %d-%b-%Y %H:%M} UTC · {summary.get('rows', len(snap)):,} tankers · {n_snapshots_text(n_snaps)}{px_date}</span>
<nav>{nav}</nav></header>
<main>
<section id="today"><h2>Today</h2>
{tiles(px, lc, fix, snap)}
<div class="read"><ul>{''.join(f'<li>{x}</li>' for x in bullets)}</ul></div>
</section>
<section id="prices"><h2>Prices</h2>{prices_section(px)}</section>
<section id="arbs"><h2>Arbitrage</h2>{arbs_section(px, fix)}</section>
<section id="flows"><h2>Crude and oil flows</h2>{flows_section(snap, voy, calls, prev_time, fix, px, lc)}</section>
<section id="fixtures"><h2>Crude fixtures</h2>{fixtures_section(fix, snap, voy, summary.get("fixtures"))}</section>
<section id="fleet"><h2>Fleet</h2>{fleet_section(snap, voy, changes)}</section>
<section id="map"><h2>Map</h2>{card(f"Tankers ≥ {C.REPORT_MIN_DWT:,} dwt with AIS in the last {C.STALE_DAYS} days", fleet_map(snap))}</section>
<section id="notes"><h2>Notes</h2>{NOTES}</section>
</main>
<script>
// Charts draw while the page is still parsing, before every grid cell exists: refit them once it is laid out.
window.addEventListener("load", () => window.Plotly &&
  document.querySelectorAll(".js-plotly-plot").forEach(g => Plotly.Plots.resize(g)));
</script>
</body></html>"""


def n_snapshots_text(n: int) -> str:
    return "history: today only" if n == 1 else f"{n} snapshots"
