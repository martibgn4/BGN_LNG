"""Daily HTML report: fleet state, oil on water, today's loads/discharges, map.

Report tables leave out ships under ``REPORT_MIN_DWT`` (coastal/bunker sized)
and ships AIS has not heard from in ``STALE_DAYS`` (shown as a count only).
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go

from OilTankerTracker import config as C

SHORT_TYPE = {"Crude Oil Tanker": "Crude", "Oil Products Tanker": "Products",
              "Chemical/Oil Products Tanker": "Chem/Products"}
PRODUCT_COLORS = {"Crude/Condensates": "#E87722", "Dirty Petroleum Products": "#D62728",
                  "Clean Petroleum Products": "#3CB371"}


def _table(df: pd.DataFrame, floatfmt="{:,.0f}") -> str:
    if df is None or df.empty:
        return '<p class="muted">None.</p>'
    out = df.copy()
    out.columns.name = None
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
        elif pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d").fillna("")
        elif out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].astype(object).where(out[c].notna(), "")
    return out.to_html(index=False, border=0, classes="t", na_rep="", escape=True)


def fleet_status(snap: pd.DataFrame) -> pd.DataFrame:
    big = snap[snap["dwt"] >= C.REPORT_MIN_DWT].copy()
    big["type"] = big["vessel_type_4"].map(SHORT_TYPE)
    state = pd.Series("ballast at sea", index=big.index)
    state[big["laden"] & ~big["in_port"]] = "laden at sea"
    state[big["laden"] & big["in_port"]] = "laden in port"
    state[~big["laden"] & big["in_port"]] = "ballast in port"
    state[big["cargo_status"].isna()] = "status unknown"
    state[big["stale"]] = "stale (no AIS > 3 d)"
    t = pd.crosstab(big["type"], state.rename("state"), margins=True, margins_name="Total")
    t.columns.name = None
    return t.reset_index().rename(columns={"type": "Ship type"})


def oil_on_water(snap: pd.DataFrame, voy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Laden, fresh, >= min DWT. Mt by product x load region, and by destination region."""
    live = snap[(snap["dwt"] >= C.REPORT_MIN_DWT) & snap["laden"] & ~snap["stale"]].copy()
    open_v = voy[~voy["status"].str.startswith("completed")].drop_duplicates("imo", keep="last")
    live = live.merge(open_v[["imo", "load_region", "load_port"]], on="imo", how="left")
    live["origin"] = live["load_region"].fillna("Unknown origin")
    live["product"] = live["cargo_product"].fillna("Product not reported")
    live["mt"] = live["cargo_t"] / 1e6
    by_origin = (live.pivot_table(index="origin", columns="product", values="mt", aggfunc="sum", fill_value=0)
                 .assign(Total=lambda x: x.sum(axis=1)).sort_values("Total", ascending=False))
    by_origin.loc["Total"] = by_origin.sum()
    counts = live.groupby("origin").size()
    by_origin["Ships"] = counts.reindex(by_origin.index).fillna(len(live)).astype(int)
    live["dest_r"] = live["dest_region"].fillna("Unknown / for orders")
    by_dest = (live.pivot_table(index="dest_r", columns="product", values="mt", aggfunc="sum", fill_value=0)
               .assign(Total=lambda x: x.sum(axis=1)).sort_values("Total", ascending=False))
    return (by_origin.reset_index().rename(columns={"origin": "Load region (Mt)"}),
            by_dest.reset_index().rename(columns={"dest_r": "Declared destination region (Mt)"}))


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


def fleet_map(snap: pd.DataFrame) -> str:
    s = snap[(snap["dwt"] >= C.REPORT_MIN_DWT) & ~snap["stale"]]
    fig = go.Figure()
    ballast = s[~s["laden"]]
    fig.add_trace(go.Scattergeo(lat=ballast["lat"], lon=ballast["lon"], mode="markers",
                                marker=dict(size=3, color="#6E7681"), name=f"Ballast ({len(ballast):,})",
                                text=ballast["name"], hoverinfo="text"))
    laden = s[s["laden"]]
    for prod, g in laden.groupby(laden["cargo_product"].fillna("Laden, product not reported")):
        hover = (g["name"].fillna("") + "<br>" + g["vessel_class"].fillna("") + "<br>from "
                 + g["depart_port_name"].fillna("?") + " to " + g["dest"].fillna("?"))
        fig.add_trace(go.Scattergeo(lat=g["lat"], lon=g["lon"], mode="markers",
                                    marker=dict(size=4, color=PRODUCT_COLORS.get(prod, "#9B8CFA")),
                                    name=f"{prod} ({len(g):,})", text=hover, hoverinfo="text"))
    fig.update_geos(showland=True, landcolor="#161B22", showocean=True, oceancolor="#0D1117",
                    showcountries=True, countrycolor="#30363D", coastlinecolor="#30363D",
                    projection_type="natural earth", bgcolor="#0D1117")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0D1117", height=620,
                      margin=dict(l=0, r=0, t=30, b=0), font=dict(color="#C9D1D9", size=11),
                      title=dict(text=f"Tankers >= {C.REPORT_MIN_DWT:,} dwt, AIS in the last {C.STALE_DAYS} days",
                                 x=0.01, font=dict(size=13)),
                      legend=dict(orientation="h", y=1.0, x=1.0, xanchor="right", yanchor="bottom"))
    return fig.to_html(include_plotlyjs="cdn", full_html=False)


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
    t = t.sort_values(f"Last {days} d", ascending=False).head(top)
    return t.reset_index().rename(columns={"origin": "Load region", "destination": "Discharge region"})


def charterers(fix: pd.DataFrame, today: pd.Timestamp, days: int = 30, top: int = 15) -> pd.DataFrame:
    last = fix[fix["fixture_date"] > today - pd.Timedelta(days=days)]
    if last.empty:
        return pd.DataFrame()
    g = last.groupby("charterer")
    route = (last["origin"] + " > " + last["destination"]).groupby(last["charterer"]).agg(
        lambda r: r.value_counts().index[0])
    t = pd.DataFrame({"Fixtures": g.size(), "VLCC": g["size_class"].apply(lambda c: (c == "VLCC").sum()),
                      "Main route": route}).sort_values("Fixtures", ascending=False).head(top)
    return t.rename_axis("Charterer").reset_index()


def fixtures_section(fix: pd.DataFrame, snap: pd.DataFrame, voy: pd.DataFrame, fx_summary) -> str:
    from OilTankerTracker import fixtures as F

    if fix is None or fix.empty:
        return ('<h2>Crude fixtures</h2><p class="muted">No fixtures stored: set config.FIXTURE_BIKEYS '
                'and run without --no-fixtures.</p>')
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
            "pos_region": "position region", "dest": "declared dest", "eta": "ETA", "now": "now (ship state)"})
    tb = F.tonnage_balance(fix, snap).rename(columns={
        "origin": "Load region", "size_class": "Class", "fixtures_next": "Fixtures loading",
        "unfixed_ballasters": "Unfixed ballasters", "ballasters_per_fixture": "Ballasters per fixture"})
    mv = F.match_voyages(fix, voy)
    mv_tab = pd.DataFrame()
    if len(mv):
        mv_tab = mv.sort_values("loading_date", ascending=False)[
            ["loading_date", "ship_name", "size_class", "charterer", "origin", "destination", "load_port",
             "load_country", "load_t", "discharge_port", "discharge_country", "status", "declared_dest"]]
        mv_tab = mv_tab.assign(cargo_kt=mv.loc[mv_tab.index, "cargo_t"] / 1e3)
    n_dup = int(fix["dup_suspect"].sum()) if "dup_suspect" in fix else 0
    return f"""
<h2>Crude fixtures (Bloomberg trade flows, Gibson)</h2>
<p class="muted">{len(fix):,} fixtures stored, fixed {fix['fixture_date'].min():%d-%b-%Y} to
{fix['fixture_date'].max():%d-%b-%Y}.{new_txt} Regions are the feed's freight regions; no rates, no ports.
{n_dup} rows share ship and fixture date with another (reported twice, or a failed and replaced fixture).</p>

<h3>Fixing activity by load region</h3>{_table(fixing_activity(fix, today), "{:,.1f}")}

<h3>Loading programme: fixtures by loading week</h3>{_table(loading_programme(fix, today))}

<h3>Routes fixed in the last 30 days</h3>{_table(routes(fix, today))}

<h3>Charterers, last 30 days</h3>{_table(charterers(fix, today))}

<h3>Laden crude tankers by fixture route (Mt)</h3>
<p class="muted">{len(lb):,} of {len(lad):,} laden crude tankers seen in the last {C.STALE_DAYS} days carry a cargo
fixed in the feed (loading date in the last 70 days and, where the tracker saw the load, within 10 days of it
and in the fixture's region):
{lb['cargo_t'].sum() / 1e6:,.1f} Mt, {cov:.0%} of laden crude by tonnes. The rest was fixed privately,
under COA, on own tonnage or before the feed's window.</p>
{_table(on_water, "{:,.1f}")}

<h3>Tonnage balance, next {C.TONNAGE_WINDOW_DAYS} days</h3>
<p class="muted">Fixtures loading in the next {C.TONNAGE_WINDOW_DAYS} days vs crude tankers (55k dwt and up) in
ballast, seen in the last {C.STALE_DAYS} days, declaring a destination in that region (or, no usable
destination, positioned there), and not on a fixture still to load. Unfixed means not in this feed, so the
supply side is an upper bound; compare regions and days, not the absolute ratio.</p>
{_table(tb, "{:,.1f}")}

<h3>Fixed tankers loading in the next {C.FIXTURE_LOOKAHEAD_DAYS} days: where they are now</h3>
<div class="scroll">{_table(up_tab)}</div>

<h3>Fixtures matched to loads the tracker saw</h3>
<p class="muted">{len(mv):,} fixtures matched to an inferred voyage whose load fell between 5 days before and
15 days after the loading date, in the fixture's load region. Discharge port fills in when the tracker sees the discharge.</p>
<div class="scroll">{_table(mv_tab)}</div>
"""


def trading_section(snap: pd.DataFrame, voy: pd.DataFrame, fix: pd.DataFrame | None,
                    px: pd.DataFrame | None) -> str:
    """Prices, differentials, OSPs, freight, arbs, and crude grades on the water."""
    from OilTankerTracker import grades as G
    from OilTankerTracker import prices as P

    lc = G.laden_crude(snap, voy, fix)
    t_snap = snap["snapshot_time"].iloc[0]
    by_grade = G.on_water_by_grade(lc, px)
    loads = G.exports_by_grade(voy, t_snap)
    known = lc.loc[~lc["grade"].str.startswith("Unknown"), "mb"].sum()
    grade_note = (f"{len(lc):,} laden crude tankers seen in the last {C.STALE_DAYS} days, {lc['mb'].sum():,.0f} mb. "
                  f"Grade known for {known:,.0f} mb ({known / max(lc['mb'].sum(), 1):.0%}), from the load "
                  f"terminal; the rest left the terminal before tracking started or last called at a bunker "
                  f"hub. Where a crude fixture matches, its load region is shown instead.")
    if px is None or px.empty:
        price_html = '<p class="muted">No prices stored: run without --no-prices.</p>'
    else:
        wk = P.weekly_arbs_vs_fixtures(px, fix)
        price_html = f"""
<h3>Benchmarks and spreads</h3>
<p class="muted">Bloomberg composites and futures, $/bbl. Changes are over calendar days to the last close;
"1y pctile" is where the last value sits in its own last year (0 = lowest).</p>
{_table(P.board(px), "{:,.2f}")}

<h3>Arbitrage indicators</h3>
<p class="muted">Indicative, $/bbl: FOB price + Baltic spot freight (FFA $/t ÷ bbl/t), same day, no insurance,
losses, port costs or quality adjustment. Above zero = the US barrel lands cheaper than the local alternative.</p>
{_table(P.arb_table(px), "{:,.2f}")}

<h3>Arbs against the fixtures they should move</h3>
<p class="muted">Weekly average arb and EFS, and crude fixtures fixed that week (feed regions; East = China,
Japan, Korea, India, South East Asia).</p>
{_table(wk, "{:,.2f}")}

<h3>Landed China, cheapest first</h3>
<p class="muted">Basis "formula" = Bloomberg prices the grade as Oman/Dubai plus the monthly OSP, i.e. the
term price, not a spot discount. Dubai and Oman are the benchmarks.</p>
{_table(P.landed_china(px), "{:,.2f}")}

<h3>Grade differentials</h3>
<p class="muted">Price minus benchmark, $/bbl. "market" grades are assessed daily. "formula" grades move only
when the OSP changes. Bloomberg has no composite for Urals, ESPO, CPC, Brazilian, Guyanese, West African or
North Sea grades: those need a Platts or Argus entitlement on the Terminal.</p>
{_table(P.grade_diffs(px), "{:,.2f}")}

<h3>Official selling prices</h3>
{_table(P.osp_table(px), "{:,.2f}")}

<h3>Freight</h3>{_table(P.freight_table(px), "{:,.2f}")}
"""
    return f"""
<h2>Trading view</h2>
{price_html}
<h3>Crude on the water by grade and declared destination (million barrels)</h3>
<p class="muted">{grade_note}</p>
<div class="scroll">{_table(by_grade, "{:,.1f}")}</div>

<h3>Crude loads in the last 30 days, by grade</h3>
<p class="muted">Loads the tracker dated (voyage load departure). "Observed" = seen as ballast before and laden
after; the rest are inferred from the last departure on the first snapshot, so kb/d undercounts until a month
of history exists. "Other: country" = terminal not in the grade map.</p>
<div class="scroll">{_table(loads, "{:,.1f}")}</div>
"""


def build(snap, calls, voy, changes, prev_time, summary, fix=None, px=None) -> str:
    t = snap["snapshot_time"].iloc[0]
    status = fleet_status(snap)
    by_origin, by_dest = oil_on_water(snap, voy)
    events = recent_events(calls, prev_time, snap)
    longl = long_laden(snap, voy)
    n_long_stale = len(long_laden(snap.assign(stale=False), voy)) - len(longl)
    big = snap[snap["dwt"] >= C.REPORT_MIN_DWT]
    ff = big[big["false_flag"]]
    n_snaps = summary.get("n_snapshots", 1)
    vstat = voy["status"].value_counts().rename_axis("Voyage status").reset_index(name="Voyages")

    note_events = ("First snapshot: load and discharge events start from the next run."
                   if prev_time is None else f"Since the previous snapshot ({prev_time:%Y-%m-%d %H:%M} UTC).")
    ch_html = _table(changes.merge(snap[["imo", "dwt"]], on="imo", how="left")
                     .query("dwt >= @C.REPORT_MIN_DWT")) if len(changes) else '<p class="muted">None.</p>'
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Oil tankers {t:%Y-%m-%d}</title>
<style>
body {{ background:#0D1117; color:#C9D1D9; font-family:sans-serif; font-size:12px; margin:10px 16px; }}
h1 {{ font-size:18px; }} h2 {{ font-size:14px; margin:18px 0 4px; border-bottom:1px solid #30363D; }}
h3 {{ font-size:12px; margin:12px 0 2px; color:#E6EDF3; }}
.muted {{ color:#8B949E; }}
table.t {{ border-collapse:collapse; margin:4px 0; }}
table.t th, table.t td {{ border:1px solid #30363D; padding:2px 6px; text-align:right; white-space:nowrap; }}
table.t th {{ background:#161B22; }}
table.t td:first-child, table.t th:first-child {{ text-align:left; }}
.scroll {{ max-height:420px; overflow:auto; display:inline-block; }}
</style></head><body>
<h1>Global oil tankers: {t:%d-%b-%Y %H:%M} UTC</h1>
<p class="muted">Bloomberg BSRCH COMDTY:SHIP, in-service {', '.join(C.VESSEL_TYPES)}.
{summary.get('rows', len(snap)):,} ships pulled ({summary.get('missing_imos', 0)} missing from the detail pull),
{summary.get('seconds', 0):.0f} s. History: {n_snapshots_text(n_snaps)}.
Tables cover ships of at least {C.REPORT_MIN_DWT:,} dwt; Mt = million tonnes, Bloomberg's "Cargo quantity"
(an estimate from draft, given for every laden ship).</p>

<h2>Fleet status</h2>{_table(status)}

{trading_section(snap, voy, fix, px)}

<h2>Oil on water by load region</h2>
<p class="muted">Laden and seen in the last {C.STALE_DAYS} days. Load region comes from the voyage history;
"Unknown origin" = loaded before tracking started at a bunker hub or waypoint, or not yet resolved.</p>
{_table(by_origin, "{:,.2f}")}

<h2>Oil on water by declared destination</h2>{_table(by_dest, "{:,.2f}")}

<h2>Loads and discharges detected</h2><p class="muted">{note_events}</p>
<div class="scroll">{_table(events)}</div>

<h2>Laden more than {C.LONG_LADEN_DAYS} days</h2>
<p class="muted">Floating storage, slow steaming or unsold cargo; AIS seen in the last {C.STALE_DAYS} days
({n_long_stale:,} more are laden this long but silent). Days counted from the load port departure,
or from the last departure when the origin is unknown (a lower bound then).</p>
<div class="scroll">{_table(longl, "{:,.1f}")}</div>

{fixtures_section(fix, snap, voy, summary.get("fixtures"))}

<h2>Map</h2>{fleet_map(snap)}

<h2>Voyages in the history</h2>{_table(vstat)}

<h2>Flags Bloomberg marks as false</h2>
<p>{len(ff):,} ships (of which {int(ff['laden'].sum()):,} laden). By flag:
{html.escape(', '.join(f'{k} {v}' for k, v in ff['flag_country'].value_counts().items()))}</p>

<h2>Name, flag and owner changes in this snapshot</h2>{ch_html}
</body></html>"""


def n_snapshots_text(n: int) -> str:
    return "1 snapshot (today only)" if n == 1 else f"{n} snapshots"
