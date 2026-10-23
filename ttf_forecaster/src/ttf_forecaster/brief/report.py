"""Assemble the LNG morning brief: compute every view, draw the charts, write one self-contained HTML file.

Entry point: ``build(as_of=None) -> Path``. Reads only the live store (no vendor calls, nothing is sent anywhere).
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.brief import analytics as A
from ttf_forecaster.brief import charts as G
from ttf_forecaster.brief import insights as I
from ttf_forecaster.brief.data import BriefData, brief_config, load
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.settings import PROJECT_ROOT

log = get_logger(__name__)

FRESHNESS = [("Gas/oil forward curves", "curve:TTF"), ("EU storage (AGSI via Bloomberg)", "storage.eu.inventory_twh"),
             ("Norway flows", "flow.no.exit_total_mcmd"), ("EU LNG send-out", "lng.eu.sendout_gwhd"),
             ("LNG imports by country (cargoes)", "lng.region.nwe.imports_mcm"),
             ("Global LNG flows (AHOY)", "lng.global.exports_t_per_d"),
             ("Baltic LNG freight", "freight.blng2_usg_cont.front_future_usd_per_d"),
             ("Day-ahead power", "price.power_de.da_eur_mwh"), ("EUA / API2", "price.eua.front_eur_t"),
             ("TTF implied vol", "vol.ttf.m1_atm_implied_pct"), ("FX", "fx.eurusd.spot_usd_per_eur"),
             ("BQL weather forecast (ECMWF/GFS)", "forecast:weather.nwe.hdd18_degc_day"),
             ("EFOR energy forecasts", "forecast:efor.de.gas_rescom_bbg_mcmd"),
             ("LNG fleet snapshot (declared ETAs)", "fleet"),
             ("Gassco outage sheet", "forecast:outage.no.gassco_planned_mcmd")]

CSS = """
:root{--ink:#1f2933;--muted:#7b8794;--line:#e4e7eb;--bg:#ffffff;--panel:#f7f9fb;--bull:#2e7d32;--bear:#c62828;--info:#0b5394;--warn:#b26a00}
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);margin:0;padding:0 16px 40px;max-width:1180px;margin:auto;font-size:13px}
h1{font-size:22px;margin:18px 0 2px}h2{font-size:16px;margin:28px 0 8px;border-bottom:2px solid var(--ink);padding-bottom:4px}
h3{font-size:13px;margin:14px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--muted);margin:0 0 12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}.kpi .l{color:var(--muted);font-size:11px}
.kpi .v{font-size:18px;font-weight:600}.kpi .c{font-size:11px}
table{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:12px}th{text-align:right;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);padding:4px 6px}
td{text-align:right;padding:3px 6px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
.pos{color:var(--bull)}.neg{color:var(--bear)}.muted{color:var(--muted)}
.ins{list-style:none;padding:0;margin:0}.ins li{padding:6px 10px;margin:4px 0;border-left:4px solid var(--info);background:var(--panel);border-radius:0 4px 4px 0}
.ins li.bullish{border-color:var(--bull)}.ins li.bearish{border-color:var(--bear)}.tag{font-size:10px;text-transform:uppercase;color:var(--muted);margin-right:6px}
.box{background:#fff8e6;border:1px solid #f0d9a8;border-radius:6px;padding:10px 12px;margin:10px 0}
img{max-width:100%;height:auto;display:block;margin:6px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:800px){.two{grid-template-columns:1fr}}.stale{color:var(--warn);font-weight:600}
.state{display:inline-block;padding:2px 8px;border-radius:10px;font-weight:600}.state.chill{background:#d6eaf8}.state.normal{background:#eceff1}.state.hot{background:#fadbd8}
nav a{margin-right:10px;color:var(--info);text-decoration:none;font-size:12px}
"""


def _num(x: Any, nd: int = 2, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "<span class='muted'>–</span>"
    if isinstance(x, (int, float, np.floating, np.integer)):
        s = f"{x:+,.{nd}f}" if signed else f"{x:,.{nd}f}"
        if signed and x != 0:
            return f"<span class='{'pos' if x > 0 else 'neg'}'>{s}</span>"
        return s
    return html.escape(str(x))


def table(df: pd.DataFrame, cols: dict[str, tuple[str, int, bool]], raw: frozenset[str] = frozenset()) -> str:
    """``cols``: column -> (header, decimals, signed-colouring); ``raw`` columns hold trusted HTML."""
    if df is None or df.empty:
        return "<p class='muted'>No data.</p>"
    head = "".join(f"<th>{html.escape(h)}</th>" for h, _, _ in cols.values())
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c, (_, nd, sg) in cols.items():
            v = r.get(c)
            d = int(r["_nd"]) if "_nd" in r and pd.notna(r["_nd"]) and nd > 0 else nd  # optional per-row decimals
            txt = v if c in raw else (_num(v, d, sg) if not isinstance(v, str) else html.escape(v))
            cells.append(f"<td>{txt}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def img(fig: Any) -> str:
    return f"<img src='data:image/png;base64,{G.to_png_b64(fig)}'/>"


def kpi(label: str, value: str, change: str = "") -> str:
    return f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div><div class='c'>{change}</div></div>"


def freshness(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    rows = []
    for lab, key in FRESHNESS:
        d = b.last_points.get(key)
        if d is None:
            rows.append({"family": lab, "last": "missing", "lag_bdays": np.nan, "status": "MISSING"})
            continue
        lag = int(np.busday_count(pd.Timestamp(d).date(), today.date()))
        rows.append({"family": lab, "last": pd.Timestamp(d).strftime("%a %d %b %Y"), "lag_bdays": lag,
                     "status": "STALE" if lag > int(cfg["stale_bdays"]) else "ok"})
    return pd.DataFrame(rows)


def compute(b: BriefData, cfg: dict[str, Any]) -> dict[str, Any]:
    pr = A.prompts(b, cfg)
    sp = A.spreads(b, cfg, pr)
    v: dict[str, Any] = {"prompts": pr, "board": A.price_board(b, cfg, pr), "spreads": sp, "spread_table": A.spread_table(sp),
                         "arb": A.arb_strip(b, cfg), "arb_hist": A.arb_history(b, cfg, sp), "storage": A.storage_view(b, cfg),
                         "supply": A.table(b, A.SUPPLY, cfg), "stocks": A.table(b, A.STOCKS, cfg),
                         "global": A.table(b, A.GLOBAL_LNG, cfg), "transits": A.table(b, A.TRANSITS, cfg),
                         "freight": A.table(b, A.FREIGHT, cfg), "demand": A.table(b, A.DEMAND, cfg),
                         "imports": A.lng_imports_by_region(b, cfg), "gassco": A.gassco_outages(b, cfg),
                         "arrivals": A.arrivals(b, cfg), "diversions": A.diversions(b, cfg), "hdd_table": A.hdd_table(b, cfg), "region": cfg["weather"]["region"],
                         "hdd": {g: A.hdd_view(b, cfg, g) for g in (cfg["weather"]["region"], "de", "gb", "it")},
                         "efor": A.efor_view(b, cfg), "switching": A.fuel_switching(b, cfg, pr), "power_da": A.power_da(b, cfg),
                         "oi": A.open_interest(b), "freshness": freshness(b, cfg)}
    v["vol"] = A.vol_view(b, cfg)
    v["state"] = A.behaviour_view(v["vol"]["front"])
    v["insights"] = I.build(v)
    return v


def _usd_curves(b: BriefData, cfg: dict[str, Any]) -> dict[str, pd.Series]:
    out = {}
    for hub in ("TTF", "JKM", "NBP", "HH"):
        w = b.curves.get(hub)
        if w is None:
            continue
        eurusd, eurgbp = A.fx_series(b, w.index)
        row = w.iloc[-1]
        if b.units[hub] != "USD/MMBtu":
            row = A.to_usd_mmbtu(row, b.units[hub], eurusd.iloc[-1], eurgbp.iloc[-1], cfg)
        out[hub] = row
    return out


def render(b: BriefData, cfg: dict[str, Any], v: dict[str, Any]) -> str:
    asof_local = b.as_of.tz_convert("Europe/Amsterdam")
    px_date = b.curves["TTF"].index[-1]
    board, st, bv, vv = v["board"], v["storage"], v["state"], v["vol"]
    P: list[str] = []
    P.append(f"<h1>LNG &amp; European Gas Morning Brief</h1><p class='sub'>Built {asof_local:%a %d %b %Y %H:%M} "
             f"Amsterdam · prices as of the {px_date:%a %d %b} settle · source: ttf_forecaster live store "
             f"(Bloomberg/BNEF/BSRCH/BQL, licensed, internal use only)</p>")
    P.append("<nav>" + "".join(f"<a href='#{a}'>{t}</a>" for a, t in (
        ("head", "Headlines"), ("prices", "Prices"), ("arb", "Arbitrage"), ("storage", "Storage"), ("supply", "Supply"),
        ("global", "Global LNG"), ("weather", "Weather & demand"), ("power", "Power"), ("risk", "Risk & forecast"),
        ("data", "Data")) ) + "</nav>")
    fr = v["freshness"]
    stale = fr.loc[fr["status"] != "ok", "family"].tolist()
    if stale:
        P.append(f"<div class='box'><b>Stale inputs:</b> {html.escape(', '.join(stale))}. Prices, storage, flows and LNG refresh "
                 "with <code>scripts/refresh_market_data.py</code>; weather, EFOR, outages and the fleet with the daily snapshot; "
                 "the Gassco sheet is updated by hand.</div>")

    # ---- headline KPIs
    def k_row(hub: str, unit: str, nd: int = 2) -> str:
        r = board.loc[board["hub"] == hub]
        if r.empty:
            return ""
        r = r.iloc[0]
        return kpi(f"{hub} {r['contract']} ({unit})", f"{r['last']:,.{nd}f}",
                   f"{_num(r['chg_1d'], nd, True)} d/d · {_num(r['chg_1w'], nd, True)} w/w")
    k = [k_row("TTF", "EUR/MWh"), k_row("JKM", "EUR/MWh"), k_row("Henry Hub", "EUR/MWh"), k_row("NBP", "EUR/MWh"),
         k_row("Brent", "EUR/MWh oil-eq.")]
    sm = v["spread_table"]
    jt = sm.loc[sm["spread"].str.startswith("JKM-TTF")]
    if len(jt):
        k.append(kpi("JKM–TTF same month ($/MMBtu)", f"{jt['last'].iloc[0]:+.2f}", f"{_num(jt['chg_1w'].iloc[0], 2, True)} w/w"))
    k.append(kpi("EU storage", f"{st['cur']:.1f}%", f"{_num(st['cur'] - st['avg5'], 1, True)} pp vs 5y"))
    k.append(kpi("Behaviour state", f"<span class='state {bv['state']}'>{bv['state']}</span>",
                 f"{bv['days_in_state']} sessions · P(hot≥3/5d) {bv['p_hot_5']:.0%}"))
    P.append("<h2 id='head'>Headlines</h2><div class='grid'>" + "".join(k) + "</div>")
    P.append("<h3>What matters today (ranked by how unusual it is)</h3><ul class='ins'>" + "".join(
        f"<li class='{i['tag']}'><span class='tag'>{i['section']} · {i['tag']}</span>{html.escape(i['text'])}</li>"
        for i in v["insights"][:12]) + "</ul>")
    P.append("<div class='box'><b>How to read this brief.</b> Our research on this store (D-037…D-071) found that no "
             "fundamentals model beat the forward curve out of sample for TTF price direction at 1–20 days. The fundamentals "
             "below are situational awareness: they explain where the curve is and what could move it, but they are not a "
             "directional forecast. The forecasts we can stand behind are the risk ones: volatility (HAR, trailing vol) and "
             "persistence of the behaviour state. The forward curve itself is the best point forecast of the price.</div>")

    # ---- prices
    P.append("<h2 id='prices'>Prices &amp; curve</h2>")
    P.append("<h3>Price board, all in EUR/MWh</h3>" + table(board, {
        "hub": ("Hub", 0, False), "contract": ("Contract", 0, False), "last": ("Last EUR/MWh", 2, False),
        "chg_1d": ("Δ1d EUR/MWh", 2, True), "chg_1w": ("Δ1w EUR/MWh", 2, True), "chg_1m": ("Δ1m EUR/MWh", 2, True),
        "usd_mmbtu": ("Last $/MMBtu", 2, False), "native": ("Exchange quote", 0, False), "z_1w": ("1w z", 1, True),
        "pct_1y": ("1y pctile", 0, False)}))
    P.append("<p class='muted'>Every hub is converted to EUR/MWh day by day (EURUSD, EURGBP; 3.412 MMBtu/MWh; Brent on "
             "5.8 MMBtu/bbl as an oil-equivalent). Changes are on the same contract (no roll effects) and include FX moves. "
             "JKM is quoted for the month it prices (expiry the 15th of the prior month), so in the second half of each month "
             "its prompt is a month ahead of TTF's.</p>")
    P.append(img(G.global_prices(v["prompts"])))
    P.append(img(G.forward_curves(b.curves, _usd_curves(b, cfg))))
    for unit, title in (("$/MMBtu", "Inter-basin spreads, $/MMBtu"), ("EUR/MWh", "European basis and TTF curve spreads, EUR/MWh"),
                        ("%", "Oil indexation, % of Brent ($/MMBtu per $/bbl)")):
        part = sm.loc[sm["unit"] == unit]
        if len(part):
            P.append(f"<h3>{title}</h3>" + table(part, {"spread": ("Spread", 0, False), "last": (f"Last {unit}", 2, True),
                                                       "chg_1w": (f"Δ1w {unit}", 2, True), "avg_1y": (f"1y avg {unit}", 2, True),
                                                       "pct_1y": ("1y pctile", 0, False), "z_1w": ("1w z", 1, True)}))
    cols = [c for c in v["spreads"].columns if c.startswith(("JKM-TTF", "TTF-HH", "TTF M1-M2", "TTF Sum"))]
    P.append(img(G.spreads_chart(v["spreads"], cols)))
    oi = v["oi"]
    if oi:
        P.append(f"<p>TTF open interest (all months): <b>{oi['oi_total'] / 1e6:.2f}m lots</b> ({_num(oi['oi_chg_1w'] / 1e3, 1, True)}k w/w, "
                 f"{oi['oi_pct_1y']:.0f}th pct 1y). Volume 5d avg {oi['vol_5d'] / 1e3:.0f}k vs 60d {oi['vol_60d'] / 1e3:.0f}k lots/day.</p>")

    # ---- arbitrage
    arb = v["arb"]
    P.append("<h2 id='arb'>Inter-basin arbitrage &amp; US cargo economics</h2>")
    if len(arb):
        at = arb.attrs
        P.append(f"<p class='muted'>US Gulf FOB netbacks: hub price minus shipping. Shipping = Baltic front-month day rate × round trip "
                 f"+ fixed voyage costs (ASSUMED, configs/brief.yaml): NWE {at['cost_eu']:.2f} $/MMBtu incl. regas "
                 f"(BLNG2 {at['freight'].get('usg_nwe', np.nan) / 1e3:.1f}k$/d), N Asia {at['cost_asia']:.2f} "
                 f"(BLNG3 {at['freight'].get('usg_nasia', np.nan) / 1e3:.1f}k$/d). Today's freight is applied to every month.</p>")
        t = arb.assign(month=arb["month"].dt.strftime("%b-%y"))
        P.append("<h3>All values in $/MMBtu</h3>" + table(t, {
            "month": ("Delivery", 0, False), "ttf_usd": ("TTF", 2, False), "jkm": ("JKM", 2, False), "hh": ("HH", 2, False),
            "netback_eu": ("Netback NWE", 2, False), "netback_asia": ("Netback N Asia", 2, False),
            "asia_minus_eu": ("Asia − NWE", 2, True), "us_cost": ("115% HH", 2, False), "us_margin": ("US margin", 2, True)}))
        P.append(img(G.arb_chart(arb, v["arb_hist"])))

    # ---- storage
    P.append("<h2 id='storage'>European storage</h2>")
    pe = st["proj"].iloc[-1] if len(st["proj"]) else pd.Series(dtype=float)
    P.append("<div class='grid'>" + kpi("EU % full", f"{st['cur']:.1f}%", f"{st['date']:%d %b}") +
             kpi("vs 5y avg", _num(st["cur"] - st["avg5"], 1, True) + " pp", f"5y avg {st['avg5']:.1f}%") +
             kpi("vs last year", _num(st["cur"] - st["ly"], 1, True) + " pp", f"LY {st['ly']:.1f}%") +
             kpi("Net injection 7d", f"{st['net7']:,.0f} GWh/d", f"5y {st['net7_5y']:,.0f}") +
             kpi(f"Projected {st['end']:%d %b}", f"{pe.mean():.0f}%" if len(pe) else "–",
                 f"range {pe.min():.0f}–{pe.max():.0f}%" if len(pe) else "") + "</div>")
    P.append(img(G.storage_chart(st, float(cfg["storage"]["target_full_pct"]))))
    P.append("<p class='muted'>Projection: today's inventory plus each of the last five winters' realised daily changes over the "
             "same dates. It is a scenario fan, not a forecast; it ignores this year's prices, LNG and weather.</p>")
    P.append("<h3>By country: fill in % of working gas volume (changes in percentage points), inventory in TWh</h3>" +
             table(st["countries"], {"country": ("Country", 0, False), "pct_full": ("% full", 1, False),
                                     "chg_1w_pp": ("Δ1w pp", 1, True), "vs_5y_pp": ("vs 5y pp", 1, True),
                                     "vs_ly_pp": ("vs LY pp", 1, True), "twh": ("Inventory TWh", 1, False)}))

    # ---- supply
    def lvl_cols(unit: str, nd: int = 0) -> dict[str, tuple[str, int, bool]]:
        return {"series": ("Series", 0, False), "last_date": ("Last day", 0, False), "last": (f"Last {unit}", nd, False),
                "avg_7d": (f"7d avg {unit}", nd, False), "vs_prior_30d": (f"vs prior 30d {unit}", nd, True),
                "vs_last_year": (f"vs LY {unit}", nd, True), "vs_ly_pct": ("vs LY %", 0, True)}

    gwh = cfg["conversions"]["gwh_per_mcm"]
    P.append("<h2 id='supply'>European supply</h2><h3>Pipeline, production and LNG send-out, GWh/d</h3>" +
             table(v["supply"], lvl_cols("GWh/d")))
    P.append(f"<p class='muted'>mcm/d converted at {gwh} GWh per mcm (GCV; Gassco's own mcm/GWh pairs give exactly this).</p>")
    go = v["gassco"]
    extra = {}
    if len(go):
        no = v["supply"].loc[v["supply"]["series"] == "Norway exits, total", "avg_7d"]
        extra = {"Norway exits, total": (no.iloc[0] - go["planned"]) if len(no) else go["planned"]}
        P.append("<h3>Gassco planned / unplanned reductions, next 14 days, GWh/d (user's outage sheet)</h3>" +
                 table(go.T.reset_index().rename(columns={"index": "type"}).rename(columns=lambda c: c.strftime("%d-%b") if isinstance(c, pd.Timestamp) else c),
                       {"type": ("", 0, False), **{c.strftime("%d-%b"): (c.strftime("%d-%b"), 0, False) for c in go.index}}))
    ser = A.spec_series(b, [A.SUPPLY[0], A.SUPPLY[4], A.SUPPLY[5]], cfg)
    P.append(img(G.lines_vs_last_year(ser, "Supply vs last year", "GWh/d", extra=extra)))
    P.append("<p class='muted'>Dashed orange on Norway: today's 7-day average minus the planned Gassco reductions, a "
             "rough maintenance-adjusted path (not a flow forecast).</p>")
    lt = cfg["conversions"]["lng_mwh_per_t"]
    P.append("<h3>LNG imports by region, last 30 days (cargo arrivals; energy in TWh)</h3>" +
             table(v["imports"], {"region": ("Region", 0, False), "cargoes_30d": ("Cargoes", 0, False),
                                  "cargoes_30d_ly": ("Cargoes LY", 0, False), "twh_30d": ("TWh", 2, False),
                                  "twh_30d_ly": ("TWh LY", 2, False)}))
    ar = v["arrivals"]
    if len(ar):
        at = ar.attrs
        P.append(f"<h3>Arrivals pipeline: laden vessels declaring a European port, energy in GWh (fleet snapshot "
                 f"{at['snapshot']:%d %b %H:%M} UTC" + (f", vs {at['prev']:%d %b}" if at["prev"] is not None else "") + ")</h3>")
        P.append(table(ar, {"region": ("Destination", 0, False), "window": ("ETA within", 0, False),
                            "cargoes_now": ("Cargoes", 0, False), "gwh_now": ("GWh", 0, False),
                            "cargoes_prev": ("Cargoes, prev snapshot", 0, False), "gwh_prev": ("GWh, prev snapshot", 0, False)}))
        P.append(f"<p class='muted'>{at['laden']} laden vessels in the snapshot; {at['undeclared_share']:.0%} declare no "
                 "mapped destination, the floating optionality that can still be pulled to either basin. "
                 f"LNG tonnes converted at {lt} MWh/t (GCV, ASSUMED).</p>")
    dv = v["diversions"]
    if len(dv):
        P.append("<h3>Diversions, cargoes over the last 14 days</h3>" +
                 table(dv, {"series": ("Series", 0, False), "last_date": ("Day", 0, False), "last": ("Cargoes", 0, False)}))
        P.append("<p class='muted'>Diversion counts start with the fleet snapshots (20 Oct 2026); comparisons appear once "
                 "history builds.</p>")

    # ---- global
    P.append("<h2 id='global'>Global LNG &amp; freight</h2><h3>LNG flows (AHOY ship tracking), GWh/d</h3>" +
             table(v["global"], lvl_cols("GWh/d")))
    P.append(img(G.lines_vs_last_year(A.spec_series(b, A.GLOBAL_LNG, cfg, 6), "Global LNG flows vs last year", "GWh/d")))
    P.append("<h3>LNG stocks, GWh</h3>" + table(v["stocks"], lvl_cols("GWh")))
    P.append(f"<p class='muted'>Tank inventory in m3 of LNG at {cfg['conversions']['lng_t_per_m3']} t/m3; afloat volumes in "
             f"tonnes; both at {lt} MWh/t.</p>")
    P.append("<h3>Laden canal and cape transits, vessels per day</h3>" + table(v["transits"], lvl_cols("vessels/d", 1)))
    P.append("<h3>Baltic LNG freight futures (front month), k$/day</h3>" + table(v["freight"], lvl_cols("k$/d", 1)))
    P.append(img(G.lines_vs_last_year(A.spec_series(b, A.FREIGHT, cfg), "Baltic LNG freight futures (front month)", "k$/day")))
    P.append("<p class='muted'>Spark30S/25S spot assessments and the NWE DES basis are not in this store; the desk report "
             "(Data/lng_report) carries them.</p>")

    # ---- weather & demand
    P.append("<h2 id='weather'>Weather &amp; demand</h2>")
    P.append("<h3>Heating degree days (base 18 °C), °C·day summed over each week</h3>" +
             table(v["hdd_table"], {"area": ("Area", 0, False), "hdd_next7": ("HDD next 7d", 1, False),
                                    "anom_wk1": ("Wk1 vs normal", 1, True), "anom_wk2": ("Wk2 vs normal", 1, True),
                                    "revision_dod": ("Revision d/d", 1, True), "issue": ("Run", 0, False)}))
    P.append("<p class='muted'>HDD sums over the week; positive = colder than the 10-year normal (bullish demand). The revision "
             "compares the latest ECMWF ensemble mean run with the previous day's run on the days both cover.</p>")
    P.append(img(G.hdd_chart(v["hdd"])))
    e = v["efor"]
    P.append(f"<h3>EFOR forecasts (Bloomberg COMDTY:MODEL, {e['issue']:%d %b %H:%M} UTC run)</h3>" if e["issue"] is not None else "<h3>EFOR forecasts</h3>")
    P.append(img(G.efor_chart(e)))
    P.append("<p class='muted'>EFOR gas demand is published in mcm/d and shown in GWh/d (same factor as supply); wind and "
             "residual load are daily means in GW of electric power.</p>")
    P.append("<h3>Observed gas demand, GWh/d</h3>" + table(v["demand"], lvl_cols("GWh/d")))

    # ---- power
    P.append("<h2 id='power'>Power &amp; fuel switching</h2>")
    sw = v["switching"]
    fs = sw.dropna(subset=["TTF"]).iloc[-1]
    ad = {k: (f"{d:%d %b}" if d is not None else "n/a") for k, d in sw.attrs.get("asof", {}).items()}
    P.append("<div class='grid'>" + kpi("Coal-switch price", _num(fs["switch_price"], 1), f"EUR/MWh gas · {fs.name:%d %b}") +
             kpi("Clean spark DE M1", _num(fs["clean_spark"], 1, True), f"EUR/MWh · power {ad.get('power')}") +
             kpi("Clean dark DE M1", _num(fs["clean_dark"], 1, True), f"EUR/MWh · API2 {ad.get('coal')}") +
             kpi("EUA", _num(fs["EUA"], 2), f"EUR/t · {ad.get('eua')}") +
             kpi("API2 (thermal)", _num(fs["coal_eur_mwh_th"], 2), f"EUR/MWh · {ad.get('coal')}") + "</div>")
    P.append("<p class='muted'>Inputs that have not printed for the latest TTF day are carried forward (up to 3 sessions); "
             "the date under each figure is the day it comes from.</p>")
    thermal, electric, quotes = A.switching_table(b, cfg, v["prompts"], sw)
    sw_cols = {"item": ("Item", 0, False), "value": ("Value", 2, False), "as_of": ("As of", 0, False),
               "chg_1d": ("Δ1d", 2, True), "chg_1w": ("Δ1w", 2, True), "source": ("Source", 0, False)}
    P.append("<h3>Fuel and carbon cost per MWh of fuel burnt, EUR/MWh (thermal)</h3>" + table(thermal, sw_cols))
    P.append("<h3>Cost and margin per MWh of electricity, EUR/MWh (electric)</h3>" + table(electric, sw_cols))
    P.append("<p class='muted'>Exchange quotes behind the table: " + "; ".join(
        f"{r['item']} {r['value']:,.{r['_nd']}f} {r['unit']} ({r['as_of']})" for _, r in quotes.iterrows()) + ".</p>")
    P.append("<p class='muted'>API2, EUA and EURUSD count as published the next business day at 19:00 (registry lag, a "
             "conservative backtest assumption), so they usually show one session behind TTF and power.</p>")
    P.append(img(G.switching_chart(v["switching"])))
    P.append(f"<p class='muted'>Efficiencies: gas {cfg['power']['gas_efficiency']:.0%}, coal {cfg['power']['coal_efficiency']:.0%} "
             "(ASSUMED, open user input). Switch price = gas price at which a gas plant's fuel + carbon cost equals a coal plant's.</p>")
    da = v["power_da"]
    P.append("<h3>Day-ahead base power, EUR/MWh (GB converted from GBP)</h3><div class='two'><div>" + table(
        da, {"series": ("Market", 0, False), "last": ("Last DA", 1, False), "avg_7d": ("7d avg", 1, False),
             "vs_prior_30d": ("vs prior 30d", 1, True), "vs_ly_pct": ("vs LY %", 0, True)})
             + "</div><div>" + (img(G.bars(da, "series", "avg_7d", "Day-ahead base power, 7-day average", "EUR/MWh")) if len(da) else "") + "</div></div>")

    # ---- risk & forecast
    P.append("<h2 id='risk'>Risk &amp; forecast</h2>")
    iv = vv["iv"].iloc[-1] if len(vv["iv"]) else np.nan
    pr = bv["probs"]
    P.append("<div class='grid'>" + kpi("Realised vol 20d", f"{100 * vv['rv20'].dropna().iloc[-1]:.0f}%") +
             kpi("HAR vol, next 20d", f"{100 * vv['har']:.0f}%", "price-only benchmark (H5)") +
             kpi("Implied ATM M1", f"{iv:.0f}%", f"premium {iv - 100 * vv['har']:+.0f} pts vs HAR") +
             kpi(f"5d 1σ range ({A.mlabel(vv['front_month'])})", f"{vv['cone1'][5][0]:.1f}–{vv['cone1'][5][1]:.1f}", "EUR/MWh") +
             kpi("20d 1σ range", f"{vv['cone1'][20][0]:.1f}–{vv['cone1'][20][1]:.1f}", f"2σ {vv['cone2'][20][0]:.0f}–{vv['cone2'][20][1]:.0f}") +
             kpi("State probabilities", f"{pr['p_chill']:.2f} / {pr['p_normal']:.2f} / {pr['p_hot']:.2f}", "chill / normal / hot") + "</div>")
    P.append(img(G.vol_chart(vv, bv)))
    dur = bv["durations"]
    P.append(f"<p>Behaviour states (D-070): 3-state HMM on relative vol, shock size and curve activity, refit each half-year on "
             f"past data, filtered only. Expected episode lengths now {dur[0]:.1f} / {dur[1]:.1f} / {dur[2]:.1f} sessions "
             "(chill / normal / hot). The state persists, and that persistence is the forecastable part (R4); the state "
             "does not predict price direction (R2/R3). The cone is the forward ± HAR vol, centred on today's settle "
             "(the forward is the best point forecast).</p>")

    # ---- data
    P.append("<h2 id='data'>Data freshness</h2>")
    f2 = fr.assign(status=fr["status"].map(lambda s: f"<span class='stale'>{s}</span>" if s != "ok" else s))
    P.append(table(f2, {"family": ("Family", 0, False), "last": ("Last point", 0, False),
                        "lag_bdays": ("Business days old", 0, False), "status": ("Status", 0, False)}, raw=frozenset({"status"})))
    P.append("<p class='muted'>Read-only from <code>ttf_forecaster/data/live</code>. To refresh prices, storage and flows before "
             "the brief, run <code>scripts/refresh_market_data.py</code> (live Bloomberg calls through a temporary authorised config). Assumptions are in "
             "<code>configs/brief.yaml</code>.</p>")
    return f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" \
           f"<title>LNG Morning Brief</title><style>{CSS}</style></head><body>{''.join(P)}</body></html>"


def build(as_of: pd.Timestamp | str | None = None, *, config_dir: str | None = None, out: Path | None = None,
          data: BriefData | None = None) -> Path:
    cfg = brief_config(config_dir)
    b = data or load(as_of, config_dir=config_dir)
    v = compute(b, cfg)
    page = render(b, cfg, v)
    out_dir = out or PROJECT_ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"lng_brief_{b.as_of.tz_convert('Europe/Amsterdam'):%Y-%m-%d}.html"
    path.write_text(page, encoding="utf-8")
    log.info("brief written %s (%d KB)", path, path.stat().st_size // 1024)
    return path
