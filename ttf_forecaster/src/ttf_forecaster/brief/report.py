"""Assemble the LNG morning brief: compute every view, draw the charts, write one self-contained HTML file.

Entry point: ``build(as_of=None) -> Path``. Reads only the live store (no vendor calls, nothing is sent anywhere).
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import numpy as np
from plotly.offline import get_plotlyjs
import pandas as pd

from ttf_forecaster.brief import analytics as A
from ttf_forecaster.brief import charts as G
from ttf_forecaster.brief import insights as I
from ttf_forecaster.brief import liquefaction as Q
from ttf_forecaster.brief import power_mix as PM
from ttf_forecaster.data import liquefaction as liq_data
from ttf_forecaster.brief.data import BriefData, brief_config, load, store_root
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.settings import PROJECT_ROOT, load_config

log = get_logger(__name__)

PLOTLY_JS = get_plotlyjs()  # embedded once, so the brief works offline and as an attachment

FRESHNESS = [("Gas/oil forward curves", "curve:TTF"), ("EU storage (AGSI via Bloomberg)", "storage.eu.inventory_twh"),
             ("Norway flows", "flow.no.exit_total_mcmd"), ("EU LNG send-out", "lng.eu.sendout_gwhd"),
             ("LNG imports by country (cargoes)", "lng.region.nwe.imports_mcm"),
             ("Global LNG flows (AHOY)", "lng.global.exports_t_per_d"),
             ("Baltic LNG freight", "freight.blng2_usg_cont.front_future_usd_per_d"),
             ("Day-ahead power (auction date)", "price.power_de.da_eur_mwh"), ("EUA / API2", "price.eua.front_eur_t"),
             ("TTF implied vol", "vol.ttf.m1_atm_implied_pct"), ("FX", "fx.eurusd.spot_usd_per_eur"),
             ("Government yields", "rates.de.bund_10y_pct"), ("CPI (monthly)", "infl.ea.hicp_yoy_pct", 35),
             ("Inflation consensus / swaps", "infl.ea.swap_zc_1y_pct"),
             ("COT: TTF (ICE Endex, weekly)", "cot.ttf.mm_net_mwh", 10),
             ("COT: Brent (ICE, weekly)", "cot.brent.mm_net_contracts", 8),
             ("COT: Henry Hub (CFTC, weekly)", "cot.hh.mm_net_contracts", 8),
             ("Options volume (TTF, Brent)", "opt.ttf.call_volume_lots"),
             ("Weather forecast (Bloomberg WSI, ECMWF/GFS)", "forecast:weather.nwe.hdd18_degc_day"),
             ("EFOR energy forecasts", "forecast:efor.de.gas_rescom_bbg_mcmd"),
             ("LNG fleet snapshot (declared ETAs)", "fleet"),
             ("Liquefaction database (S&P Global)", "liquefaction", 25),
             ("Platts JKM MOC tape (eWindow)", "jkm_moc"),
             ("Gassco outage sheet", "forecast:outage.no.gassco_planned_mcmd"),
             ("EEX power forwards DE/FR", "power_fwd"),
             ("SMARD hourly (day-ahead DE/FR, German mix)", "smard"),
             ("Power actuals DE (generation, load)", "power.de.load_act_mw", 3),
             ("Power actuals FR (nuclear, load)", "power.fr.load_act_mw", 3),
             ("REMIT outage plan DE/FR (BSRCH)", "forecast:power.fr.outage_nuclear_unavail_mw")]

CSS = """
:root{--ink:#1f2933;--muted:#7b8794;--line:#e4e7eb;--bg:#ffffff;--panel:#f7f9fb;--bull:#2e7d32;--bear:#c62828;--info:#0b5394;--warn:#b26a00}
body{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);margin:0;font-size:13px}
.layout{display:grid;grid-template-columns:210px minmax(0,1fr);max-width:1440px;margin:0 auto}
.side{position:sticky;top:0;align-self:start;height:100vh;overflow-y:auto;border-right:1px solid var(--line);
  padding:18px 10px 18px 14px;background:var(--panel);box-sizing:border-box}
.side .brand{font-weight:700;font-size:13px;margin:0 0 2px}.side .when{color:var(--muted);font-size:11px;margin:0 0 12px}
.side a{display:block;padding:5px 8px;margin:1px 0;border-radius:5px;color:var(--ink);text-decoration:none;font-size:12.5px;
  border-left:3px solid transparent}
.side a:hover{background:#e9eef4}.side a.active{background:#dfe8f3;border-left-color:var(--info);font-weight:600;color:var(--info)}
.side .top{margin-top:12px;color:var(--muted);font-size:11px}
main{padding:0 22px 40px;min-width:0}h2{scroll-margin-top:12px}
@media(max-width:900px){.layout{grid-template-columns:1fr}.side{position:sticky;top:0;height:auto;z-index:10;display:flex;
  overflow-x:auto;white-space:nowrap;border-right:none;border-bottom:1px solid var(--line);padding:6px}
  .side .brand,.side .when,.side .top{display:none}.side a{display:inline-block}main{padding:0 16px 40px}h2{scroll-margin-top:52px}}
h1{font-size:22px;margin:18px 0 2px}h2{font-size:16px;margin:28px 0 8px;border-bottom:2px solid var(--ink);padding-bottom:4px}
h3{font-size:13px;margin:14px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--muted);margin:0 0 12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}.kpi .l{color:var(--muted);font-size:11px}
.kpi .v{font-size:18px;font-weight:600}.kpi .c{font-size:11px}
.tw{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;width:auto;margin:4px 0 10px;font-size:12px}th{text-align:right;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);padding:3px 8px;white-space:nowrap;vertical-align:bottom}
td{text-align:right;padding:2px 8px;border-bottom:1px solid var(--line);white-space:nowrap}tr:hover td{background:#f2f5f8}
.chart{margin:6px 0 14px;border:1px solid var(--line);border-radius:6px}th:first-child,td:first-child{text-align:left}
.pos{color:var(--bull)}.neg{color:var(--bear)}.muted{color:var(--muted)}
.ins{list-style:none;padding:0;margin:0}.ins li{padding:6px 10px;margin:4px 0;border-left:4px solid var(--info);background:var(--panel);border-radius:0 4px 4px 0}
.ins li.bullish{border-color:var(--bull)}.ins li.bearish{border-color:var(--bear)}.tag{font-size:10px;text-transform:uppercase;color:var(--muted);margin-right:6px}
.box{background:#fff8e6;border:1px solid #f0d9a8;border-radius:6px;padding:10px 12px;margin:10px 0}
img{max-width:100%;height:auto;display:block;margin:6px 0}.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px;align-items:start}
.two{display:grid;grid-template-columns:auto 1fr;gap:16px;align-items:start}
@media(max-width:800px){.two{grid-template-columns:1fr}}.stale{color:var(--warn);font-weight:600}
.state{display:inline-block;padding:2px 8px;border-radius:10px;font-weight:600}.state.chill{background:#d6eaf8}.state.normal{background:#eceff1}.state.hot{background:#fadbd8}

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
    return f"<div class='tw'><table><tr>{head}</tr>{''.join(rows)}</table></div>"


def img(fig: Any) -> str:
    """Interactive chart (hover values, zoom, legend toggles)."""
    return f"<div class='chart'>{G.to_html(fig)}</div>"


def kpi(label: str, value: str, change: str = "") -> str:
    return f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div><div class='c'>{change}</div></div>"


def freshness(b: BriefData, cfg: dict[str, Any]) -> pd.DataFrame:
    today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    rows = []
    for lab, key, *limit in FRESHNESS:  # optional third item: allowed age in business days (weekly / monthly data)
        max_age = int(limit[0]) if limit else int(cfg["stale_bdays"])
        d = b.last_points.get(key)
        if d is None:
            rows.append({"family": lab, "last": "missing", "lag_bdays": np.nan, "status": "MISSING"})
            continue
        lag = int(np.busday_count(pd.Timestamp(d).date(), today.date()))
        rows.append({"family": lab, "last": pd.Timestamp(d).strftime("%a %d %b %Y"), "lag_bdays": lag,
                     "status": "STALE" if lag > max_age else "ok"})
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
                         "oi": A.open_interest(b), "freshness": freshness(b, cfg),
                         "yields": A.yields(b), "yields_table": A.yields_table(b), "slopes": A.slopes_table(b),
                         "policy": A.policy_table(b), "inflation": A.inflation_table(b),
                         "implied_infl": A.implied_inflation(b), "infl_paths": A.inflation_paths(b),
                         "cot_summary": A.cot_summary(b), "cot_native": {m: A.cot_native(b, m) for m in A.COT_MARKETS},
                         "cot_pct": {m: A.cot_pct(A.cot_frame(b, m)) for m in A.COT_MARKETS},
                         "liq": liquefaction_view(b), "options": A.options_table(b),
                         "options_frames": {m: A.options_frame(b, m) for m in A.OPT_MARKETS},
                         "moc": A.moc_flow(b, cfg, load_config("sources/platts_moc"))}
    v["usd_mmbtu_per_eur_mwh"] = float(b.obs["fx.eurusd.spot_usd_per_eur"].dropna().iloc[-1]) / cfg["conversions"]["mmbtu_per_mwh"]
    v["vol"] = A.vol_view(b, cfg)
    v["state"] = A.behaviour_view(v["vol"]["front"])
    try:  # the power section is additive: a failure there must not cost the rest of the brief
        v["power_mix"] = PM.view(b, cfg)
    except Exception as exc:  # noqa: BLE001
        log.exception("power mix section failed")
        v["power_mix"] = {"error": f"{type(exc).__name__}: {exc}"}
    v["insights"] = I.build(v)
    return v


def liquefaction_view(b: BriefData) -> dict[str, Any]:
    raw = liq_data.load_latest(store_root())
    if raw.empty:
        return {}
    d = Q.prepare(raw)
    today = b.as_of.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    tl_est = Q.timeline(d, "est")
    tl_avail, disrupted = tl_est, {}
    for spec in (brief_config().get("liquefaction") or {}).get("disruptions") or []:
        exports = {c: b.obs.get(sid) for c, sid in (spec.get("countries") or {}).items()}
        tl_avail, det = Q.disruption_overlay(tl_avail, exports, spec, today)
        disrupted.update({c: {**x, "route": spec["name"], "start": spec["start"], "note": spec.get("note", "")}
                          for c, x in det.items()})
    m0 = today.to_period("M").to_timestamp()
    summ = Q.summary(d, today)
    summ["available"] = float(tl_avail.loc[m0].sum()) if m0 in tl_avail.index else np.nan
    bc = Q.by_country(d, today)
    avail_now = tl_avail.loc[m0] if m0 in tl_avail.index else pd.Series(dtype=float)
    bc.insert(2, "available", [float(avail_now.get(c, np.nan)) if c not in ("World",) and not c.startswith("Other")
                               else np.nan for c in bc["country"]])
    other = bc["country"].str.startswith("Other")
    named = bc.loc[~other & (bc["country"] != "World"), "country"]
    bc.loc[other, "available"] = float(avail_now.drop(labels=list(named), errors="ignore").sum())
    bc.loc[bc["country"] == "World", "available"] = float(avail_now.sum())
    up = Q.upcoming(d, today)
    up.insert(5, "route", up["country"].map(lambda c: f"{disrupted[c]['route']}: shut" if c in disrupted else ""))
    return {"d": d, "today": today, "summary": summ, "by_country": bc, "tl_avail": tl_avail, "disrupted": disrupted,
            "upcoming": up, "recent": Q.recent_startups(d, today), "adds": Q.additions_by_year(d, today),
            "tl_est": tl_est, "tl_ann": Q.timeline(d, "ann").sum(axis=1),
            "tl_pre": Q.timeline(d, "est", statuses=Q.OPERATED + Q.FIRM + Q.PRE_FID).sum(axis=1),
            "snapshot": raw.attrs.get("snapshot_time"), "source": raw.attrs.get("source"),
            "modified": raw["modifiedDate"].max() if "modifiedDate" in raw else None}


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


NAV_LABELS = {"head": "Headlines", "prices": "Prices & curve", "arb": "Arbitrage & US netbacks", "storage": "EU storage",
              "supply": "EU supply & LNG imports", "global": "Global LNG & freight", "liq": "Liquefaction capacity",
              "weather": "Weather & demand", "power": "Power & fuel switching", "powermix": "Power mix generation",
              "cot": "Positioning (COT)",
              "options": "Options activity", "macro": "Inflation & rates", "risk": "Risk & forecast", "data": "Data freshness"}

SIDEBAR_JS = """
(function(){var links=[].slice.call(document.querySelectorAll('.side a[href^="#"]'));
var map={};links.forEach(function(a){map[a.getAttribute('href').slice(1)]=a;});
var heads=[].slice.call(document.querySelectorAll('main h2[id]'));
function set(id){links.forEach(function(a){a.classList.remove('active');});if(map[id]){map[id].classList.add('active');
 var s=document.querySelector('.side');var r=map[id].getBoundingClientRect(),q=s.getBoundingClientRect();
 if(r.top<q.top||r.bottom>q.bottom||r.left<q.left||r.right>q.right){map[id].scrollIntoView({block:'nearest',inline:'nearest'});}}}
function onScroll(){var cur=heads.length?heads[0].id:null;for(var i=0;i<heads.length;i++){
 if(heads[i].getBoundingClientRect().top<=120){cur=heads[i].id;}}
 if(heads.length&&window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-2){cur=heads[heads.length-1].id;}
 set(cur);}
window.addEventListener('scroll',onScroll,{passive:true});onScroll();
// Charts draw and resize after a jump to #section and push it down: keep the target pinned for a few seconds
// (and after every index click) unless the reader scrolls by hand.
var manual=false;['wheel','touchstart','keydown','mousedown'].forEach(function(e){window.addEventListener(e,function(ev){
 if(!(ev.target.closest&&ev.target.closest('.side'))){manual=true;}},{passive:true});});
function pin(id){if(!id){return;}manual=false;var n=0;var timer=setInterval(function(){var el=document.getElementById(id);
 if(manual||!el||++n>12){clearInterval(timer);return;}var top=el.getBoundingClientRect().top;
 if(Math.abs(top-parseFloat(getComputedStyle(el).scrollMarginTop||0))>4){el.scrollIntoView();}onScroll();},250);}
links.forEach(function(a){a.addEventListener('click',function(){pin(a.getAttribute('href').slice(1));});});
window.addEventListener('load',function(){if(location.hash){pin(location.hash.slice(1));}});})();
"""


def sidebar(parts: list[str], built: str) -> str:
    """Index of every h2 section actually present on the page (optional sections drop out on their own)."""
    items = []
    for sid, title in re.findall(r"<h2 id='([^']+)'>(.*?)</h2>", "".join(parts)):
        label = NAV_LABELS.get(sid) or html.unescape(re.sub(r"<[^>]+>", "", title))
        items.append(f"<a href='#{sid}'>{html.escape(label)}</a>")
    return ("<aside class='side'><p class='brand'>LNG Morning Brief</p>"
            f"<p class='when'>{html.escape(built)}</p>" + "".join(items)
            + "<a class='top' href='#'>↑ back to top</a></aside>")


def power_mix_html(pm: dict[str, Any], cfg: dict[str, Any]) -> str:
    """The "Power Mix Generation" section (D-080): prices and their drivers, renewables, French nuclear, thermal
    availability, the generation mix and the stack-model fair value. All prices EUR/MWh, all power GW."""
    P: list[str] = ["<h2 id='powermix'>Power Mix Generation</h2>"]
    pw = cfg["power"]
    P.append("<p class='muted'>Germany and France. Day-ahead: EPEX base/peak indices (Bloomberg) and hourly prices (SMARD). "
             "Forwards: EEX settles of specific contracts (DE Phelix, FR financial; configs/sources/eex_power.yaml). "
             "Generation, load and capacity: Bloomberg (ENTSO-E / RTE / BNEF); forecasts: Bloomberg EFOR; outages: REMIT via "
             f"Bloomberg BSRCH. Gas-plant cost = TTF / {pw['gas_efficiency']:.0%} + EUA × {pw['gas_t_co2_per_mwh_th']} / "
             f"{pw['gas_efficiency']:.0%} (same plant as the fuel-switching section, ASSUMED).</p>")
    da, bd, at = pm["da"], pm["board"], pm["attr"]
    ren, nuc, th, mix = pm["ren"], pm["nuc"], pm["thermal"], pm["mix"]
    st = pm.get("stack") or {}

    # KPI row
    k = []
    for mkt in ("DE base", "FR base"):
        r = da.loc[da["market"] == mkt] if len(da) else da
        if len(r):
            r = r.iloc[0]
            k.append(kpi(f"{mkt} day-ahead ({r['day']})", f"{r['last']:.1f}", f"{_num(r['chg_1d'], 1, True)} d/d · "
                         f"{_num(r['chg_1w'], 1, True)} vs week before"))
    for prod in ("DE base", "FR base"):
        r = bd.loc[(bd["product"] == prod) & (bd["slot"] == "Cal+1")] if len(bd) else bd
        if len(r):
            r = r.iloc[0]
            k.append(kpi(f"EEX {prod} {r['contract']}", f"{r['last']:.2f}", f"{_num(r['chg_1d'], 2, True)} d/d · "
                         f"{_num(r['chg_1w'], 2, True)} w/w"))
    rt = ren.get("table", pd.DataFrame())
    w = rt.loc[rt["series"] == "DE wind"] if len(rt) else rt
    if len(w):
        w = w.iloc[0]
        k.append(kpi("DE wind next 7d (EFOR)", f"{w['fc_7d']:.1f} GW", f"{_num(w['fc_vs_normal'], 1, True)} GW vs normal"))
    if nuc:
        k.append(kpi("FR nuclear available today", f"{nuc['now']:.1f} GW",
                     f"next 28d {nuc['next28']:.1f} · {_num(nuc['next28'] - nuc['next28_wk'], 1, True)} vs plan 1w ago"))
    burn = mix.get("de_gas_burn")
    if burn:
        k.append(kpi("DE gas-fired output (7d)", f"{burn['gw_7d']:.1f} GW",
                     f"≈ {burn['gwhd_7d']:,.0f} GWh/d gas · {_num(burn['gwhd_7d'] - burn['gwhd_ly'], 0, True)} vs LY"))
    stt = st.get("table", pd.DataFrame())
    cal = stt.loc[(stt["product"] == "DE base") & stt["contract"].str.startswith("Cal")] if len(stt) else stt
    if len(cal):
        c = cal.iloc[0]
        fvv = c["fv_now"] if np.isfinite(c["fv_now"]) else c["fv"]
        k.append(kpi(f"Stack model {c['contract']} DE base", f"{fvv:.1f}", f"EEX {c['settle_now']:.1f} · gap {_num(c['gap_now'], 1, True)}"))
    P.append("<div class='grid'>" + "".join(k) + "</div>")

    # ---- prices and what moved them
    P.append("<h3>Day-ahead prices by delivery day, EUR/MWh (EPEX base and peak indices)</h3>" + table(da, {
        "market": ("Market", 0, False), "day": ("Delivery day", 0, False), "last": ("Price", 1, False),
        "chg_1d": ("Δ d/d", 1, True), "chg_1w": ("Δ vs same day last week", 1, True), "avg_7d": ("7d avg", 1, False),
        "avg_30d": ("30d avg", 1, False), "pct_1y": ("1y pctile", 0, False), "z_1d": ("Δ d/d z (1y)", 1, True)}))
    tabs = []
    for c in ("DE", "FR"):
        a = at.get(c) or {}
        if not a:
            continue
        t = a["table"].assign(
            coef_txt=lambda d: d["coef"].map(lambda x: f"{x:+.2f}" if pd.notna(x) else ""),
            driver=lambda d: [f"{x.split(' (')[0]}, {u}" if u and u != "flag" else x.split(" (")[0]
                              for x, u in zip(d["driver"], d["unit"].fillna(""))])
        tabs.append(f"<div><h3>{c}: {a['prev_day']:%a %d %b} {a['price_prev']:.1f} → {a['day']:%a %d %b} {a['price']:.1f} "
                    f"EUR/MWh ({_num(a['change'], 1, True)})</h3>" + table(t, {
                        "driver": ("Driver, unit", 0, False), "prev": ("Day before", 1, False),
                        "value": ("Day", 1, False), "change": ("Change", 1, True), "coef_txt": ("Per unit", 0, False),
                        "contribution": ("EUR/MWh", 1, True)})
                    + f"<p><b>Probable cause:</b> {html.escape(PM.cause_text(a))}.</p>"
                    + f"<p class='muted'>Fit: {a['n']} delivery days {a['fit_from']:%d %b}–{a['fit_to']:%d %b %Y}, "
                      f"R² {a['r2']:.2f}. Driver values: {html.escape(a['source'])}.</p></div>")
    if tabs:
        P.append("<h3>Probable cause of the latest day-ahead move: linear driver fit, contributions in EUR/MWh</h3>"
                 "<div class='grid3'>" + "".join(tabs) + "</div>")
        P.append(img(G.attribution_chart(at)))
        P.append("<p class='muted'>Daily base price regressed on residual load (load − wind − solar), the gas-plant cost of the gas "
                 "traded the day before, weekend flags and, for France, nuclear available capacity, over the last "
                 f"{cfg['power_mix']['regression_days']} delivery days with published actuals. Per unit = EUR/MWh of price per "
                 "unit of the driver; EUR/MWh = per unit × change (the driver's contribution). "
                 "A description of the recent past, not a forecast; the merit order is convex, so large moves are under-explained "
                 "by a linear fit.</p>")
    if len(bd):
        P.append("<h3>EEX forwards, EUR/MWh: fixed-contract changes and how much of the day's move fuel explains</h3>" + table(bd, {
            "product": ("Product", 0, False), "contract": ("Contract", 0, False), "last": ("Settle", 2, False),
            "chg_1d": ("Δ1d", 2, True), "chg_1w": ("Δ1w", 2, True), "chg_1m": ("Δ1m", 2, True),
            "cost": ("Gas-plant cost", 2, False), "spark": ("Clean spark", 2, True), "chg_cost_1d": ("Δ cost 1d", 2, True),
            "beta": ("Pass-through β", 2, False), "r2": ("R²", 2, False), "expl_gas": ("Δ1d from gas", 2, True),
            "expl_co2": ("Δ1d from CO2", 2, True), "other": ("Δ1d power-specific", 2, True)}))
        P.append(f"<p class='muted'>Settles of {bd['trade_date'].max():%a %d %b}. Gas-plant cost of the same delivery period: TTF "
                 "monthly settles averaged over the period (weeks: TTF day-ahead) with the EUA December of the delivery year "
                 "(ICE Endex settle of the same trade date). Pass-through β = "
                 f"slope of daily power changes on daily cost changes, same contract, last {cfg['power_mix']['passthrough_days']} "
                 "trade dates, no intercept. Δ from gas/CO2 = β × that input's cost change; power-specific = the rest (renewables "
                 "and nuclear outlook, demand, risk premium). Peak and base use the same cost.</p>")
        P.append(img(G.power_prices_chart(pm["da_hist"], pm.get("fwd_hist") or {})))
        if pm.get("curves"):
            P.append(img(G.power_curve_chart(pm["curves"])))
    hv = pm.get("hourly") or {}
    if hv.get("profiles"):
        P.append("<h3>Hourly shape of the day-ahead price, EUR/MWh (SMARD)</h3>")
        P.append("<p>" + " · ".join(
            f"<b>{c}</b> {x['day']:%a %d %b}: min {x['min']:.1f}, max {x['max']:.1f}, midday (11–15h) {x['solar_hours']:.1f}, "
            f"evening (17–21h) {x['evening_peak']:.1f}, {x['neg_hours']} negative hours" for c, x in hv["profiles"].items()) + "</p>")
        P.append(img(G.hourly_profile_chart(hv)))
    if len(hv.get("mix", [])):
        P.append(img(G.hourly_mix_chart(hv)))
        P.append("<p class='muted'>SMARD actual generation in GW (hourly MWh = average MW), last 7 days; SMARD publishes the "
                 "German day-ahead later than Bloomberg, so its last price day can trail the table above.</p>")

    # ---- renewables
    if len(rt):
        iss = rt["issue"].dropna()
        P.append("<h3>Wind and solar: installed capacity, realised and EFOR forecast output, GW (load factor in %)</h3>" + table(rt, {
            "series": ("Series", 0, False), "cap_now": ("Capacity now", 1, False), "cap_end_next": ("Capacity end next year", 1, False),
            "last_day": ("Last actual", 0, False), "last": ("Last day", 1, False), "avg_7d": ("7d avg", 1, False),
            "lf_7d": ("7d load factor %", 0, False), "normal_7d": ("7d normal", 1, False), "fc_7d": ("Next 7d (EFOR)", 1, False),
            "normal_next7": ("Next 7d normal", 1, False), "fc_vs_normal": ("Next 7d vs normal", 1, True),
            "fc_wk2": ("Week 2 (EFOR)", 1, False), "revision": ("Revision vs prev run", 1, True)}))
        P.append(img(G.renewables_chart(ren)))
        yrs = ren.get("years") or []
        P.append(f"<p class='muted'>Normal = the {len(yrs)} complete years {yrs[0] if yrs else ''}–{yrs[-1] if yrs else ''}: each year's "
                 "load factor (output ÷ installed capacity, 7-day centred mean) on the same calendar day, averaged and applied to "
                 "today's capacity; the band is the lowest and highest year. Capacity: Bloomberg/BNEF year-end installed capacity, "
                 "linear within a year and extrapolated past the last year-end at that year's pace (scenario, not a forecast). "
                 "EFOR: Bloomberg's ECMWF/GFS-driven model, latest run"
                 + (f" {pd.Timestamp(iss.max()):%d %b %H:%M} UTC" if len(iss) else "") + "; solar runs about 8 days, wind 10–16. "
                 "FR wind = RTE total wind (onshore and offshore) against onshore capacity only, so its load factor reads slightly "
                 "high.</p>")
        P.append(img(G.capacity_chart(ren)))

    # ---- French nuclear
    if nuc:
        mt = nuc["monthly"]
        P.append(f"<h3>French nuclear, GW (REMIT plan of {nuc['issue']:%d %b}, compared with {nuc['issue_wk']:%d %b})</h3>"
                 if nuc.get("issue_wk") is not None else "<h3>French nuclear, GW</h3>")
        P.append("<div class='grid'>" + kpi("Output, last day", f"{nuc['last_output']:.1f} GW",
                                            f"{pd.Timestamp(nuc['last_output_day']):%a %d %b} · 7d {nuc['output_7d']:.1f}")
                 + kpi("Available today", f"{nuc['now']:.1f} GW", f"{nuc['unavail_now']:.1f} GW out on REMIT")
                 + kpi("Available next 28d", f"{nuc['next28']:.1f} GW", f"{_num(nuc['next28'] - nuc['next28_wk'], 1, True)} vs plan 1w ago")
                 + kpi("Fleet capacity", f"{nuc['cap']:.1f} GW", f"output + outages peaked at {nuc['implied_cap']:.1f}") + "</div>")
        P.append(img(G.nuclear_chart(nuc)))
        P.append("<h3>Available nuclear by month, GW: latest plan vs a week earlier and vs a year earlier</h3>" + table(mt, {
            "month": ("Month", 0, False), "avail_plan": ("Plan, latest", 1, False), "avail_plan_wk": ("Plan, 1w earlier", 1, False),
            "revision": ("Revision", 1, True), "avail_ly": ("Realised a year earlier", 1, False), "vs_ly": ("Plan vs LY", 1, True),
            "output_ly": ("Output a year earlier", 1, False)}))
        P.append(f"<p class='muted'>Available = fleet capacity {nuc['cap']:.1f} GW (ASSUMED, RTE/EDF incl. Flamanville 3; "
                 "configs/brief.yaml) − REMIT unavailable capacity (BSRCH ASSET_OUTAGE:POWER_PLANT, daily snapshots). Output sits "
                 "below availability because nuclear modulates with price and demand, so the outage plan, not output, is the "
                 "supply shock. Plans are snapshotted daily from 13 Oct 2026; realised availability runs back a year.</p>")

    # ---- thermal availability
    tt = th.get("table", pd.DataFrame())
    if len(tt):
        P.append(f"<h3>Thermal fleet availability, GW (REMIT; next month = {th['m1']})</h3>" + table(tt, {
            "country": ("Country", 0, False), "fuel": ("Fuel", 0, False), "installed": ("Installed", 1, False),
            "unavail_now": ("Out today", 1, False), "avail_now": ("Available today", 1, False), "avail_pct": ("Available %", 0, False),
            "unavail_28d": ("Out, next 28d avg", 1, False), "rev_28d": ("vs plan 1w ago", 1, True),
            "unavail_ly": ("Out, same days LY", 1, False), "unavail_m1": ("Out, next month", 1, False),
            "gen_7d": ("Output 7d avg", 1, False), "util": ("Output / available %", 0, False)}))
        P.append(img(G.thermal_chart(th)))
        P.append("<p class='muted'>German installed capacity: Bundesnetzagentur plant list (MaStR, 05 Nov 2026), units in the market "
                 "(configs/brief.yaml). REMIT covers units of 100 MW and more, so availability is an upper bound. France has no "
                 "verified thermal capacity here: its non-nuclear rows show outages only.</p>")

    # ---- generation mix
    mt = mix.get("table", pd.DataFrame())
    if len(mt):
        P.append("<h3>Generation mix, GW (daily means; share of total generation in %)</h3>" + table(mt, {
            "country": ("Country", 0, False), "fuel": ("Fuel", 0, False), "last_day": ("To", 0, False),
            "avg_7d": ("7d avg", 1, False), "share": ("Share %", 0, False), "vs_prior_30d": ("vs prior 30d", 1, True),
            "vs_ly": ("vs LY", 1, True)}))
        P.append(img(G.mix_chart(mix)))
        if burn:
            P.append(f"<p class='muted'>German gas burn for power ≈ gas-fired output × 24 h ÷ {burn['eff']:.0%} (GCV efficiency, "
                     "ASSUMED, as the fuel-switching section).</p>")

    # ---- stack model
    if len(stt):
        age = f"{st['asof']:%d %b %Y}, {st['age_days']} days old" + (" — STALE, re-run it" if st["stale"] else "")
        P.append(f"<h3>Fundamental fair value: German merit-order stack model (PowerFundamentalsModels/power_stack, v2_gas; "
                 f"run of {html.escape(age)}), EUR/MWh</h3>" + table(stt, {
                     "product": ("Product", 0, False), "contract": ("Contract", 0, False), "fv": ("Model FV (run)", 1, False),
                     "fv_p10": ("p10", 1, False), "fv_p90": ("p90", 1, False), "settle_asof": ("EEX at run", 2, False),
                     "fv_now": ("Model FV at today's fuel", 1, False), "settle_now": ("EEX now", 2, False),
                     "gap_now": ("EEX − model", 1, True)}))
        P.append("<p class='muted'>Model fair value = mean of the hourly stack price over 11 weather years (2015–2025) with today's "
                 "fleet, capacity and fuel forwards at the run date; p10/p90 across weather years. For the calendar year it is "
                 "re-evaluated at today's TTF Cal and EUA through the model's own (TTF, EUA) sensitivity grid; other contracts are "
                 "shown at the run's fuel prices. The gap is risk premium plus model error (the model is known to price evenings "
                 "too low); read it as relative value, not a signal. Report: power_stack/REPORT.pdf.</p>")
    return "".join(P)


def render(b: BriefData, cfg: dict[str, Any], v: dict[str, Any]) -> str:
    asof_local = b.as_of.tz_convert("Europe/Amsterdam")
    px_date = b.curves["TTF"].index[-1]
    board, st, bv, vv = v["board"], v["storage"], v["state"], v["vol"]
    P: list[str] = []
    P.append(f"<h1>LNG &amp; European Gas Morning Brief</h1><p class='sub'>Built {asof_local:%a %d %b %Y %H:%M} "
             f"Amsterdam · prices as of the {px_date:%a %d %b} settle · source: ttf_forecaster live store "
             f"(Bloomberg/BNEF/BSRCH/BQL, licensed, internal use only)</p>")
    fr = v["freshness"]
    stale = fr.loc[fr["status"] != "ok", "family"].tolist()
    if stale:
        P.append(f"<div class='box'><b>Stale inputs:</b> {html.escape(', '.join(stale))}. Prices, storage, flows and LNG refresh "
                 "with <code>scripts/refresh_market_data.py</code>; weather, EFOR, outages and the fleet with the daily snapshot; "
                 "the Gassco sheet is updated by hand.</div>")

    # ---- headline KPIs: every price in $/MMBtu (user request 2026-11-20); changes on the same contract, FX included
    def k_row(hub: str, unit: str, nd: int = 2) -> str:
        r = board.loc[board["hub"] == hub]
        if r.empty:
            return ""
        r = r.iloc[0]
        return kpi(f"{hub} {r['contract']} ({unit})", f"{r['usd_mmbtu']:,.{nd}f}",
                   f"{_num(r['chg_1d_usd'], nd, True)} d/d · {_num(r['chg_1w_usd'], nd, True)} w/w")
    k = [k_row("TTF", "$/MMBtu"), k_row("JKM", "$/MMBtu"), k_row("Henry Hub", "$/MMBtu"), k_row("NBP", "$/MMBtu"),
         k_row("Brent", "$/MMBtu oil-eq.")]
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
    asia = [s for s in A.GLOBAL_LNG if s[0] in A.ASIA_IMPORTS]
    P.append(img(G.lines_vs_last_year(A.spec_series(b, asia, cfg), "Asian LNG importers vs last year (AHOY net imports)",
                                      "GWh/d")))
    P.append("<h3>LNG stocks, GWh</h3>" + table(v["stocks"], lvl_cols("GWh")))
    P.append(f"<p class='muted'>Tank inventory in m3 of LNG at {cfg['conversions']['lng_t_per_m3']} t/m3; afloat volumes in "
             f"tonnes; both at {lt} MWh/t.</p>")
    P.append("<h3>Laden canal and cape transits, vessels per day</h3>" + table(v["transits"], lvl_cols("vessels/d", 1)))
    P.append("<h3>Baltic LNG freight futures (front month), k$/day</h3>" + table(v["freight"], lvl_cols("k$/d", 1)))
    P.append(img(G.lines_vs_last_year(A.spec_series(b, A.FREIGHT, cfg), "Baltic LNG freight futures (front month)", "k$/day")))
    P.append("<p class='muted'>Spark30S/25S spot assessments and the NWE DES basis are not in this store; the desk report "
             "(Data/lng_report) carries them.</p>")

    # ---- liquefaction capacity
    lq = v.get("liq") or {}
    if lq:
        s = lq["summary"]
        P.append("<h2 id='liq'>Liquefaction capacity (S&amp;P Global LNG Analytics)</h2>")
        P.append(f"<p class='muted'>Train-level database: {len(lq['d'])} trains with a capacity, records modified up to "
                 f"{pd.Timestamp(lq['modified']):%d %b %Y}; snapshot {pd.Timestamp(lq['snapshot']):%d %b %Y} from "
                 f"{html.escape(str(lq['source']))}. Nameplate capacity in mtpa (1 mtpa ≈ {Q.GWHD_PER_MTPA:.1f} GWh/d of "
                 "gas at 15.2 MWh/t). Firm = under construction, commissioning or FID reached; pre-FID = Proposed (stalled, "
                 "speculative and cancelled trains are excluded). <b>Available</b> = nameplate, except where an export route "
                 "is disrupted (configs/brief.yaml): there it is the country's actual exports (AHOY), annualised and capped at "
                 "nameplate, and ahead of today the last 30 days' rate held flat while the disruption lasts (a scenario, not a "
                 "forecast).</p>")
        dis = lq.get("disrupted") or {}
        if dis:
            P.append("<div class='box'><b>Route disruption in force.</b> " + "; ".join(
                f"{html.escape(c)}: nameplate {x['nameplate']:.1f} mtpa, exporting at {x['available']:.1f} mtpa (last 30 days; "
                f"{x['pre_disruption']:.1f} in the 90 days before {html.escape(str(x['start']))})" for c, x in dis.items())
                + f". {html.escape(next(iter(dis.values()))['route'])}: {html.escape(next(iter(dis.values()))['note'])}</div>")
        P.append("<div class='grid'>" + kpi("Available now", f"{s['available']:.0f} mtpa",
                                            f"{s['available'] * Q.GWHD_PER_MTPA:,.0f} GWh/d")
                 + kpi("Operating, nameplate", f"{s['operating']:.0f} mtpa",
                       f"{s['operating'] - s['available']:.0f} mtpa cut off by route disruption")
                 + kpi("Started, last 12 months", f"{s['started_12m']:.1f} mtpa")
                 + kpi("Firm adds, next 12 months", f"+{s['add_12m']:.1f} mtpa", f"{100 * s['add_12m'] / s['operating']:.0f}% of today")
                 + kpi("Firm adds, next 24 months", f"+{s['add_24m']:.1f} mtpa", f"next 36m +{s['add_36m']:.0f}")
                 + kpi("Firm adds to end-2030", f"+{s['firm_by_2030']:.0f} mtpa", f"firm pipeline {s['firm_total']:.0f}")
                 + kpi("Pre-FID (Proposed)", f"{s['pre_fid']:.0f} mtpa", "not sanctioned") + "</div>")
        P.append(img(G.liquefaction_timeline_chart(lq["tl_avail"], lq["tl_ann"], lq["tl_pre"], lq["today"],
                                                   nameplate=lq["tl_est"].sum(axis=1))))
        P.append("<div class='two'><div><h3>Capacity starting each year, mtpa</h3>" + table(lq["adds"], {
            "year": ("Year", 0, False), "firm_est": ("Firm (S&P date)", 1, False), "firm_ann": ("Firm (announced)", 1, False),
            "pre_fid": ("Pre-FID (S&P date)", 1, False)}) + "</div><div>" + img(G.liquefaction_additions_chart(lq["adds"]))
                 + "</div></div>")
        P.append("<h3>By country, mtpa (S&amp;P estimated start dates)</h3>" + table(lq["by_country"], {
            "country": ("Country", 0, False), "operating": ("Nameplate", 1, False), "available": ("Available now", 1, False),
            "share_pct": ("Share of nameplate %", 1, False),
            "add_12m": ("Firm +12m", 1, False), "add_24m": ("Firm +24m", 1, False), "operating_2030": ("End-2030 nameplate", 1, False),
            "firm_total": ("Firm pipeline", 1, False), "pre_fid": ("Pre-FID", 1, False)}))
        P.append(img(G.liquefaction_country_chart(lq["by_country"])))
        P.append("<h3>Firm trains starting in the next 36 months (capacity in mtpa; slip = S&amp;P estimate minus "
                 "announced, months; risk = S&amp;P overall risk score)</h3>" + table(lq["upcoming"], {
                     "train": ("Train", 0, False), "project": ("Project", 0, False), "country": ("Country", 0, False),
                     "capacity": ("mtpa", 1, False), "status": ("Status", 0, False), "route": ("Export route", 0, False),
                     "start_est": ("S&P start", 0, False),
                     "start_ann": ("Announced", 0, False), "slip": ("Slip, months", 0, True), "fid": ("FID", 0, False),
                     "risk": ("Risk", 0, False)}))
        if len(lq["recent"]):
            P.append("<h3>Started in the last 12 months, mtpa</h3>" + table(lq["recent"], {
                "train": ("Train", 0, False), "country": ("Country", 0, False), "capacity": ("mtpa", 1, False),
                "status": ("Status", 0, False), "start_est": ("Start", 0, False)}))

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
    if len(da):
        da = da.assign(day=pd.to_datetime(da["last_date"]).dt.strftime("%a %d %b"))
    P.append("<h3>Day-ahead base power by delivery day, EUR/MWh (GB converted from GBP)</h3><div class='two'><div>" + table(
        da, {"series": ("Market", 0, False), "day": ("Delivery day", 0, False), "last": ("Last DA", 1, False),
             "avg_7d": ("7d avg", 1, False), "vs_prior_30d": ("vs prior 30d", 1, True), "vs_ly_pct": ("vs LY %", 0, True)})
             + "</div><div>" + (img(G.bars(da, "series", "avg_7d", "Day-ahead base power, 7-day average", "EUR/MWh")) if len(da) else "") + "</div></div>")

    # ---- power mix generation
    pm = v.get("power_mix") or {}
    if pm.get("error"):
        P.append("<h2 id='powermix'>Power Mix Generation</h2>"
                 f"<div class='box'><b>Section not built:</b> {html.escape(pm['error'])}. See the build log.</div>")
    elif pm:
        P.append(power_mix_html(pm, cfg))

    # ---- positioning (COT)
    P.append("<h2 id='cot'>Positioning: Commitments of Traders</h2>")
    P.append("<p class='muted'>Weekly reports, futures and options combined. TTF: ICE Endex MiFID II position report (as of "
             "Friday, published the next Wednesday; investment funds are the speculative category). Brent: ICE Futures Europe COT; "
             "Henry Hub: CFTC disaggregated, NYMEX (both as of Tuesday, published Friday). Read it as crowding and context: in "
             "IntradayPrice_forecaster (D-021..D-024) positioning did not forecast 1-day or 1-week returns in any of the three "
             "markets.</p>")
    P.append("<h3>Speculative (fund) positioning across markets, % of open interest (changes in percentage points)</h3>" +
             table(v["cot_summary"], {"market": ("Market", 0, False), "report": ("Report as of", 0, False),
                                      "fund_label": ("Fund category", 0, False), "mm_net_pct": ("Net % OI", 1, True),
                                      "chg_1w_pp": ("Δ1w pp", 1, True), "chg_4w_pp": ("Δ4w pp", 1, True),
                                      "z_3y": ("z (3y)", 1, True), "pct_3y": ("3y pctile", 0, False),
                                      "mm_long_pct": ("Gross long % OI", 1, False), "mm_short_pct": ("Gross short % OI", 1, False),
                                      "pm_net_pct": ("Commercials net % OI", 1, True)}))
    labels = {m: A.COT_MARKETS[m]["cats"]["mm"] for m in A.COT_MARKETS}
    prices = {m: v["prompts"][A.COT_MARKETS[m]["price"]].level for m in A.COT_MARKETS if A.COT_MARKETS[m]["price"] in v["prompts"]}
    P.append(img(G.cot_net_chart(v["cot_pct"], prices, labels)))
    P.append(img(G.cot_categories_chart(v["cot_pct"], {m: A.COT_MARKETS[m]["cats"] for m in A.COT_MARKETS})))
    P.append(img(G.cot_gross_chart(v["cot_pct"], labels)))
    nat = []
    for m, tb in v["cot_native"].items():
        if tb.empty:
            continue
        u = tb.attrs["unit"]
        nd = 1 if u == "TWh" else 0
        nat.append(f"<div><h3>{m}, net positions in {u} (report {tb.attrs['report']:%d %b})</h3>" + table(tb, {
            "category": ("Category", 0, False), "net": (f"Net {u}", nd, True), "chg_1w": (f"Δ1w {u}", nd, True),
            "chg_4w": (f"Δ4w {u}", nd, True), "pct_oi": ("% of OI", 1, True)}) + "</div>")
    P.append("<div class='grid3'>" + "".join(nat) + "</div>")
    P.append("<p class='muted'>Contracts: Henry Hub 10,000 MMBtu, Brent 1,000 bbl. TTF positions are reported in MWh and shown "
             "in TWh; TTF open interest is the sum of the category longs (the report has no total).</p>")

    # ---- options activity
    ot = v.get("options")
    if ot is not None and len(ot):
        P.append("<h2 id='options'>Options activity</h2>")
        P.append("<p class='muted'>Aggregate exchange volume and open interest across all strikes and expiries "
                 "(Bloomberg AGGREGATE_CALL_VOL / AGGREGATE_PUT_VOL / *_OPEN_INT on FJSA Comdty for TTF, ICE Endex, and COA Comdty "
                 "for Brent, ICE). Volumes in lots; a day's figure is final the next morning. Henry Hub is not shown: the "
                 "equivalent NGA aggregate covers only a small part of the NYMEX gas options complex.</p>")
        P.append("<h3>Last session: volumes in lots, put/call ratios unitless</h3>" + table(ot, {
            "market": ("Market", 0, False), "day": ("Session", 0, False), "calls": ("Calls", 0, False),
            "puts": ("Puts", 0, False), "total": ("Calls + puts", 0, False), "avg20": ("20-day avg", 0, False),
            "vs_avg20_pct": ("vs 20d avg %", 0, True), "pct_1y": ("20d avg, 1y pctile", 0, False),
            "pc_day": ("P/C day", 2, False), "pc_20d": ("P/C 20d", 2, False), "pc_oi": ("P/C open int.", 2, False),
            "oi_total": ("Open interest", 0, False)}))
        P.append(img(G.options_volume_chart(v["options_frames"])))
        P.append(img(G.options_ratio_chart(v["options_frames"])))

    # ---- Platts JKM MOC flow
    mf = v.get("moc")
    if mf:
        P.append("<h2 id='moc'>JKM MOC flow (Platts)</h2>")
        P.append(f"<p class='muted'>Platts eWindow Market-on-Close, Asia LNG derivatives: consummated trades on the JKM front "
                 f"and next-contract swaps (spread trades left out), last trade {mf['last']:%a %d %b %Y}. Net = lots bought − "
                 f"lots sold per counterparty; 1 lot = 10,000 MMBtu, about {mf['lots_per_cargo']:.0f} lots per cargo. Net "
                 "position shows where the risk ended up, not who initiated it: a market maker can end short just by "
                 "quoting. Same views as the desk report (<code>Data/lng_report/platts.py</code>); the tape is refreshed by "
                 "<code>scripts/pull_jkm_moc.py</code>.</p>")
        P.append(img(G.moc_history_chart(mf["history"], mf["lots_per_cargo"], mf["sessions"])))
        P.append(img(G.moc_heatmap_chart(mf["heatmap"])))

    # ---- inflation & fixed income
    P.append("<h2 id='macro'>Inflation &amp; fixed income</h2>")
    P.append("<p class='muted'>Why it matters for gas: real rates and the dollar drive the cost of carry and storage financing, "
             "energy is the swing component of headline CPI (euro-area HICP tracks TTF with a lag), and central-bank reaction "
             "to energy-led inflation moves risk appetite across commodities. Euro-area yields are German Bunds.</p>")
    P.append("<h3>Government yields: level in %, changes in basis points</h3>" + table(v["yields_table"], {
        "market": ("Market", 0, False), "tenor": ("Tenor", 0, False), "last": ("Yield %", 2, False), "as_of": ("As of", 0, False),
        "chg_1d_bp": ("Δ1d bp", 1, True), "chg_1w_bp": ("Δ1w bp", 1, True), "chg_1m_bp": ("Δ1m bp", 1, True),
        "chg_1y_bp": ("Δ1y bp", 0, True), "pct_1y": ("1y pctile", 0, False)}))
    P.append("<div class='two'><div><h3>Curve slopes, basis points</h3>" + table(v["slopes"], {
        "market": ("Market", 0, False), "slope": ("Slope", 0, False), "last_bp": ("Last bp", 1, True),
        "chg_1w_bp": ("Δ1w bp", 1, True), "chg_1m_bp": ("Δ1m bp", 1, True), "chg_1y_bp": ("Δ1y bp", 1, True),
        "pct_1y": ("1y pctile", 0, False)}) + "</div><div><h3>Policy rates, %</h3>" + table(v["policy"], {
        "market": ("Market", 0, False), "rate": ("Rate", 0, False), "last": ("Level %", 2, False),
        "last_move": ("Last move", 0, False), "chg_1y_bp": ("Δ1y bp", 0, True)}) + "</div></div>")
    P.append(img(G.yields_chart(v["yields"])))
    P.append(img(G.curve_chart(v["yields"])))
    it = v["inflation"]
    years = sorted({int(c[5:9]) for c in it.columns if c.startswith("cons_") and c[5:9].isdigit()})
    icols = {"market": ("Economy", 0, False), "ref_month": ("CPI month", 0, False), "cpi": ("CPI YoY", 1, False),
             "core": ("Core YoY", 1, False)}
    for y in years:
        icols[f"cons_{y}"] = (f"Consensus {y}", 1, False)
        icols[f"cons_{y}_chg_1m"] = (f"Δ1m {y}", 2, True)
    icols.update({"swap_1y": ("1Y swap", 2, False), "swap_2y": ("2Y swap", 2, False), "fwd_5y5y": ("5y5y swap", 2, False),
                  "be_10y": ("10Y breakeven", 2, False)})
    P.append("<h3>Inflation: realised, consensus and market-implied, all in %</h3>" + table(it, icols))
    P.append("<p class='muted'>Consensus = Bloomberg economist median for the calendar-year average CPI YoY (ECFC); Δ1m is its "
             "revision over the last month, in percentage points. Swaps are zero-coupon inflation swaps (EUR on HICP ex-tobacco); "
             "5y5y = 5-year inflation 5 years forward; breakevens from inflation-linked bonds. Japan has no liquid swap quotes "
             "on this terminal.</p>")
    P.append(img(G.inflation_chart(v["infl_paths"])))
    P.append(img(G.implied_inflation_chart(v["implied_infl"])))
    P.append(img(G.consensus_revisions_chart(v["infl_paths"])))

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
           f"<title>LNG Morning Brief</title><style>{CSS}</style><script>{PLOTLY_JS}</script></head><body>" \
           f"<div class='layout'>{sidebar(P, f'{asof_local:%a %d %b %Y %H:%M}')}<main>{''.join(P)}</main></div>" \
           f"<script>{SIDEBAR_JS}</script></body></html>"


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
