"""FOB cargo -> DES Gate / DES Rovigo / DES Ain Sukhna: netback comparison workbook (04-Dec-26).

For each destination, per MMBtu bought (desk FOB convention, LNGDesk/fob.py):

    FOB netback = [ DES x delivered - charter - fuel oil - port charges - EUA - canal - financing ] / bought
    delivered   = bought - boil-off;  boil-off = (laden + ballast %/day)/2 x round-trip days x cargo m3
    round trip  = 2 x distance / speed / 24 + port days + canal transit days + extra days

DES prices are TTF of the delivery month (Bloomberg live) plus a Platts differential:
Gate = Platts NWE DES vs Dutch TTF (desk, 01-Dec-26); Rovigo = Platts PSV-TTF spread less a DES
discount to PSV; Ain Sukhna = Platts EMM vs TTF (or the desk's Egypt contract TTF + constant).

Every result is a live Excel formula over the Market / Routes sheets. The build recalculates the
workbook in Excel for every picker state, checks there are no formula errors, and checks the
default state against the same arithmetic in Python.

    python LNGDesk/deals/2026-12-04_fob-des-alternatives/build.py [--market market_<ts>.json] [--no-excel]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MMBTU_PER_MWH = 3.412141633

FONT = "Aptos Narrow"
F_BASE = Font(name=FONT, size=9)
F_BOLD = Font(name=FONT, size=9, bold=True)
F_HEAD = Font(name=FONT, size=9, bold=True, color="FFFFFF")
F_TITLE = Font(name=FONT, size=13, bold=True, color="002060")
F_NOTE = Font(name=FONT, size=8, italic=True, color="595959")
F_RED = Font(name=FONT, size=9, bold=True, color="C00000")
NAVY = PatternFill("solid", fgColor="002060")
YELLOW = PatternFill("solid", fgColor="FFFF99")
PULLED = PatternFill("solid", fgColor="FCE4D6")
KEY = PatternFill("solid", fgColor="DDEBF7")
GREY = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="A6A6A6")
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
USD3, MUSD3, DAYS1, NM0, PERDAY0, PCT3 = "0.000", "0.000", "0.0", "#,##0", "#,##0", "0.000%"

DESTS = ["Gate", "Rovigo", "Ain Sukhna"]
COL = {"Gate": "C", "Rovigo": "D", "Ain Sukhna": "E"}
FREIGHT_SOURCES = ["Spark30FFA", "Spark25FFA", "BLNG2", "Spark30S"]
AS_BASES = ["Platts EMM", "Egypt contract TTF+const"]

DESCR = {
    "ttf_eur": "TTF (ICE Endex) EUR/MWh, delivery month",
    "ttf_usd_tmr": "TTF (ICE Endex) USD/MMBtu contract, cross-check only",
    "ttf_usd_settle": "TTF (ICE Endex) USD/MMBtu settlement (rolls EMM diff Jan->Feb)",
    "nbp": "NBP (ICE) p/th, reference only",
    "the": "THE (EEX) EUR/MWh, reference only",
    "psv_eex": "PSV (EEX) EUR/MWh, cross-check only (desk PSV source = Platts)",
    "blng2": "Baltic BLNG2 US Gulf-Continent $/day (freight option)",
    "eurusd_spot": "EUR/USD spot", "gbpusd_spot": "GBP/USD spot",
    "fuel_oil": "Fuel oil (GX VLSFO) $/t, 4 t/day on the voyage",
    "eurusd_fwd": "EUR/USD outright forward, delivery month",
    "psv_ttf_ma": "PSV - TTF month ahead (Jan-27) EUR/MWh",
    "psv_ttf_qa": "PSV - TTF quarter ahead (Q1-27) EUR/MWh",
    "psv_ma": "PSV month ahead (Jan-27) EUR/MWh, check", "psv_q1": "PSV Q1-27 EUR/MWh, check",
    "ttf_ma_platts": "Dutch TTF month ahead (Platts) EUR/MWh, check",
    "emm_jan": "EMM DES (Jan) $/MMBtu", "emm_h2dec": "EMM DES H2 Dec $/MMBtu",
    "emm_h1jan": "EMM DES H1 Jan $/MMBtu", "emm_h2jan": "EMM DES H2 Jan $/MMBtu",
    "emm_h1feb": "EMM DES H1 Feb $/MMBtu", "emm_h2feb": "EMM DES H2 Feb $/MMBtu",
    "emm_vs_next_month_ttf": "EMM vs next-month TTF (Jan) $/MMBtu",
    "emm_vs_ttf": "EMM vs TTF (Jan) $/MMBtu, check",
    "med_vs_next_month_ttf": "DES Med vs next-month TTF (Jan) $/MMBtu",
    "med_vs_ttf_mo01": "DES Med vs Dutch TTF Mo01 $/MMBtu, check",
    "med_vs_emm": "DES Med vs EMM $/MMBtu, check",
    "nwe": "NWE DES vs Dutch TTF $/MMBtu, delivery month",
    "spark30ffa": "Spark30FFA Atlantic 174k 2-stroke $/day", "spark25ffa": "Spark25FFA Pacific 174k 2-stroke $/day",
    "spark30s": "Spark30S Atlantic spot (smoothed) $/day", "spark25s": "Spark25S Pacific spot (smoothed) $/day",
}


def describe(key: str) -> str:
    base = key.rsplit("_", 1)
    if len(base) == 2 and len(base[1]) == 7 and base[1][4] == "-":
        return f"{DESCR.get(base[0], base[0])} [{pd.Timestamp(base[1] + '-01'):%b-%y}]"
    return DESCR.get(key, key)


def latest_snapshot() -> Path:
    snaps = sorted(HERE.glob("market_*.json"))
    if not snaps:
        raise SystemExit("No market_<ts>.json: run pull_market.py first")
    return snaps[-1]


def port_db_distance(frm: str, to: str, via: str = "direct"):
    path = ROOT / "LNGDesk" / "database" / "port_distances.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8"))
            if r["from_port"] == frm and r["to_port"] == to and r["via"] == via]
    return (float(rows[-1]["distance_nm"]), rows[-1]["source"]) if rows else (None, None)


def port_db_cost(port: str):
    path = ROOT / "LNGDesk" / "database" / "port_costs.csv"
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8"))
            if r["port"] == port and r["cost_item"] == "port charges per cargo"]
    return (float(rows[-1]["amount"]), rows[-1]["source"]) if rows else (None, None)


def style(c, font=F_BASE, fill=None, fmt=None, border=True, align=None):
    c.font = font
    if fill:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if border:
        c.border = BOX
    if align:
        c.alignment = Alignment(horizontal="left" if align == "wrap" else align, vertical="center", wrap_text=align == "wrap")


# =============================================================================================
def build(snap: dict, cfg: dict, out: Path) -> dict:
    items = {i["key"]: i for i in snap["items"]}
    months = [pd.Timestamp(str(m) + "-01") for m in cfg["delivery_months"]]
    nm = len(months)
    wb = Workbook()
    ws = wb.active
    ws.title = "Netback"
    mk = wb.create_sheet("Market")
    rt = wb.create_sheet("Routes")
    asn = wb.create_sheet("Assumptions")

    # ------------------------------------------------------------------ Market: raw prices
    mk["A1"] = "Market data: every price with its source, identifier, field and as-of time"
    mk["A1"].font = F_TITLE
    mk["A2"] = (f"Snapshot pulled {snap['pulled_at']} (London) by pull_market.py. Orange cells are pulled values: "
                "overwrite one to test a level; the Netback sheet follows. Platts = 16:30 London close; "
                "Spark = daily release; Bloomberg 'live' = bid/ask mid or today's trade at pull time.")
    mk["A2"].font = F_NOTE
    mk["A3"], mk["C3"] = "MMBtu per MWh", MMBTU_PER_MWH
    mk["A3"].font = F_BOLD
    hdr = ["Key", "Description", "Value", "Unit", "System", "Identifier / ticker", "Field", "As of",
           "Live / close", "Retrieved at", "Notes"]
    for j, h in enumerate(hdr):
        style(mk.cell(5, 1 + j, h), F_HEAD, NAVY)
    addr = {}
    r = 6
    for key, it in items.items():
        vals = [key, describe(key), it["value"], it["unit"], it["system"], it["identifier"], it["field"],
                it["as_of"], it["kind"], it["retrieved_at"], it["notes"]]
        for j, v in enumerate(vals):
            c = mk.cell(r, 1 + j, v)
            style(c, fill=PULLED if j == 2 else None, fmt="0.0000" if j == 2 else None)
        addr[key] = f"Market!$C${r}"
        r += 1
    last_raw = r - 1
    for f in snap["failures"]:
        style(mk.cell(r, 1, "FAILED"), F_RED)
        mk.cell(r, 2, f).font = F_RED
        r += 1
    for col, w in zip("ABCDEFGHIJK", [22, 52, 11, 11, 10, 46, 30, 20, 13, 19, 70]):
        mk.column_dimensions[col].width = w

    def a(key):  # local (same-sheet) address of a raw price
        if key not in addr:
            raise KeyError(f"snapshot has no {key}")
        return addr[key].replace("Market!", "")

    # ------------------------------------------------------------------ Market: monthly table
    T0 = 5  # header row of the monthly table (columns M..AC)
    mcols = ["Delivery month", "TTF EUR/MWh (live)", "EUR/USD fwd", "TTF $/MMBtu",
             "NWE DES vs TTF $", "PSV-TTF EUR/MWh", "PSV-TTF $/MMBtu", "EMM vs TTF $",
             "DES Med vs TTF $", "Implied DES disc. to PSV $", "Spark30FFA", "Spark25FFA", "BLNG2",
             "Spark30S", "ICE TTF settle $", "EMM outright $", "How this month is built"]
    mletters = ["M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "AA", "AB", "AC"]
    for L, h in zip(mletters, mcols):
        mk[f"{L}{T0}"] = h
        style(mk[f"{L}{T0}"], F_HEAD, NAVY, align="wrap")
    mk.row_dimensions[T0].height = 30
    mk[f"M{T0 - 1}"] = "Per delivery month (formulas over the raw prices on the left). Freight column headers are the picker's choices."
    mk[f"M{T0 - 1}"].font = F_BOLD
    for i, m in enumerate(months):
        rr = T0 + 1 + i
        ym = f"{m:%Y-%m}"
        f = {
            "M": m.to_pydatetime(),
            "N": f"={a('ttf_eur_' + ym)}",
            "O": f"={a('eurusd_fwd_' + ym)}",
            "P": f"=N{rr}*O{rr}/$C$3",
            "Q": f"={a('nwe_' + ym)}",
            "R": f"={a('psv_ttf_ma')}" if i == 0 else f"=(3*{a('psv_ttf_qa')}-{a('psv_ttf_ma')})/2",
            "S": f"=R{rr}*O{rr}/$C$3",
            "U": f"={a('med_vs_next_month_ttf')}" if i == 0 else f"=U{T0 + 1}",
            "V": f"=U{rr}-S{rr}",
            "W": f"={a('spark30ffa_' + ym)}",
            "X": f"={a('spark25ffa_' + ym)}",
            "Y": f"={a('blng2_' + ym)}",
            "Z": f"={a('spark30s')}",
            "AA": f"={a('ttf_usd_settle_' + ym)}" if ('ttf_usd_settle_' + ym) in addr else None,
        }
        notes = []
        if i == 0:
            f["AB"] = f"={a('emm_jan')}"
            f["T"] = f"={a('emm_vs_next_month_ttf')}"
            notes.append("front month: Platts month-ahead / Mo01 differentials")
        elif i == 1:
            f["AB"] = f"=({a('emm_h1feb')}+{a('emm_h2feb')})/2"
            f["T"] = f"=T{rr - 1}+(AB{rr}-AB{rr - 1})-(AA{rr}-AA{rr - 1})"
            notes.append("EMM Feb = avg H1/H2 Feb; diff = Jan diff + EMM Feb-Jan - ICE TTF Feb-Jan settles")
        else:
            f["AB"] = None
            f["T"] = f"=T{rr - 1}"
            notes.append("EMM: no Platts assessment, Feb differential held flat")
        if i > 0:
            notes.append("PSV-TTF = (3 x QA - MA)/2 (Q1 strip less Jan); Med DES diff held flat at Jan")
        f["AC"] = "; ".join(notes)
        for L in mletters:
            v = f.get(L)
            c = mk[f"{L}{rr}"]
            c.value = v
            fmt = {"M": "mmm-yy", "N": "0.000", "O": "0.0000", "R": "0.000", "W": PERDAY0, "X": PERDAY0,
                   "Y": PERDAY0, "Z": PERDAY0, "AC": None}.get(L, USD3)
            style(c, fmt=fmt)
    MROW0, MROW1 = T0 + 1, T0 + nm
    for L, w in zip(mletters, [10, 10, 9, 9, 9, 9, 9, 9, 9, 10, 9, 9, 9, 9, 9, 9, 80]):
        mk.column_dimensions[L].width = w

    def mrange(L):
        return f"Market!${L}${MROW0}:${L}${MROW1}"

    # ------------------------------------------------------------------ Routes
    rt["A1"] = "Routes, distances, canal and port costs"
    rt["A1"].font = F_TITLE
    rt["A2"] = ("Distances: desk port DB where it has the route (LNGDesk/database/port_distances.csv), else Spark Routes. "
                "Canal days/toll and port costs: Spark Routes (cost source GAC), Jan-27 data point, release "
                f"{snap['routes'][0]['release'] if snap['routes'] else 'n/a'}. Yellow = editable.")
    rt["A2"].font = F_NOTE
    rh = ["Key", "Load port", "Destination", "Via", "Distance nm (one way)", "Distance source",
          "Canal transit days (round trip, Spark)", "Canal toll USD (round trip, Spark/GAC)",
          "Spark port costs USD (load + discharge)", "Spark round-trip days (17 kn, 2 port days)",
          "Spark release", "Spark route uuid"]
    for j, h in enumerate(rh):
        style(rt.cell(4, 1 + j, h), F_HEAD, NAVY, align="wrap")
    rt.row_dimensions[4].height = 42
    load_ports = [cfg["load_port"]]
    complete = {}
    for r_ in snap["routes"]:
        complete.setdefault(r_["load_port"], set()).add((r_["destination"], r_["via"]))
    need = {("Gate", "direct"), ("Rovigo", "direct"), ("Ain Sukhna", "suez"), ("Ain Sukhna", "cogh")}
    for lp in cfg["other_load_ports"]:
        if need <= complete.get(lp, set()):
            load_ports.append(lp)
    dropped_lps = [lp for lp in cfg["other_load_ports"] if lp not in load_ports]
    routes = [r_ for r_ in snap["routes"] if r_["load_port"] in load_ports]
    routes.sort(key=lambda r_: (load_ports.index(r_["load_port"]), DESTS.index(r_["destination"]), r_["via"]))
    rrow = 5
    route_rows = {}
    for r_ in routes:
        jan = r_["costs"].get(f"{months[0]:%Y-%m}", {})
        dist, dsrc = port_db_distance(r_["load_port"], r_["destination"], r_["via"])
        if dist is None:
            dist, dsrc = r_["distance_nm"], f"Spark Routes ({r_['name']}), release {r_['release']}"
        elif r_["distance_nm"] is not None:
            dsrc = f"Port DB: {dsrc}; Spark {r_['distance_nm']:,.0f}"
        key = f"{r_['load_port']}|{r_['destination']}|{r_['via']}"
        vals = [key, r_["load_port"], r_["destination"], r_["via"], dist, dsrc, r_["canal_days"] or 0,
                jan.get("canal") or 0, jan.get("port"), r_["round_trip_days"], r_["release"], r_["uuid"]]
        for j, v in enumerate(vals):
            c = rt.cell(rrow, 1 + j, v)
            style(c, fill=YELLOW if j in (4, 6, 7) else None,
                  fmt={4: NM0, 6: DAYS1, 7: PERDAY0, 8: PERDAY0, 9: DAYS1}.get(j))
        route_rows[key] = rrow
        rrow += 1
    RT0, RT1 = 5, rrow - 1
    # load port charges (M$)
    sab_gate = f"INDEX($I${RT0}:$I${RT1},MATCH(\"{cfg['load_port']}|Gate|direct\",$A${RT0}:$A${RT1},0))"
    sab_cost, sab_src = port_db_cost(cfg["load_port"])
    gate_cost, gate_src = port_db_cost("Gate")
    for j, h in enumerate(["Load port", "Port charges M$", "Source"]):
        style(rt.cell(4, 14 + j, h), F_HEAD, NAVY, align="wrap")
    for i, lp in enumerate(load_ports):
        rr = 5 + i
        style(rt.cell(rr, 14, lp))
        if lp == cfg["load_port"]:
            rt.cell(rr, 15, sab_cost)
            src = f"Port DB: {sab_src}"
        else:
            rt.cell(rr, 15, f"=$O$5+(INDEX($I${RT0}:$I${RT1},MATCH(\"{lp}|Gate|direct\",$A${RT0}:$A${RT1},0))-{sab_gate})/1e6")
            src = f"DEFAULT: desk {cfg['load_port']} {sab_cost} + Spark port-cost difference vs {cfg['load_port']} (same discharge port)"
        style(rt.cell(rr, 15), fill=YELLOW, fmt=MUSD3)
        style(rt.cell(rr, 16, src), F_NOTE)
    LP0, LP1 = 5, 4 + len(load_ports)
    for j, h in enumerate(["Discharge port", "Port charges M$", "Source"]):
        style(rt.cell(4, 18 + j, h), F_HEAD, NAVY, align="wrap")
    for i, d in enumerate(DESTS):
        rr = 5 + i
        style(rt.cell(rr, 18, d))
        if d == "Gate":
            rt.cell(rr, 19, gate_cost)
            src = f"Port DB: {gate_src}"
        else:
            via = cfg["destinations"][d]["via"]
            rt.cell(rr, 19, f"=$S$5+(INDEX($I${RT0}:$I${RT1},MATCH(\"{cfg['load_port']}|{d}|{via}\",$A${RT0}:$A${RT1},0))-{sab_gate})/1e6")
            src = (f"DEFAULT: desk Gate {gate_cost} + Spark port costs ({cfg['load_port']}-{d}) minus "
                   f"({cfg['load_port']}-Gate). Not in port DB.")
        style(rt.cell(rr, 19), fill=YELLOW, fmt=MUSD3)
        style(rt.cell(rr, 20, src), F_NOTE)
    for col, w in zip(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T"],
                      [34, 14, 11, 7, 11, 60, 11, 13, 13, 11, 11, 38, 2, 15, 10, 70, 2, 13, 10, 80]):
        rt.column_dimensions[col].width = w
    rt[f"A{RT1 + 2}"] = ("Spark port costs are additive (load + discharge): e.g. Freeport minus Sabine Pass is the same for "
                         "all three destinations, so the differences above isolate one port. Absolute levels are anchored "
                         "on the desk's own Sabine Pass 0.25 / Gate 0.35 M$ (Spark has 0.354 M$ for both ends of Sabine-Gate).")
    rt[f"A{RT1 + 2}"].font = F_NOTE
    if dropped_lps:
        rt[f"A{RT1 + 3}"] = f"Load ports left out of the picker (Spark has no route to every destination): {', '.join(dropped_lps)}"
        rt[f"A{RT1 + 3}"].font = F_NOTE

    def rlook(col, key_cell):
        return f"INDEX(Routes!${col}${RT0}:${col}${RT1},MATCH({key_cell},Routes!$A${RT0}:$A${RT1},0))"

    # ------------------------------------------------------------------ Netback: inputs
    ws["A1"] = "FOB cargo: delivered netback, DES Gate vs DES Rovigo vs DES Ain Sukhna"
    ws["A1"].font = F_TITLE
    plat = sorted({i["as_of"] for i in snap["items"] if i["system"] == "Platts"})
    spk = sorted({str(i["as_of"]) for i in snap["items"] if i["system"] == "Spark"})
    ws["A2"] = (f"Valuation {snap['valuation_date']}. Snapshot {snap['pulled_at']} London: TTF/FX Bloomberg live; "
                f"Platts closes {', '.join(plat)}; Spark releases {', '.join(spk)}. Yellow = input. "
                "Sources per price: Market sheet; distances/costs: Routes; assumptions: Assumptions.")
    ws["A2"].font = F_NOTE
    style(ws["A4"], F_HEAD, NAVY)
    ws["A4"] = "INPUTS"
    for c in ("B4", "C4", "D4"):
        style(ws[c], F_HEAD, NAVY)
    cg = cfg["cargo"]
    inputs = [
        (5, "Load port (FOB origin)", cfg["load_port"], None, "picker; default = desk FOB US tooling (fob_us.yaml load_port)"),
        (6, "Delivery month", months[0].to_pydatetime(), "mmm-yy", "picker; Jan-27 = front month"),
        (7, "Ain Sukhna route", "Suez", None, "Suez (Spark default) or Cape"),
        (8, "Ain Sukhna DES basis", AS_BASES[0], None, "Platts EMM (market) or the desk's Egypt contract TTF + constant"),
        (9, "Egypt contract constant over TTF", 0.80, USD3, "$/MMBtu; VaR_Engine_BGN/config/book.yaml Egypt DES sale (TTF + 0.80)"),
        (10, "Cargo bought (TBtu)", cg["purchase_qty_tbtu"], USD3, "fob_us.yaml cargo.purchase_qty_tbtu"),
        (11, "Vessel capacity (m3)", cg["vessel_capacity_m3"], NM0, "174k 2-stroke"),
        (12, "Fill ratio", cg["fill_ratio"], "0.000", "fob_us.yaml"),
        (13, "MMBtu per m3 LNG", cg["conversion_mmbtu_per_m3"], "0.00", "fob_us.yaml"),
        (14, "Speed (knots)", cg["speed_knots"], "0.0", "fob_us.yaml (Spark uses 17)"),
        (15, "Boil-off laden (%/day)", cg["laden_boiloff_per_day"], PCT3, "fob_us.yaml"),
        (16, "Boil-off ballast (%/day)", cg["ballast_boiloff_per_day"], PCT3, "fob_us.yaml"),
        (17, "Days at port (round trip)", cg["port_days"], "0.0", "trader 01-Dec-26: 3"),
        (18, "Fuel oil ($/t)", f"={addr['fuel_oil']}", "0.0", "Bloomberg GMP02176 Index (Market sheet)"),
        (19, "Fuel oil consumption (t/day)", cg["fo_consumption_t_per_day"], "0.0", "fob_us.yaml"),
        (20, "Financing rate (p.a.)", 0.04, "0.0%", "trader 02-Dec-26 (BOTAS): sale x days/365 x rate"),
        (21, "EUR/USD fwd, delivery month", f"=INDEX({mrange('O')},$C$22)", "0.0000", "Bloomberg EUR BGN fwd (Market)"),
        (22, "(helper) delivery month row", f"=MATCH($C$6,{mrange('M')},0)", "0", "row in the Market monthly table"),
    ]
    for rr, lab, val, fmt, note in inputs:
        style(ws.cell(rr, 1, lab))
        c = ws.cell(rr, 3, val)
        style(c, F_BOLD, YELLOW if rr not in (21, 22) else GREY, fmt, align="right")
        ws.cell(rr, 4, note).font = F_NOTE
    dv_lp = DataValidation(type="list", formula1=f"=Routes!$N${LP0}:$N${LP1}", allow_blank=False)
    dv_m = DataValidation(type="list", formula1=f"={mrange('M')}", allow_blank=False)
    dv_via = DataValidation(type="list", formula1='"Suez,Cape"', allow_blank=False)
    dv_basis = DataValidation(type="list", formula1='"' + ",".join(AS_BASES) + '"', allow_blank=False)
    dv_fr = DataValidation(type="list", formula1='"' + ",".join(FREIGHT_SOURCES) + '"', allow_blank=False)
    for dv, ref in [(dv_lp, "C5"), (dv_m, "C6"), (dv_via, "C7"), (dv_basis, "C8")]:
        ws.add_data_validation(dv)
        dv.add(ref)
    ws.add_data_validation(dv_fr)

    # ------------------------------------------------------------------ Netback: comparison table
    H = 25
    heads = ["Item", "Unit", "DES Gate (Rotterdam, NL)", "DES Rovigo (Adriatic LNG, IT)", "DES Ain Sukhna (EG)",
             "Source / note"]
    for j, h in enumerate(heads):
        style(ws.cell(H, 1 + j, h), F_HEAD, NAVY, align="wrap")
    ws.row_dimensions[H].height = 28
    ws["C24"], ws["D24"], ws["E24"] = "Gate", "Rovigo", "Ain Sukhna"   # short names (ranking lookups)
    for L in "CDE":
        ws[f"{L}24"].font = F_NOTE
    M = "$C$22"
    Q = "$C$10"
    rows = {}

    def line(r_, label, unit, per: dict, note="", fmt=USD3, fill=None, font=F_BASE):
        rows[label] = r_
        style(ws.cell(r_, 1, label), font)
        style(ws.cell(r_, 2, unit), F_NOTE)
        for d in DESTS:
            v = per[d] if isinstance(per, dict) else per
            v = v.replace("{c}", COL[d]) if isinstance(v, str) else v
            c = ws[f"{COL[d]}{r_}"]
            c.value = v
            fl = fill(d) if callable(fill) else fill
            style(c, font, fl, fmt, align="right")
        style(ws.cell(r_, 6, note), F_NOTE, align="wrap")

    yel = YELLOW
    line(26, "Terminal / country", "", {"Gate": "Gate terminal, NL", "Rovigo": "Adriatic LNG (offshore Rovigo), IT",
                                        "Ain Sukhna": "Ain Sukhna FSRUs, EG"}, fmt=None)
    line(27, "DES price basis", "", {
        "Gate": "TTF + Platts NWE DES vs TTF",
        "Rovigo": "TTF + Platts PSV-TTF - DES discount to PSV",
        "Ain Sukhna": '=IF($C$8="Platts EMM","TTF + Platts EMM vs TTF","TTF + Egypt contract constant")'}, fmt=None,
        note="Gate: desk method (Platts, trader 01-Dec-26). Rovigo: PSV-linked per request. Ain Sukhna: Platts East Mediterranean Marker (EMM).")
    line(28, "TTF, delivery month", "$/MMBtu", f"=INDEX({mrange('P')},{M})",
         note="Bloomberg TZT<m><yy> Comdty live bid/ask mid x EUR/USD fwd / 3.412142 (Market)")
    line(29, "Index differential vs TTF", "$/MMBtu", {
        "Gate": f"=INDEX({mrange('Q')},{M})",
        "Rovigo": f"=INDEX({mrange('S')},{M})",
        "Ain Sukhna": f'=IF($C$8="Platts EMM",INDEX({mrange("T")},{M}),$C$9)'},
        note="Gate: Platts LNDTA0x (LNG Daily). Rovigo: Platts GHPBY00 PSV-TTF MA (EUR/MWh) x EUR/USD fwd. "
             "Ain Sukhna: Platts AEMMM00 EMM vs next-month TTF. All Platts 16:30 close (Market).")
    line(30, "Index level (DES NWE / PSV / EMM)", "$/MMBtu", "={c}28+{c}29")
    line(31, "Regas / slot discount to index", "$/MMBtu", {
        "Gate": 0, "Rovigo": f"=INDEX({mrange('V')},{M})", "Ain Sukhna": 0},
        fill=yel, note="Gate, EMM: already DES prices (0). Rovigo DEFAULT: Platts-implied DES Med vs PSV "
                       "(LMDMA00 - GHPBY00 in $); type 0 for PSV flat. See sensitivity below.")
    line(32, "DES price", "$/MMBtu", "={c}30+{c}31", font=F_BOLD, fill=KEY)
    line(33, "DES vs TTF", "$/MMBtu", "={c}32-{c}28")
    line(34, "Route via", "", {"Gate": "direct", "Rovigo": "direct",
                               "Ain Sukhna": '=IF($C$7="Cape","cogh","suez")'}, fmt=None)
    line(35, "Canal / passage", "", {"Gate": "none (Atlantic crossing)", "Rovigo": "Gibraltar, no canal",
                                     "Ain Sukhna": '=IF($C$7="Cape","Cape of Good Hope + Red Sea (no canal)","SUEZ CANAL, laden + ballast")'},
         fmt=None, note="Ain Sukhna is at the south end of the Suez Canal: via Suez from the Med, no Red Sea transit.")
    key_f = {d: f'=$C$5&"|{d}|"&{COL[d]}34' for d in DESTS}
    line(36, "Route key (lookup)", "", key_f, fmt=None, font=F_NOTE)
    line(37, "Distance (one way)", "nm", {d: "=" + rlook("E", f"{COL[d]}36") for d in DESTS}, fmt=NM0,
         note="Routes sheet: Sabine-Gate from the port DB (desk, 4,975 = Spark); Rovigo, Ain Sukhna, other load ports from Spark Routes.")
    line(38, "Speed", "knots", "=$C$14", fill=yel, fmt="0.0")
    line(39, "Sea days, one way", "days", "={c}37/{c}38/24", fmt=DAYS1)
    line(40, "Days at port (round trip)", "days", "=$C$17", fill=yel, fmt=DAYS1)
    line(41, "Canal transit days (round trip)", "days", {d: "=" + rlook("G", f"{COL[d]}36") for d in DESTS},
         fill=yel, fmt=DAYS1, note="Spark Routes canal-days (Suez: 2).")
    line(42, "Extra / waiting days", "days", 0, fill=yel, fmt=DAYS1,
         note="0 = no Suez or Ain Sukhna berth wait (see Data/lng_report/egypt_lng_delays.py for the current queue).")
    line(43, "Round-trip days", "days", "=2*{c}39+{c}40+{c}41+{c}42", fmt=DAYS1, font=F_BOLD)
    line(44, "Freight source", "", "Spark30FFA", fill=yel, fmt=None,
         note="Spark30FFA (Atlantic 174k 2-stroke, delivery month) for all three: the ship loads and ballasts in the Atlantic. "
              "Options: Spark25FFA, BLNG2 (Bloomberg IKD), Spark30S spot.")
    for d in DESTS:
        dv_fr.add(f"{COL[d]}44")
    line(45, "Freight (charter)", "$/day", f"=INDEX(Market!$W${MROW0}:$Z${MROW1},{M},MATCH({{c}}44,Market!$W${T0}:$Z${T0},0))",
         fmt=PERDAY0)
    line(46, "Charter cost", "M$", "={c}45*{c}43/1e6", fmt=MUSD3)
    line(47, "Fuel oil cost", "M$", "=$C$18*$C$19*{c}43/1e6", fmt=MUSD3)
    line(48, "Boil-off, % of cargo", "%", "=($C$15+$C$16)/2*{c}43", fmt="0.00%",
         note="Laden and ballast legs each take half the round-trip days (desk convention, fob.py); ballast back to the load port.")
    line(49, "Boil-off", "TBtu", "={c}48*$C$11*$C$12*$C$13/1e6", fmt="0.0000")
    line(50, "Delivered", "TBtu", f"={Q}-{{c}}49", fmt="0.0000")
    line(51, "Load port charges", "M$", f"=INDEX(Routes!$O${LP0}:$O${LP1},MATCH($C$5,Routes!$N${LP0}:$N${LP1},0))",
         fmt=MUSD3, note="Routes sheet (desk Sabine Pass 0.25).")
    line(52, "Discharge port charges", "M$", {d: f'=INDEX(Routes!$S$5:$S$7,MATCH("{d}",Routes!$R$5:$R$7,0))' for d in DESTS},
         fmt=MUSD3, fill=yel, note="Gate 0.35 desk port DB; Rovigo, Ain Sukhna derived from Spark/GAC port costs (Routes).")
    line(53, "EUA (EU ETS)", "M$", {d: cfg["destinations"][d]["eua_musd"] for d in DESTS}, fmt=MUSD3, fill=yel,
         note="Desk flat 0.35 M$ per cargo into an EU port (Gate Q5; Piombino 03-Dec-26); 0 for Egypt.")
    line(54, "Canal toll (round trip)", "M$", {d: "=" + rlook("H", f"{COL[d]}36") + "/1e6" for d in DESTS},
         fmt=MUSD3, fill=yel, note="Suez: Spark Routes / GAC, laden + ballast transits, 0% rebate assumed.")
    line(55, "Port + EUA + canal", "M$", "={c}51+{c}52+{c}53+{c}54", fmt=MUSD3)
    line(56, "Payment terms", "days", {"Gate": 0, "Rovigo": 0, "Ain Sukhna": '=IF($C$8="Platts EMM",0,180)'},
         fmt="0", fill=yel, note="0 = market terms, no financing charge. Egypt contract basis: 180 days (VaR book.yaml).")
    line(57, "Financing cost", "M$", "={c}32*{c}50*{c}56/365*$C$20", fmt=MUSD3)
    line(58, "DES revenue", "M$", "={c}32*{c}50", fmt=MUSD3)
    line(59, "Total voyage + port + finance costs", "M$", "={c}46+{c}47+{c}55+{c}57", fmt=MUSD3)
    line(60, "FOB netback", "M$", "={c}58-{c}59", fmt=MUSD3)
    line(61, "FOB NETBACK", "$/MMBtu bought", f"={{c}}60/{Q}", font=F_BOLD, fill=KEY)
    line(62, "FOB netback vs TTF (delivery month)", "$/MMBtu", "={c}61-{c}28")
    line(63, "Rank", "", "=RANK({c}61,$C$61:$E$61,0)+COUNTIF($C$61:{c}61,{c}61)-1", fmt="0", font=F_BOLD)
    line(64, "Spread vs best", "$/MMBtu", "={c}61-MAX($C$61:$E$61)", font=F_BOLD)
    line(65, "Spread vs best, per cargo", "M$", f"={{c}}64*{Q}", fmt=MUSD3)
    ws.conditional_formatting.add("C61:E61", FormulaRule(formula=["C61=MAX($C$61:$E$61)"],
                                                         fill=PatternFill("solid", fgColor="C6EFCE"),
                                                         font=Font(name=FONT, size=9, bold=True, color="006100")))

    # build-up
    B = 67
    style(ws.cell(B, 1, "Netback build-up ($/MMBtu bought)"), F_HEAD, NAVY)
    for j in range(2, 7):
        style(ws.cell(B, j), F_HEAD, NAVY)
    bu = [("DES price", "={c}32"), ("Boil-off (DES x boil-off / bought)", f"=-{{c}}32*{{c}}49/{Q}"),
          ("Charter", f"=-{{c}}46/{Q}"), ("Fuel oil", f"=-{{c}}47/{Q}"),
          ("Port charges + EUA", f"=-({{c}}51+{{c}}52+{{c}}53)/{Q}"), ("Canal toll", f"=-{{c}}54/{Q}"),
          ("Financing", f"=-{{c}}57/{Q}")]
    for i, (lab, f) in enumerate(bu):
        line(B + 1 + i, lab, "$/MMBtu", f)
    line(B + 8, "FOB netback (sum)", "$/MMBtu", f"=SUM({{c}}{B + 1}:{{c}}{B + 7})", font=F_BOLD)
    line(B + 9, "Check: sum - netback (must be 0)", "", f"=ROUND({{c}}{B + 8}-{{c}}61,9)", fmt="0.000000000", font=F_NOTE)

    # ------------------------------------------------------------------ ranking block
    style(ws["H4"], F_HEAD, NAVY)
    ws["H4"] = "RANKING: FOB netback"
    for j, h in enumerate(["Rank", "Destination", "DES $/MMBtu", "Netback $/MMBtu", "vs best $/MMBtu", "vs best M$/cargo"]):
        style(ws.cell(5, 8 + j, h), F_HEAD, NAVY, align="wrap")
    for i in range(3):
        rr = 6 + i
        style(ws.cell(rr, 8, i + 1), F_BOLD, fmt="0", align="center")
        mt = f"MATCH($H{rr},$C$63:$E$63,0)"
        ws.cell(rr, 9, f"=INDEX($C$24:$E$24,{mt})")
        ws.cell(rr, 10, f"=INDEX($C$32:$E$32,{mt})")
        ws.cell(rr, 11, f"=INDEX($C$61:$E$61,{mt})")
        ws.cell(rr, 12, f"=K{rr}-$K$6")
        ws.cell(rr, 13, f"=L{rr}*{Q}")
        for j, fmt in zip(range(9, 14), [None, USD3, USD3, USD3, MUSD3]):
            style(ws.cell(rr, j), F_BOLD if i == 0 else F_BASE, KEY if i == 0 else None, fmt, align="right")
    ws["H10"] = '="Best: DES "&I6&" by "&TEXT(K6-K7,"0.000")&" $/MMBtu over "&I7&" ("&TEXT((K6-K7)*$C$10,"0.00")&" M$/cargo)"'
    ws["H10"].font = F_BOLD
    ws["H11"] = '="Load "&$C$5&", delivery "&TEXT($C$6,"mmm-yy")&", Ain Sukhna via "&$C$7&", Rovigo discount to PSV "&TEXT($D$31,"0.000")'
    ws["H11"].font = F_NOTE

    # ------------------------------------------------------------------ sensitivities
    S = 79
    style(ws.cell(S, 1, "SENSITIVITIES (exact: each re-prices one input, everything else as above)"), F_HEAD, NAVY)
    for j in range(2, 7):
        style(ws.cell(S, j), F_HEAD, NAVY)
    # (1) Rovigo discount to PSV
    r_ = S + 1
    ws.cell(r_, 1, "1. Rovigo: DES discount to PSV (regas + slot)").font = F_BOLD
    for j, h in enumerate(["Discount $/MMBtu", "DES Rovigo $/MMBtu", "Rovigo netback", "Best of Gate / Ain Sukhna", "Rovigo minus best other"]):
        style(ws.cell(r_ + 1, 1 + j, h), F_HEAD, NAVY, align="wrap")
    fin_d = "(1-$D$56/365*$C$20)"
    for i, x in enumerate([0, -0.25, -0.5, -0.75, -1.0, -1.25, "=$D$31"]):
        rr = r_ + 2 + i
        ws.cell(rr, 1, x)
        ws.cell(rr, 2, f"=$D$30+A{rr}")
        ws.cell(rr, 3, f"=$D$61+(A{rr}-$D$31)*$D$50*{fin_d}/{Q}")
        ws.cell(rr, 4, "=MAX($C$61,$E$61)")
        ws.cell(rr, 5, f"=C{rr}-D{rr}")
        for j in range(1, 6):
            style(ws.cell(rr, j), fill=YELLOW if j == 1 and i < 6 else None, fmt=USD3, align="right")
    ws.cell(r_ + 8, 6, "current (Platts-implied unless overwritten)").font = F_NOTE
    rr = r_ + 9
    ws.cell(rr, 1, "Breakeven discount: Rovigo = best other").font = F_BOLD
    ws.cell(rr, 2, f"=$D$31+(MAX($C$61,$E$61)-$D$61)*{Q}/($D$50*{fin_d})")
    style(ws.cell(rr, 2), F_BOLD, KEY, USD3)
    ws.cell(rr, 3, "$/MMBtu below PSV; a smaller discount (closer to 0) favours Rovigo").font = F_NOTE
    # (2) freight
    r_ = rr + 2
    ws.cell(r_, 1, "2. Freight $/day (same rate on all three voyages)").font = F_BOLD
    for j, h in enumerate(["Freight $/day", "Gate netback", "Rovigo netback", "Ain Sukhna netback", "Best"]):
        style(ws.cell(r_ + 1, 1 + j, h), F_HEAD, NAVY, align="wrap")
    for i, fr in enumerate([10000, 20000, 30000, 40000, 60000, 80000, 100000]):
        rr = r_ + 2 + i
        ws.cell(rr, 1, fr)
        style(ws.cell(rr, 1), fill=YELLOW, fmt=PERDAY0, align="right")
        for j, d in enumerate(DESTS):
            L = COL[d]
            ws.cell(rr, 2 + j, f"=${L}$61-($A{rr}-${L}$45)*${L}$43/1e6/{Q}")
            style(ws.cell(rr, 2 + j), fmt=USD3, align="right")
        ws.cell(rr, 5, f"=INDEX($C$24:$E$24,MATCH(MAX(B{rr}:D{rr}),B{rr}:D{rr},0))")
        style(ws.cell(rr, 5), align="right")
    # (3) Suez toll
    r_ = r_ + 10
    ws.cell(r_, 1, "3. Ain Sukhna: Suez toll as % of Spark/GAC (rebates)").font = F_BOLD
    for j, h in enumerate(["% of toll", "Toll M$", "Ain Sukhna netback", "Best of Gate / Rovigo", "Ain Sukhna minus best other"]):
        style(ws.cell(r_ + 1, 1 + j, h), F_HEAD, NAVY, align="wrap")
    for i, p in enumerate([0, 0.5, 0.75, 0.85, 1.0, 1.25]):
        rr = r_ + 2 + i
        ws.cell(rr, 1, p)
        ws.cell(rr, 2, f"=A{rr}*" + rlook("H", "$E$36") + "/1e6")
        ws.cell(rr, 3, f"=$E$61-(B{rr}-$E$54)/{Q}")
        ws.cell(rr, 4, "=MAX($C$61,$D$61)")
        ws.cell(rr, 5, f"=C{rr}-D{rr}")
        style(ws.cell(rr, 1), fill=YELLOW, fmt="0%", align="right")
        for j in range(2, 6):
            style(ws.cell(rr, j), fmt=USD3, align="right")
    # (4) EMM differential
    r_ = r_ + 9
    ws.cell(r_, 1, "4. Ain Sukhna: DES differential vs TTF").font = F_BOLD
    for j, h in enumerate(["Diff $/MMBtu", "DES Ain Sukhna", "Ain Sukhna netback", "Best of Gate / Rovigo", "Ain Sukhna minus best other"]):
        style(ws.cell(r_ + 1, 1 + j, h), F_HEAD, NAVY, align="wrap")
    fin_e = "(1-$E$56/365*$C$20)"
    for i, x in enumerate([-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.8]):
        rr = r_ + 2 + i
        ws.cell(rr, 1, x)
        ws.cell(rr, 2, f"=$E$28+A{rr}+$E$31")
        ws.cell(rr, 3, f"=$E$61+(A{rr}-$E$29)*$E$50*{fin_e}/{Q}")
        ws.cell(rr, 4, "=MAX($C$61,$D$61)")
        ws.cell(rr, 5, f"=C{rr}-D{rr}")
        style(ws.cell(rr, 1), fill=YELLOW, fmt=USD3, align="right")
        for j in range(2, 6):
            style(ws.cell(rr, j), fmt=USD3, align="right")
    rr = r_ + 10
    ws.cell(rr, 1, "Breakeven Ain Sukhna diff vs TTF").font = F_BOLD
    ws.cell(rr, 2, f"=$E$29+(MAX($C$61,$D$61)-$E$61)*{Q}/($E$50*{fin_e})")
    style(ws.cell(rr, 2), F_BOLD, KEY, USD3)
    last_sens = rr

    # sources box
    r_ = last_sens + 3
    style(ws.cell(r_, 1, "SOURCES (snapshot)"), F_HEAD, NAVY)
    for j in range(2, 7):
        style(ws.cell(r_, j), F_HEAD, NAVY)
    src_lines = sources_lines(snap, cfg)
    for i, s in enumerate(src_lines):
        ws.cell(r_ + 1 + i, 1, s).font = F_BASE

    for col, w in zip("ABCDEFGHIJKLM", [40, 13, 22, 26, 22, 90, 2, 6, 12, 11, 12, 12, 12]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = None  # trader wants free scrolling: no frozen panes
    ws.sheet_view.zoomScale = 100

    # ------------------------------------------------------------------ Assumptions
    asn["A1"] = "Assumptions (the request said proceed without asking: each line is a default to confirm)"
    asn["A1"].font = F_TITLE
    for j, h in enumerate(["#", "Assumption", "Value used", "Source / basis", "What it moves", "Question"]):
        style(asn.cell(3, 1 + j, h), F_HEAD, NAVY)
    for i, row in enumerate(assumptions(snap, cfg, dropped_lps), start=1):
        for j, v in enumerate([i, *row]):
            style(asn.cell(3 + i, 1 + j, v), align="wrap" if j else "center")
    for col, w in zip("ABCDEF", [4, 46, 30, 60, 50, 10]):
        asn.column_dimensions[col].width = w

    # Trader wants nothing locked: clear the Locked flag on every written cell, no sheet protection.
    from openpyxl.styles import Protection
    unlocked = Protection(locked=False, hidden=False)
    for ws_ in wb.worksheets:
        ws_.protection.sheet = False
        for row_ in ws_.iter_rows():
            for c_ in row_:
                c_.protection = unlocked

    wb.calculation.fullCalcOnLoad = True
    wb.save(out)
    return {"rows": rows, "load_ports": load_ports, "months": months, "addr": addr}


def sources_lines(snap, cfg):
    it = {i["key"]: i for i in snap["items"]}
    m0 = cfg["delivery_months"][0]

    def s(k, lab):
        i = it.get(k)
        if not i:
            return f"{lab}: NOT PULLED"
        return f"{lab}: {i['value']:g} {i['unit']} ({i['system']} {i['identifier']} {i['field']}, {i['kind']} {i['as_of']})"
    ym = str(m0)
    out = [s(f"ttf_eur_{ym}", "TTF Jan-27"), s(f"eurusd_fwd_{ym}", "EUR/USD fwd Jan-27"),
           s(f"nwe_{ym}", "NWE DES vs TTF Jan-27"), s("psv_ttf_ma", "PSV-TTF Jan-27"),
           s("emm_vs_next_month_ttf", "EMM vs TTF Jan-27"), s("med_vs_next_month_ttf", "DES Med vs TTF Jan-27"),
           s(f"spark30ffa_{ym}", "Spark30FFA Jan-27"), s("spark30s", "Spark30S spot"), s(f"blng2_{ym}", "BLNG2 Jan-27"),
           s("fuel_oil", "Fuel oil")]
    rel = snap["routes"][0]["release"] if snap["routes"] else "n/a"
    out.append(f"Routes: Spark Routes API release {rel} (distance, canal days, GAC canal and port costs); "
               "Sabine-Gate distance and Sabine/Gate port charges from the desk port DB.")
    out.append("Dates differ: Bloomberg live 04-Dec intraday; Platts 03-Dec 16:30 close; Spark FFA 03-Dec release; "
               "fuel oil last updated 03-Dec. TTF moves today are in; Platts/Spark differentials are yesterday's.")
    for f in snap["failures"]:
        out.append(f"FAILED: {f}")
    return out


def assumptions(snap, cfg, dropped):
    it = {i["key"]: i for i in snap["items"]}
    g = lambda k: it[k]["value"] if k in it else float("nan")  # noqa: E731
    return [
        ("FOB origin", "Sabine Pass (picker: Sabine Pass, Freeport, Plaquemines, Cove Point)",
         "Desk FOB US tooling (config/fob_us.yaml load_port, only load port in the refresh)." +
         (f" Not offered (Spark lacks a route to every destination): {', '.join(dropped)}." if dropped else ""),
         "Distances, load-port charges", "T27"),
        ("Delivery month and pricing month", "Jan-27 (picker Jan/Feb/Mar-27); whole cargo priced in that month, no M/M+1 blend",
         "Request: front month", "All prices", ""),
        ("Price timing", "TTF live (TZT mid) + Platts differentials of the 03-Dec 16:30 close",
         "Bloomberg live intraday 04-Dec; Platts 04-Dec closes publish after 16:30 London",
         "Differentials are one day old; TTF itself is live", ""),
        ("Gate DES", "TTF + Platts NWE DES vs Dutch TTF (LNDTA01 for Jan-27)",
         "Desk method, trader 01-Dec-26 (Platts, not Spark). Regas sits with the DES buyer.", "Gate DES", ""),
        ("Rovigo DES", f"TTF + Platts PSV-TTF MA (GHPBY00 {g('psv_ttf_ma'):g} EUR/MWh) - DES discount to PSV",
         "Request: PSV or TTF + PSV spread. PSV is a hub price; a DES cargo at Rovigo sells below it by the regas + slot cost.",
         "Rovigo DES 1:1", "T28"),
        ("Rovigo DES discount to PSV", "Platts-implied: DES Med vs next-month TTF (LMDMA00) minus PSV-TTF in $, i.e. DES Rovigo = Platts DES Med",
         "No desk figure for Adriatic LNG regas/slot. Platts Med DES is Spain-weighted, so this may be too low for Italy. PSV flat (0) is in sensitivity 1.",
         "Ranking: the breakeven discount is shown", "T28"),
        ("Ain Sukhna DES", f"TTF + Platts EMM vs next-month TTF (AEMMM00 {g('emm_vs_next_month_ttf'):g})",
         "Platts East Mediterranean Marker (DES). Option: desk Egypt contract TTF + 0.80 with 180-day payment (VaR_Engine_BGN book.yaml).",
         "Ain Sukhna DES 1:1", "T29"),
        ("Feb/Mar-27 differentials", "PSV-TTF = (3xQA-MA)/2; EMM Feb from half-months, Mar flat; Med DES flat",
         "Platts publishes month-ahead and quarter-ahead only for PSV; EMM only to H2 Feb", "Only when the picker is Feb/Mar", ""),
        ("Distances", "Sabine-Gate 4,975 nm (port DB); Sabine-Rovigo 6,485 and Sabine-Ain Sukhna 6,795 (Suez) / 12,936 (Cape) from Spark Routes",
         "Rovigo and Ain Sukhna are NOT in the desk port DB; Spark figures used, not stored in the DB", "Voyage days, freight, boil-off", "T30"),
        ("Ship figures", "16.5 kn, 0.085%/0.075% boil-off per day, 3 port days, 4 t/day fuel oil, 3.75 TBtu bought, ballast back to the load port",
         "config/fob_us.yaml (desk 23-Nov-26, trader 01-Dec-26). Spark itself uses 17 kn and 2 port days", "All three voyages", ""),
        ("Suez Canal", "2 transit days and 1.963 M$ toll per round trip (laden + ballast), no SCA rebate",
         "Spark Routes (cost source GAC), Jan-27; VaR book uses a 2.0 M$ placeholder", "Ain Sukhna netback ~0.52 $/MMBtu", "T31"),
        ("Port charges", "Sabine 0.25, Gate 0.35 M$ (port DB); Rovigo and Ain Sukhna discharge, other load ports: desk anchor + Spark/GAC differences",
         "Spark port costs are additive by port, so differences isolate one port", "Rovigo, Ain Sukhna fixed costs", "T30"),
        ("EUA", "Gate 0.35, Rovigo 0.35, Ain Sukhna 0 M$",
         "Desk flat 0.35 for EU ports (Gate Q5, Piombino 03-Dec-26); no EU port at either end for Egypt (as T11). Spark carbon: Gate 0.26, Rovigo 0.33 M$",
         "Rovigo vs Gate", "T32"),
        ("Freight", "Spark30FFA of the delivery month, same rate on all three voyages",
         "Desk freight chain starts at Spark30FFA (fob_us.yaml). Desk FOB convention charters at the LOAD month; the Jan-27 delivery loads in Dec/Jan. Spark30S spot (04-Dec) and BLNG2 are in the picker.",
         "Longer voyages (Ain Sukhna, Rovigo) more", "T33"),
        ("Waiting / congestion", "0 extra days at Suez and Ain Sukhna", "Spark congestion 0. The desk's Egypt delay monitor tracks real queues.",
         "Ain Sukhna: each day ~ freight/day + boil-off", "T34"),
        ("Financing / credit", "None on market terms; 180 days at 4% only on the Egypt contract basis",
         "Trader 02-Dec-26 finance formula (BOTAS); Egypt payment terms from VaR book.yaml", "Ain Sukhna on contract basis", "T29"),
        ("Platts login", "From the repo file Data/lng_report/platts.py",
         "Trader decision 01-Dec-26 (LNGDesk/platts_access.py order); SPGCI_* env vars not set on this PC", "", ""),
    ]


# =============================================================================================
def python_twin(snap, cfg, load_port, month, as_via="suez", as_basis="Platts EMM", rovigo_disc=None):
    """Same arithmetic as the workbook, for checking Excel."""
    it = {i["key"]: i["value"] for i in snap["items"]}
    ym = f"{month:%Y-%m}"
    months = [pd.Timestamp(str(m) + "-01") for m in cfg["delivery_months"]]
    k = months.index(month)
    fx = it[f"eurusd_fwd_{ym}"]
    ttf = it[f"ttf_eur_{ym}"] * fx / MMBTU_PER_MWH
    psv_eur = it["psv_ttf_ma"] if k == 0 else (3 * it["psv_ttf_qa"] - it["psv_ttf_ma"]) / 2
    psv = psv_eur * fx / MMBTU_PER_MWH
    emm = it["emm_vs_next_month_ttf"]
    if k >= 1:
        emm += ((it["emm_h1feb"] + it["emm_h2feb"]) / 2 - it["emm_jan"]) - (
            it[f"ttf_usd_settle_{months[1]:%Y-%m}"] - it[f"ttf_usd_settle_{months[0]:%Y-%m}"])
    implied = it["med_vs_next_month_ttf"] - psv
    cg = cfg["cargo"]
    routes = {(r["load_port"], r["destination"], r["via"]): r for r in snap["routes"]}
    cost = lambda lp, d, v: routes[(lp, d, v)]["costs"][f"{months[0]:%Y-%m}"]  # noqa: E731
    sab = cfg["load_port"]
    lp_ch = 0.25 + (cost(load_port, "Gate", "direct")["port"] - cost(sab, "Gate", "direct")["port"]) / 1e6
    out = {}
    for d in DESTS:
        via = as_via if d == "Ain Sukhna" else "direct"
        r = routes[(load_port, d, via)]
        dist, _ = port_db_distance(load_port, d, via)
        dist = dist or r["distance_nm"]
        if d == "Gate":
            diff, disc, dch = it[f"nwe_{ym}"], 0.0, 0.35
        elif d == "Rovigo":
            diff, disc = psv, (implied if rovigo_disc is None else rovigo_disc)
            dch = 0.35 + (cost(sab, d, "direct")["port"] - cost(sab, "Gate", "direct")["port"]) / 1e6
        else:
            diff, disc = (emm if as_basis == "Platts EMM" else 0.80), 0.0
            dch = 0.35 + (cost(sab, d, "suez")["port"] - cost(sab, "Gate", "direct")["port"]) / 1e6
        des = ttf + diff + disc
        rtd = 2 * dist / cg["speed_knots"] / 24 + cg["port_days"] + (r["canal_days"] or 0)
        freight = it[f"spark30ffa_{ym}"]
        charter = freight * rtd / 1e6
        fuel = it["fuel_oil"] * cg["fo_consumption_t_per_day"] * rtd / 1e6
        bog = (cg["laden_boiloff_per_day"] + cg["ballast_boiloff_per_day"]) / 2 * rtd * cg["vessel_capacity_m3"] * \
            cg["fill_ratio"] * cg["conversion_mmbtu_per_m3"] / 1e6
        delivered = cg["purchase_qty_tbtu"] - bog
        canal = (r["costs"][f"{months[0]:%Y-%m}"].get("canal") or 0) / 1e6
        eua = cfg["destinations"][d]["eua_musd"]
        days = 180 if (d == "Ain Sukhna" and as_basis != "Platts EMM") else 0
        finance = des * delivered * days / 365 * 0.04
        nb = (des * delivered - charter - fuel - lp_ch - dch - eua - canal - finance) / cg["purchase_qty_tbtu"]
        out[d] = dict(des=des, netback=nb, rtd=rtd, dist=dist)
    return out


def excel_check(path: Path, snap, cfg, meta) -> list[str]:
    import xlwings as xw

    msgs = []
    app = xw.App(visible=False, add_book=False)
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.Calculation = -4105
        sh = book.sheets["Netback"]

        def errors():
            found = []
            for s in book.sheets:
                try:
                    rng = s.api.UsedRange.SpecialCells(-4123, 16)   # formulas that evaluate to errors
                    found.append(f"{s.name}!{rng.Address}")
                except Exception:  # noqa: BLE001 - "no cells were found"
                    pass
            return found

        states = []
        for lp in meta["load_ports"]:
            for m in meta["months"]:
                for via in ("Suez", "Cape"):
                    for basis in AS_BASES:
                        states.append((lp, m, via, basis))
        default = (cfg["load_port"], meta["months"][0], "Suez", AS_BASES[0])
        n_err = 0
        for st in states + [default]:
            lp, m, via, basis = st
            sh["C5"].value, sh["C6"].value, sh["C7"].value, sh["C8"].value = lp, m.to_pydatetime(), via, basis
            app.api.CalculateFull()
            err = errors()
            if err:
                n_err += 1
                msgs.append(f"ERRORS in state {lp} {m:%b-%y} {via} {basis}: {err}")
            py = python_twin(snap, cfg, lp, m, "cogh" if via == "Cape" else "suez", basis)
            for d in DESTS:
                xl = sh[f"{COL[d]}61"].value
                if xl is None or abs(xl - py[d]["netback"]) > 1e-9:
                    msgs.append(f"MISMATCH {lp} {m:%b-%y} {via} {basis} {d}: Excel {xl} vs Python {py[d]['netback']}")
            chk = [sh[f"{COL[d]}76"].value for d in DESTS]
            if any(abs(c or 0) > 1e-9 for c in chk):
                msgs.append(f"BUILD-UP CHECK fails {st}: {chk}")
        msgs.insert(0, f"Excel recalculated {len(states)} picker states (+ default): {n_err} with formula errors; "
                       f"netbacks checked against Python to 1e-9")
        res = {d: (sh[f"{COL[d]}32"].value, sh[f"{COL[d]}61"].value, sh[f"{COL[d]}63"].value,
                   sh[f"{COL[d]}64"].value, sh[f"{COL[d]}43"].value, sh[f"{COL[d]}37"].value) for d in DESTS}
        msgs.append("Default state (DES, netback, rank, vs best, RT days, nm): " +
                    "; ".join(f"{d}: {v[0]:.3f} / {v[1]:.3f} / #{v[2]:.0f} / {v[3]:+.3f} / {v[4]:.1f} d / {v[5]:,.0f}" for d, v in res.items()))
        sens = {lab: sh[cell].value for lab, cell in [("Rovigo breakeven discount", "B89"),
                                                      ("Ain Sukhna breakeven diff", "B120")]}
        msgs.append(f"Sensitivity cells: {sens}")
        msgs.append(f"Rovigo at PSV flat: netback {sh['C82'].value:.3f}, vs best other {sh['E82'].value:+.3f}")
        # No locked cells anywhere: unprotect and unlock every cell on every sheet (incl. empty ones).
        for ws_ in book.sheets:
            ws_.api.Unprotect()
            ws_.api.Cells.Locked = False
            ws_.api.ScrollArea = ""  # no scroll restriction
        book.api.Unprotect()
        msgs.append("All sheets unprotected; every cell unlocked")
        book.save()
        book.close()
    finally:
        app.quit()
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", type=Path, default=None)
    ap.add_argument("--no-excel", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    snap_path = args.market or latest_snapshot()
    snap = json.loads(Path(snap_path).read_text(encoding="utf-8"))
    out = HERE / f"FOB_DES_Alternatives_Gate_Rovigo_AinSukhna_{snap['valuation_date']}.xlsx"
    meta = build(snap, cfg, out)
    print(f"wrote {out} from {Path(snap_path).name}")
    py = python_twin(snap, cfg, cfg["load_port"], meta["months"][0])
    for d, v in py.items():
        print(f"  python {d:11s} DES {v['des']:.3f}  netback {v['netback']:.3f}  RT {v['rtd']:.1f} d  {v['dist']:,.0f} nm")
    if not args.no_excel:
        for m in excel_check(out, snap, cfg, meta):
            print("  " + m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
