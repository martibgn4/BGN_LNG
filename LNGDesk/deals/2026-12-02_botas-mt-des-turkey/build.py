"""BOTAS mid-term DES Turkey: pricing workbook (trader, 02-Dec-26).

CP = TTF(Month M) - x. The cargo is bought at the fair FOB Sabine (its NWE netback at Gate), so
the breakeven DES Turkey price is the equivalent DES NWE plus the extra shipping to Turkey:

    fair FOB      = (DES_NWE x Q_unload_NWE - NWE charter - fuel - ports - EUA) / Q_load
    breakeven DES = (fair FOB x Q_load + TR charter + fuel + ports (capped) + straits) / Q_unload_TR
    breakeven x   = TTF(M) - breakeven DES
    P&L at offer  = (TTF(M) - x) x Q_unload_TR - TR costs - fair FOB x Q_load

Writes an Excel workbook in the layout of the desk's LT econ template (inputs on the left, yellow
input cells, ports table, market data, P&L per cargo), every number a live formula, then
recalculates it in Excel and checks it against the same arithmetic in Python.

    python LNGDesk/deals/2026-12-02_botas-mt-des-turkey/build.py [--no-excel] [--market-csv PATH]
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from LNGDesk import market_data as md, platts_access  # noqa: E402

FOB_CFG = ROOT / "LNGDesk" / "config" / "fob_us.yaml"
OUT_DIR = ROOT / "LNGDesk" / "output" / "deals"

# ---- template look (EconsModel_LT_template.xlsm, sheet Main) -------------------------------
FONT = "Aptos Narrow"
F_BASE = Font(name=FONT, size=8)
F_BOLD = Font(name=FONT, size=8, bold=True)
F_HEAD = Font(name=FONT, size=10, bold=True, color="FFFFFF")
F_TITLE = Font(name=FONT, size=12, bold=True, color="002060")
F_WHITE = Font(name=FONT, size=8, bold=True, color="FFFFFF")
F_NOTE = Font(name=FONT, size=8, italic=True, color="595959")
NAVY = PatternFill("solid", fgColor="002060")
GREEN = PatternFill("solid", fgColor="006647")
YELLOW = PatternFill("solid", fgColor="FFFF00")
ORANGE = PatternFill("solid", fgColor="FFC000")
GREY = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="808080")
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
MED = Border(bottom=Side(style="medium"))

N2, N3 = "0.00", "0.000"
MUSD = '#,##0.000;[Red]-#,##0.000'
PX = '0.000;[Red]-0.000'
DATE, MONTH = "dd-mmm-yy", "mmm-yy"


# ---- market data -----------------------------------------------------------------------------
def pull_market(first: str, last: str) -> tuple[pd.DataFrame, dict]:
    """TTF, NWE discount and charter per month with the FOB US refresh's sources and chains."""
    cfg = yaml.safe_load(FOB_CFG.read_text(encoding="utf-8"))
    src = cfg["sources"]
    months = md.month_range(first, last)
    print("Pulling TTF settlements from Bloomberg ...")
    ttf = md.ttf_usd(months, src["ttf"], mode="settle")
    print("Pulling fuel oil from Bloomberg ...")
    fuel = md.fuel_oil_price(src["fuel_oil"])
    print("Reading the NWE curve from the latest Platts LNG Daily ...")
    p_month, p_strip, _ = platts_access.nwe_vs_ttf(months, use_strips=src["nwe_discount"].get("use_strips", True))
    nwe_beyond = src["nwe_discount"]["beyond_curve"]
    nwe, nwe_src = md.first_available(months, [p_month, p_strip], nwe_beyond["value"], nwe_beyond["label"])
    print("Pulling freight (Spark30FFA, BLNG2) ...")
    frt_cfg = src["freight"]
    token = md.spark_token()
    chain = []
    for c in frt_cfg["chain"]:
        if c.get("system", "spark") == "spark":
            chain.append(md.spark_curve(token, c["contract"], frt_cfg["price_key"], c["label"],
                                        vessel_type=frt_cfg["vessel_type"]))
        else:
            full = md.bbg_monthly_curve(c["root"], months, "px_settle", "px_settle_last_dt", c["label"],
                                        require_all=False)
            cut = pd.Timestamp(str(c["use_until"])) if c.get("use_until") else None
            chain.append(replace(full, values=full.values[full.values.index <= cut] if cut is not None else full.values))
    frt_beyond = frt_cfg["beyond_curve"]
    frt, frt_src = md.first_available(months, chain, frt_beyond["value"], frt_beyond["label"])
    market = pd.DataFrame({
        "ttf": ttf.values.reindex(months),
        "ttf_ticker": pd.Series(ttf.per_month_id).reindex(months).str.replace(" Comdty", ""),
        "nwe": nwe, "nwe_source": nwe_src, "freight": frt, "freight_source": frt_src,
    }, index=pd.DatetimeIndex(months, name="month"))
    meta = {
        "ttf": f"{ttf.label()} ({ttf.notes})",
        "fuel": float(fuel.values), "fuel_label": fuel.label(),
        "nwe": f"Platts LNG Daily NWE vs TTF (months, then strips); beyond: {nwe_beyond['label']}",
        "freight": f"Spark30FFA monthly ({frt_cfg['vessel_type']}), BLNG2 to {frt_cfg['chain'][-1].get('use_until')}, "
                   f"then {frt_beyond['label']}",
        "warnings": list(ttf.warnings) + list(p_month.warnings),
    }
    return market, meta


MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def freight_shape(market: pd.DataFrame, shape_year: int) -> list[float]:
    """Monthly shape of one full FFA calendar year: month / that year's average (12 factors, mean 1)."""
    yr = market.loc[market.index.year == shape_year, "freight"].astype(float)
    assert len(yr) == 12, f"freight shape year {shape_year} is not a full calendar year on the curve"
    return list(yr.values / yr.mean())


def shape_freight(market: pd.DataFrame, yearly: dict, shape: list[float]) -> pd.DataFrame:
    """Charter $/d = yearly average x monthly shape, for the years in `yearly` (trader, 07-Dec-26)."""
    m = market.copy()
    for ts in m.index:
        if ts.year in yearly:
            m.at[ts, "freight"] = yearly[ts.year] * shape[ts.month - 1]
            m.at[ts, "freight_source"] = "Main yearly avg x FFA shape"
    return m


def load_market_csv(path: Path) -> tuple[pd.DataFrame, dict]:
    m = pd.read_csv(path, parse_dates=["month"]).set_index("month")
    meta = yaml.safe_load(path.with_suffix(".yaml").read_text(encoding="utf-8"))
    return m, meta


# ---- cargo schedule and Python model ---------------------------------------------------------
def schedule(ts: dict) -> list[dict]:
    first, last = pd.Timestamp(ts["first_window"]), pd.Timestamp(ts["last_window"])
    rows = []
    for year in range(first.year, last.year + 1):
        for month, half in ts["windows_per_year"]:
            y = year if month >= 11 else year + 1
            start = pd.Timestamp(y, month, 1 if half == 1 else 16)
            if not (first <= start <= last):
                continue
            end = pd.Timestamp(y, month, 15) if half == 1 else start + pd.offsets.MonthEnd(0)
            cy = f"{year % 100:02d}/{(year + 1) % 100:02d}"
            rows.append({"cy": cy, "label": f"{start:%b-%y} H{half}", "start": start, "end": end})
    return sorted(rows, key=lambda r: r["start"])


def insurance_per_cargo(ins: dict, last_arrival: pd.Timestamp, n: int) -> float:
    """Insurance to BOTAS (trader, 09-Dec-26): amount x rate x years from signing to the last cargo's arrival,
    spread evenly over the n cargoes (M$ per cargo)."""
    years = (last_arrival - pd.Timestamp(ins["signing_date"])).days / 365
    return ins["amount_musd"] * ins["rate_pa"] * years / n


def _mstart(ts: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(ts.year, ts.month, 1)


def model(inp: dict, market: pd.DataFrame, fuel: float, offer_x: float, base_port: str, worst_port: str
          ) -> pd.DataFrame:
    c, k, ports, ts = inp["cargo"], inp["costs"], inp["ports"], inp["termsheet"]
    q = c["load_qty_tbtu"]
    m3 = c["vessel_capacity_m3"] * c["fill_ratio"]
    bo = c["laden_boiloff_per_day"] + c["ballast_boiloff_per_day"]
    pdays, spd = c["port_days"], c["speed_knots"]
    cap = ts["port_charge_cap_musd"]
    nwe = ports[inp["nwe_port"]]

    def sea(port):
        return ports[port]["distance_nm"] / spd / 24

    def leg(port, charter, esc, capped):
        rt = 2 * sea(port) + pdays
        unload = q - bo * m3 * rt / 2 * c["conversion_mmbtu_per_m3"] / 1e6
        chg = ports[port]["port_charges_musd"] * esc
        if capped:
            chg = min(chg, cap)              # flat cap, not escalated (trader, 07-Dec-26)
        return rt, unload, charter * rt / 1e6, fuel * c["fo_consumption_t_per_day"] * rt / 1e6, chg

    out = []
    sched = schedule(ts)
    ins = insurance_per_cargo(inp["insurance"], sched[-1]["start"] + pd.Timedelta(days=c["arrival_day_in_window"]),
                              len(sched))
    for i, w in enumerate(sched, 1):
        arrival = w["start"] + pd.Timedelta(days=c["arrival_day_in_window"])
        mm = _mstart(w["start"])
        load = arrival - pd.Timedelta(days=sea(base_port))
        lm = _mstart(load)
        nwe_m = _mstart(load + pd.Timedelta(days=sea(inp["nwe_port"])))
        ttf_m = market.at[mm, "ttf"]
        des_nwe = market.at[nwe_m, "ttf"] + market.at[nwe_m, "nwe"]
        charter = market.at[lm, "freight"]
        esc = (1 + k["inflation_pa"]) ** (mm.year - k["inflation_base_year"])
        rt, un, ch, fu, chg = leg(inp["nwe_port"], charter, esc, capped=False)
        nwe_ports = k["sabine_port_charges_musd"] * esc + chg + k["gate_eua_musd"] * esc + nwe["straits_musd"]
        fob = (des_nwe * un - ch - fu - nwe_ports) / q
        row = {"n": i, "cy": w["cy"], "label": w["label"], "month_m": mm, "load_month": lm, "nwe_month": nwe_m,
               "ttf_m": ttf_m, "des_nwe": des_nwe, "charter": charter, "fair_fob": fob, "nwe_unload": un, "ins": ins}
        for tag, port in (("base", base_port), ("worst", worst_port)):
            rt, un, ch, fu, chg = leg(port, charter, esc, capped=True)
            cost = ch + fu + k["sabine_port_charges_musd"] * esc + chg + k["turkey_eua_musd"] * esc + ports[port]["straits_musd"] \
                + ins                                          # insurance to BOTAS (trader, 09-Dec-26)
            f = k["payment_days"] / 365 * k["finance_rate"]   # finance cost = sale price x days/365 x rate
            be = (fob * q + cost) / un / (1 - f)
            row |= {f"{tag}_unload": un, f"{tag}_be_price": be, f"{tag}_be_x": ttf_m - be,
                    f"{tag}_x_margin": ttf_m - (fob * q + cost + k["target_margin_musd"]) / un / (1 - f),
                    f"{tag}_pnl": (ttf_m - offer_x) * (1 - f) * un - cost - fob * q}
        out.append(row)
    return pd.DataFrame(out).set_index("n")


# ---- workbook --------------------------------------------------------------------------------
def _name(wb, name, ref):
    wb.defined_names[name] = DefinedName(name, attr_text=ref)


def _cell(ws, ref, value, font=F_BASE, fill=None, fmt=None, border=None, align=None):
    c = ws[ref]
    c.value = value
    c.font = font
    if fill:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if border:
        c.border = border
    if align:
        c.alignment = Alignment(horizontal="center" if align == "wrap" else align, vertical="center", wrap_text=align == "wrap")
    return c


# Cargoes sheet columns: key -> (column, header, number format, formula with {r} = row)
CARGO_COLS = [
    ("n", "A", "#", "0", None),
    ("cy", "B", "Contract year", None, None),
    ("label", "C", "Window", None, None),
    ("start", "D", "Window start", DATE, None),
    ("end", "E", "Window end", DATE, None),
    ("arrival", "F", "Arrival TR (assumed)", DATE, "=D{r}+arr_day"),
    ("month_m", "G", "Month M (TTF)", MONTH, "=DATE(YEAR(D{r}),MONTH(D{r}),1)"),
    ("tr_sea", "H", "Sea days TR base", N2, "=INDEX(port_dist,MATCH(base_port,port_names,0))/speed/24"),
    ("load", "I", "Load date Sabine", DATE, "=F{r}-H{r}"),
    ("load_month", "J", "Load month (charter)", MONTH, "=DATE(YEAR(I{r}),MONTH(I{r}),1)"),
    ("nwe_sea", "K", "Sea days NWE", N2, "=INDEX(port_dist,MATCH(nwe_port,port_names,0))/speed/24"),
    ("nwe_arr", "L", "Arrival NWE (same load)", DATE, "=I{r}+K{r}"),
    ("nwe_month", "M", "NWE price month", MONTH, "=DATE(YEAR(L{r}),MONTH(L{r}),1)"),
    ("ttf_m", "N", "TTF Month M $/MMBtu", N3, "=INDEX(mkt_ttf,MATCH(G{r},mkt_month,0))"),
    ("ttf_nwe", "O", "TTF NWE month", N3, "=INDEX(mkt_ttf,MATCH(M{r},mkt_month,0))"),
    ("nwe_disc", "P", "NWE disc (Platts)", N3, "=INDEX(mkt_nwe,MATCH(M{r},mkt_month,0))"),
    ("des_nwe", "Q", "DES NWE $/MMBtu", N3, "=O{r}+P{r}"),
    ("charter", "R", "Charter $/d (load month)", "#,##0", "=INDEX(mkt_charter,MATCH(J{r},mkt_month,0))"),
    ("esc", "S", "Port/EUA escalation", "0.0000", "=(1+infl)^(YEAR(G{r})-infl_base)"),
    # NWE leg (fair FOB)
    ("nwe_rt", "T", "NWE round trip days", N2, "=2*K{r}+port_days"),
    ("nwe_unload", "U", "NWE unload TBtu", N3, "=qty-(bo_laden+bo_ballast)*vessel_m3*fill_ratio*T{r}/2*conv/1000000"),
    ("nwe_charter", "V", "NWE charter M$", MUSD, "=R{r}*T{r}/1000000"),
    ("nwe_fuel", "W", "NWE fuel M$", MUSD, "=fo_price*fo_cons*T{r}/1000000"),
    ("nwe_ports", "X", "NWE ports+EUA M$", MUSD,
     "=(sabine_chg+INDEX(port_chg,MATCH(nwe_port,port_names,0)))*S{r}+gate_eua*S{r}+INDEX(port_straits,MATCH(nwe_port,port_names,0))"),
    ("fair_fob", "Y", "FAIR FOB $/MMBtu", PX, "=(Q{r}*U{r}-V{r}-W{r}-X{r})/qty"),
    ("fob_vs_ttf", "Z", "Fair FOB - TTF(M)", PX, "=Y{r}-N{r}"),
    # Turkey base port
    ("base_rt", "AA", "TR base round trip days", N2, "=2*H{r}+port_days"),
    ("base_unload", "AB", "TR base unload TBtu", N3, "=qty-(bo_laden+bo_ballast)*vessel_m3*fill_ratio*AA{r}/2*conv/1000000"),
    ("base_charter", "AC", "TR base charter M$", MUSD, "=R{r}*AA{r}/1000000"),
    ("base_fuel", "AD", "TR base fuel M$", MUSD, "=fo_price*fo_cons*AA{r}/1000000"),
    ("base_ports", "AE", "TR base ports (capped 0.35)+straits M$", MUSD,
     "=sabine_chg*S{r}+MIN(INDEX(port_chg,MATCH(base_port,port_names,0))*S{r},cap)+tr_eua*S{r}"
     "+INDEX(port_straits,MATCH(base_port,port_names,0))"),
    ("base_be_price", "AF", "TR base BREAKEVEN DES $/MMBtu (incl. finance)", PX, "=(Y{r}*qty+AC{r}+AD{r}+AE{r}+AU{r})/AB{r}/(1-pay_days/365*fin_rate)"),
    ("base_be_x", "AG", "TR base BREAKEVEN x", PX, "=N{r}-AF{r}"),
    ("base_x_margin", "AH", "TR base x for target margin", PX, "=N{r}-(Y{r}*qty+AC{r}+AD{r}+AE{r}+AU{r}+margin)/AB{r}/(1-pay_days/365*fin_rate)"),
    ("base_pnl", "AI", "TR base P&L at offer x M$", MUSD, "=(N{r}-offer_x)*(1-pay_days/365*fin_rate)*AB{r}-AC{r}-AD{r}-AE{r}-AU{r}-Y{r}*qty"),
    ("base_qcheck", "AJ", "Unload in 3.5-3.8?", None, '=IF(AND(AB{r}>=unl_min,AB{r}<=unl_max),"OK","OUT")'),
    # Turkey worst port
    ("worst_sea", "AK", "Sea days TR worst", N2, "=INDEX(port_dist,MATCH(worst_port,port_names,0))/speed/24"),
    ("worst_rt", "AL", "TR worst round trip days", N2, "=2*AK{r}+port_days"),
    ("worst_unload", "AM", "TR worst unload TBtu", N3, "=qty-(bo_laden+bo_ballast)*vessel_m3*fill_ratio*AL{r}/2*conv/1000000"),
    ("worst_charter", "AN", "TR worst charter M$", MUSD, "=R{r}*AL{r}/1000000"),
    ("worst_fuel", "AO", "TR worst fuel M$", MUSD, "=fo_price*fo_cons*AL{r}/1000000"),
    ("worst_ports", "AP", "TR worst ports (capped 0.35)+straits M$", MUSD,
     "=sabine_chg*S{r}+MIN(INDEX(port_chg,MATCH(worst_port,port_names,0))*S{r},cap)+tr_eua*S{r}"
     "+INDEX(port_straits,MATCH(worst_port,port_names,0))"),
    ("worst_be_price", "AQ", "TR worst BREAKEVEN DES $/MMBtu (incl. finance)", PX, "=(Y{r}*qty+AN{r}+AO{r}+AP{r}+AU{r})/AM{r}/(1-pay_days/365*fin_rate)"),
    ("worst_be_x", "AR", "TR worst BREAKEVEN x", PX, "=N{r}-AQ{r}"),
    ("worst_x_margin", "AS", "TR worst x for target margin", PX, "=N{r}-(Y{r}*qty+AN{r}+AO{r}+AP{r}+AU{r}+margin)/AM{r}/(1-pay_days/365*fin_rate)"),
    ("worst_pnl", "AT", "TR worst P&L at offer x M$", MUSD, "=(N{r}-offer_x)*(1-pay_days/365*fin_rate)*AM{r}-AN{r}-AO{r}-AP{r}-AU{r}-Y{r}*qty"),
    # Insurance to BOTAS (trader, 09-Dec-26), in every TR cost above
    ("ins", "AU", "Insurance to BOTAS per cargo M$", MUSD, "=ins_cargo"),
    ("base_ins_px", "AV", "TR base insurance $/MMBtu", PX, "=AU{r}/AB{r}"),
    ("worst_ins_px", "AW", "TR worst insurance $/MMBtu", PX, "=AU{r}/AM{r}"),
]
COL = {k: col for k, col, *_ in CARGO_COLS}
FIRST = 6


def write_workbook(path: Path, inp: dict, market: pd.DataFrame, meta: dict, offer_x: float, valuation: date):
    c, k, ts, ports = inp["cargo"], inp["costs"], inp["termsheet"], inp["ports"]
    sched = schedule(ts)
    n = len(sched)
    last = FIRST + n - 1
    wb = Workbook()

    # ---------------- Main ----------------
    ws = wb.active
    ws.title = "Main"
    ws.sheet_view.showGridLines = False
    for col, w in {"A": 2, "B": 30, "C": 14, "D": 14, "E": 14, "F": 9, "G": 3, "H": 34, "I": 13, "J": 13,
                   "K": 13, "L": 13, "M": 13, "N": 13, "O": 40}.items():
        ws.column_dimensions[col].width = w

    _cell(ws, "B2", "BOTAS MID-TERM DES TÜRKIYE - Base Case", F_TITLE)
    _cell(ws, "B3", "USGC (Sabine Pass) to Türkiye DES vs equivalent DES NWE + shipping; supply at fair FOB", F_BOLD)
    _cell(ws, "B4", "Valuation (market data as of)", F_BASE)
    _cell(ws, "C4", valuation, F_BOLD, fmt=DATE)
    _cell(ws, "D4", "Termsheet 25-Nov-26: Nov-27 H2 to Mar-31 H1, 8 cargoes/yr, CP = TTF(M) - x", F_NOTE)

    def inp_row(r, label, value, unit, name, fmt=None, note=None, fill=YELLOW):
        _cell(ws, f"B{r}", label)
        _cell(ws, f"C{r}", value, F_BOLD, fill=fill, fmt=fmt, border=BOX)
        _cell(ws, f"D{r}", unit)
        if note:
            _cell(ws, f"E{r}", note, F_NOTE)
        if name:
            _name(wb, name, f"Main!$C${r}")

    _cell(ws, "B6", "OFFER", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}6"].fill = NAVY
    inp_row(7, "Offer x  (CP = TTF(M) - x)", offer_x, "$/MMBtu", "offer_x", N2, "type the x to quote")
    inp_row(8, "Target margin per cargo", k["target_margin_musd"], "M$", "margin", N2, "drives 'x for target margin'")
    inp_row(9, "Base discharge port", ts["base_port"], "", "base_port", None, "termsheet: Marmaraereğlisi")
    inp_row(10, "Worst-case discharge port", inp["worst_port"], "", "worst_port", None, "BOTAS may switch ≥15 d before window")
    inp_row(11, "NWE reference port", inp["nwe_port"], "", "nwe_port", None, "equivalent NWE sale")

    _cell(ws, "B13", "CARGO & SHIP", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}13"].fill = NAVY
    rows = [
        ("Load Qty", c["load_qty_tbtu"], "TBtu", "qty", N2, "as FOB US workbook"),
        ("CF Value", c["conversion_mmbtu_per_m3"], "MMBtu/m3", "conv", "0.00", None),
        ("Vessel Size", c["vessel_capacity_m3"], "cbm", "vessel_m3", "#,##0", "termsheet: 130-185k m3"),
        ("Fill ratio", c["fill_ratio"], "", "fill_ratio", "0.000", None),
        ("Laden Boil Off", c["laden_boiloff_per_day"], "/day", "bo_laden", "0.000%", None),
        ("Ballast Boil Off", c["ballast_boiloff_per_day"], "/day", "bo_ballast", "0.000%", None),
        ("Speed", c["speed_knots"], "knots", "speed", "0.0", None),
        ("Days at Port (round trip)", c["port_days"], "days", "port_days", "0", "trader 01-Dec-26"),
        ("FO Cost", round(meta["fuel"], 2), "USD/MT", "fo_price", "#,##0.00", meta["fuel_label"]),
        ("Consumption", c["fo_consumption_t_per_day"], "MT/Day", "fo_cons", "0", None),
        ("Arrival = window start +", c["arrival_day_in_window"], "days", "arr_day", "0", "DEFAULT: mid-window"),
    ]
    for i, (label, v, unit, name, fmt, note) in enumerate(rows):
        inp_row(14 + i, label, v, unit, name, fmt, note)

    _cell(ws, "B26", "COSTS", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}26"].fill = NAVY
    rows = [
        ("Sabine Pass port charges", k["sabine_port_charges_musd"], "M$", "sabine_chg", N3, "desk 23-Nov-26"),
        ("Gate EUA per cargo", k["gate_eua_musd"], "M$", "gate_eua", N3, "desk 23-Nov-26; 2027 $, escalated with inflation"),
        ("Türkiye EUA per cargo", k["turkey_eua_musd"], "M$", "tr_eua", N3, "trader 01-Dec-26 (T11)"),
        ("Seller port charge cap (TR)", ts["port_charge_cap_musd"], "M$", "cap", N3, "trader 07-Dec-26: flat, NOT escalated"),
        ("Annual inflation: ports & EUA", k["inflation_pa"], "", "infl", "0.0%", "LT template; CPI proxy"),
        ("Inflation base year", k["inflation_base_year"], "", "infl_base", "0", "DEFAULT"),
        ("Unload range min", ts["unload_range_tbtu"][0], "TBtu", "unl_min", N2, "termsheet (+/-5%)"),
        ("Unload range max", ts["unload_range_tbtu"][1], "TBtu", "unl_max", N2, "termsheet (+/-5%)"),
        ("Payment days (BOTAS)", k["payment_days"], "days", "pay_days", "0", "finance = TR price x days/365 x rate"),
        ("Financing rate", k["finance_rate"], "p.a.", "fin_rate", "0.00%", "not on the NWE leg"),
    ]
    for i, (label, v, unit, name, fmt, note) in enumerate(rows):
        inp_row(27 + i, label, v, unit, name, fmt, note)

    # Ports table
    pr0 = 37
    _cell(ws, f"B{pr0}", "PORTS (from Sabine Pass)", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}{pr0}"].fill = NAVY
    for col, h in zip("BCDEF", ["Port", "Distance nm", "Port charges M$", "Straits/canal M$", "Sea days"]):
        _cell(ws, f"{col}{pr0 + 1}", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    _cell(ws, f"H{pr0 + 1}", "Source", F_WHITE, fill=GREEN, border=BOX)
    names = list(ports)
    for i, p in enumerate(names):
        r = pr0 + 2 + i
        _cell(ws, f"B{r}", p, F_BOLD, border=BOX)
        _cell(ws, f"C{r}", ports[p]["distance_nm"], F_BASE, YELLOW, "#,##0", BOX)
        _cell(ws, f"D{r}", ports[p]["port_charges_musd"], F_BASE, YELLOW, N3, BOX)
        _cell(ws, f"E{r}", ports[p]["straits_musd"], F_BASE, YELLOW, N3, BOX)
        _cell(ws, f"F{r}", f"=C{r}/speed/24", F_BASE, fmt=N2, border=BOX)
        _cell(ws, f"H{r}", ports[p]["source"], F_NOTE)
    p1, p2 = pr0 + 2, pr0 + 1 + len(names)
    _name(wb, "port_names", f"Main!$B${p1}:$B${p2}")
    _name(wb, "port_dist", f"Main!$C${p1}:$C${p2}")
    _name(wb, "port_chg", f"Main!$D${p1}:$D${p2}")
    _name(wb, "port_straits", f"Main!$E${p1}:$E${p2}")
    _cell(ws, f"B{p2 + 1}", "Türkiye port charges (escalated) are capped at 0.35 M$ flat; Gate is not.", F_NOTE)
    tr_list = f"=$B${p1 + 1}:$B${p2}"
    dv = DataValidation(type="list", formula1=tr_list, allow_blank=False)
    ws.add_data_validation(dv)
    dv.add("C9")
    dv.add("C10")

    # Freight: yearly averages (input) x monthly shape of the last full Spark30FFA year
    mk = inp["market"]
    yearly, sy = mk["freight_yearly_avg_usd_day"], mk["freight_shape_year"]
    mrow = {m: 6 + i for i, m in enumerate(market.index)}             # MarketData row of each month
    s_rows = [mrow[pd.Timestamp(sy, mo, 1)] for mo in range(1, 13)]
    s_rng = f"MarketData!$F${s_rows[0]}:$F${s_rows[-1]}"
    f0 = p2 + 3
    _cell(ws, f"B{f0}", "FREIGHT: CHARTER $/d BY LOAD MONTH", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}{f0}"].fill = NAVY
    _cell(ws, f"B{f0 + 1}", "Charter $/d = yearly average (yellow) x monthly shape; feeds MarketData charter column.", F_NOTE)

    def fheads(r, heads):
        for col, h in zip("BCD", heads):
            _cell(ws, f"{col}{r}", h, F_WHITE, fill=GREEN, border=BOX, align="center")

    fheads(f0 + 2, ["Year", "Avg $/d", "Source"])
    r = f0 + 3
    _cell(ws, f"B{r}", str(sy), F_BOLD, border=BOX, align="center")
    _cell(ws, f"C{r}", f"=AVERAGE({s_rng})", F_BASE, GREY, "#,##0", BOX)
    _cell(ws, f"D{r}", f"Spark30FFA Cal-{sy % 100} average (market; reference only)", F_NOTE)
    y1 = r + 1
    for i, (y, v) in enumerate(sorted(yearly.items())):
        r = y1 + i
        _cell(ws, f"B{r}", int(y), F_BOLD, fmt="0", border=BOX, align="center")
        _cell(ws, f"C{r}", float(v), F_BOLD, YELLOW, "#,##0", BOX)
        _cell(ws, f"D{r}", "DEFAULT: owned vessel 84,000 $/d; type the yearly average", F_NOTE)
    _name(wb, "frt_year", f"Main!$B${y1}:$B${r}")
    _name(wb, "frt_avg", f"Main!$C${y1}:$C${r}")
    fheads(r + 2, ["Month", "Shape", "Source"])
    s1 = r + 3
    for i, mo in enumerate(MONTHS):
        _cell(ws, f"B{s1 + i}", mo, F_BOLD, border=BOX, align="center")
        _cell(ws, f"C{s1 + i}", f"=MarketData!$F${s_rows[i]}/AVERAGE({s_rng})", F_BASE, fmt="0.0000", border=BOX)
    _cell(ws, f"D{s1}", f"Spark30FFA Cal-{sy % 100} month / Cal-{sy % 100} average (MarketData)", F_NOTE)
    _cell(ws, f"D{s1 + 1}", "Overwrite to use another shape; keep the 12 factors averaging 1.", F_NOTE)
    _cell(ws, f"B{s1 + 12}", "Avg", F_BOLD, border=BOX, align="center")
    _cell(ws, f"C{s1 + 12}", f"=AVERAGE(C{s1}:C{s1 + 11})", F_BOLD, fmt="0.0000", border=BOX)
    _cell(ws, f"D{s1 + 12}", "must be 1.0000, or the yearly averages are not met", F_NOTE)
    _name(wb, "frt_shape", f"Main!$C${s1}:$C${s1 + 11}")

    # Insurance to BOTAS (trader, 09-Dec-26)
    write_insurance(ws, wb, s1 + 14, inp["insurance"], f"Cargoes!$F${FIRST}:$F${FIRST + n - 1}",
                    f"Cargoes!$AB${FIRST}:$AB${FIRST + n - 1}", inp_row)

    # Results
    R = "Cargoes!"
    rng = lambda key: f"{R}${COL[key]}${FIRST}:${COL[key]}${last}"  # noqa: E731
    _cell(ws, "H6", f"RESULTS ({n} cargoes)", F_HEAD, fill=NAVY)
    for col in "IJ":
        ws[f"{col}6"].fill = NAVY
    _cell(ws, "I7", "=base_port", F_WHITE, fill=GREEN, border=BOX, align="center")
    _cell(ws, "J7", "=worst_port", F_WHITE, fill=GREEN, border=BOX, align="center")
    res = [
        ("Breakeven x, flat over term (qty-weighted)", "SUMPRODUCT({be},{un})/SUM({un})", PX, ORANGE),
        ("x for target margin, flat over term", "SUMPRODUCT({xm},{un})/SUM({un})", PX, None),
        ("Breakeven x, lowest cargo", "MIN({be})", PX, None),
        ("Breakeven x, highest cargo", "MAX({be})", PX, None),
        ("P&L at offer x, total (M$)", "SUM({pnl})", MUSD, ORANGE),
        ("P&L at offer x, per cargo (M$)", "AVERAGE({pnl})", MUSD, None),
        ("Cargoes with P&L < 0 at offer x", 'COUNTIF({pnl},"<0")', "0", None),
        ("Avg unload qty (TBtu)", "AVERAGE({un})", N3, None),
    ]
    for i, (label, f, fmt, fill) in enumerate(res):
        r = 8 + i
        _cell(ws, f"H{r}", label, F_BOLD if fill else F_BASE, fill=fill, border=BOX)
        for col, tag in (("I", "base"), ("J", "worst")):
            formula = "=" + f.format(be=rng(f"{tag}_be_x"), un=rng(f"{tag}_unload"), xm=rng(f"{tag}_x_margin"),
                                     pnl=rng(f"{tag}_pnl"))
            _cell(ws, f"{col}{r}", formula, F_BOLD if fill else F_BASE, fill=fill, fmt=fmt, border=BOX)
    _cell(ws, "H16", "Flat x: the single x over the 32 cargoes whose total P&L vs the fair FOB is 0 "
                     "(no discounting).", F_NOTE)

    # By contract year
    _cell(ws, "H18", "BY CONTRACT YEAR (Nov-Mar)", F_HEAD, fill=NAVY)
    for col in "IJKLMNO":
        ws[f"{col}18"].fill = NAVY
    heads = ["Contract year", "Cargoes", "BE x base", "BE x worst", "P&L base M$", "P&L worst M$", "Avg TTF(M)",
             "Insurance M$"]
    for col, h in zip("HIJKLMNO", heads):
        _cell(ws, f"{col}19", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    cys = list(dict.fromkeys(w["cy"] for w in sched))
    cy_rng = rng("cy")
    for i, cy in enumerate(cys):
        r = 20 + i
        _cell(ws, f"H{r}", cy, F_BOLD, border=BOX, align="center")
        _cell(ws, f"I{r}", f"=COUNTIF({cy_rng},H{r})", border=BOX, fmt="0")
        for col, tag in (("J", "base"), ("K", "worst")):
            _cell(ws, f"{col}{r}", f"=SUMPRODUCT(({cy_rng}=H{r})*{rng(f'{tag}_be_x')}*{rng(f'{tag}_unload')})"
                                   f"/SUMIFS({rng(f'{tag}_unload')},{cy_rng},H{r})", border=BOX, fmt=PX)
        _cell(ws, f"L{r}", f"=SUMIFS({rng('base_pnl')},{cy_rng},H{r})", border=BOX, fmt=MUSD)
        _cell(ws, f"M{r}", f"=SUMIFS({rng('worst_pnl')},{cy_rng},H{r})", border=BOX, fmt=MUSD)
        _cell(ws, f"N{r}", f"=AVERAGEIFS({rng('ttf_m')},{cy_rng},H{r})", border=BOX, fmt=N3)
        _cell(ws, f"O{r}", f"=SUMIFS({rng('ins')},{cy_rng},H{r})", border=BOX, fmt=MUSD)
    rt = 20 + len(cys)
    _cell(ws, f"H{rt}", "Total / flat", F_BOLD, fill=ORANGE, border=BOX)
    _cell(ws, f"I{rt}", f"=SUM(I20:I{rt - 1})", F_BOLD, ORANGE, "0", BOX)
    _cell(ws, f"J{rt}", "=I8", F_BOLD, ORANGE, PX, BOX)
    _cell(ws, f"K{rt}", "=J8", F_BOLD, ORANGE, PX, BOX)
    _cell(ws, f"L{rt}", f"=SUM(L20:L{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"M{rt}", f"=SUM(M20:M{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"N{rt}", f"=AVERAGE({rng('ttf_m')})", F_BOLD, ORANGE, N3, BOX)
    _cell(ws, f"O{rt}", f"=SUM(O20:O{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)

    # Selected cargo, template P&L block
    s0 = 27
    _cell(ws, f"H{s0}", "SELECTED CARGO (template P&L block)", F_HEAD, fill=NAVY)
    for col in "IJK":
        ws[f"{col}{s0}"].fill = NAVY
    _cell(ws, f"H{s0 + 1}", "Cargo # (1-32)")
    _cell(ws, f"I{s0 + 1}", 1, F_BOLD, YELLOW, "0", BOX)
    _name(wb, "sel", f"Main!$I${s0 + 1}")
    dv2 = DataValidation(type="whole", operator="between", formula1="1", formula2=str(n))
    ws.add_data_validation(dv2)
    dv2.add(f"I{s0 + 1}")
    _cell(ws, f"J{s0 + 1}", f"=INDEX({rng('label')},sel)", F_BOLD)
    _cell(ws, f"K{s0 + 1}", f"=INDEX({rng('cy')},sel)", F_BOLD)
    for col, h in zip("IJKL", ["USGC → NWE (fair FOB)", "=\"USGC → \"&base_port", "=\"USGC → \"&worst_port", "unit"]):
        _cell(ws, f"{col}{s0 + 2}", h, F_WHITE, fill=GREEN, border=BOX, align="center")

    def pick(key):
        return f"INDEX({rng(key)},sel)"

    blk = [
        ("Load Qty", "=qty", "=qty", "=qty", "TBtu", N3),
        ("Load date (Sabine)", f"={pick('load')}", f"={pick('load')}", f"={pick('load')}", "", DATE),
        ("Freight (load month)", f"={pick('charter')}", f"={pick('charter')}", f"={pick('charter')}", "USD/d", "#,##0"),
        ("Purchase Price (fair FOB)", f"={pick('fair_fob')}", f"={pick('fair_fob')}", f"={pick('fair_fob')}", "$/MMBtu", PX),
        ("Price month", f"={pick('nwe_month')}", f"={pick('month_m')}", f"={pick('month_m')}", "", MONTH),
        ("Index Price (TTF)", f"={pick('ttf_nwe')}", f"={pick('ttf_m')}", f"={pick('ttf_m')}", "$/MMBtu", PX),
        ("Premium (+)/discount (-)", f"={pick('nwe_disc')}", "=-offer_x", "=-offer_x", "$/MMBtu", PX),
        ("Selling Price", "=I{a}+I{b}", "=J{a}+J{b}", "=K{a}+K{b}", "$/MMBtu", PX),
        ("Finance Costs (-)", "=0", "=-J{s}*pay_days/365*fin_rate", "=-K{s}*pay_days/365*fin_rate", "$/MMBtu", PX),
        ("Unload Qty", f"={pick('nwe_unload')}", f"={pick('base_unload')}", f"={pick('worst_unload')}", "TBtu", N3),
        ("Total Charter Period", f"={pick('nwe_rt')}", f"={pick('base_rt')}", f"={pick('worst_rt')}", "days", N2),
        ("Charter cost", f"={pick('nwe_charter')}", f"={pick('base_charter')}", f"={pick('worst_charter')}", "M$", MUSD),
        ("Fuel (FO) cost", f"={pick('nwe_fuel')}", f"={pick('base_fuel')}", f"={pick('worst_fuel')}", "M$", MUSD),
        ("Port + EUA + straits", f"={pick('nwe_ports')}", f"={pick('base_ports')}", f"={pick('worst_ports')}", "M$", MUSD),
        ("Insurance to BOTAS", "=0", f"={pick('ins')}", f"={pick('ins')}", "M$", MUSD),
        ("Freight Cost (total)", "=SUM(I{c}:I{d})", "=SUM(J{c}:J{d})", "=SUM(K{c}:K{d})", "M$", MUSD),
        ("Revenue net of finance", "=(I{s}+I{f})*I{u}", "=(J{s}+J{f})*J{u}", "=(K{s}+K{f})*K{u}", "M$", MUSD),
        ("Purchase cost", "=I{p}*I{q}", "=J{p}*J{q}", "=K{p}*K{q}", "M$", MUSD),
        ("Margin (P&L)", "=I{rv}-I{pc}-I{fc}", "=J{rv}-J{pc}-J{fc}", "=K{rv}-K{pc}-K{fc}", "M$", MUSD),
        ("Breakeven x", "", f"={pick('base_be_x')}", f"={pick('worst_be_x')}", "$/MMBtu", PX),
    ]
    base = s0 + 3
    idx = {label: base + i for i, (label, *_) in enumerate(blk)}
    refs = dict(a=idx["Index Price (TTF)"], b=idx["Premium (+)/discount (-)"], c=idx["Charter cost"],
                d=idx["Insurance to BOTAS"], s=idx["Selling Price"], u=idx["Unload Qty"], f=idx["Finance Costs (-)"],
                p=idx["Purchase Price (fair FOB)"], q=idx["Load Qty"], rv=idx["Revenue net of finance"],
                pc=idx["Purchase cost"], fc=idx["Freight Cost (total)"])
    for label, fi, fj, fk, unit, fmt in blk:
        r = idx[label]
        hot = label in ("Margin (P&L)", "Breakeven x")
        _cell(ws, f"H{r}", label, F_BOLD if hot else F_BASE, fill=ORANGE if hot else None, border=BOX)
        for col, f in zip("IJK", (fi, fj, fk)):
            _cell(ws, f"{col}{r}", f.format(**refs) if f else None, F_BOLD if hot else F_BASE,
                  fill=ORANGE if hot else None, fmt=fmt, border=BOX)
        _cell(ws, f"L{r}", unit)
    _cell(ws, f"H{base + len(blk)}", "NWE margin is 0 by construction: the cargo is bought at its NWE netback.", F_NOTE)

    # ---------------- Cargoes ----------------
    wc = wb.create_sheet("Cargoes")
    wc.sheet_view.showGridLines = False
    _cell(wc, "A1", "P&L PER CARGO - BOTAS MT DES Türkiye (every column is a formula on Main / MarketData)", F_TITLE)
    _cell(wc, "A2", "Fair FOB = (DES NWE x NWE unload - NWE charter - fuel - ports - EUA) / load qty.  "
                    "Breakeven DES TR = (fair FOB x load qty + TR charter + fuel + ports capped + straits + insurance) / TR unload.  "
                    "x = TTF(M) - DES.", F_NOTE)
    groups = [("A", "S", "SCHEDULE & MARKET", NAVY), ("T", "Z", "USGC → NWE (fair FOB)", GREEN),
              ("AA", "AJ", "USGC → TÜRKIYE BASE PORT", NAVY), ("AK", "AT", "USGC → TÜRKIYE WORST PORT", GREEN),
              ("AU", "AW", "INSURANCE TO BOTAS", NAVY)]
    from openpyxl.utils import get_column_letter as gl
    for a, b, title, fill in groups:
        wc.merge_cells(f"{a}4:{b}4")
        _cell(wc, f"{a}4", title, F_WHITE, fill=fill, align="center")
    for key, col, head, fmt, f in CARGO_COLS:
        _cell(wc, f"{col}5", head, F_WHITE, fill=GREEN, border=BOX, align="wrap")
        wc.column_dimensions[col].width = 11
    wc.column_dimensions["C"].width = 10
    wc.row_dimensions[5].height = 36
    for i, w in enumerate(sched):
        r = FIRST + i
        static = {"n": i + 1, "cy": w["cy"], "label": w["label"], "start": w["start"].to_pydatetime(),
                  "end": w["end"].to_pydatetime()}
        for key, col, head, fmt, f in CARGO_COLS:
            hot = key in ("fair_fob", "base_be_x", "worst_be_x", "base_pnl", "worst_pnl")
            v = static[key] if key in static else f.format(r=r)
            _cell(wc, f"{col}{r}", v, F_BOLD if hot else F_BASE, fill=ORANGE if hot else None, fmt=fmt, border=BOX)
    for key in ("base_pnl", "worst_pnl"):
        wc.conditional_formatting.add(f"{COL[key]}{FIRST}:{COL[key]}{last}",
                                      CellIsRule(operator="lessThan", formula=["0"], font=Font(color="C00000", bold=True)))
    wc.conditional_formatting.add(f"AJ{FIRST}:AJ{last}",
                                  CellIsRule(operator="equal", formula=['"OUT"'], fill=PatternFill("solid", fgColor="FFC7CE")))

    # ---------------- MarketData ----------------
    wm = wb.create_sheet("MarketData")
    wm.sheet_view.showGridLines = False
    _cell(wm, "A1", "MARKET DATA", F_TITLE)
    _cell(wm, "A2", f"TTF: {meta['ttf']}", F_NOTE)
    _cell(wm, "A3", f"NWE: {meta['nwe']}.  Freight: {meta['freight']}; from {min(yearly)} = Main FREIGHT yearly average "
                    f"x Spark30FFA Cal-{sy % 100} monthly shape (formula).", F_NOTE)
    _cell(wm, "A4", "Values are pasted (refresh by re-running build.py); yellow = you may overwrite.", F_NOTE)
    heads = ["Month", "TTF $/MMBtu", "TTF ticker", "NWE disc vs TTF", "NWE source", "Charter $/d", "Charter source"]
    for j, h in enumerate(heads):
        _cell(wm, f"{gl(j + 1)}5", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    for i, (m, row) in enumerate(market.iterrows()):
        r = 6 + i
        _cell(wm, f"A{r}", m.to_pydatetime(), F_BOLD, fmt=MONTH, border=BOX)
        _cell(wm, f"B{r}", float(row["ttf"]), fill=YELLOW, fmt=N3, border=BOX)
        _cell(wm, f"C{r}", row["ttf_ticker"], border=BOX)
        _cell(wm, f"D{r}", float(row["nwe"]), fill=YELLOW, fmt=N3, border=BOX)
        _cell(wm, f"E{r}", row["nwe_source"], border=BOX)
        if m.year in yearly:
            _cell(wm, f"F{r}", f"=INDEX(frt_avg,MATCH(YEAR(A{r}),frt_year,0))*INDEX(frt_shape,MONTH(A{r}))",
                  fmt="#,##0", border=BOX)
        else:
            _cell(wm, f"F{r}", float(row["freight"]), fill=YELLOW, fmt="#,##0", border=BOX)
        _cell(wm, f"G{r}", row["freight_source"], border=BOX)
    mlast = 6 + len(market) - 1
    for name, col in (("mkt_month", "A"), ("mkt_ttf", "B"), ("mkt_nwe", "D"), ("mkt_charter", "F")):
        _name(wb, name, f"MarketData!${col}$6:${col}${mlast}")
    for col, w in zip("ABCDEFG", (9, 11, 10, 12, 28, 11, 26)):
        wm.column_dimensions[col].width = w

    # ---------------- Notes ----------------
    wn = wb.create_sheet("Notes")
    wn.column_dimensions["A"].width = 150
    notes = [
        ("METHOD", True),
        ("Supply is bought at the fair FOB Sabine = the cargo's netback from a DES NWE sale at Gate (TTF + Platts NWE "
         "discount of the Gate arrival month), trader 02-Dec-26.", False),
        ("The BOTAS price that leaves us indifferent is that FOB plus the Türkiye voyage: charter (load month), fuel, "
         "Sabine + Türkiye port charges (capped), straits, over the Türkiye unload quantity. x = TTF(Month M) - that price.", False),
        ("Month M = month of the first day of the delivery window (termsheet). Our TTF is the ICE Endex TTF USD/MMBtu "
         "settlement (TMR); BOTAS's TTF is the EUR/MWh front-month average x ECB EURUSD, so the FX/averaging basis is not modelled.", False),
        ("Same load date for both legs: load = assumed Türkiye arrival - sea days to the base port; NWE arrival = load + Gate sea days.", False),
        ("Boil-off, charter, fuel and port days follow the FOB US workbook (desk 23-Nov-26 / 01-Dec-26).", False),
        ("Finance: BOTAS sale price x payment days/365 x financing rate, per MMBtu sold (Main, COSTS); the breakeven DES price is grossed up by 1/(1 - days/365 x rate). No discounting, no separate credit charge for BOTAS's open credit; no rounding of CP to 2 dp.", False),
        ("Insurance to BOTAS (trader, 09-Dec-26): amount x cost p.a. x years from signing to the last cargo's arrival "
         "(Main, INSURANCE TO BOTAS), spread evenly over the cargoes and added to each cargo's cost, so it is in the "
         "breakeven x, the x for target margin and the P&L. Signing date is a DEFAULT until confirmed.", False),
        ("", False),
        ("ASSUMPTIONS TO CONFIRM (Marti, 02-Dec-26)", True),
        ("M1  Arrival = window start + 7 days (8th / 23rd). Moves the load month and so the charter rate on some cargoes.", False),
        ("M2  Port charges escalate at 2.5%/yr from 2027 (LT template inflation as CPI proxy); the Türkiye port charges are "
         "then capped at 0.35 M$ flat, not escalated (trader, 07-Dec-26).", False),
        ("M3  Dortyol distance 6,730 nm from Sabine is my estimate (Gibraltar - Iskenderun); its charges are taken at the cap.", False),
        ("M4  Etki and Egegaz FSRUs are at Aliaga, so they share the Aliaga row (6,355 nm, 0.27 M$).", False),
        ("M5  Gate EUA 0.35 M$ per cargo in 2027, escalated with the port inflation (2.5%/yr) from then on (trader, 02-Dec-26).", False),
        ("M6  Long-dated curves: Platts NWE strips to 2029, then -0.50 flat (desk); freight Spark30FFA to Dec-28, "
         "then the yearly averages on Main (default 84,000 $/d owned vessel) x the Spark30FFA Cal-28 monthly shape "
         "(trader, 07-Dec-26); TTF Bloomberg settlements for every month.", False),
        ("M7  Dardanelles transit for Marmara Ereglisi = 0 (open question T1).", False),
        ("", False),
        ("TERMS NOT PRICED", True),
        ("Volume tolerance +/-5% and the seller's nomination of unload qty 30 days ahead; BOTAS port switch is costed "
         "only as the worst-port column, not as an option value; Russian-origin restriction (US supply complies).", False),
    ]
    for i, (text, bold) in enumerate(notes):
        _cell(wn, f"A{i + 1}", text, F_BOLD if bold else F_BASE)
    wb.active = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_insurance(ws, wb, r0, ins, arr_rng, un_rng, inp_row):
    """Main block: insurance to BOTAS, amount x rate x years signing -> last cargo, spread over the cargoes."""
    _cell(ws, f"B{r0}", "INSURANCE TO BOTAS", F_HEAD, fill=NAVY)
    for col in "CDEF":
        ws[f"{col}{r0}"].fill = NAVY
    inp_row(r0 + 1, "Insurance amount", ins["amount_musd"], "M$", "ins_amt", "#,##0", "trader 09-Dec-26")
    inp_row(r0 + 2, "Insurance cost", ins["rate_pa"], "p.a.", "ins_rate", "0.00%", "trader 09-Dec-26")
    inp_row(r0 + 3, "Deal signing date", pd.Timestamp(ins["signing_date"]).to_pydatetime(), "", "ins_sign", DATE,
            "DEFAULT: type the signing date")
    rows = [("Last cargo arrival", f"=MAX({arr_rng})", "", None, DATE, "insured until the last cargo"),
            ("Insured period", f"=(C{r0 + 4}-ins_sign)/365", "years", None, N2, None),
            ("Total insurance cost", f"=ins_amt*ins_rate*C{r0 + 5}", "M$", None, MUSD, "no discounting"),
            ("Insurance per cargo", f"=C{r0 + 6}/COUNT({arr_rng})", "M$", "ins_cargo", MUSD,
             "spread evenly; added to every cargo's cost"),
            ("Insurance, avg $/MMBtu (base port)", f"=ins_cargo/AVERAGE({un_rng})", "$/MMBtu", None, PX, None)]
    for i, (label, f, unit, name, fmt, note) in enumerate(rows):
        inp_row(r0 + 4 + i, label, f, unit, name, fmt, note, fill=ORANGE if name else None)


def excel_values(path: Path) -> pd.DataFrame:
    """Recalculate in Excel, save (so cached values exist), and read the Cargoes table back."""
    import xlwings as xw
    app = xw.App(visible=False, add_book=False)
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.CalculateFull()
        book.save()
        ws = book.sheets["Cargoes"]
        n = int(ws.range("A6").expand("down").count)
        data = ws.range(f"A6:{CARGO_COLS[-1][1]}{5 + n}").value
        main = book.sheets["Main"].range("I8:J15").value
        book.close()
    finally:
        app.quit()
    cols = [k for k, *_ in CARGO_COLS]
    frame = pd.DataFrame(data, columns=cols).set_index("n")
    frame.index = frame.index.astype(int)
    frame.attrs["main"] = main
    return frame


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-excel", action="store_true")
    ap.add_argument("--market-csv", type=Path, help="reuse a market CSV saved by a previous run")
    a = ap.parse_args(argv)
    inp = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    valuation = date.today()
    if a.market_csv:
        market, meta = load_market_csv(a.market_csv)
    else:
        market, meta = pull_market(inp["market"]["months"]["first"], inp["market"]["months"]["last"])
    mk = inp["market"]
    market = shape_freight(market, mk["freight_yearly_avg_usd_day"], freight_shape(market, mk["freight_shape_year"]))
    stem = f"BOTAS_MT_DES_Turkey_{valuation:%Y-%m-%d}"
    out = OUT_DIR / f"{stem}.xlsx"
    v = 1
    while out.exists():                 # never overwrite an earlier version (it may be open in Excel)
        v += 1
        out = OUT_DIR / f"{stem}_v{v}.xlsx"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    market.reset_index().to_csv(OUT_DIR / f"{stem}_market.csv", index=False)
    (OUT_DIR / f"{stem}_market.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8")

    base, worst = inp["termsheet"]["base_port"], inp["worst_port"]
    probe = model(inp, market, meta["fuel"], 0.0, base, worst)
    flat_be = (probe["base_be_x"] * probe["base_unload"]).sum() / probe["base_unload"].sum()
    offer_x = inp["costs"]["offer_x"]
    if offer_x is None:
        offer_x = math.floor(flat_be * 20) / 20     # rounded down to 0.05: a price at or above breakeven
    py = model(inp, market, round(meta["fuel"], 2), offer_x, base, worst)

    write_workbook(out, inp, market, meta, offer_x, valuation)
    print(f"\nWorkbook: {out}")

    if not a.no_excel:
        xl = excel_values(out)
        worst_diff = 0.0
        for key in ("fair_fob", "base_be_x", "worst_be_x", "base_pnl", "worst_pnl", "base_unload", "ins"):
            d = (xl[key].astype(float) - py[key]).abs().max()
            worst_diff = max(worst_diff, d)
            print(f"  Excel vs Python {key:12s} max |diff| = {d:.2e}")
        print("  CHECK", "OK" if worst_diff < 1e-6 else "FAILED")

    w = py["base_unload"]
    print(f"\nOffer x in the workbook: {offer_x:.2f}")
    print(f"Flat breakeven x  base {base}: {(py['base_be_x'] * w).sum() / w.sum():.3f}   "
          f"worst {worst}: {(py['worst_be_x'] * py['worst_unload']).sum() / py['worst_unload'].sum():.3f}")
    print(f"P&L at offer x    base: {py['base_pnl'].sum():.2f} M$   worst: {py['worst_pnl'].sum():.2f} M$")
    print(f"Insurance to BOTAS: {py['ins'].iloc[0]:.4f} M$/cargo, {py['ins'].sum():.2f} M$ total, "
          f"{(py['ins'] / py['base_unload']).mean():.4f} $/MMBtu (base)")
    show = py[["cy", "label", "ttf_m", "des_nwe", "charter", "fair_fob", "base_unload", "base_be_price", "base_be_x",
               "worst_be_x", "base_pnl"]]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(show.to_string())
        print(py.groupby("cy").apply(lambda g: pd.Series({
            "be_x_base": (g.base_be_x * g.base_unload).sum() / g.base_unload.sum(),
            "be_x_worst": (g.worst_be_x * g.worst_unload).sum() / g.worst_unload.sum(),
            "pnl_base": g.base_pnl.sum()}), include_groups=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
