"""Build the Brent calendar-spread trading & risk workbook (successor of DFT_CrudeSpreadv19.xlsm).

    python build_model.py              # pull Bloomberg, rebuild, keep Trades + Settings, recalc in Excel
    python build_model.py --offline    # rebuild from data_cache/ (no Bloomberg)
    python build_model.py --no-recalc  # skip the Excel recalculation step

The workbook is all formulas (no VBA). Prices are static settlements written here; live
marks come from Bloomberg BDP formulas inside the workbook and fall back to the settle.
See README.md (and the README sheet) for the method and the daily workflow.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.axis import DateAxis
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as CL
from openpyxl.workbook.defined_name import DefinedName
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pull_data  # noqa: E402

OUTPUT = HERE / "DFT_CrudeSpread_2026.xlsx"
N_TRADE_ROWS = 500
CHART_DAYS = 260
FONT = "Arial"

# ---------------------------------------------------------------- styles
F_BASE = Font(name=FONT, size=10)
F_BOLD = Font(name=FONT, size=10, bold=True)
F_HDR = Font(name=FONT, size=10, bold=True, color="FFFFFF")
F_TITLE = Font(name=FONT, size=14, bold=True, color="1F3864")
F_SUB = Font(name=FONT, size=11, bold=True, color="1F3864")
F_INPUT = Font(name=FONT, size=10, color="0000FF")
F_LINK = Font(name=FONT, size=10, color="008000")
F_NOTE = Font(name=FONT, size=9, italic=True, color="595959")
FILL_HDR = PatternFill("solid", fgColor="1F3864")
FILL_SEC = PatternFill("solid", fgColor="D9E1F2")
FILL_INPUT = PatternFill("solid", fgColor="FFF2CC")
FILL_KEY = PatternFill("solid", fgColor="FFFF00")
FILL_RED = PatternFill("solid", fgColor="F8CBAD")
FILL_GREEN = PatternFill("solid", fgColor="C6EFCE")
FILL_AMBER = PatternFill("solid", fgColor="FFE699")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

NF_PX = '#,##0.00;[Red]-#,##0.00;"-"'
NF_SPR = '0.00;[Red]-0.00;0.00'
NF_USD = '#,##0;[Red](#,##0);"-"'
NF_BBL = '#,##0;[Red]-#,##0;"-"'
NF_PCT = '0.0%'
NF_DATE = 'dd-mmm-yy'
NF_Z = '0.00;[Red]-0.00'


def put(ws, ref, value, font=F_BASE, nf=None, fill=None, align=None, border=False):
    c = ws[ref]
    c.value = value
    c.font = font
    if nf:
        c.number_format = nf
    if fill:
        c.fill = fill
    if align:
        c.alignment = align
    if border:
        c.border = BOX
    return c


def header_row(ws, row, col0, labels, widths=None):
    for j, lab in enumerate(labels):
        c = ws.cell(row, col0 + j, lab)
        c.font, c.fill, c.border = F_HDR, FILL_HDR, BOX
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if widths:
        for j, w in enumerate(widths):
            ws.column_dimensions[CL(col0 + j)].width = w


def name(wb, nm, ref):
    wb.defined_names[nm] = DefinedName(nm, attr_text=ref)


# ---------------------------------------------------------------- carry-over of user inputs
SETTINGS = [  # (name, label, default, unit, note, kind)   kind: in = user input, f = formula
    ("§", "General", None, None, None, None),
    ("AsOf", "As-of date (last settlement in Prices)", "=MAX(PxDates)", "date",
     "Formula. The date of the last settlement row; all history statistics end here.", "f"),
    ("MarkSource", "Mark positions at", "Live", "Live / Settle",
     "Live = Bloomberg BDP mid (falls back to settle when no feed). Settle = last official settlement.", "in"),
    ("LotSize", "Contract size", 1000, "bbl/lot", "ICE Brent futures: 1 lot = 1,000 bbl.", "in"),
    ("FeePerLot", "Fees per lot per leg", 2.0, "USD/lot",
     "PLACEHOLDER - replace with your all-in exchange + clearing + brokerage rate. A spread pays it on both legs.", "in"),
    ("FeePerTicket", "Fixed fee per ticket", 0.0, "USD/ticket",
     "Optional fixed charge per trade line (v19 used 19.02 per ticket plus 0.012 USD/bbl).", "in"),
    ("EURUSD_Live", "EURUSD live (Bloomberg)", '=IFERROR(BDP("EURUSD Curncy","PX_LAST"),"n/a")', "USD per EUR",
     "Bloomberg BDP; shows n/a without the Bloomberg Excel add-in.", "f"),
    ("EURUSD_Fallback", "EURUSD fallback", None, "USD per EUR",
     "Written by the build script from Bloomberg (EURUSD Curncy PX_LAST at pull time). Used when there is no live feed.", "in"),
    ("EURUSD", "EURUSD used", "=IF(ISNUMBER(EURUSD_Live),EURUSD_Live,EURUSD_Fallback)", "USD per EUR",
     "Formula: live if available, else fallback.", "f"),
    ("§", "Spread signal (mean-reversion bands)", None, None, None, None),
    ("EMA_Days", "EMA window (centre line)", 60, "business days",
     "v19 used 90. Exponential moving average of the spread level, alpha = 2/(N+1).", "in"),
    ("Band_Days", "Band window (level st.dev.)", 60, "business days",
     "Rolling st.dev. of the spread LEVEL in $/bbl; bands = EMA +/- K x st.dev. (Bollinger-style).", "in"),
    ("Band_K1", "Inner band K1", 1.0, "st.dev.", "z beyond +/-K1 = 'rich' / 'cheap' (watch).", "in"),
    ("Band_K2", "Outer band K2", 2.0, "st.dev.", "z beyond +/-K2 = 'RICH - sell' / 'CHEAP - buy' signal.", "in"),
    ("Pctl_Days", "Percentile look-back", 250, "business days", "Where today's spread sits within this window (0% = lowest).", "in"),
    ("§", "Volatility and VaR", None, None, None, None),
    ("EWMA_Lambda", "EWMA decay factor (lambda)", 0.94, "", "RiskMetrics daily value, as in the v19 manual.", "in"),
    ("Vol_Days", "EWMA window", 90, "business days", "Number of daily changes used by the EWMA (weights beyond are cut).", "in"),
    ("VaR_Days", "Historical-simulation window", 250, "business days", f"Max {{maxvar}} (history in the workbook).", "in"),
    ("Conf_1", "Confidence level 1", 0.99, "", "", "in"),
    ("Conf_2", "Confidence level 2", 0.95, "", "", "in"),
    ("Horizon_Long", "Long VaR horizon", 10, "business days", "Scaled from 1-day by square root of time.", "in"),
    ("§", "Trade management", None, None, None, None),
    ("TP_Mult", "Take-profit trigger", 3.0, "x daily sigma",
     "Open P&L per bbl >= TP_Mult x EWMA daily sigma of that instrument -> 'TAKE PROFIT'. (v19: 'volatility factor' 5.)", "in"),
    ("SL_Mult", "Stop-loss review trigger", 3.0, "x daily sigma", "Open loss per bbl >= SL_Mult x daily sigma -> 'STOP-LOSS REVIEW'.", "in"),
    ("Expiry_Warn", "Expiry warning", 10, "business days", "Open positions whose front contract expires within this -> flagged.", "in"),
    ("§", "Stress scenarios", None, None, None, None),
    ("Flat_Shock", "Flat price shock", 10.0, "USD/bbl", "Whole curve moves up / down by this amount.", "in"),
    ("Tilt_Shock", "Curve tilt shock (front month)", 5.0, "USD/bbl",
     "Front month moves by this, fading linearly to 0 at Tilt_Months. + = backwardation steepens.", "in"),
    ("Tilt_Months", "Curve tilt length", 12, "contracts", "", "in"),
]


def read_existing_inputs(path: Path) -> tuple[dict, list[list]]:
    """Settings input values and Trades input rows from an existing workbook, if any."""
    if not path.exists():
        return {}, []
    wb = load_workbook(path, data_only=False)
    settings = {}
    if "Settings" in wb.sheetnames:
        ws = wb["Settings"]
        for r in range(1, ws.max_row + 1):
            nm = ws.cell(r, 6).value  # hidden name tag in column F
            if nm and ws.cell(r, 7).value == "in":
                settings[nm] = ws.cell(r, 3).value
    trades = []
    if "Trades" in wb.sheetnames:
        ws = wb["Trades"]
        for r in range(6, ws.max_row + 1):
            row = [ws.cell(r, c).value for c in range(1, 11)]
            if any(v not in (None, "") for v in row[1:9]):
                trades.append(row)
    return settings, trades


def example_trades(prices: pd.DataFrame) -> list[list]:
    """Four illustrative trades at historical settlements, so every block shows numbers."""
    def px(d, c):
        d = pd.Timestamp(d)
        return round(float(prices.loc[prices.index[prices.index <= d][-1], c]), 2)

    c = prices.columns
    f0, f1 = c[0], c[1]
    z1 = next(x for x in c if x.startswith("DEC"))
    z2 = next(x for x in c if x.startswith("DEC") and x != z1)
    a = c[2]
    return [
        ["Y", pd.Timestamp("2026-11-20"), "Spread", f0, f1, "Buy", 25, round(px("2026-11-20", f0) - px("2026-11-20", f1), 2),
         "DEMO1", "EXAMPLE - delete. Long front spread at that day's settlement"],
        ["Y", pd.Timestamp("2026-12-01"), "Spread", z1, z2, "Sell", 10, round(px("2026-12-01", z1) - px("2026-12-01", z2), 2),
         "DEMO2", "EXAMPLE - delete. Short Dec/Dec at settlement"],
        ["Y", pd.Timestamp("2026-12-03"), "Flat", a, None, "Buy", 5, px("2026-12-03", a), "DEMO3",
         "EXAMPLE - delete. Outright buy"],
        ["Y", pd.Timestamp("2026-12-08"), "Flat", a, None, "Sell", 5, px("2026-12-08", a), "DEMO3",
         "EXAMPLE - delete. Closes DEMO3 -> realized"],
    ]


# ---------------------------------------------------------------- build
def build(data: dict, settings_in: dict, trades_in: list[list], out: Path) -> Path:
    prices: pd.DataFrame = data["prices"]
    contracts: pd.DataFrame = data["contracts"].set_index("label")
    generic: pd.DataFrame = data["generic"]
    meta = data["meta"]

    labels = list(prices.columns)
    n_act = int(contracts.loc[labels, "active"].sum())
    NC = len(labels)
    n = len(prices)
    R0 = 6
    RL = R0 + n - 1
    LC = CL(1 + NC)                      # last contract column on Prices / Changes
    pair_cols = n_act - 1

    wb = Workbook()
    wb.remove(wb.active)
    ws_readme = wb.create_sheet("README")
    ws_dash = wb.create_sheet("Dashboard")
    ws_tr = wb.create_sheet("Trades")
    ws_ch = wb.create_sheet("Spread Chart")
    ws_risk = wb.create_sheet("Risk")
    ws_set = wb.create_sheet("Settings")
    ws_px = wb.create_sheet("Prices")
    ws_chg = wb.create_sheet("Changes")
    ws_spr = wb.create_sheet("Spreads")
    ws_hist = wb.create_sheet("History")
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False

    # ------------------------------------------------ names for ranges
    name(wb, "PxDates", f"Prices!$A${R0}:$A${RL}")
    name(wb, "PxData", f"Prices!$B${R0}:${LC}${RL}")
    name(wb, "Contracts", f"Prices!$B$1:${LC}$1")
    name(wb, "ChgData", f"Changes!$B${R0}:${LC}${RL}")
    WCOL = CL(NC + 3)                    # EWMA weight column on Changes
    PCOL = CL(NC + 4)                    # portfolio P&L column on Changes
    name(wb, "Wts", f"Changes!${WCOL}${R0}:${WCOL}${RL}")
    name(wb, "PnLHist", f"Changes!${PCOL}${R0}:${PCOL}${RL}")
    name(wb, "N_Rows", f"Settings!$C$3")

    # ------------------------------------------------ Settings
    ws = ws_set
    put(ws, "B1", "Settings - model parameters", F_TITLE)
    put(ws, "B2", "Blue text on yellow = input you can change. Black = formula. Names in column F are used by formulas.", F_NOTE)
    put(ws, "B3", "Rows of settlement history", F_BASE)
    put(ws, "C3", "=COUNT(PxDates)", F_BASE, "0")
    r = 4
    for nm, lab, default, unit, note, kind in SETTINGS:
        if nm == "§":
            r += 1
            put(ws, f"B{r}", lab, F_SUB, fill=FILL_SEC)
            for col in "CDE":
                ws[f"{col}{r}"].fill = FILL_SEC
            r += 1
            continue
        val = default
        if nm == "EURUSD_Fallback":
            val = round(meta["eurusd"], 4)
        if kind == "in" and nm in settings_in and settings_in[nm] not in (None, "") and nm != "EURUSD_Fallback":
            val = settings_in[nm]
        if nm == "VaR_Days":
            note = note.replace("{maxvar}", str(n - 1))
        put(ws, f"B{r}", lab, F_BASE, border=True)
        c = put(ws, f"C{r}", val, F_INPUT if kind == "in" else F_BASE, border=True,
                fill=FILL_INPUT if kind == "in" else None, align=Alignment(horizontal="right"))
        if nm in ("Conf_1", "Conf_2"):
            c.number_format = NF_PCT
        elif nm == "AsOf":
            c.number_format = NF_DATE
        elif nm.startswith("EURUSD"):
            c.number_format = "0.0000"
        put(ws, f"D{r}", unit, F_NOTE)
        put(ws, f"E{r}", note, F_NOTE)
        put(ws, f"F{r}", nm, Font(name=FONT, size=8, color="A6A6A6"))
        put(ws, f"G{r}", kind, Font(name=FONT, size=8, color="FFFFFF"))
        name(wb, nm, f"Settings!$C${r}")
        if nm == "MarkSource":
            dv = DataValidation(type="list", formula1='"Live,Settle"', allow_blank=False)
            ws.add_data_validation(dv)
            dv.add(f"C{r}")
        r += 1
    r += 1
    put(ws, f"B{r}", "Data source", F_SUB)
    put(ws, f"B{r+1}", f"{meta['source']}. Settlements to {meta['settle_end']}, pulled {meta['pulled_at']}.", F_NOTE)
    for col, w in zip("ABCDEFG", (2, 40, 14, 16, 100, 14, 4)):
        ws.column_dimensions[col].width = w

    # ------------------------------------------------ Prices
    ws = ws_px
    put(ws, "A1", "Contract", F_BOLD)
    put(ws, "A2", "Bloomberg ticker", F_BOLD)
    put(ws, "A3", "Last trade date", F_BOLD)
    put(ws, "A4", "Bus. days to expiry", F_BOLD)
    put(ws, "A5", "Curve index", F_BOLD)
    for j, lab in enumerate(labels):
        col = CL(2 + j)
        put(ws, f"{col}1", lab, F_HDR, fill=FILL_HDR, align=Alignment(horizontal="center"))
        put(ws, f"{col}2", contracts.loc[lab, "ticker"], F_BASE)
        lt = contracts.loc[lab, "last_trade"]
        put(ws, f"{col}3", None if pd.isna(lt) else lt.to_pydatetime(), F_BASE, NF_DATE)
        put(ws, f"{col}4", f"=IF(ISNUMBER({col}3),MAX(0,NETWORKDAYS(AsOf,{col}3)-1),0)", F_BASE, "0")
        put(ws, f"{col}5", j + 1, F_BASE, "0")
        ws.column_dimensions[col].width = 9.5
    ws.column_dimensions["A"].width = 18
    for i, (d, row) in enumerate(prices.iterrows()):
        rr = R0 + i
        ws.cell(rr, 1, d.to_pydatetime()).number_format = NF_DATE
        for j, v in enumerate(row.values):
            if pd.notna(v):
                ws.cell(rr, 2 + j, float(v)).number_format = "0.00"
    put(ws, f"{CL(NC + 3)}1", "ICE Brent futures daily settlement (PX_SETTLE), USD/bbl. Static values written by build_model.py - "
        "rebuild to refresh. Do not insert columns: formulas address contracts by position.", F_NOTE)

    # ------------------------------------------------ Changes (daily $ changes, EWMA weights, portfolio P&L)
    ws = ws_chg
    put(ws, "A1", "Contract", F_BOLD)
    put(ws, "A4", "EWMA daily sigma", F_BOLD)
    put(ws, "A5", "Daily change, USD/bbl", F_NOTE)
    for j in range(NC):
        col = CL(2 + j)
        put(ws, f"{col}1", f"=Prices!{col}1", F_LINK, align=Alignment(horizontal="center"))
        put(ws, f"{col}4", f"=SQRT(SUMPRODUCT(Wts,{col}{R0}:{col}{RL},{col}{R0}:{col}{RL})/SUM(Wts))", F_BASE, "0.000")
        ws.column_dimensions[col].width = 8.5
        put(ws, f"{col}{R0}", 0, F_BASE, "0.00")
        for rr in range(R0 + 1, RL + 1):
            c = ws.cell(rr, 2 + j, f"=IF(AND(ISNUMBER(Prices!{col}{rr}),ISNUMBER(Prices!{col}{rr-1})),Prices!{col}{rr}-Prices!{col}{rr-1},0)")
            c.number_format = "0.00"
    ws.column_dimensions["A"].width = 18
    put(ws, f"{WCOL}5", "EWMA weight", F_BOLD)
    put(ws, f"{PCOL}5", "Portfolio P&L, USD", F_BOLD)
    put(ws, f"{WCOL}3", "Weight = lambda^(age) inside the EWMA window, 0 outside", F_NOTE)
    put(ws, f"{PCOL}3", "Today's positions x that day's price changes (historical simulation)", F_NOTE)
    for rr in range(R0, RL + 1):
        ws.cell(rr, 1, f"=Prices!A{rr}").number_format = NF_DATE
        ws.cell(rr, NC + 3, f"=IF(ROW()-{R0 - 1}>N_Rows-Vol_Days,EWMA_Lambda^(N_Rows-(ROW()-{R0 - 1})),0)").number_format = "0.0000"
        ws.cell(rr, NC + 4, f"=SUMPRODUCT(Risk!$C$8:${CL(2 + NC)}$8,B{rr}:{LC}{rr})").number_format = NF_USD
    ws.column_dimensions[WCOL].width = 12
    ws.column_dimensions[PCOL].width = 16

    # ------------------------------------------------ Spreads (consecutive calendar spreads, level + EMA)
    ws = ws_spr
    E0 = pair_cols + 3                   # first EMA column
    put(ws, "A1", "Spread", F_BOLD)
    put(ws, "A2", "Front", F_BOLD)
    put(ws, "A3", "Back", F_BOLD)
    put(ws, "A5", "Front - Back, USD/bbl", F_NOTE)
    put(ws, f"{CL(E0)}4", "EMA of the spread (alpha = 2/(EMA_Days+1))", F_NOTE)
    for k in range(pair_cols):
        cs, ce = CL(2 + k), CL(E0 + k)
        fc, bc = CL(2 + k), CL(3 + k)   # Prices columns of front / back
        for col in (cs, ce):
            put(ws, f"{col}1", f'=Prices!{fc}1&"/"&Prices!{bc}1', F_HDR, fill=FILL_HDR, align=Alignment(horizontal="center"))
            put(ws, f"{col}2", f"=Prices!{fc}1", F_LINK)
            put(ws, f"{col}3", f"=Prices!{bc}1", F_LINK)
            ws.column_dimensions[col].width = 12
        for rr in range(R0, RL + 1):
            ws.cell(rr, 2 + k, f"=Prices!{fc}{rr}-Prices!{bc}{rr}").number_format = "0.00"
            if rr == R0:
                ws.cell(rr, E0 + k, f"={cs}{rr}").number_format = "0.000"
            else:
                ws.cell(rr, E0 + k, f"={ce}{rr-1}+2/(EMA_Days+1)*({cs}{rr}-{ce}{rr-1})").number_format = "0.000"
    for rr in range(R0, RL + 1):
        ws.cell(rr, 1, f"=Prices!A{rr}").number_format = NF_DATE
    ws.column_dimensions["A"].width = 18

    # ------------------------------------------------ History (generic CO1..CO13 since 2010)
    ws = ws_hist
    gl = [f"M{i}" for i in range(1, 14)]
    header_row(ws, 1, 1, ["Date"] + gl + ["", "M1-M2", "M1-M7 (6m)", "M1-M13 (12m)"],
               [11] + [8] * 13 + [2, 10, 11, 12])
    put(ws, "T1", "Generic front-month ICE Brent settlements CO1..CO13 Comdty (rolled series): used only for the long-run "
        "regime percentiles of spread LEVELS on the Dashboard, never for changes (roll jumps).", F_NOTE)
    gh = generic.dropna(subset=["CO1 Comdty", "CO2 Comdty"])
    H0, HL = 2, 2 + len(gh) - 1
    for i, (d, row) in enumerate(gh.iterrows()):
        rr = H0 + i
        ws.cell(rr, 1, d.to_pydatetime()).number_format = NF_DATE
        for j, v in enumerate(row.values):
            if pd.notna(v):
                ws.cell(rr, 2 + j, float(v)).number_format = "0.00"
        ws.cell(rr, 16, f'=IF(AND(ISNUMBER(B{rr}),ISNUMBER(C{rr})),B{rr}-C{rr},"")').number_format = "0.00"
        ws.cell(rr, 17, f'=IF(AND(ISNUMBER(B{rr}),ISNUMBER(H{rr})),B{rr}-H{rr},"")').number_format = "0.00"
        ws.cell(rr, 18, f'=IF(AND(ISNUMBER(B{rr}),ISNUMBER(N{rr})),B{rr}-N{rr},"")').number_format = "0.00"

    # ------------------------------------------------ Trades
    ws = ws_tr
    T0, TL = 6, 6 + N_TRADE_ROWS - 1
    put(ws, "A1", "Trades blotter - one line per executed trade (outright or calendar spread)", F_TITLE)
    put(ws, "A2", "Fill the yellow columns A-J only. Spread price = Front minus Back (positive = backwardation). "
        "Buy spread = buy Front + sell Back. Any pair works (Feb/Mar, Dec/Dec, Feb/Dec strip...).", F_NOTE)
    put(ws, "A3", "Lines with Include = N are ignored everywhere. Lines marked EXAMPLE are illustrative: delete them before use. "
        "Close a position by entering the opposite trade with the SAME position code: when a code's net volume in an instrument is 0 its P&L becomes Realized.", F_NOTE)
    cols = ["Include\n(Y/N)", "Trade date", "Type\n(Flat/Spread)", "Contract /\nFront", "Back\n(spread only)", "Side\n(Buy/Sell)",
            "Lots", "Price\nUSD/bbl", "Position\ncode", "Comment",
            "Signed bbl", "Instrument", "Current mark\nUSD/bbl", "Gross MtM\nUSD", "Fees\nUSD", "Open bbl\n(code+instr.)",
            "Status", "Realized\nUSD", "Unrealized\nUSD", "Front leg\nbbl", "Back leg\ncontract", "Back leg\nbbl",
            "Long bbl", "Long\nnotional", "Short bbl", "Short\nnotional", "Input check", "Bus. days\nto expiry", "EWMA daily\nsigma"]
    widths = [8, 11, 9, 9, 9, 8, 7, 9, 10, 44, 10, 13, 11, 12, 9, 11, 10, 11, 11, 10, 9, 10, 9, 10, 9, 10, 13, 9, 9]
    header_row(ws, 5, 1, cols, widths)
    ws.row_dimensions[5].height = 42
    for j in range(10):
        ws.cell(4, 1 + j, "INPUT").font = Font(name=FONT, size=8, bold=True, color="0000FF")
    for j in range(10, len(cols)):
        ws.cell(4, 1 + j, "calc").font = Font(name=FONT, size=8, color="808080")
    DASH_C0 = 15                          # first data row of the Dashboard curve table
    DASH_CL = DASH_C0 + NC - 1
    dash_lab = f"Dashboard!$B${DASH_C0}:$B${DASH_CL}"
    dash_mark = f"Dashboard!$L${DASH_C0}:$L${DASH_CL}"
    rows = trades_in
    for i in range(N_TRADE_ROWS):
        r = T0 + i
        vals = rows[i] if i < len(rows) else [None] * 10
        for j in range(10):
            v = vals[j]
            if isinstance(v, pd.Timestamp):
                v = v.to_pydatetime()
            c = ws.cell(r, 1 + j, v)
            c.font, c.fill, c.border = F_INPUT, FILL_INPUT, BOX
        ws.cell(r, 2).number_format = NF_DATE
        ws.cell(r, 7).number_format = "#,##0"
        ws.cell(r, 8).number_format = "0.00"
        f = {
            "K": f'=IF(OR(G{r}="",F{r}=""),0,IF(F{r}="Buy",1,-1)*G{r}*LotSize)',
            "L": f'=IF(D{r}="","",IF(C{r}="Spread",D{r}&"/"&E{r},D{r}))',
            "M": f'=IF(L{r}="","",IFERROR(INDEX({dash_mark},MATCH(D{r},{dash_lab},0))'
                 f'-IF(C{r}="Spread",INDEX({dash_mark},MATCH(E{r},{dash_lab},0)),0),""))',
            "N": f'=IF(AND(A{r}="Y",ISNUMBER(M{r}),ISNUMBER(H{r})),K{r}*(M{r}-H{r}),0)',
            "O": f'=IF(AND(A{r}="Y",L{r}<>""),G{r}*FeePerLot*IF(C{r}="Spread",2,1)+FeePerTicket,0)',
            "P": f'=IF(L{r}="","",SUMIFS($K${T0}:$K${TL},$L${T0}:$L${TL},L{r},$I${T0}:$I${TL},I{r},$A${T0}:$A${TL},"Y"))',
            "Q": f'=IF(L{r}="","",IF(A{r}<>"Y","excluded",IF(P{r}=0,"Realized","Open")))',
            "R": f'=IF(Q{r}="Realized",N{r},0)',
            "S": f'=IF(Q{r}="Open",N{r},0)',
            "T": f'=IF(AND(A{r}="Y",L{r}<>""),K{r},0)',
            "U": f'=IF(AND(C{r}="Spread",E{r}<>""),E{r},"")',
            "V": f'=IF(AND(A{r}="Y",C{r}="Spread"),-K{r},0)',
            "W": f'=IF(A{r}="Y",MAX(K{r},0),0)',
            "X": f'=IF(ISNUMBER(H{r}),W{r}*H{r},0)',
            "Y": f'=IF(A{r}="Y",MIN(K{r},0),0)',
            "Z": f'=IF(ISNUMBER(H{r}),Y{r}*H{r},0)',
            "AA": f'=IF(L{r}="","",IF(OR(B{r}="",G{r}="",H{r}="",I{r}="",ISNA(MATCH(D{r},Contracts,0)),'
                  f'AND(C{r}="Spread",ISNA(MATCH(E{r},Contracts,0))),AND(C{r}<>"Spread",C{r}<>"Flat"),'
                  f'AND(F{r}<>"Buy",F{r}<>"Sell")),"CHECK INPUTS","OK"))',
            "AB": f'=IF(L{r}="","",IFERROR(INDEX(Prices!$B$4:${LC}$4,MATCH(D{r},Contracts,0)),""))',
            "AC": f'=IF(L{r}="","",IFERROR(SQRT(SUMPRODUCT(Wts,(INDEX(ChgData,0,MATCH(D{r},Contracts,0))'
                  f'-IF(C{r}="Spread",INDEX(ChgData,0,MATCH(E{r},Contracts,0)),0))^2)/SUM(Wts)),""))',
        }
        nfs = {"K": NF_BBL, "M": "0.00", "N": NF_USD, "O": NF_USD, "P": NF_BBL, "R": NF_USD, "S": NF_USD, "T": NF_BBL,
               "V": NF_BBL, "W": NF_BBL, "X": NF_USD, "Y": NF_BBL, "Z": NF_USD, "AB": "0", "AC": "0.000"}
        for col, formula in f.items():
            c = ws[f"{col}{r}"]
            c.value = formula
            c.font = F_BASE
            if col in nfs:
                c.number_format = nfs[col]
    for col, lst in (("A", '"Y,N"'), ("C", '"Flat,Spread"'), ("F", '"Buy,Sell"')):
        dv = DataValidation(type="list", formula1=lst, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}{T0}:{col}{TL}")
    dv = DataValidation(type="list", formula1="=Contracts", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"D{T0}:E{TL}")
    ws.conditional_formatting.add(f"AA{T0}:AA{TL}", CellIsRule(operator="equal", formula=['"CHECK INPUTS"'], fill=FILL_RED))
    ws.conditional_formatting.add(f"Q{T0}:Q{TL}", CellIsRule(operator="equal", formula=['"Open"'], fill=FILL_AMBER))
    ws.conditional_formatting.add(f"AB{T0}:AB{TL}", FormulaRule(
        formula=[f'AND(Q{T0}="Open",ISNUMBER(AB{T0}),AB{T0}<=Expiry_Warn)'], fill=FILL_RED))

    TR = lambda col: f"Trades!${col}${T0}:${col}${TL}"  # noqa: E731

    # ------------------------------------------------ Risk
    ws = ws_risk
    put(ws, "B1", "Risk - positions, VaR, expected shortfall and stress (USD)", F_TITLE)
    put(ws, "B2", "Positions are net bbl per contract month from all Included trades (a spread adds +bbl on the front and "
        "-bbl on the back). Long = +.", F_NOTE)
    put(ws, "B6", "Contract", F_BOLD)
    put(ws, "B7", "Curve index", F_BOLD)
    put(ws, "B8", "Net position, bbl", F_BOLD)
    put(ws, "B9", "Net position, lots", F_BOLD)
    put(ws, "B10", "EWMA daily sigma, USD/bbl", F_BOLD)
    put(ws, "B11", "Stand-alone VaR 1d @Conf_1", F_BOLD)
    put(ws, "B12", "Flat +shock P&L", F_BOLD)
    put(ws, "B13", "Tilt shock, USD/bbl", F_BOLD)
    put(ws, "B14", "Tilt +shock P&L", F_BOLD)
    ws.column_dimensions["A"].width = 2
    ws.column_dimensions["B"].width = 44
    for j in range(NC):
        col, pc = CL(3 + j), CL(2 + j)
        put(ws, f"{col}6", f"=Prices!{pc}1", F_HDR, fill=FILL_HDR, align=Alignment(horizontal="center"))
        put(ws, f"{col}7", f"=Prices!{pc}5", F_BASE, "0")
        put(ws, f"{col}8", f'=SUMIFS({TR("T")},{TR("D")},{col}6)+SUMIFS({TR("V")},{TR("U")},{col}6)', F_BASE, NF_BBL)
        put(ws, f"{col}9", f"={col}8/LotSize", F_BASE, '#,##0.0;[Red]-#,##0.0;"-"')
        put(ws, f"{col}10", f"=Changes!{pc}4", F_LINK, "0.000")
        put(ws, f"{col}11", f"=NORMSINV(Conf_1)*ABS({col}8)*{col}10", F_BASE, NF_USD)
        put(ws, f"{col}12", f"={col}8*Flat_Shock", F_BASE, NF_USD)
        put(ws, f"{col}13", f"=IF(Prices!{pc}4>0,Tilt_Shock*MAX(0,(Tilt_Months-{col}7)/(Tilt_Months-1)),0)", F_BASE, "0.00")
        put(ws, f"{col}14", f"={col}8*{col}13", F_BASE, NF_USD)
        ws.column_dimensions[col].width = 10
    LRC = CL(2 + NC)
    win = f"INDEX(PnLHist,N_Rows-VaR_Days+1):INDEX(PnLHist,N_Rows)"
    put(ws, "B17", "Value at Risk and Expected Shortfall", F_SUB)
    header_row(ws, 18, 2, ["Measure (loss shown positive)", '="1 day "&TEXT(Conf_1,"0%")', '="1 day "&TEXT(Conf_2,"0%")',
                           '=Horizon_Long&" days "&TEXT(Conf_1,"0%")', '=Horizon_Long&" days "&TEXT(Conf_2,"0%")'])
    for col in "CDEF":
        ws.column_dimensions[col].width = 13
    meas = [
        ("Historical-simulation VaR", lambda conf, h: f"=-PERCENTILE({win},1-{conf})*SQRT({h})"),
        ("Historical Expected Shortfall", lambda conf, h:
            f'=IFERROR(-AVERAGEIF({win},"<="&PERCENTILE({win},1-{conf}))*SQRT({h}),0)'),
        ("Parametric VaR (EWMA, portfolio)", lambda conf, h:
            f"=NORMSINV({conf})*SQRT(SUMPRODUCT(Wts,PnLHist,PnLHist)/SUM(Wts))*SQRT({h})"),
        ("Sum of stand-alone VaR (no diversification)", lambda conf, h:
            f"=NORMSINV({conf})*SUMPRODUCT(ABS($C$8:${LRC}$8),$C$10:${LRC}$10)*SQRT({h})"),
    ]
    for i, (lab, fn) in enumerate(meas):
        rr = 20 + i
        put(ws, f"B{rr}", lab, F_BASE, border=True)
        for j, (conf, h) in enumerate((("Conf_1", 1), ("Conf_2", 1), ("Conf_1", "Horizon_Long"), ("Conf_2", "Horizon_Long"))):
            put(ws, f"{CL(3 + j)}{rr}", fn(conf, h), F_BASE, NF_USD, border=True)
    put(ws, "B24", "Diversification effect (EWMA - sum)", F_BOLD, border=True)
    for j in range(4):
        col = CL(3 + j)
        put(ws, f"{col}24", f"={col}22-{col}23", F_BOLD, NF_USD, border=True)
    put(ws, "B25", "Same in EUR: divide by EURUSD on the Dashboard. Long horizon = 1-day x SQRT(Horizon_Long).", F_NOTE)
    put(ws, "B27", "Stress scenarios (P&L, USD)", F_SUB)
    header_row(ws, 28, 2, ["Scenario", "P&L USD", "P&L EUR", "Note"])
    stress = [
        ('="Flat price +"&Flat_Shock&" $/bbl"', f"=SUM($C$12:${LRC}$12)", "Whole curve up"),
        ('="Flat price -"&Flat_Shock&" $/bbl"', f"=-SUM($C$12:${LRC}$12)", "Whole curve down"),
        ('="Backwardation steepens (front +"&Tilt_Shock&")"', f"=SUM($C$14:${LRC}$14)",
         "Front +shock fading to 0 at Tilt_Months"),
        ('="Backwardation collapses (front -"&Tilt_Shock&")"', f"=-SUM($C$14:${LRC}$14)", "Mirror of the above"),
        ("Worst day in VaR window", f"=MIN({win})", '="on "&TEXT(INDEX(PxDates,MATCH(MIN(' + win + '),PnLHist,0)),"dd-mmm-yy")'),
    ]
    for i, (lab, f, note) in enumerate(stress):
        rr = 29 + i
        put(ws, f"B{rr}", lab, F_BASE, border=True)
        put(ws, f"C{rr}", f, F_BASE, NF_USD, border=True)
        put(ws, f"D{rr}", f"=C{rr}/EURUSD", F_BASE, NF_USD, border=True)
        put(ws, f"E{rr}", note, F_NOTE, border=True)
    put(ws, "B35", "Worst stress loss", F_BOLD, border=True)
    put(ws, "C35", "=MIN(C29:C33)", F_BOLD, NF_USD, border=True)
    ws.column_dimensions["E"].width = 14
    put(ws, "B37", "Method notes", F_SUB)
    notes = [
        "Historical simulation: today's net positions are revalued on each of the last VaR_Days daily settlement changes of the SAME "
        "contracts (no roll contamination). VaR = loss at the (1-confidence) percentile, ES = average loss beyond it.",
        "Parametric EWMA: sigma of the portfolio P&L series with RiskMetrics weights (lambda, window). Mathematically the same as the "
        "v19 correlation-matrix formula, but on signed positions and on daily $ changes rather than on unsigned volumes and price levels.",
        "Stand-alone VaR per contract ignores offsets; a calendar spread is mostly hedged, so the diversification effect is large and negative.",
    ]
    for i, t in enumerate(notes):
        put(ws, f"B{38 + i}", t, F_NOTE)

    # ------------------------------------------------ Dashboard
    ws = ws_dash
    put(ws, "B1", "Brent calendar spreads - live dashboard", F_TITLE)
    put(ws, "B2", '="Settlements to "&TEXT(AsOf,"dd-mmm-yyyy")&"   |   marks: "&MarkSource&"   |   EURUSD "&TEXT(EURUSD,"0.0000")',
        F_NOTE)
    def kv(lab_rng, val_rng, lab, f, font=F_BASE, nf=None, vfont=None):
        a, b = lab_rng.split(":")
        put(ws, a, lab, font, border=True)
        ws.merge_cells(lab_rng)
        va = val_rng.split(":")[0]
        put(ws, va, f, vfont or font, nf, border=True, align=Alignment(horizontal="right"))
        if ":" in val_rng:
            ws.merge_cells(val_rng)

    put(ws, "B4", "Status", F_SUB)
    stat = [("Marks", f'=IF(COUNT(H{DASH_C0}:H{DASH_CL})>0,"LIVE (Bloomberg)","SETTLE (no feed)")', None),
            ("Positions near expiry", f'=COUNTIF(N{DASH_C0}:N{DASH_CL},"ROLL / CLOSE")', "0"),
            ("Trade lines to check", f'=COUNTIF({TR("AA")},"CHECK INPUTS")', "0"),
            ("RICH/CHEAP signals", "=0", "0")]
    for i, (lab, f, nf) in enumerate(stat):
        kv(f"B{5 + i}:C{5 + i}", f"D{5 + i}:E{5 + i}", lab, f, F_BASE, nf, F_BOLD)

    put(ws, "F4", "P&L", F_SUB)
    put(ws, "H4", "USD", F_BOLD, align=Alignment(horizontal="right"))
    put(ws, "I4", "EUR", F_BOLD, align=Alignment(horizontal="right"))
    pl = [("Realized", f"=SUM({TR('R')})"), ("Unrealized", f"=SUM({TR('S')})"), ("Fees", f"=-SUM({TR('O')})"),
          ("Net P&L", "=SUM(H5:H7)")]
    for i, (lab, f) in enumerate(pl):
        rr = 5 + i
        bold = F_BOLD if lab == "Net P&L" else F_BASE
        kv(f"F{rr}:G{rr}", f"H{rr}", lab, f, bold, NF_USD)
        put(ws, f"I{rr}", f"=H{rr}/EURUSD", bold, NF_USD, border=True)

    put(ws, "K4", "Risk (USD, loss positive)", F_SUB)
    rk = [('="VaR 1d "&TEXT(Conf_1,"0%")&" hist. sim."', "=Risk!C20"),
          ('="VaR 1d "&TEXT(Conf_1,"0%")&" EWMA"', "=Risk!C22"),
          ('="VaR "&Horizon_Long&"d "&TEXT(Conf_1,"0%")&" hist. sim."', "=Risk!E20"),
          ('="ES 1d "&TEXT(Conf_1,"0%")', "=Risk!C21"),
          ("Worst stress scenario", "=Risk!C35")]
    for i, (lab, f) in enumerate(rk):
        kv(f"K{5 + i}:M{5 + i}", f"N{5 + i}", lab, f, F_BASE, NF_USD, F_LINK)

    put(ws, "R4", "Book", F_SUB)
    bk = [("Net flat delta, bbl", f"=SUM(Risk!$C$8:${LRC}$8)", NF_BBL),
          ("Gross legs, bbl", f"=SUMPRODUCT(ABS(Risk!$C$8:${LRC}$8))", NF_BBL),
          ("Open trade lines", f'=COUNTIF({TR("Q")},"Open")', "0"),
          ("Included trade lines", f'=COUNTIF({TR("A")},"Y")', "0")]
    for i, (lab, f, nf) in enumerate(bk):
        kv(f"R{5 + i}:T{5 + i}", f"U{5 + i}:V{5 + i}", lab, f, F_BASE, nf)

    # outright curve table
    put(ws, "B12", "Outright curve (USD/bbl)", F_SUB)
    put(ws, "R12", "Consecutive calendar spreads: Front - Back (USD/bbl, positive = backwardation)", F_SUB)
    curve_hdr = ["Contract", "Bloomberg ticker", "Last trade", "Bus. days\nleft", "Settle", "Chg d/d", "Bid (live)", "Ask (live)",
                 "Last (live)", "Live mid", "MARK", "Net bbl", "Expiry flag"]
    header_row(ws, 14, 2, curve_hdr, [9, 14, 10, 8, 9, 8, 9, 9, 9, 9, 9, 11, 13])
    ws.column_dimensions["A"].width = 2
    ws.row_dimensions[14].height = 44
    for i, lab in enumerate(labels):
        rr = DASH_C0 + i
        pc = CL(2 + i)
        put(ws, f"B{rr}", f"=Prices!{pc}1", F_LINK, border=True)
        put(ws, f"C{rr}", f"=Prices!{pc}2", F_LINK, border=True)
        put(ws, f"D{rr}", f"=Prices!{pc}3", F_LINK, NF_DATE, border=True)
        put(ws, f"E{rr}", f"=Prices!{pc}4", F_LINK, "0", border=True)
        put(ws, f"F{rr}", f"=INDEX(Prices!{pc}${R0}:{pc}${RL},N_Rows)", F_LINK, NF_PX, border=True)
        put(ws, f"G{rr}", f"=F{rr}-INDEX(Prices!{pc}${R0}:{pc}${RL},N_Rows-1)", F_BASE, NF_SPR, border=True)
        put(ws, f"H{rr}", f'=IFERROR(BDP(C{rr},"PX_BID"),"n/a")', F_BASE, NF_PX, border=True)
        put(ws, f"I{rr}", f'=IFERROR(BDP(C{rr},"PX_ASK"),"n/a")', F_BASE, NF_PX, border=True)
        put(ws, f"J{rr}", f'=IFERROR(BDP(C{rr},"PX_LAST"),"n/a")', F_BASE, NF_PX, border=True)
        put(ws, f"K{rr}", f'=IF(AND(ISNUMBER(H{rr}),ISNUMBER(I{rr})),(H{rr}+I{rr})/2,IF(ISNUMBER(J{rr}),J{rr},""))',
            F_BASE, NF_PX, border=True)
        put(ws, f"L{rr}", f'=IF(AND(MarkSource="Live",ISNUMBER(K{rr})),K{rr},F{rr})', F_BOLD, NF_PX, border=True)
        put(ws, f"M{rr}", f"=Risk!{CL(3 + i)}8", F_LINK, NF_BBL, border=True)
        put(ws, f"N{rr}", f'=IF(AND(M{rr}<>0,E{rr}<=Expiry_Warn),"ROLL / CLOSE","")', F_BOLD, border=True)
    # the expiry-flag column is N; the summary counts it
    ws.conditional_formatting.add(f"N{DASH_C0}:N{DASH_CL}", CellIsRule(operator="equal", formula=['"ROLL / CLOSE"'], fill=FILL_RED))
    ws.conditional_formatting.add(f"E{DASH_C0}:E{DASH_CL}", FormulaRule(formula=[f"E{DASH_C0}<=Expiry_Warn"], fill=FILL_AMBER))

    # consecutive spreads table
    s_hdr = ["Spread", "Settle", "Chg d/d", "MARK", "EMA", "Band\nst.dev.", "z-score", "Percentile\n(look-back)",
             "Daily sigma\n(EWMA)", "Signal", "Net bbl\n(this spread)", "Avg long\nprice", "Avg short\nprice", "MtM USD\n(open+closed)",
             "Open P&L\nUSD/bbl", "Action", "Expiry"]
    S0 = 18                              # column R
    header_row(ws, 14, S0, s_hdr, [13, 8, 8, 8, 8, 8, 8, 10, 10, 13, 11, 9, 9, 12, 9, 17, 13])
    sc = {h: CL(S0 + j) for j, h in enumerate(["pair", "settle", "chg", "mark", "ema", "sd", "z", "pct", "sig", "signal", "net",
                                              "avgl", "avgs", "mtm", "ppb", "action", "exp"])}
    for k in range(pair_cols):
        rr = DASH_C0 + k
        scol, ecol = CL(2 + k), CL(E0 + k)
        rng = f"Spreads!{scol}${R0}:{scol}${RL}"
        put(ws, f"{sc['pair']}{rr}", f"=Spreads!{scol}1", F_LINK, border=True)
        put(ws, f"{sc['settle']}{rr}", f"=INDEX({rng},N_Rows)", F_LINK, NF_SPR, border=True)
        put(ws, f"{sc['chg']}{rr}", f"={sc['settle']}{rr}-INDEX({rng},N_Rows-1)", F_BASE, NF_SPR, border=True)
        put(ws, f"{sc['mark']}{rr}", f"=L{rr}-L{rr + 1}", F_BOLD, NF_SPR, border=True)
        put(ws, f"{sc['ema']}{rr}", f"=INDEX(Spreads!{ecol}${R0}:{ecol}${RL},N_Rows)", F_LINK, NF_SPR, border=True)
        put(ws, f"{sc['sd']}{rr}", f"=STDEV(INDEX({rng},N_Rows-Band_Days+1):INDEX({rng},N_Rows))", F_BASE, "0.000", border=True)
        put(ws, f"{sc['z']}{rr}", f"=IF({sc['sd']}{rr}>0,({sc['mark']}{rr}-{sc['ema']}{rr})/{sc['sd']}{rr},0)", F_BOLD, NF_Z, border=True)
        put(ws, f"{sc['pct']}{rr}",
            f'=COUNTIF(INDEX({rng},N_Rows-Pctl_Days+1):INDEX({rng},N_Rows),"<"&{sc["mark"]}{rr})/Pctl_Days', F_BASE, NF_PCT,
            border=True)
        put(ws, f"{sc['sig']}{rr}",
            f"=SQRT(SUMPRODUCT(Wts,Changes!{scol}${R0}:{scol}${RL}-Changes!{CL(3 + k)}${R0}:{CL(3 + k)}${RL},"
            f"Changes!{scol}${R0}:{scol}${RL}-Changes!{CL(3 + k)}${R0}:{CL(3 + k)}${RL})/SUM(Wts))", F_BASE, "0.000", border=True)
        z = f"{sc['z']}{rr}"
        put(ws, f"{sc['signal']}{rr}",
            f'=IF({z}>=Band_K2,"RICH - sell",IF({z}<=-Band_K2,"CHEAP - buy",IF({z}>=Band_K1,"rich",IF({z}<=-Band_K1,"cheap",""))))',
            F_BOLD, border=True)
        key = f"{sc['pair']}{rr}"
        put(ws, f"{sc['net']}{rr}", f'=SUMIFS({TR("T")},{TR("L")},{key})', F_BASE, NF_BBL, border=True)
        put(ws, f"{sc['avgl']}{rr}", f'=IFERROR(SUMIFS({TR("X")},{TR("L")},{key})/SUMIFS({TR("W")},{TR("L")},{key}),"")',
            F_BASE, NF_SPR, border=True)
        put(ws, f"{sc['avgs']}{rr}", f'=IFERROR(SUMIFS({TR("Z")},{TR("L")},{key})/SUMIFS({TR("Y")},{TR("L")},{key}),"")',
            F_BASE, NF_SPR, border=True)
        put(ws, f"{sc['mtm']}{rr}", f'=SUMIFS({TR("N")},{TR("L")},{key})', F_BASE, NF_USD, border=True)
        net = f"{sc['net']}{rr}"
        put(ws, f"{sc['ppb']}{rr}", f'=IF({net}=0,"",SUMIFS({TR("S")},{TR("L")},{key})/ABS({net}))', F_BASE, NF_SPR, border=True)
        ppb, sig = f"{sc['ppb']}{rr}", f"{sc['sig']}{rr}"
        put(ws, f"{sc['action']}{rr}",
            f'=IF({net}=0,"",IF({ppb}>=TP_Mult*{sig},"TAKE PROFIT",IF({ppb}>0,"in profit",'
            f'IF({ppb}<=-SL_Mult*{sig},"STOP-LOSS REVIEW","losing"))))', F_BOLD, border=True)
        put(ws, f"{sc['exp']}{rr}", f'=IF(AND({net}<>0,E{rr}<=Expiry_Warn),"FRONT EXPIRES","")', F_BOLD, border=True)
    SP_L = DASH_C0 + pair_cols - 1
    ws["D8"].value = (f'=COUNTIF({sc["signal"]}{DASH_C0}:{sc["signal"]}{SP_L},"RICH*")'
                      f'+COUNTIF({sc["signal"]}{DASH_C0}:{sc["signal"]}{SP_L},"CHEAP*")')
    zr = f"{sc['z']}{DASH_C0}:{sc['z']}{SP_L}"
    ws.conditional_formatting.add(zr, ColorScaleRule(start_type="num", start_value=-3, start_color="63BE7B",
                                                     mid_type="num", mid_value=0, mid_color="FFFFFF",
                                                     end_type="num", end_value=3, end_color="F8696B"))
    sg = f"{sc['signal']}{DASH_C0}:{sc['signal']}{SP_L}"
    ws.conditional_formatting.add(sg, FormulaRule(formula=[f'LEFT({sc["signal"]}{DASH_C0},4)="RICH"'], fill=FILL_RED))
    ws.conditional_formatting.add(sg, FormulaRule(formula=[f'LEFT({sc["signal"]}{DASH_C0},5)="CHEAP"'], fill=FILL_GREEN))
    ac = f"{sc['action']}{DASH_C0}:{sc['action']}{SP_L}"
    ws.conditional_formatting.add(ac, CellIsRule(operator="equal", formula=['"TAKE PROFIT"'], fill=FILL_GREEN))
    ws.conditional_formatting.add(ac, CellIsRule(operator="equal", formula=['"STOP-LOSS REVIEW"'], fill=FILL_RED))
    ex = f"{sc['exp']}{DASH_C0}:{sc['exp']}{SP_L}"
    ws.conditional_formatting.add(ex, CellIsRule(operator="equal", formula=['"FRONT EXPIRES"'], fill=FILL_RED))

    # custom spreads (any pair) below the consecutive table
    CU0 = SP_L + 4
    put(ws, f"R{CU0 - 2}", "Custom spreads - pick any Front / Back (Dec/Dec, strips, quarterlies...)", F_SUB)
    cu_hdr = ["Front", "Back", "Settle", "Chg d/d", "MARK", "Look-back\nlow", "Look-back\nhigh", "Percentile\n(look-back)",
              "Daily sigma\n(EWMA)", "Net bbl\n(this spread)", "MtM USD\n(open+closed)", "Open P&L\nUSD/bbl", "Action"]
    header_row(ws, CU0 - 1, S0, cu_hdr)
    ws.row_dimensions[CU0 - 1].height = 44
    z_labels = [l for l in labels[:n_act] if l.startswith("DEC")]
    defaults = [(labels[0], z_labels[0]), (z_labels[0], z_labels[1]), (z_labels[1], z_labels[2] if len(z_labels) > 2 else ""),
                (labels[0], labels[3]), (labels[3], labels[6]), ("", "")]
    dv = DataValidation(type="list", formula1="=Contracts", allow_blank=True)
    ws.add_data_validation(dv)
    for i, (fr, bk_) in enumerate(defaults):
        rr = CU0 + i
        for col, v in ((CL(S0), fr), (CL(S0 + 1), bk_)):
            put(ws, f"{col}{rr}", v or None, F_INPUT, fill=FILL_INPUT, border=True)
            dv.add(f"{col}{rr}")
        F_, B_ = f"{CL(S0)}{rr}", f"{CL(S0 + 1)}{rr}"
        fi = f"MATCH({F_},Contracts,0)"
        bi = f"MATCH({B_},Contracts,0)"
        ok = f'AND({F_}<>"",{B_}<>"")'
        colF = f"INDEX(PxData,0,{fi})"
        colB = f"INDEX(PxData,0,{bi})"
        winF = f"INDEX(PxData,N_Rows-Pctl_Days+1,{fi}):INDEX(PxData,N_Rows,{fi})"
        winB = f"INDEX(PxData,N_Rows-Pctl_Days+1,{bi}):INDEX(PxData,N_Rows,{bi})"
        c = {h: f"{CL(S0 + 2 + j)}{rr}" for j, h in enumerate(["settle", "chg", "mark", "lo", "hi", "pct", "sig", "net", "mtm", "ppb", "act"])}
        key = f'{F_}&"/"&{B_}'
        put(ws, c["settle"], f'=IF({ok},IFERROR(INDEX(PxData,N_Rows,{fi})-INDEX(PxData,N_Rows,{bi}),""),"")', F_BASE, NF_SPR, border=True)
        put(ws, c["chg"], f'=IF({ok},IFERROR({c["settle"]}-(INDEX(PxData,N_Rows-1,{fi})-INDEX(PxData,N_Rows-1,{bi})),""),"")',
            F_BASE, NF_SPR, border=True)
        put(ws, c["mark"], f'=IF({ok},IFERROR(INDEX($L${DASH_C0}:$L${DASH_CL},{fi})-INDEX($L${DASH_C0}:$L${DASH_CL},{bi}),""),"")',
            F_BOLD, NF_SPR, border=True)
        ws[c["lo"]] = ArrayFormula(c["lo"], f'=IF({ok},IFERROR(MIN({winF}-{winB}),""),"")')
        ws[c["hi"]] = ArrayFormula(c["hi"], f'=IF({ok},IFERROR(MAX({winF}-{winB}),""),"")')
        for h in ("lo", "hi"):
            ws[c[h]].font, ws[c[h]].number_format, ws[c[h]].border = F_BASE, NF_SPR, BOX
        put(ws, c["pct"], f'=IF({ok},IFERROR(SUMPRODUCT(--(({winF})-({winB})<{c["mark"]}))/Pctl_Days,""),"")', F_BASE, NF_PCT, border=True)
        put(ws, c["sig"], f'=IF({ok},IFERROR(SQRT(SUMPRODUCT(Wts,(INDEX(ChgData,0,{fi})-INDEX(ChgData,0,{bi}))^2)/SUM(Wts)),""),"")',
            F_BASE, "0.000", border=True)
        put(ws, c["net"], f'=IF({ok},SUMIFS({TR("T")},{TR("L")},{key}),0)', F_BASE, NF_BBL, border=True)
        put(ws, c["mtm"], f'=IF({ok},SUMIFS({TR("N")},{TR("L")},{key}),0)', F_BASE, NF_USD, border=True)
        put(ws, c["ppb"], f'=IF({c["net"]}=0,"",SUMIFS({TR("S")},{TR("L")},{key})/ABS({c["net"]}))', F_BASE, NF_SPR, border=True)
        put(ws, c["act"], f'=IF({c["net"]}=0,"",IF({c["ppb"]}>=TP_Mult*{c["sig"]},"TAKE PROFIT",IF({c["ppb"]}>0,"in profit",'
            f'IF({c["ppb"]}<=-SL_Mult*{c["sig"]},"STOP-LOSS REVIEW","losing"))))', F_BOLD, border=True)
        ws.conditional_formatting.add(c["act"], CellIsRule(operator="equal", formula=['"TAKE PROFIT"'], fill=FILL_GREEN))
        ws.conditional_formatting.add(c["act"], CellIsRule(operator="equal", formula=['"STOP-LOSS REVIEW"'], fill=FILL_RED))

    # long-run regime of the front spreads (generic history)
    RG0 = DASH_CL + 4
    put(ws, f"B{RG0 - 1}", "Regime: where today's curve shape sits in the long run (generic CO1..CO13 settlements)", F_SUB)
    header_row(ws, RG0, 2, ["Spread", "Today\n(settle)", "Percentile\nsince start", "Average", "Min", "Max", "Last 1y\naverage",
                             "History\nfrom"])
    ws.row_dimensions[RG0].height = 30
    for i, (lab, col) in enumerate((("M1-M2", "P"), ("M1-M7", "Q"), ("M1-M13", "R"))):
        rr = RG0 + 1 + i
        rng = f"History!${col}${H0}:${col}${HL}"
        put(ws, f"B{rr}", lab, F_BASE, border=True)
        put(ws, f"C{rr}", f"=History!{col}{HL}", F_LINK, NF_SPR, border=True)
        put(ws, f"D{rr}", f'=COUNTIF({rng},"<"&C{rr})/COUNT({rng})', F_BOLD, NF_PCT, border=True)
        put(ws, f"E{rr}", f"=AVERAGE({rng})", F_BASE, NF_SPR, border=True)
        put(ws, f"F{rr}", f"=MIN({rng})", F_BASE, NF_SPR, border=True)
        put(ws, f"G{rr}", f"=MAX({rng})", F_BASE, NF_SPR, border=True)
        put(ws, f"H{rr}", f"=AVERAGE(History!{col}{max(H0, HL - 249)}:{col}{HL})", F_BASE, NF_SPR, border=True)
        put(ws, f"I{rr}", f"=History!A{H0}", F_LINK, NF_DATE, border=True)
    put(ws, f"B{RG0 + 5}", "Read: a percentile near 100% = backwardation unusually steep; mean-reversion trades against a trend "
        "this strong need tight risk limits. Min / Max include expiry-day prints (e.g. M1-M2 +14.38 on 31-Mar-2026).", F_NOTE)

    # legend
    LG = RG0 + 7
    put(ws, f"B{LG}", "Legend", F_SUB)
    leg = [(F_INPUT, FILL_INPUT, "Input (edit)"), (F_BASE, None, "Formula"), (F_LINK, None, "Link to another sheet"),
           (F_BOLD, FILL_RED, "Needs attention"), (F_BOLD, FILL_GREEN, "Favourable")]
    for i, (fnt, fill, txt) in enumerate(leg):
        put(ws, f"B{LG + 1 + i}", "123", fnt, fill=fill, border=True)
        put(ws, f"C{LG + 1 + i}", txt, F_NOTE)

    # ------------------------------------------------ Spread Chart
    ws = ws_ch
    put(ws, "B1", "Spread chart - any pair (or an outright)", F_TITLE)
    for rr, lab in ((3, "Front contract"), (4, "Back (blank = outright)"), (5, "Instrument")):
        put(ws, f"A{rr}", lab, F_BOLD)
        ws.merge_cells(f"A{rr}:B{rr}")
    put(ws, "C3", labels[0], F_INPUT, fill=FILL_INPUT, border=True)
    put(ws, "C4", labels[1], F_INPUT, fill=FILL_INPUT, border=True)
    dv = DataValidation(type="list", formula1="=Contracts", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add("C3:C4")
    put(ws, "J3", "=MATCH(C3,Contracts,0)", Font(name=FONT, size=8, color="A6A6A6"))
    put(ws, "J4", '=IF(C4="","",MATCH(C4,Contracts,0))', Font(name=FONT, size=8, color="A6A6A6"))
    put(ws, "I3", "col idx", Font(name=FONT, size=8, color="A6A6A6"))
    put(ws, "C5", '=IF(C4="",C3,C3&"/"&C4)', F_BOLD)
    ws.merge_cells("C5:D5")
    C0, CLR = 10, 10 + n - 1
    stats = [("Last settle", f"=B{CLR}", NF_SPR), ("EMA", f"=C{CLR}", NF_SPR), ("Band st.dev.", f"=D{CLR}", "0.000"),
             ("z-score", f"=K{CLR}", NF_Z)]
    for i, (lab, f, nf) in enumerate(stats):
        put(ws, f"E{3 + i}", lab, F_BOLD)
        ws.merge_cells(f"E{3 + i}:F{3 + i}")
        put(ws, f"G{3 + i}", f, F_BOLD, nf)
    put(ws, "B7", "Chart: last 260 business days. Lines: spread, EMA, +/-K1 and +/-K2 bands. Triangles: your trades in this "
        "instrument (up = buy, down = sell). Columns I-J use #N/A on purpose so Excel skips days without trades.", F_NOTE)
    header_row(ws, 9, 1, ["Date", "Spread", "EMA", "Band st.dev.", "+K1", "+K2", "-K1", "-K2", "Buys", "Sells", "z-score"],
               [13, 9, 9, 10, 9, 9, 9, 9, 9, 9, 9])
    for i in range(n):
        rr, pr = C0 + i, R0 + i
        prow = f"Prices!$B${pr}:${LC}${pr}"
        ws.cell(rr, 1, f"=Prices!A{pr}").number_format = NF_DATE
        ws.cell(rr, 2, f'=IFERROR(INDEX({prow},$J$3)-IF($C$4="",0,INDEX({prow},$J$4)),NA())').number_format = "0.00"
        if i == 0:
            ws.cell(rr, 3, f"=B{rr}")
        else:
            ws.cell(rr, 3, f"=IF(ISNUMBER(B{rr}),C{rr-1}+2/(EMA_Days+1)*(B{rr}-C{rr-1}),C{rr-1})")
        ws.cell(rr, 3).number_format = "0.00"
        ws.cell(rr, 4, f"=IF(ROWS($B${C0}:B{rr})>=Band_Days,STDEV(INDEX($B${C0}:B{rr},ROWS($B${C0}:B{rr})-Band_Days+1):B{rr}),\"\")"
                ).number_format = "0.000"
        ws.cell(rr, 5, f'=IF(ISNUMBER(D{rr}),C{rr}+Band_K1*D{rr},"")').number_format = "0.00"
        ws.cell(rr, 6, f'=IF(ISNUMBER(D{rr}),C{rr}+Band_K2*D{rr},"")').number_format = "0.00"
        ws.cell(rr, 7, f'=IF(ISNUMBER(D{rr}),C{rr}-Band_K1*D{rr},"")').number_format = "0.00"
        ws.cell(rr, 8, f'=IF(ISNUMBER(D{rr}),C{rr}-Band_K2*D{rr},"")').number_format = "0.00"
        for col, side in ((9, "Buy"), (10, "Sell")):
            ws.cell(rr, col, f'=IFERROR(AVERAGEIFS({TR("H")},{TR("L")},$C$5,{TR("B")},A{rr},{TR("F")},"{side}",{TR("A")},"Y"),NA())'
                    ).number_format = "0.00"
        ws.cell(rr, 11, f'=IFERROR((B{rr}-C{rr})/D{rr},"")').number_format = NF_Z
        for col in range(1, 12):
            ws.cell(rr, col).font = F_BASE

    cs = max(C0, CLR - CHART_DAYS + 1)
    ch = LineChart()
    ch.title = None
    ch.height, ch.width = 11, 26
    ch.y_axis.title = "USD/bbl"
    ch.y_axis.majorGridlines = None
    cats = Reference(ws, min_col=1, min_row=cs, max_row=CLR)
    styles = {2: ("1F3864", 22000, None), 3: ("C00000", 15000, None), 5: ("7F7F7F", 9000, "dash"), 6: ("7F7F7F", 9000, "sysDot"),
              7: ("7F7F7F", 9000, "dash"), 8: ("7F7F7F", 9000, "sysDot")}
    for col in (2, 3, 5, 6, 7, 8, 9, 10):
        ref = Reference(ws, min_col=col, min_row=cs - 1 if False else cs, max_row=CLR)
        ch.add_data(ref, titles_from_data=False)
    ch.set_categories(cats)
    names_ = ["Spread", "EMA", "+K1", "+K2", "-K1", "-K2", "Buy", "Sell"]
    from openpyxl.chart.series import SeriesLabel
    for s, nm_, col in zip(ch.series, names_, (2, 3, 5, 6, 7, 8, 9, 10)):
        s.tx = SeriesLabel(v=nm_)
        s.smooth = False
        if col in styles:
            color, wdt, dash = styles[col]
            s.graphicalProperties.line.solidFill = color
            s.graphicalProperties.line.width = wdt
            if dash:
                s.graphicalProperties.line.dashStyle = dash
            s.marker.symbol = "none"
        else:
            s.marker.symbol = "triangle"
            s.marker.size = 9
            clr = "00B050" if col == 9 else "FF0000"
            s.marker.graphicalProperties.solidFill = clr
            s.marker.graphicalProperties.line.solidFill = clr
            s.graphicalProperties.line.noFill = True
    ch.x_axis = DateAxis(crossAx=100)
    ch.x_axis.number_format = "mmm-yy"
    ch.x_axis.majorTimeUnit = "months"
    ch.x_axis.tickLblPos = "low"
    ch.y_axis.crossAx = 500
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.legend.position = "b"
    ch.legend.overlay = False
    ch.roundedCorners = False
    ws.add_chart(ch, "M3")

    # curve snapshot table + charts
    CV0 = 3
    put(ws, f"AD{CV0 - 1}", "Curve snapshots (settlement)", F_SUB)
    header_row(ws, CV0, 30, ["Contract", "Today", "1 week ago", "1 month ago", "3 months ago", "", "Spread", "Today",
                             "1 month ago"], [9, 9, 9, 10, 11, 2, 12, 9, 10])
    lags = (0, 5, 21, 63)
    for i in range(n_act):
        rr = CV0 + 1 + i
        pc = CL(2 + i)
        ws.cell(rr, 30, f"=Prices!{pc}1").font = F_LINK
        for j, lag in enumerate(lags):
            c = ws.cell(rr, 31 + j, f"=INDEX(Prices!{pc}${R0}:{pc}${RL},N_Rows-{lag})")
            c.number_format, c.font = "0.00", F_BASE
        if i < pair_cols:
            scol = CL(2 + i)
            ws.cell(rr, 36, f"=Spreads!{scol}1").font = F_LINK
            for j, lag in enumerate((0, 21)):
                c = ws.cell(rr, 37 + j, f"=INDEX(Spreads!{scol}${R0}:{scol}${RL},N_Rows-{lag})")
                c.number_format, c.font = "0.00", F_BASE
    for (col0, ncol, ttl, ytl, anchor, last) in ((31, 4, "Forward curve", "USD/bbl", "M27", CV0 + n_act),
                                                (37, 2, "Calendar spread curve (Front - Back)", "USD/bbl", "M50", CV0 + pair_cols)):
        lc = LineChart()
        lc.height, lc.width = 11, 26
        lc.title = ttl
        lc.y_axis.title = ytl
        lc.y_axis.majorGridlines = None
        for j in range(ncol):
            lc.add_data(Reference(ws, min_col=col0 + j, min_row=CV0, max_row=last), titles_from_data=True)
        lc.set_categories(Reference(ws, min_col=col0 - 1 if col0 == 31 else 36, min_row=CV0 + 1, max_row=last))
        palette = ["1F3864", "C00000", "7F7F7F", "BF9000"]
        for s, colr in zip(lc.series, palette):
            s.graphicalProperties.line.solidFill = colr
            s.graphicalProperties.line.width = 19000
            s.marker.symbol = "none"
            s.smooth = False
        lc.x_axis.delete = False
        lc.y_axis.delete = False
        lc.legend.position = "b"
        lc.legend.overlay = False
        lc.title.overlay = False
        lc.y_axis.title.overlay = False
        lc.roundedCorners = False
        lc.x_axis.tickLblPos = "low"
        if col0 == 31:
            lo = float(prices.iloc[-64:, :n_act].min().min())
            lc.y_axis.scaling.min = 5 * int(lo // 5) - 5
        ws.add_chart(lc, anchor)

    # ------------------------------------------------ README sheet
    write_readme_sheet(ws_readme, meta, n_act, labels)

    wb.calculation.fullCalcOnLoad = True
    for w in wb.worksheets:
        w.sheet_properties.tabColor = {"README": "1F3864", "Dashboard": "C00000", "Trades": "FFC000", "Spread Chart": "00B050",
                                       "Risk": "C00000", "Settings": "FFC000"}.get(w.title, "A6A6A6")
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def write_readme_sheet(ws, meta, n_act, labels):
    ws.column_dimensions["A"].width = 2
    ws.column_dimensions["B"].width = 150
    lines = [
        ("t", "Brent calendar-spread model - trading and risk (successor of DFT_CrudeSpreadv19.xlsm)"),
        ("n", f"Data: {meta['source']}. Settlements to {meta['settle_end']}, pulled {meta['pulled_at']}. "
              f"Curve: {labels[0]} to {labels[n_act - 1]} ({n_act} contracts)."),
        ("h", "What the model does"),
        ("p", "1. Marks a book of ICE Brent outrights and calendar spreads (any pair) live from Bloomberg, splitting P&L into realized / unrealized."),
        ("p", "2. For every consecutive spread it shows where the spread sits against its EMA and volatility bands (z-score, percentile) and gives a RICH / CHEAP signal."),
        ("p", "3. For every open position it compares the open P&L per bbl with the spread's daily volatility and says TAKE PROFIT / STOP-LOSS REVIEW."),
        ("p", "4. Measures risk on the whole book: historical-simulation VaR and Expected Shortfall, EWMA parametric VaR, diversification, stress scenarios."),
        ("h", "Sheets"),
        ("p", "Dashboard - the one screen to watch: P&L, VaR, outright curve with live prices, all consecutive spreads with signals and actions, custom spreads, long-run regime."),
        ("p", "Trades - the blotter. Fill the yellow columns A-J; everything else is calculated."),
        ("p", "Spread Chart - choose any Front / Back pair (or an outright): spread, EMA, bands and your trades over the last year; forward-curve and spread-curve snapshots."),
        ("p", "Risk - net position per contract month, VaR / ES table, stress scenarios."),
        ("p", "Settings - every parameter (yellow cells). Prices / Changes / Spreads / History - data and helper calculations; do not edit."),
        ("h", "Daily routine"),
        ("p", "1. Refresh settlements (once a day, after ICE settlement): close the workbook, then from BGN_LNG\\BrentSpreadModel run"),
        ("c", "   C:\\Marti\\python_tests_2\\env_local\\Scripts\\python.exe build_model.py"),
        ("p", "   It pulls Bloomberg, rebuilds the workbook with the new history and the rolled curve, and carries over your Trades and Settings. "
              "The previous file is kept as a dated backup in backups\\."),
        ("p", "2. Open the workbook in Excel with the Bloomberg add-in logged in: the Bid / Ask / Last columns fill and MARK uses the live mid "
              "(Settings > Mark positions at = Live). Without a feed everything marks at the last settlement and the Dashboard says so."),
        ("p", "3. Book trades on the Trades sheet as they happen. Read the Dashboard: Signal, Action and Expiry columns, VaR vs your limit."),
        ("h", "Entering trades"),
        ("p", "One line per execution. Type = Flat (outright) or Spread. Contract names as on the curve (FEB27, MAR27, ...) - use the drop-down."),
        ("p", "Spread price = Front minus Back, the market convention (Feb/Mar quoted +2.00 = Feb is 2 $ over Mar = backwardation). "
              "Buy spread = buy Front + sell Back: it profits when backwardation widens."),
        ("p", "Any pair is one line: a Feb/Dec strip spread, a Dec27/Dec28, a quarterly. No need to split it into monthly spreads (the v19 'Calcolatore Curve')."),
        ("p", "Lots are 1,000 bbl. Position code groups trades into a strategy; enter the closing trade with the same code - when a code's net "
              "volume in an instrument is zero its P&L moves to Realized."),
        ("p", "Set Include = N to keep a line for the record without counting it. The four EXAMPLE lines are illustrative: delete them."),
        ("h", "Reading the signals"),
        ("p", "z-score = (spread - EMA) / st.dev. of the spread level over Band_Days. RICH - sell when z >= K2, CHEAP - buy when z <= -K2; 'rich' / 'cheap' beyond K1."),
        ("p", "These are mean-reversion signals. They fail when the curve is trending, as in 2026 (Feb27/Mar27 ranged from -0.1 to +3.55 $/bbl over the last year; the generic M1-M2 hit +14 on the 31-Mar-2026 expiry squeeze): "
              "check the Regime block and the Spread Chart before acting on a signal."),
        ("p", "Action uses the open P&L per bbl against the instrument's EWMA daily sigma: TAKE PROFIT above TP_Mult x sigma, STOP-LOSS REVIEW below -SL_Mult x sigma."),
        ("p", "Expiry: ICE Brent expires on the last business day of the second month before delivery. An open line within Expiry_Warn business days is flagged ROLL / CLOSE."),
        ("h", "What changed versus v19 (and why)"),
        ("p", "Data: Reuters RData / PAW copy-paste replaced by Bloomberg (python build for settlements, BDP in the sheet for live prices). Curve rolled to today's contracts."),
        ("p", "Spread sign: v19 stored Back - Front and 'bought the curve' as short that number. Now Front - Back, buy = long front, as on ICE and broker screens."),
        ("p", "Volatility: v19 used a log 'yield' of the spread level, LN(S_t / S_t-1), with patches when the spread crossed zero. Spreads cross zero often "
              "(every front spread did in the last year), so the measure exploded. Now: EWMA of daily $/bbl changes - well defined at any level."),
        ("p", "VaR: v19 multiplied unsigned volumes by % vol x price and correlated spread LEVELS, so a long and a short in two months never offset. Now signed "
              "positions per contract, daily changes, plus historical simulation and ES (fat tails) and stress tests."),
        ("p", "Monte Carlo VBA macro removed: it simulated each spread independently as a lognormal (no correlation, no negative spreads). Historical simulation "
              "on the real joint moves replaces it; the workbook now has no macros (.xlsx)."),
        ("p", "One blotter instead of two report sheets with fixed 30-row blocks per month; one dynamic chart instead of ten 'Brent Spread-MMMYY' sheets; any pair supported."),
        ("p", "Take-profit rule: v19 compared $/bbl P&L with a unit-less yield sigma x 5. Now both sides in $/bbl."),
        ("p", "Fees: per lot per leg + per ticket, in Settings. The value shipped (2 USD/lot) is a PLACEHOLDER - set your own."),
        ("p", "Known v19 slips fixed: the Fixing formulas in the report sheets pointed at the wrong row (relative reference drift); manual Expiring dates now come from Bloomberg."),
        ("h", "Limits"),
        ("p", "Live spread = difference of the two legs' mids, not the exchange spread order book (usually tighter). VaR assumes today's positions are held over the horizon "
              "and scales 1-day to N-day by square root of time. History only covers the contracts on the curve; expired contracts referenced by trades are pulled too."),
        ("p", "Formulas address contracts by column position: do not insert or delete columns in Prices / Changes / Spreads / Risk. Rebuild instead."),
    ]
    r = 1
    for kind, txt in lines:
        f = {"t": F_TITLE, "h": F_SUB, "p": F_BASE, "n": F_NOTE, "c": Font(name="Consolas", size=10, color="0000FF")}[kind]
        if kind == "h":
            r += 1
        c = ws.cell(r, 2, txt)
        c.font = f
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if kind == "h":
            c.fill = FILL_SEC
        r += 1


# ---------------------------------------------------------------- recalc in Excel
def _excel_pids() -> set[int]:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-Process EXCEL -ErrorAction SilentlyContinue | ForEach-Object { $_.Id }"],
                         capture_output=True, text=True).stdout
    return {int(x) for x in out.split()}


def recalc_excel(path: Path, timeout_s: int = 300) -> bool:
    """Recalc + save in a private hidden Excel. On a hang (a modal prompt in the hidden instance),
    stop only the Excel process this call started; the openpyxl file stays valid and Excel
    recalculates it on open (fullCalcOnLoad)."""
    ps = HERE / "recalc_excel.ps1"
    before = _excel_pids()
    try:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), str(path)],
                       check=True, timeout=timeout_s)
        return True
    except subprocess.TimeoutExpired:
        for pid in _excel_pids() - before:
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        print(f"WARNING: Excel recalculation timed out after {timeout_s}s; the workbook is saved without cached "
              "values and will calculate when opened. Re-run with --offline to retry.")
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use data_cache/ instead of Bloomberg")
    ap.add_argument("--no-recalc", action="store_true", help="skip the Excel recalculation")
    ap.add_argument("--fresh", action="store_true", help="ignore the existing workbook's Trades/Settings (start with examples)")
    ap.add_argument("--out", type=Path, default=OUTPUT)
    a = ap.parse_args()

    settings_in, trades_in = ({}, []) if a.fresh else read_existing_inputs(a.out)
    extra = sorted({str(t[k]) for t in trades_in for k in (3, 4) if t[k]})
    if a.offline:
        data = pull_data.load_cache()
    else:
        data = pull_data.pull(extra_labels=extra)
    if not trades_in:
        trades_in = example_trades(data["prices"])
    if a.out.exists():
        bk = a.out.parent / "backups"
        bk.mkdir(exist_ok=True)
        shutil.copy2(a.out, bk / f"{a.out.stem}_{datetime.now():%Y%m%d_%H%M%S}{a.out.suffix}")
    out = build(data, settings_in, trades_in, a.out)
    print(f"built {out}  ({len(trades_in)} trade lines carried)")
    if not a.no_recalc:
        if recalc_excel(out):
            print("recalculated and saved in Excel")


if __name__ == "__main__":
    main()
