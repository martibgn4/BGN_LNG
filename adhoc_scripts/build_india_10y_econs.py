"""Extend India_4y_Brent_EconsModel.xlsm to the 10-year GEL deal (Jan-2028 to Dec-2037), intrinsic only.

Works on a copy (India_10y_Brent_EconsModel.xlsm) through a hidden Excel instance, so
the charts, external links and macros of the original survive.

Changes against the 4y model:
  * Market data (Z:AG) runs to Mar-2038. Past the last snapshot month (Dec-2032) every
    column repeats the same month of the previous year (flat year on year); CharterBGN
    keeps the model's +5%/yr escalation; EURUSD stays blank as in the snapshot.
  * Termsheet pricing for both the 3rd party and BGN legs: slope x ICE Brent, ICE Brent =
    mean of BRICE over the 3 months before delivery (snapshot Brent column is the front
    month during each month, i.e. BRICE), and no constant (Q7:Q9 = 0).
  * Alternative 2 volume: 2 cargoes per month for every month of 2028-2037.
  * Periods: 2028 (P8/S8) and 2029-2037 (P9/S9); row 7 is unused (pre-deal).
  * Solve: P8 -> 3rd party avg 0.20 M$/cargo in 2028, P9 -> 0.15 in 2029-2037,
    then S8/S9 -> BGN avg 0. PnL is linear in the slopes, so a two-point solve is exact;
    Excel GoalSeek then confirms.

    python BGN_LNG/adhoc_scripts/build_india_10y_econs.py
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import xlwings as xw

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "India_4y_Brent_EconsModel.xlsm"
OUTPUT = ROOT / "India_10y_Brent_EconsModel.xlsm"
OLD_SHEET, SHEET = "Egypt_Brent", "India_Brent"

MKT_FIRST, MKT_LAST_SNAP = 6, 74            # Apr-27 .. Dec-32 snapshot rows
MKT_LAST = 137                              # Mar-38
DT_FIRST, DT_LAST = 7, 126                  # Jan-28 .. Dec-37 data-table rows
P2029 = DT_FIRST + 12                       # first 2029 row
CARGOES_PER_MONTH = 2
TARGETS = {"2028": 0.20, "2029-2037": 0.15}
YEARS = list(range(2028, 2038))


def month(y, m):
    return datetime(y + (m - 1) // 12, (m - 1) % 12 + 1, 1)


def extend_market_data(sh):
    # Clear the two junk rows after the snapshot, then write Apr-27 + k months down to Mar-38.
    sh.range(f"Z{MKT_LAST_SNAP + 1}:AG{MKT_LAST}").clear_contents()
    for r in range(MKT_LAST_SNAP + 1, MKT_LAST + 1):
        k = r - MKT_FIRST
        sh.range(f"Z{r}").value = month(2027, 4 + k)
        for col in ("AA", "AB", "AC", "AD", "AE"):
            sh.range(f"{col}{r}").formula = f"={col}{r - 12}"
        sh.range(f"AF{r}").formula = f"=AF{r - 12}*1.05"
    sh.range(f"Z{MKT_LAST_SNAP + 1}:Z{MKT_LAST}").number_format = sh.range("Z74").number_format
    sh.range(f"AA{MKT_LAST_SNAP + 1}:AG{MKT_LAST}").font.italic = True   # flags extended rows
    # G50 (JKM-route charter) has a mixed $Z76 reference.
    for old, new in (("$Z$76", f"$Z${MKT_LAST}"), ("$Z76", f"$Z${MKT_LAST}"), ("$AG$76", f"$AG${MKT_LAST}")):
        sh.api.Cells.Replace(What=old, Replacement=new, LookAt=2)   # xlPart


def termsheet_pricing(sh):
    avg = ('=AVERAGEIFS($AC${f}:$AC${l},$Z${f}:$Z${l},">="&EDATE({d},-3),$Z${f}:$Z${l},"<"&{d})')
    sh.range("K23").formula = avg.format(f=MKT_FIRST, l=MKT_LAST, d="L21")
    sh.range("O23").formula = avg.format(f=MKT_FIRST, l=MKT_LAST, d="P21")
    sh.range("J23").value = "ICE Brent (3m avg BRICE)"
    sh.range("N23").value = "ICE Brent (3m avg BRICE)"
    sh.range("Q7:Q9").value = 0
    sh.range("N7").value = "pre-2028 (unused)"
    sh.range("N8").value = "2028"
    sh.range("N9").value = "2029-2037"


def rebuild_tables(sh):
    # Data tables must be cleared whole before their months can move.
    for rng in ("AJ7:AJ77", "AN7:AN77", "AT7:AT77"):
        sh.range(rng).clear_contents()
    sh.range("AH7:AI77").clear_contents()
    sh.range("AK7:AM77").clear_contents()
    sh.range("AO7:AP77").clear_contents()
    sh.range("AS7:AS77").clear_contents()
    sh.range("AP5").clear_contents()          # old cancellation column: options come later

    n = DT_LAST - DT_FIRST + 1
    months = [[month(2028, 1 + k)] for k in range(n)]
    for col in ("AI", "AM", "AS"):
        sh.range(f"{col}{DT_FIRST}").value = months
        sh.range(f"{col}{DT_FIRST}:{col}{DT_LAST}").number_format = "mmm-yy"
    for col in ("AH", "AL"):
        sh.range(f"{col}{DT_FIRST}:{col}{DT_LAST}").value = CARGOES_PER_MONTH
    d3 = sh.range("D3").api
    for col_m, col_v in (("AI", "AJ"), ("AM", "AN"), ("AS", "AT")):
        sh.range(f"{col_m}6:{col_v}{DT_LAST}").api.Table(ColumnInput=d3)

    # Period averages (what the solve targets) and labels.
    for avg_col, w, v in (("AK", "AH", "AJ"), ("AO", "AL", "AN")):
        for top, bot in ((DT_FIRST, P2029 - 1), (P2029, DT_LAST)):
            sh.range(f"{avg_col}{top}").formula = (
                f"=SUMPRODUCT({w}{top}:{w}{bot},{v}{top}:{v}{bot})/SUM({w}{top}:{w}{bot})")
    sh.range("AK6").value = "Period avg"
    sh.range("AO6").value = "Period avg"
    sh.range("AI4").value = "10y avg"
    sh.range("AM4").value = "10y avg"
    sh.range("AJ4").formula = f"=SUMPRODUCT(AH{DT_FIRST}:AH{DT_LAST},AJ{DT_FIRST}:AJ{DT_LAST})/SUM(AH{DT_FIRST}:AH{DT_LAST})"
    sh.range("AN4").formula = f"=SUMPRODUCT(AL{DT_FIRST}:AL{DT_LAST},AN{DT_FIRST}:AN{DT_LAST})/SUM(AL{DT_FIRST}:AL{DT_LAST})"
    sh.range("AT4").formula = f"=AVERAGE(AT{DT_FIRST}:AT{DT_LAST})"


def yearly_table(sh):
    sh.range("U7:W14").clear_contents()
    span = lambda c: f"${c}${DT_FIRST}:${c}${DT_LAST}"        # noqa: E731
    for i, y in enumerate(YEARS):
        r = 7 + i
        sh.range(f"U{r}").value = y
        sh.range(f"V{r}").formula = f"=SUMPRODUCT((YEAR({span('AI')})=U{r})*{span('AH')}*{span('AJ')})"
        sh.range(f"W{r}").formula = f"=SUMPRODUCT((YEAR({span('AM')})=U{r})*{span('AL')}*{span('AN')})"
    sh.range("U18").value = "SUM"
    sh.range("V18").formula = "=SUM(V7:V16)"
    sh.range("W18").formula = "=SUM(W7:W16)"
    sh.range("U19").value = "AVG X CARGO"
    sh.range("V19").formula = "=V18/T17"
    sh.range("W19").formula = "=W18/T17"
    sh.range("T17").formula = f"=SUM(AH{DT_FIRST}:AH{DT_LAST})"
    # Hedging IM cost: spread over the 10-year deal volume.
    sh.range("T30").formula = "=T28*T29*10"
    sh.range("T31").formula = f"=SUM(AL{DT_FIRST}:AL{DT_LAST})*3.6"
    sh.range("X6").value = "Target PnL/cargo M$ (3rd party)"
    sh.range("X8").value = TARGETS["2028"]
    sh.range("X9").value = TARGETS["2029-2037"]
    sh.range("S4").formula = (
        '="10Y PnL x cargo (M$) into India BGN: '
        '2028 at "&ROUND(T8,4)*100&"%Brent, '
        '2029-2037 at "&ROUND(T9,4)*100&"%Brent (ICE Brent 3m avg, no constant)"')


def fix_chart(sh):
    for ch in sh.charts:
        for i in range(1, ch.api[1].SeriesCollection().Count + 1):
            s = ch.api[1].SeriesCollection(i)
            s.Formula = s.Formula.replace("$66", f"${DT_LAST}")


def solve(sh, app):
    """Linear two-point solve, then GoalSeek to confirm."""
    def avg(cell):
        app.calculate()
        return sh.range(cell).value

    def linear(target_cell, slope_cell, goal):
        x0 = sh.range(slope_cell).value
        y0 = avg(target_cell)
        sh.range(slope_cell).value = x0 + 0.01
        y1 = avg(target_cell)
        x = x0 + 0.01 * (goal - y0) / (y1 - y0)
        sh.range(slope_cell).value = x
        sh.range(target_cell).api.GoalSeek(Goal=goal, ChangingCell=sh.range(slope_cell).api)
        return sh.range(slope_cell).value, avg(target_cell)

    out = {}
    out["P8"] = linear(f"AK{DT_FIRST}", "P8", TARGETS["2028"])
    out["P9"] = linear(f"AK{P2029}", "P9", TARGETS["2029-2037"])
    out["S8"] = linear(f"AO{DT_FIRST}", "S8", 0.0)
    out["S9"] = linear(f"AO{P2029}", "S9", 0.0)
    # P moves BGN's purchase price too: re-check the 3rd-party targets after S.
    out["check"] = (avg(f"AK{DT_FIRST}"), avg(f"AK{P2029}"), avg(f"AO{DT_FIRST}"), avg(f"AO{P2029}"))
    return out


def main():
    shutil.copyfile(SOURCE, OUTPUT)
    app = xw.App(visible=False, add_book=False)
    app.display_alerts = False
    try:
        wb = app.books[app.books.api.Open(str(OUTPUT), UpdateLinks=0).Name]
        app.api.Calculation = -4105                       # automatic, tables included
        sh = wb.sheets[OLD_SHEET]
        sh.name = SHEET
        rebuild_tables(sh)           # first: the old data tables block edits to their cells
        extend_market_data(sh)
        termsheet_pricing(sh)
        yearly_table(sh)
        fix_chart(sh)
        sh.range("D3").value = month(2028, 1)
        res = solve(sh, app)
        for k, v in res.items():
            print(k, v)
        print("GEL slopes T8/T9:", sh.range("T8").value, sh.range("T9").value)
        print("yearly:", sh.range("U7:W19").value)
        wb.save()
    finally:
        app.kill()
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
