"""Put the Platts long-term view into India_10y_Brent_EconsModel.xlsm (sheet India_Brent).

From FROM_YEAR the market table (Z:AG) takes LT_CURVES:
  * JKM (AA), TTF (AB): Platts annual x (SHAPE_YEAR month / SHAPE_YEAR average) of
    the same column, as live formulas on LT_CURVES.
  * Brent (AC): Platts annual, flat. AC is BRICE (front month during the month),
    so the termsheet 3-month average phases the view in over Q1 of FROM_YEAR.
Everything else (NWE diff, charter, CharterBGN escalation) is unchanged, and the
slopes P/S are left as they are. Prints the PnL per cargo before and after.

    python BGN_LNG/adhoc_scripts/apply_lt_curves_econs.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import xlwings as xw

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "India_10y_Brent_EconsModel.xlsm"
SHEET = "India_Brent"
FROM_YEAR, SHAPE_YEAR = 2031, 2028
MKT_FIRST, MKT_LAST = 6, 137
LT = "LT_CURVES"
LT_YEARS, LT_COL = "$D$7:$D$24", {"AA": "$F$7:$F$24", "AB": "$G$7:$G$24", "AC": "$E$7:$E$24"}   # JKM, TTF, Brent


def snapshot_pnl(sh, app):
    app.calculate()
    return {"3rd party 2028": sh.range("AK7").value, "3rd party 2029-37": sh.range("AK19").value,
            "BGN 2028": sh.range("AO7").value, "BGN 2029-37": sh.range("AO19").value,
            "GEL slopes": (sh.range("T8").value, sh.range("T9").value),
            "yearly 3rd/BGN M$": [(int(r[0]), round(r[1], 1), round(r[2], 1)) for r in sh.range("U7:W16").value]}


def main():
    shutil.copyfile(BOOK, BOOK.with_name(BOOK.stem + ".before_platts.xlsm"))
    app = xw.App(visible=False, add_book=False)
    app.display_alerts = False
    try:
        app.books.api.Open(str(BOOK), UpdateLinks=0)
        wb = app.books[BOOK.name]
        sh = wb.sheets[SHEET]
        before = snapshot_pnl(sh, app)
        z = f"$Z${MKT_FIRST}:$Z${MKT_LAST}"
        rows = [r for r in range(MKT_FIRST, MKT_LAST + 1) if sh.range(f"Z{r}").value.year >= FROM_YEAR]
        for r in rows:
            for col in ("AA", "AB"):
                rng = f"${col}${MKT_FIRST}:${col}${MKT_LAST}"
                shape_row = f"INDEX({rng},MATCH(DATE({SHAPE_YEAR},MONTH(Z{r}),1),{z},0))"
                shape_avg = f'AVERAGEIFS({rng},{z},">="&DATE({SHAPE_YEAR},1,1),{z},"<"&DATE({SHAPE_YEAR + 1},1,1))'
                sh.range(f"{col}{r}").formula = (
                    f"=INDEX({LT}!{LT_COL[col]},MATCH(YEAR(Z{r}),{LT}!{LT_YEARS},0))*{shape_row}/{shape_avg}")
            sh.range(f"AC{r}").formula = f"=INDEX({LT}!{LT_COL['AC']},MATCH(YEAR(Z{r}),{LT}!{LT_YEARS},0))"
        cells = sh.range(f"AA{rows[0]}:AC{rows[-1]}")
        cells.color = (226, 239, 218)                      # green: Platts LT
        cells.font.italic = False
        sh.range("AA1").value =f"Green: Platts LT ({LT}) from {FROM_YEAR}, JKM/TTF x {SHAPE_YEAR} monthly shape, Brent flat"
        after = snapshot_pnl(sh, app)
        for k in before:
            print(f"{k}:\n  before {before[k]}\n  after  {after[k]}")
        wb.save()
    finally:
        app.kill()
    print(f"wrote {BOOK} (backup {BOOK.stem}.before_platts.xlsm)")


if __name__ == "__main__":
    main()
