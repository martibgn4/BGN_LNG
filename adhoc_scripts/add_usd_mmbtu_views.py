"""Add USD/MMBtu views to IndiaBrent_Options.xlsm in place (keeps the user's inputs and curves).

Two bases, values being PVs (M$) over undiscounted volumes (TBtu): M$ / TBtu = USD/MMBtu.
  * own volume: what the right covers - cancellations / optional cargoes: cap x cargo size
    per Contract Year; termination / extension: ACQ x cargo size over the 5-year strip.
  * deal volume: the base contract, ACQ x cargo size x 10 Contract Years (2028-37).

    python BGN_LNG/adhoc_scripts/add_usd_mmbtu_views.py
"""

from pathlib import Path

import xlwings as xw

BOOK = Path(__file__).resolve().parents[2] / "IndiaBrent_Options.xlsm"
N_CY = 10                                    # base Contract Years 2028-37
STRIP_YEARS = 5
IN = {"size": "Summary!$B$10", "acq": "Summary!$B$11", "cap_dqt": "Summary!$B$13", "cap_opt": "Summary!$B$14"}
DEAL = "Summary!$F$12"                       # deal volume, TBtu
FORMATS = -4122                              # xlPasteFormats


def head(sh, src, cells):
    for addr, text in cells:
        sh.range(src).api.Copy()
        sh.range(addr).api.PasteSpecial(Paste=FORMATS)
        sh.range(addr).value = text


def summary(sh):
    sh.range("I5:I11").api.Cut(sh.range("N5").api)            # Basis moves to N
    head(sh, "F5", [("I5", "Volume of the right TBtu"), ("J5", "Lower USD/MMBtu (own vol)"),
                    ("K5", "Upper USD/MMBtu (own vol)"), ("L5", "Lower USD/MMBtu (deal vol)"),
                    ("M5", "Upper USD/MMBtu (deal vol)")])
    vol = {6: f"={IN['cap_dqt']}*{IN['size']}*{N_CY}", 7: f"={IN['cap_opt']}*{IN['size']}*{N_CY}",
           8: f"={IN['acq']}*{IN['size']}*{STRIP_YEARS}", 9: f"={IN['acq']}*{IN['size']}*{STRIP_YEARS}"}
    for r, f in vol.items():
        sh.range(f"I{r}").formula = f
        sh.range(f"J{r}").formula = f"=F{r}/I{r}"
        sh.range(f"K{r}").formula = f"=G{r}/I{r}"
    for r in range(6, 11):
        sh.range(f"L{r}").formula = f"=F{r}/{DEAL}"
        sh.range(f"M{r}").formula = f"=G{r}/{DEAL}"
    sh.range("F10").api.Copy()
    sh.range("I10:M10").api.PasteSpecial(Paste=FORMATS)
    sh.range("I6:I9").number_format = "#,##0"
    sh.range("J6:M10").number_format = "0.000"
    sh.range("E12").value = "Deal volume 2028-37, TBtu (ACQ x cargo size x 10)"
    sh.range("F12").formula = f"={IN['acq']}*{IN['size']}*{N_CY}"
    sh.range("F12").number_format = "#,##0"
    sh.range("E13").value = ("USD/MMBtu = PV M$ / undiscounted TBtu. Own vol: cancellation / optional = cap x size per CY; "
                             "termination / extension = 5 years of ACQ. Deal vol: the 2028-37 base contract.")
    sh.range("E13").font.italic = True
    sh.range("I:M").column_width = 11
    sh.range("N:N").column_width = 60

    # Per Contract Year: K..P next to the M$ table (E15:J30)
    head(sh, "F15", [("K15", "Cancellation lower USD/MMBtu"), ("L15", "Cancellation upper USD/MMBtu"),
                     ("M15", "Optional lower USD/MMBtu"), ("N15", "Optional upper USD/MMBtu"),
                     ("O15", "Extension (yearly) USD/MMBtu"), ("P15", "Cancel + optional lower, USD/MMBtu of CY ACQ")])
    r = 16
    while sh.range(f"E{r}").value is not None:
        def own(c, cap):
            return f'=IF({c}{r}="","",{c}{r}/({cap}*{IN["size"]}))'
        sh.range(f"K{r}").formula = own("F", IN["cap_dqt"])
        sh.range(f"L{r}").formula = own("G", IN["cap_dqt"])
        sh.range(f"M{r}").formula = own("H", IN["cap_opt"])
        sh.range(f"N{r}").formula = own("I", IN["cap_opt"])
        sh.range(f"O{r}").formula = f'=IF(J{r}="","",J{r}/({IN["acq"]}*{IN["size"]}))'
        sh.range(f"P{r}").formula = f'=IF(F{r}="","",(F{r}+H{r})/({IN["acq"]}*{IN["size"]}))'
        r += 1
    sh.range(f"K16:P{r - 1}").number_format = "0.000"
    sh.range("O:P").column_width = 13


def slot_tab(sh, cap):
    head(sh, "AC4", [("AG4", "Upper USD/MMBtu (cap volume)"), ("AH4", "Lower USD/MMBtu (cap volume)")])
    r = 5
    while sh.range(f"AA{r}").value not in (None, "Total"):
        sh.range(f"AG{r}").formula = f"=AC{r}/({cap}*{IN['size']})"
        sh.range(f"AH{r}").formula = f"=AD{r}/({cap}*{IN['size']})"
        r += 1
    sh.range(f"AG{r}").formula = f"=AC{r}/({cap}*{IN['size']}*COUNT(AA5:AA{r - 1}))"
    sh.range(f"AH{r}").formula = f"=AD{r}/({cap}*{IN['size']}*COUNT(AA5:AA{r - 1}))"
    sh.range(f"AC{r}").api.Copy()
    sh.range(f"AG{r}:AH{r}").api.PasteSpecial(Paste=FORMATS)
    sh.range(f"AG5:AH{r}").number_format = "0.000"
    sh.range("AG:AH").column_width = 12


def strip_tab(sh):
    head(sh, "R4", [("U4", "Volume TBtu"), ("V4", "Option USD/MMBtu (own vol)"), ("W4", "Option USD/MMBtu (deal vol)")])
    first, last = 15, sh.range("B15").end("down").row
    r = 5
    while sh.range(f"A{r}").value:
        label = str(sh.range(f"A{r}").value)
        if label.startswith("Sum of years"):
            sh.range(f"U{r}").formula = f"=SUM(U6:U{r - 1})"
        else:
            sel = f"($A${first}:$A${last}>0)" if label == "Full strip" else f"($A${first}:$A${last}={label})"
            sh.range(f"U{r}").formula = f"=SUMPRODUCT({sel}*$L${first}:$L${last})*{IN['size']}"
        sh.range(f"V{r}").formula = f"=R{r}/U{r}"
        sh.range(f"W{r}").formula = f"=R{r}/{DEAL}"
        sh.range(f"U{r}").number_format = "#,##0"
        sh.range(f"V{r}:W{r}").number_format = "0.000"
        r += 1
    sh.range("U:W").column_width = 11


def show(rows):
    return [[round(x, 3) if isinstance(x, float) else x for x in row] for row in rows]


def main():
    app = xw.App(visible=False, add_book=False)
    app.display_alerts = False
    try:
        app.books.api.Open(str(BOOK), UpdateLinks=0)
        wb = app.books[BOOK.name]
        if wb.sheets["Summary"].range("I5").value != "Basis":
            raise RuntimeError("Summary!I5 is not 'Basis' - USD/MMBtu views already added?")
        summary(wb.sheets["Summary"])
        slot_tab(wb.sheets["Cancellation"], IN["cap_dqt"])
        slot_tab(wb.sheets["OptionalCargoes"], IN["cap_opt"])
        strip_tab(wb.sheets["Termination"])
        strip_tab(wb.sheets["Extension"])
        n = wb.sheets["Notes"]
        last = n.range(f"A{n.cells.last_cell.row}").end("up").row
        n.range(f"A{last + 1}").value = ("USD/MMBtu views: PV M$ / undiscounted TBtu. 'Own vol' = the volume the right covers "
                                         "(cap x size per CY; 5 years of ACQ for the strips); 'deal vol' = ACQ x size x 10 (2028-37).")
        app.calculate()
        s = wb.sheets["Summary"]
        print("Summary E5:M10")
        for row in show(s.range("E5:M10").options(err_to_str=True).value):
            print("  ", row)
        print("F12 deal TBtu:", s.range("F12").value)
        print("per CY E15:P30:")
        for row in show(s.range("E15:P30").options(err_to_str=True).value):
            print("  ", row)
        for tab in ("Cancellation", "OptionalCargoes"):
            print(tab, "AA..AH total:", show([wb.sheets[tab].range("AA15:AH15").value])[0])
        for tab in ("Termination", "Extension"):
            rows = wb.sheets[tab].range("A5:W11").options(ndim=2, err_to_str=True).value
            print(tab, [(r[0], r[17], r[20], r[21], r[22]) for r in show(rows) if r[0]])
        errs = []
        for sh in wb.sheets:
            for row_i, row in enumerate(sh.used_range.options(ndim=2, err_to_str=True).value):
                errs += [(sh.name, row_i, v) for v in row
                         if isinstance(v, str) and v.startswith("#") and "Requesting" not in v]
        print("error cells:", len(errs), errs[:6])
        wb.save()
    finally:
        app.kill()


if __name__ == "__main__":
    main()
