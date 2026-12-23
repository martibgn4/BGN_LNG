"""Build IndiaBrent_Options.xlsm: BGN's options in the GEL (India) Alternative 2 deal.

Terms from Brent_linked_GEL_TS_BGN_with_options.docx (tracked changes accepted):
  * Supply Jan-2028 to Dec-2037, 24 cargoes / Contract Year (2 per month), DES India.
  * Contract Price = B% x ICE Brent, ICE Brent = mean of BRICE over the 3 months before
    delivery (BRICE(k) = front month in k = contract k+2 -> mean of contracts m-1, m, m+1).
    Slopes are inputs: 18% for CY2028, 13.3% from CY2029 (extension years included).
  * Cancellation (DQT): Seller may cancel up to 8 cargoes in the Oct-Mar period of each
    Contract Year (read as Jan-Mar and Oct-Dec of that year), notice 45 days before the
    delivery month, no payment.
  * Optional Cargoes: up to 8 extra cargoes Apr-Sep, max 2 a month, notice 45 days before
    the month, at the Contract Price.
  * Extension: by notice no later than 31-Dec-2035, up to 5 more Contract Years on the same
    terms, Contract Price included.
  * Early termination: effective 31-Dec-2032 on 24 months' notice (by 31-Dec-2030), no liability.

BGN's margin on a delivered cargo is B% x Brent3m - (JKM - 0.2): JKM - 0.2 is both what a
cancelled cargo fetches and what an extra cargo costs.
  * Cancellation slot: Kirk call, pos JKM, neg B% x Brent, strike 0.2.
  * Optional slot:     Kirk call, pos B% x Brent, neg JKM, strike -0.2.
  * Caps (8 of 12 slots a year): lower bound = the 8 most valuable slots kept as options,
    upper bound = all 12. The true (sequential) value lies between.
  * Termination / extension: one decision on a whole strip. The strip is collapsed into
    PV-weighted forwards; each leg's strip vol combines the monthly horizon vols with an
    intra-strip correlation input (1 = perfectly correlated months). Kirk as above:
    termination = cancellation payoff on 2033-37, extension = optional payoff on 2038-42.
    Extension lower bound = all 5 years together, upper = each year separately.

Curves: Bloomberg snapshot (CO, JKL), extended flat year on year past the last quote, and
from DQT input "Platts LT curves from year" (2031) the Platts view (config/platts_lt_curves.csv):
JKM = annual x 2028 monthly shape, Brent = annual flat by BRICE month.
Vols / correlations: DeliveryOptionModel calibration, JKM vol = TTF vol, JKM/Brent corr =
TTF/Brent corr, horizon-adjusted to each decision date with vols.horizon_vol (static values).

    python BGN_LNG/adhoc_scripts/build_india_options_xlsm.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.formula import ArrayFormula

ROOT = Path(__file__).resolve().parents[2]                  # C:\Marti\python_tests_2
sys.path.insert(0, str(ROOT / "BGN_LNG"))
sys.path.insert(0, str(ROOT))

from DeliveryOptionModel.src.deliveryoption.vols import horizon_vol, profile_vol  # noqa: E402

TEMPLATE = ROOT / "Egypt_CancellationOptions.xlsm"           # carries the xlwings UDF VBA
OUTPUT = ROOT / "IndiaBrent_Options.xlsm"
CALIB_DIR = ROOT / "BGN_LNG" / "DeliveryOptionModel" / "data" / "calibration"
CALIB = CALIB_DIR / "2026-09-24_165048"                     # Brent/TTF/HH to Dec-31
CALIB_GAP = CALIB_DIR / "2026-09-29_183457"                 # has Nov/Dec-27 rows the above skips
PLATTS = ROOT / "BGN_LNG" / "DeliveryOptionModel" / "config" / "platts_lt_curves.csv"

FIRST_CY, LAST_CY = 2028, 2037
TERM_YEARS = list(range(2033, 2038))
EXT_YEARS = list(range(2038, 2043))
OCT_MAR, APR_SEP = (1, 2, 3, 10, 11, 12), (4, 5, 6, 7, 8, 9)
MONTH_CODES = "FGHJKMNQUVXZ"
LAST_JKM = pd.Period("2031-12", "M")                         # last JKL month quoted on BBG
LAST_CORR = pd.Period("2031-12", "M")                        # last calibrated TTF/Brent corr

TERM_NOTICE, EXT_NOTICE = date(2030, 12, 31), date(2035, 12, 31)
NOTICE_DAYS = 45

# key, label, value, number format, note. Rows start at Summary!B6.
INPUTS = [
    ("today", "Pricing date", "=TODAY()", "dd-mmm-yy", ""),
    ("slope", "Brent slope 2028 (B%)", 0.18, "0.00%", "Contract price = B% x ICE Brent 3m avg, CY2028"),
    ("slope_later", "Brent slope 2029+ (B%)", 0.133, "0.00%", "CY2029-2037 and the extension years"),
    ("strike", "JKM discount (USD/MMBtu)", 0.2, "0.00", "Cargo resold / sourced at JKM - this"),
    ("size", "Cargo size (TBtu)", 3.5, "0.00", "Contract Quantity range 3.20-3.80 TBtu"),
    ("acq", "ACQ (cargoes / CY)", 24, "0", "Alternative 2: 2 per month"),
    ("slots", "Cancellable cargoes / month (Oct-Mar)", 2, "0", "ACQ cargoes per Oct-Mar month that can be cancelled (2 = ACQ/12)"),
    ("cap_dqt", "Cancellations cap / CY", 8, "0", "Termsheet: up to 8 in Oct-Mar"),
    ("cap_opt", "Optional Cargoes cap / CY", 8, "0", "Termsheet: up to 8 in Apr-Sep"),
    ("notice", "Notice days (DQT, optional)", NOTICE_DAYS, "0", "Before the 1st of the delivery month"),
    ("term_notice", "Termination notice date", TERM_NOTICE, "dd-mmm-yy", "24 months before 31-Dec-2032"),
    ("ext_notice", "Extension notice date", EXT_NOTICE, "dd-mmm-yy", "No later than 31-Dec-2035"),
    ("brent_hc", "Brent vol haircut", 0.5, "0.00", "market.yaml Brent_vol_haircut"),
    ("jkm_hc", "JKM vol haircut", 0.5, "0.00", "market.yaml TTF_vol_haircut (JKM proxied by TTF)"),
    ("corr_hc", "JKM-Brent corr haircut", 1.5, "0.00", "market.yaml TTF_Brent_corr_haircut"),
    ("intra", "Intra-strip month corr", 1.0, "0.00", "Strips only: corr between months of one leg"),
    ("rate", "Discount rate", 0.04, "0.00%", "market.yaml rate"),
    ("pay_lag", "Payment lag (days)", 20, "0", "Days after mid-month delivery"),
    ("live", "Use live BBG curves (1/0)", 0, "0", "1 = Curves!BDP columns, 0 = snapshot"),
    ("lt_from", "Platts LT curves from year", 2031, "0", "JKM, Brent from this year = LT_CURVES (0 = off)"),
    ("opt_slots", "Optional Cargoes max / month (Apr-Sep)", 2, "0", "Termsheet: no more than 2 Optional Cargoes in any month"),
]
INPUT_ROW = {key: 6 + i for i, (key, *_rest) in enumerate(INPUTS)}
INP = {key: f"Summary!$B${r}" for key, r in INPUT_ROW.items()}

INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
SUB_FILL = PatternFill("solid", fgColor="DDEBF7")
TOTAL_FILL = PatternFill("solid", fgColor="E2EFDA")
HEAD_FONT = Font(bold=True, color="FFFFFF")
BOLD = Font(bold=True)
NOTE = Font(italic=True, color="595959", size=9)
THIN = Border(bottom=Side(style="thin", color="808080"))
WRAP = Alignment(wrap_text=True, horizontal="center", vertical="center")


def ticker(root: str, month: pd.Period) -> str:
    return f"{root}{MONTH_CODES[month.month - 1]}{month.year % 100:02d} Comdty"


def ts(d) -> pd.Timestamp:
    return pd.Timestamp(d)


# --------------------------------------------------------------------------- market data

def fetch_bloomberg(brent_months, jkm_months, ttf_months) -> dict[str, pd.DataFrame]:
    from xbbg import blp

    out = {}
    for name, root, months in (("Brent", "CO", brent_months), ("JKM", "JKL", jkm_months),
                               ("TTF", "TZT", ttf_months)):
        tickers = [ticker(root, m) for m in months]
        ref = blp.bdp(tickers, ["PX_LAST", "LAST_TRADEABLE_DT"]).reindex(tickers)
        out[name] = pd.DataFrame({"month": months, "ticker": tickers,
                                  "px": ref["px_last"].astype(float).to_numpy(),
                                  "fixing": pd.to_datetime(ref["last_tradeable_dt"]).to_numpy()})
    return out


def load_calibration():
    cols = ["hub", "month", "contract_month", "future", "fixing", "option_expiry", "vol", "note"]
    main = pd.read_csv(CALIB / "contracts.csv", parse_dates=["fixing", "option_expiry"])[cols]
    gap = pd.read_csv(CALIB_GAP / "contracts.csv", parse_dates=["fixing", "option_expiry"])[cols]
    gap = gap[~gap.set_index(["hub", "month"]).index.isin(main.set_index(["hub", "month"]).index)]
    contracts = pd.concat([main.assign(source=CALIB.name), gap.assign(source=CALIB_GAP.name)])
    contracts["note"] = contracts["note"].fillna("")
    profile = pd.read_csv(CALIB / "vol_profile.csv")
    scales = {}
    for hub, g in contracts[contracts["source"] == CALIB.name].groupby("hub"):
        scales[hub] = float(g["note"].str.extract(r"realised curve x([\d.]+)")[0].dropna().iloc[0])
    calib_as_of = pd.Timestamp(pd.read_json(CALIB / "meta.json", typ="series")["as_of"])
    return contracts, profile, scales, calib_as_of


def calibrated_corr(month: pd.Period) -> tuple[float, str]:
    """TTF_M/Brent_M for delivery month M, from the last calibrated year past Dec-31."""
    src = month if month <= LAST_CORR else pd.Period(f"{LAST_CORR.year}-{month.month:02d}", "M")
    tag = "" if src == month else f" (same month of {LAST_CORR.year})"
    pair = CALIB / "correlations" / f"{src}_{src + 1}.csv"
    if pair.exists():
        return float(pd.read_csv(pair, index_col=0).loc["TTF_M", "Brent_M"]), f"{pair.stem} TTF_M/Brent_M{tag}"
    prev = CALIB / "correlations" / f"{src - 1}_{src}.csv"
    return float(pd.read_csv(prev, index_col=0).loc["TTF_M1", "Brent_M1"]), f"{prev.stem} TTF_M1/Brent_M1{tag}"


class Legs:
    """Implied vol, fixing and horizon vol of each futures contract."""

    def __init__(self, bbg, as_of):
        self.contracts, self.profile, self.scales, self.calib_as_of = load_calibration()
        self.as_of = as_of
        self.fix = {"Brent": bbg["Brent"].set_index("month")["fixing"],
                    "TTF": bbg["TTF"].set_index("month")["fixing"]}

    def fixing(self, hub, c: pd.Period) -> pd.Timestamp:
        f = self.fix[hub].get(c, pd.NaT)
        if pd.notna(f):
            return ts(f)
        # Past the listed strip: Brent c expires end of c-2, TTF c two days before c.
        return (c - 1).start_time - pd.Timedelta(days=1) if hub == "Brent" else c.start_time - pd.Timedelta(days=2)

    def implied(self, hub, c: pd.Period):
        rows = self.contracts[(self.contracts["hub"] == hub) & (self.contracts["contract_month"] == str(c))]
        prof = self.profile[self.profile["hub"] == hub]
        if len(rows):
            r = rows.iloc[0]
            fix = ts(r["fixing"])
            expiry = ts(r["option_expiry"]) if pd.notna(r["option_expiry"]) else fix
            src = ("Samuelson fill" if "FILLED" in r["note"] else "market") + f" ({r['source']})"
            return float(r["vol"]), src, fix, expiry
        fix = self.fixing(hub, c)
        vol = self.scales[hub] * profile_vol(prof, (fix - self.calib_as_of).days)
        return vol, f"Samuelson fill x{self.scales[hub]:.3f} (extended)", fix, fix

    def horizon(self, hub, c: pd.Period, decision: pd.Timestamp) -> float:
        vol, _, fix, expiry = self.implied(hub, c)
        prof = self.profile[self.profile["hub"] == hub]
        h = max((min(decision, fix) - self.as_of).days, 1)
        return horizon_vol(vol, (expiry - self.as_of).days, (fix - self.as_of).days, h, prof)

    def brent3(self, m: pd.Period, decision: pd.Timestamp) -> float:
        return float(np.mean([self.horizon("Brent", c, decision) for c in (m - 1, m, m + 1)]))


def build_volcorr(legs: Legs, months) -> pd.DataFrame:
    rows = []
    for m in months:
        d45 = m.start_time - pd.Timedelta(days=NOTICE_DAYS)
        strip = ts(TERM_NOTICE) if m.year in TERM_YEARS else ts(EXT_NOTICE) if m.year in EXT_YEARS else None
        tv, tsrc, _, _ = legs.implied("TTF", m)
        bv, bsrc, _, _ = legs.implied("Brent", m)
        corr, csrc = calibrated_corr(m)
        rows.append({
            "Delivery": m.start_time.to_pydatetime(), "TTF implied vol": tv, "TTF vol source": tsrc,
            "Brent m implied vol": bv, "Brent vol source": bsrc, "Corr TTF/Brent": corr, "Corr source": csrc,
            "Decision 45d": d45.to_pydatetime(),
            "JKM σ 45d": legs.horizon("TTF", m, d45) if m.year <= LAST_CY else None,
            "Brent σ 45d": legs.brent3(m, d45) if m.year <= LAST_CY else None,
            "Strip decision": strip.to_pydatetime() if strip is not None else None,
            "JKM σ strip": legs.horizon("TTF", m, strip) if strip is not None else None,
            "Brent σ strip": legs.brent3(m, strip) if strip is not None else None,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- workbook helpers

def header(ws, row, col, labels, widths=None, height=45):
    for j, lab in enumerate(labels):
        c = ws.cell(row, col + j, lab)
        c.fill, c.font, c.alignment = HEAD_FILL, HEAD_FONT, WRAP
        if widths:
            ws.column_dimensions[get_column_letter(col + j)].width = widths[j]
    ws.row_dimensions[row].height = height


def title(ws, text, sub=None):
    ws["A1"] = text
    ws["A1"].font = Font(bold=True, size=13)
    if sub:
        ws["A2"] = sub
        ws["A2"].font = NOTE


def clear_sheet(ws):
    ws.delete_rows(1, ws.max_row + 1)
    for rng in list(ws.merged_cells.ranges):
        ws.merged_cells.remove(rng)
    ws.conditional_formatting._cf_rules.clear()
    ws.data_validations.dataValidation = []
    ws.column_dimensions.clear()
    ws.row_dimensions.clear()
    ws.freeze_panes = None


class Refs:
    """Absolute ranges into Curves and VolCorr."""

    def __init__(self, cfirst, clast, vfirst, vlast):
        self.c = lambda col: f"Curves!${col}${cfirst}:${col}${clast}"
        self.v = lambda col: f"VolCorr!${col}${vfirst}:${col}${vlast}"

    def curve(self, col, date_expr):
        return f"INDEX({self.c(col)},MATCH({date_expr},{self.c('A')},0))"

    def vol(self, col, r):
        return f"INDEX({self.v(col)},MATCH($B{r},{self.v('A')},0))"


# VolCorr columns written by write_volcorr
VC = {"Delivery": "A", "JKM σ 45d": "I", "Brent σ 45d": "J", "Corr TTF/Brent": "F",
      "JKM σ strip": "L", "Brent σ strip": "M"}


def write_curves(ws, bbg, curve_months, built):
    title(ws, "Forward curves (Brent USD/bbl by CONTRACT month, JKM USD/MMBtu by delivery month)",
          f"Snapshot = Bloomberg PX_LAST {built:%d-%b-%Y}; past the last quote each column repeats the same month "
          f"a year earlier. From {INP['lt_from']} the 'used' columns take the Platts view (LT_CURVES).")
    ws["A3"] = ("Brent contract c is BRICE of month c-2, so it switches to Platts when c-2 reaches that year and the "
                "termsheet 3m average phases in over Q1. JKM = Platts annual x the 2028 monthly shape of the snapshot.")
    ws["A3"].font = NOTE
    header(ws, 5, 1, ["Month", "Brent ticker", "Brent snapshot", "Brent live (BDP)", "Brent used",
                      "JKM ticker", "JKM snapshot", "JKM live (BDP)", "JKM used", "JKM source",
                      "Brent Platts LT (BRICE year)", "JKM Platts LT (x shape)"],
           [10, 14, 11, 11, 11, 14, 11, 11, 11, 24, 13, 13])
    brent = bbg["Brent"].set_index("month")["px"]
    jkm = bbg["JKM"].set_index("month")["px"]
    first, last = 6, 5 + len(curve_months)
    A, G = f"$A${first}:$A${last}", f"$G${first}:$G${last}"
    yrs, br, jk = "LT_CURVES!$A$5:$A$40", "LT_CURVES!$B$5:$B$40", "LT_CURVES!$C$5:$C$40"
    lt, live = INP["lt_from"], INP["live"]
    for i, m in enumerate(curve_months):
        r = first + i
        ws.cell(r, 1, m.to_timestamp().to_pydatetime()).number_format = "mmm-yy"
        if pd.notna(brent.get(m, np.nan)):
            ws.cell(r, 2, ticker("CO", m))
            ws.cell(r, 3, float(brent[m])).fill = INPUT_FILL
            ws.cell(r, 4, f'=BDP(B{r},"PX_LAST")')
        else:
            ws.cell(r, 3, f"=C{r - 12}")
            ws.cell(r, 4, f"=D{r - 12}")
        if m <= LAST_JKM and pd.notna(jkm.get(m, np.nan)):
            ws.cell(r, 6, ticker("JKL", m))
            ws.cell(r, 7, float(jkm[m])).fill = INPUT_FILL
            ws.cell(r, 8, f'=BDP(F{r},"PX_LAST")')
            base = "Bloomberg"
        else:
            ws.cell(r, 7, f"=G{r - 12}")
            ws.cell(r, 8, f"=H{r - 12}")
            base = "flat YoY past Dec-31"
        ws.cell(r, 5, f"=IF(AND({lt}>0,YEAR(EDATE(A{r},-2))>={lt}),K{r},IF({live}=1,D{r},C{r}))")
        ws.cell(r, 9, f"=IF(AND({lt}>0,YEAR(A{r})>={lt}),L{r},IF({live}=1,H{r},G{r}))")
        ws.cell(r, 10, f'=IF(AND({lt}>0,YEAR(A{r})>={lt}),"Platts LT x 2028 shape","{base}")')
        ws.cell(r, 11, f'=IFERROR(INDEX({br},MATCH(YEAR(EDATE(A{r},-2)),{yrs},0)),"")')
        ws.cell(r, 12, f'=IFERROR(INDEX({jk},MATCH(YEAR(A{r}),{yrs},0))'
                       f'*INDEX({G},MATCH(DATE(LT_CURVES!$F$5,MONTH(A{r}),1),{A},0))'
                       f'/AVERAGEIFS({G},{A},">="&DATE(LT_CURVES!$F$5,1,1),{A},"<"&DATE(LT_CURVES!$F$5+1,1,1)),"")')
        for c in (3, 4, 5, 7, 8, 9, 11, 12):
            ws.cell(r, c).number_format = "0.000"
    ws.freeze_panes = "B6"
    return first, last


def write_lt(ws):
    t = pd.read_csv(PLATTS, comment="#")
    title(ws, "Platts (S&P Global) long-term view, annual averages",
          "From India_10y_Brent_EconsModel.xlsm LT_CURVES (2026-10-14). Brent USD/bbl (Crude Oil Markets, LT 2026-06 / "
          "ST 2026-08); JKM, TTF USD/MMBtu (Global LNG / European Gas, 2026-10).")
    header(ws, 4, 1, ["Year", "Brent", "JKM", "TTF", "", "Shape year"], [8, 10, 10, 10, 3, 11], height=18)
    for i, row in t.iterrows():
        for j, v in enumerate(row):
            ws.cell(5 + i, 1 + j, int(v) if j == 0 else float(v))
    ws["F5"] = 2028
    ws["F5"].fill = INPUT_FILL
    ws["G5"] = "JKM month = annual x (shape-year month / shape-year average), shape from Curves!G"
    ws["G5"].font = NOTE


def write_volcorr(ws, vc, as_of):
    title(ws, "Vols and correlations (DeliveryOptionModel calibration)",
          f"Calibration {CALIB.name} (gaps from {CALIB_GAP.name}). JKM vol = TTF vol; JKM/Brent corr = TTF_M/Brent_M "
          f"(2032+ repeat 2031). Horizon vols = vols.horizon_vol over [{as_of:%d-%b-%Y}, decision]: 45 days before "
          f"the month (cancellation, optional) and the strip notice dates. Static: rebuild to roll them.")
    ws["A3"] = "Brent σ = mean of the horizon vols of contracts m-1, m, m+1 (the termsheet average; ~0.999 correlated)."
    ws["A3"].font = NOTE
    cols = list(vc.columns)
    header(ws, 5, 1, cols, [10, 9, 30, 9, 30, 9, 40, 10, 9, 9, 10, 9, 9])
    first = 6
    for i, rec in enumerate(vc.itertuples(index=False)):
        for j, v in enumerate(rec, start=1):
            v = None if (isinstance(v, float) and np.isnan(v)) else v
            c = ws.cell(first + i, j, v)
            if cols[j - 1] in ("Delivery",):
                c.number_format = "mmm-yy"
            elif cols[j - 1] in ("Decision 45d", "Strip decision"):
                c.number_format = "dd-mmm-yy"
            elif isinstance(v, float):
                c.number_format = "0.000"
    for col in "IJLMF":
        for r in range(first, first + len(vc)):
            ws[f"{col}{r}"].fill = SUB_FILL
    ws.freeze_panes = "B6"
    assert [get_column_letter(cols.index(k) + 1) for k in VC] == list(VC.values())
    return first, first + len(vc) - 1


def brent_cols(ws, R: Refs, r):
    ws[f"E{r}"] = f"={R.curve('E', f'EDATE($B{r},-1)')}"
    ws[f"F{r}"] = f"={R.curve('E', f'$B{r}')}"
    ws[f"G{r}"] = f"={R.curve('E', f'EDATE($B{r},1)')}"
    ws[f"H{r}"] = f"=AVERAGE(E{r}:G{r})"
    ws[f"I{r}"] = f"=IF(A{r}=2028,{INP['slope']},{INP['slope_later']})"
    ws[f"J{r}"] = f"=I{r}*H{r}"
    ws[f"K{r}"] = f"={R.curve('I', f'$B{r}')}"


def df_formula(r):
    return f"=EXP(-{INP['rate']}*(DATE(YEAR(B{r}),MONTH(B{r}),15)+{INP['pay_lag']}-{INP['today']})/365)"


def write_slot_tab(ws, kind, months, R: Refs):
    """Cancellation (Oct-Mar) or Optional Cargoes (Apr-Sep): one row per month, one slot priced."""
    cancel = kind == "cancel"
    cap = INP["cap_dqt"] if cancel else INP["cap_opt"]
    slots = INP["slots"] if cancel else INP["opt_slots"]          # separate inputs: the two rights are independent
    if cancel:
        title(ws, "Cancellation (DQT): cancel an Oct-Mar cargo and resell it at JKM - 0.2",
              "Per slot: max(JKM - 0.2 - B% x Brent3m, 0), notice 45 days before the month. 2 slots a month, "
              "up to 8 of the 12 per Contract Year: lower bound = best 8 slots, upper = all 12.")
    else:
        title(ws, "Optional Cargoes: deliver an extra Apr-Sep cargo sourced at JKM - 0.2",
              "Per slot: max(B% x Brent3m - (JKM - 0.2), 0), notice 45 days before the month. Max 2 a month, "
              "up to 8 of the 12 per Contract Year: lower bound = best 8 slots, upper = all 12.")
    h, first = 4, 5
    last = first + len(months) - 1
    cols = ["CY", "Delivery", "Decision (expiry)", "Pricing date", "Brent m-1 (BRICE M-3)", "Brent m (BRICE M-2)",
            "Brent m+1 (BRICE M-1)", "Brent 3m avg", "Slope", "Contract price", "JKM",
            "Pos fwd", "Neg fwd", "Strike", "σ JKM horizon (TTF)", "σ Brent horizon", "ρ JKM-Brent (TTF)",
            "σ pos used", "σ neg used", "ρ used", "Option / slot USD/MMBtu", "Intrinsic USD/MMBtu", "DF",
            "Option / slot M$", "Intrinsic / slot M$"]
    header(ws, h, 1, cols, [6, 9, 11, 10, 9, 9, 9, 9, 8, 9, 8, 8, 8, 7, 8, 8, 8, 8, 8, 7, 10, 10, 7, 9, 9])
    pos_hc, neg_hc = (INP["jkm_hc"], INP["brent_hc"]) if cancel else (INP["brent_hc"], INP["jkm_hc"])
    for i, m in enumerate(months):
        r = first + i
        ws[f"A{r}"] = f"=YEAR(B{r})"
        ws[f"B{r}"] = m.start_time.to_pydatetime()
        ws[f"C{r}"] = f"=DATE(YEAR(B{r}),MONTH(B{r}),1)-{INP['notice']}"
        ws[f"D{r}"] = f"={INP['today']}"
        brent_cols(ws, R, r)
        ws[f"L{r}"] = f"=K{r}" if cancel else f"=J{r}"
        ws[f"M{r}"] = f"=J{r}" if cancel else f"=K{r}"
        ws[f"N{r}"] = f"={INP['strike']}" if cancel else f"=-{INP['strike']}"
        ws[f"O{r}"] = f"={R.vol(VC['JKM σ 45d'], r)}"
        ws[f"P{r}"] = f"={R.vol(VC['Brent σ 45d'], r)}"
        ws[f"Q{r}"] = f"={R.vol(VC['Corr TTF/Brent'], r)}"
        ws[f"R{r}"] = f"={'O' if cancel else 'P'}{r}*{pos_hc}"
        ws[f"S{r}"] = f"={'P' if cancel else 'O'}{r}*{neg_hc}"
        ws[f"T{r}"] = f"=MAX(-0.999,MIN(0.999,Q{r}*{INP['corr_hc']}))"
        ws[f"V{r}"] = f"=MAX(L{r}-M{r}-N{r},0)"
        ws[f"W{r}"] = df_formula(r)
        ws[f"X{r}"] = f"=U{r}*W{r}*{INP['size']}"
        ws[f"Y{r}"] = f"=V{r}*W{r}*{INP['size']}"
    ws[f"U{first}"] = ArrayFormula(
        f"U{first}:U{last}",
        f'=BGNKirkPrice_Array(D{first}:D{last},C{first}:C{last},L{first}:L{last},M{first}:M{last},'
        f'N{first}:N{last},"c",R{first}:R{last},S{first}:S{last},T{first}:T{last})')
    fmt = {"A": "0", "B": "mmm-yy", "C": "dd-mmm-yy", "D": "dd-mmm-yy", "I": "0.00%", "W": "0.0000"}
    for r in range(first, last + 1):
        for j in range(1, len(cols) + 1):
            col = get_column_letter(j)
            ws[f"{col}{r}"].number_format = fmt.get(col, "0.000" if col in "OPQRST" else "#,##0.00")
            if (r - first) % 6 == 5:
                ws[f"{col}{r}"].border = THIN
        ws[f"U{r}"].font = BOLD

    # Per Contract Year bounds (AA:AG)
    span = lambda c: f"${c}${first}:${c}${last}"          # noqa: E731
    sh, s0 = 4, 5
    header(ws, sh, 27, ["Contract Year", "Slots", "Upper: all slots M$", "Lower: best cap slots M$",
                        "Intrinsic, all slots M$", "Intrinsic, best cap slots M$"], [9, 7, 12, 12, 12, 12])
    k = f"INT({cap}/{slots})"
    rem = f"MOD({cap},{slots})"

    def best(valcol, r, col):
        # Array formula (CSE): LARGE over the year's slots must see the whole column.
        sel = f"($A${first}:$A${last}=AA{r})*{span(valcol)}"
        text = (f"=IF({k}>0,{slots}*SUM(LARGE({sel},ROW(INDIRECT(\"1:\"&{k})))),0)"
                f"+{rem}*LARGE({sel},{k}+1)")
        return ArrayFormula(f"{col}{r}", text)
    years = list(range(FIRST_CY, LAST_CY + 1))
    for i, y in enumerate(years):
        r = s0 + i
        ws[f"AA{r}"] = y
        ws[f"AB{r}"] = f"=COUNTIFS({span('A')},AA{r})*{slots}"
        ws[f"AC{r}"] = f"=SUMIFS({span('X')},{span('A')},AA{r})*{slots}"
        ws[f"AD{r}"] = best("X", r, "AD")
        ws[f"AE{r}"] = f"=SUMIFS({span('Y')},{span('A')},AA{r})*{slots}"
        ws[f"AF{r}"] = best("Y", r, "AF")
    t = s0 + len(years)
    ws[f"AA{t}"] = "Total"
    for col in ("AB", "AC", "AD", "AE", "AF"):
        ws[f"{col}{t}"] = f"=SUM({col}{s0}:{col}{t - 1})"
    for r in range(s0, t + 1):
        for col in ("AC", "AD", "AE", "AF"):
            ws[f"{col}{r}"].number_format = "#,##0.0"
    for col in ("AA", "AB", "AC", "AD", "AE", "AF"):
        ws[f"{col}{t}"].fill, ws[f"{col}{t}"].font = TOTAL_FILL, BOLD
    ws.freeze_panes = f"C{first}"
    return {"years": (s0, t - 1), "total_row": t}


def write_strip_tab(ws, kind, months, R: Refs):
    """Termination (2033-37) or Extension (2038-42): one decision on a whole strip."""
    term = kind == "term"
    notice = INP["term_notice"] if term else INP["ext_notice"]
    if term:
        title(ws, "Early termination: end all deliveries from 31-Dec-2032 (notice 24 months before, 31-Dec-2030)",
              "Value = E[max(-PV of the 2033-37 margin, 0)] at the notice date: a Kirk call on the strip, pos = JKM, "
              "neg = B% x Brent, strike 0.2, on PV-weighted forwards and strip vols.")
    else:
        title(ws, "Extension: up to 5 more Contract Years (2038-42) on the same terms, notice by 31-Dec-2035",
              "Lower bound = all 5 years together (one Kirk on the strip); upper bound = each year its own option. "
              "Kirk call pos = B% x Brent, neg = JKM, strike -0.2. DQT/optional cargoes in the extension not valued.")
    # Monthly strip rows
    h, first = 14, 15
    last = first + len(months) - 1
    cols = ["CY", "Delivery", "Decision", "Pricing date", "Brent m-1 (BRICE M-3)", "Brent m (BRICE M-2)",
            "Brent m+1 (BRICE M-1)", "Brent 3m avg", "Slope", "Contract price", "JKM", "Cargoes", "DF",
            "Weight (cargoes x DF)", "σ JKM strip (TTF)", "σ Brent strip", "ρ JKM-Brent (TTF)",
            "Margin USD/MMBtu", "PV margin M$"]
    header(ws, h, 1, cols, [26, 9, 10, 10, 9, 9, 9, 9, 8, 9, 8, 8, 8, 9, 9, 9, 9, 10, 10])
    for i, m in enumerate(months):
        r = first + i
        ws[f"A{r}"] = f"=YEAR(B{r})"
        ws[f"B{r}"] = m.start_time.to_pydatetime()
        ws[f"C{r}"] = f"={notice}"
        ws[f"D{r}"] = f"={INP['today']}"
        brent_cols(ws, R, r)
        ws[f"L{r}"] = f"={INP['acq']}/12"
        ws[f"M{r}"] = df_formula(r)
        ws[f"N{r}"] = f"=L{r}*M{r}"
        ws[f"O{r}"] = f"={R.vol(VC['JKM σ strip'], r)}"
        ws[f"P{r}"] = f"={R.vol(VC['Brent σ strip'], r)}"
        ws[f"Q{r}"] = f"={R.vol(VC['Corr TTF/Brent'], r)}"
        ws[f"R{r}"] = f"=J{r}-(K{r}-{INP['strike']})"
        ws[f"S{r}"] = f"=R{r}*N{r}*{INP['size']}"
        fmt = {"A": "0", "B": "mmm-yy", "C": "dd-mmm-yy", "D": "dd-mmm-yy", "I": "0.00%", "M": "0.0000"}
        for j in range(1, len(cols) + 1):
            col = get_column_letter(j)
            ws[f"{col}{r}"].number_format = fmt.get(col, "0.000" if col in "NOPQ" else "#,##0.00")

    # Aggregate rows: strip collapsed into PV-weighted forwards (rows 5..)
    span = lambda c: f"${c}${first}:${c}${last}"           # noqa: E731
    scopes = [("Full strip", None)] + ([] if term else [(str(y), y) for y in sorted({m.year for m in months})])
    ah, a0 = 4, 5
    acols = ["Scope", "Σ weight", "Pricing date", "Decision (expiry)", "F JKM", "F B%·Brent", "σ JKM strip",
             "σ Brent strip", "ρ", "Pos fwd", "Neg fwd", "Strike", "σ pos", "σ neg", "ρ used",
             "Option USD/MMBtu", "Intrinsic USD/MMBtu", "Option M$", "Intrinsic M$", "PV margin M$"]
    header(ws, ah, 1, acols)
    ws.column_dimensions["T"].width = 10
    for i, (label, y) in enumerate(scopes):
        r = a0 + i
        sel = f"(${'A'}${first}:${'A'}${last}>0)" if y is None else f"($A${first}:$A${last}={y})"
        w = span("N")

        def strip_vol(fcol, vcol, hc):
            lin = f"SUMPRODUCT({sel}*{w}*{span(fcol)}*{span(vcol)})*{hc}"
            sq = f"SUMPRODUCT(({sel}*{w}*{span(fcol)}*{span(vcol)})^2)*{hc}^2"
            return (f"=SQRT({INP['intra']}*({lin})^2+(1-{INP['intra']})*{sq})"
                    f"/SUMPRODUCT({sel}*{w}*{span(fcol)})")
        ws[f"A{r}"] = label
        ws[f"B{r}"] = f"=SUMPRODUCT({sel}*{w})"
        ws[f"C{r}"] = f"={INP['today']}"
        ws[f"D{r}"] = f"={notice}"
        ws[f"E{r}"] = f"=SUMPRODUCT({sel}*{w}*{span('K')})/B{r}"
        ws[f"F{r}"] = f"=SUMPRODUCT({sel}*{w}*{span('J')})/B{r}"
        ws[f"G{r}"] = strip_vol("K", "O", INP["jkm_hc"])           # haircut applied here
        ws[f"H{r}"] = strip_vol("J", "P", INP["brent_hc"])
        ws[f"I{r}"] = f"=SUMPRODUCT({sel}*{w}*{span('Q')})/B{r}"
        ws[f"J{r}"] = f"=E{r}" if term else f"=F{r}"
        ws[f"K{r}"] = f"=F{r}" if term else f"=E{r}"
        ws[f"L{r}"] = f"={INP['strike']}" if term else f"=-{INP['strike']}"
        ws[f"M{r}"] = f"=G{r}" if term else f"=H{r}"
        ws[f"N{r}"] = f"=H{r}" if term else f"=G{r}"
        ws[f"O{r}"] = f"=MAX(-0.999,MIN(0.999,I{r}*{INP['corr_hc']}))"
        ws[f"Q{r}"] = f"=MAX(J{r}-K{r}-L{r},0)"
        ws[f"R{r}"] = f"=P{r}*B{r}*{INP['size']}"
        ws[f"S{r}"] = f"=Q{r}*B{r}*{INP['size']}"
        ws[f"T{r}"] = f"=SUMPRODUCT({sel}*{span('S')})"
        for j in range(2, len(acols) + 1):
            col = get_column_letter(j)
            ws[f"{col}{r}"].number_format = ("dd-mmm-yy" if col in "CD" else
                                             "0.000" if col in "GHIMNO" else "#,##0.00")
        ws[f"P{r}"].font = ws[f"R{r}"].font = BOLD
    alast = a0 + len(scopes) - 1
    if alast == a0:
        # One row: xlwings hands BGNKirkPrice_Array scalars, not lists - use the scalar UDF.
        ws[f"P{a0}"] = f'=BGNKirkPrice(C{a0},D{a0},J{a0},K{a0},L{a0},"c",M{a0},N{a0},O{a0})'
    else:
        ws[f"P{a0}"] = ArrayFormula(
            f"P{a0}:P{alast}",
            f'=BGNKirkPrice_Array(C{a0}:C{alast},D{a0}:D{alast},J{a0}:J{alast},K{a0}:K{alast},'
            f'L{a0}:L{alast},"c",M{a0}:M{alast},N{a0}:N{alast},O{a0}:O{alast})')
    if not term:
        r = alast + 1
        ws[f"A{r}"] = "Sum of years (upper bound)"
        for col in ("R", "S", "T"):
            ws[f"{col}{r}"] = f"=SUM({col}{a0 + 1}:{col}{alast})"
            ws[f"{col}{r}"].number_format = "#,##0.00"
            ws[f"{col}{r}"].fill, ws[f"{col}{r}"].font = TOTAL_FILL, BOLD
        ws[f"A{r}"].fill, ws[f"A{r}"].font = TOTAL_FILL, BOLD
    ws.freeze_panes = f"C{first}"
    return {"full": a0, "years": (a0 + 1, alast)}


def write_summary(ws, refs, built):
    title(ws, "GEL India (Alternative 2) - BGN's options",
          f"Termsheet: Brent_linked_GEL_TS_BGN_with_options.docx. Curves: Bloomberg {built:%d-%b-%Y} + Platts LT; "
          f"vols/corrs: DeliveryOptionModel {CALIB.name}. Margin per cargo = B% x ICE Brent - (JKM - 0.2). See Notes.")
    header(ws, 5, 1, ["Input", "Value", "Note"], [30, 11, 44], height=18)
    for key, label, val, fmt, note in INPUTS:
        r = INPUT_ROW[key]
        ws.cell(r, 1, label)
        c = ws.cell(r, 2, val)
        c.number_format, c.fill, c.font = fmt, INPUT_FILL, BOLD
        ws.cell(r, 3, note).font = NOTE

    # Totals per option (E5:I..)
    header(ws, 5, 5, ["Option", "Lower M$", "Upper M$", "Intrinsic M$ (lower)", "Basis"], [30, 11, 11, 12, 60])
    c, o, t, e = refs["cancel"], refs["opt"], refs["term"], refs["ext"]
    rows = [
        ("Cancellation (DQT), 2028-37", f"=Cancellation!AD{c['total_row']}", f"=Cancellation!AC{c['total_row']}",
         f"=Cancellation!AF{c['total_row']}", "best 8 of 12 Oct-Mar slots / all 12, per CY"),
        ("Optional Cargoes, 2028-37", f"=OptionalCargoes!AD{o['total_row']}", f"=OptionalCargoes!AC{o['total_row']}",
         f"=OptionalCargoes!AF{o['total_row']}", "best 8 of 12 Apr-Sep slots / all 12, per CY"),
        ("Early termination (2033-37)", f"=Termination!R{t['full']}", f"=Termination!R{t['full']}",
         f"=Termination!S{t['full']}", "one Kirk on the 2033-37 strip, decided 31-Dec-2030"),
        ("Extension (2038-42)", f"=Extension!R{e['full']}", f"=Extension!R{e['years'][1] + 1}",
         f"=Extension!S{e['full']}", "full 5-year strip / sum of yearly options, decided 31-Dec-2035"),
    ]
    for i, (label, lo, hi, intr, basis) in enumerate(rows):
        r = 6 + i
        ws[f"E{r}"], ws[f"F{r}"], ws[f"G{r}"], ws[f"H{r}"], ws[f"I{r}"] = label, lo, hi, intr, basis
        ws[f"I{r}"].font = NOTE
    r = 6 + len(rows)
    ws[f"E{r}"] = "Total (options valued separately)"
    for col in "FGH":
        ws[f"{col}{r}"] = f"=SUM({col}6:{col}{r - 1})"
    for rr in range(6, r + 1):
        for col in "FGH":
            ws[f"{col}{rr}"].number_format = "#,##0.0"
    for col in "EFGH":
        ws[f"{col}{r}"].fill, ws[f"{col}{r}"].font = TOTAL_FILL, BOLD
    ws[f"E{r + 1}"] = ("Termination and extension interact (no extension after terminating) and the cargo options "
                       "change with them; the total adds standalone values.")
    ws[f"E{r + 1}"].font = NOTE

    # Per Contract Year (E16..)
    yr0 = 16
    header(ws, yr0 - 1, 5, ["Contract Year", "Cancellation lower M$", "Cancellation upper M$",
                            "Optional lower M$", "Optional upper M$", "Extension (yearly) M$"], height=36)
    for i, y in enumerate(range(FIRST_CY, EXT_YEARS[-1] + 1)):
        r = yr0 + i
        ws[f"E{r}"] = y
        if y <= LAST_CY:
            ws[f"F{r}"] = f"=INDEX(Cancellation!$AD:$AD,MATCH(E{r},Cancellation!$AA:$AA,0))"
            ws[f"G{r}"] = f"=INDEX(Cancellation!$AC:$AC,MATCH(E{r},Cancellation!$AA:$AA,0))"
            ws[f"H{r}"] = f"=INDEX(OptionalCargoes!$AD:$AD,MATCH(E{r},OptionalCargoes!$AA:$AA,0))"
            ws[f"I{r}"] = f"=INDEX(OptionalCargoes!$AC:$AC,MATCH(E{r},OptionalCargoes!$AA:$AA,0))"
        else:
            ws[f"J{r}"] = f'=INDEX(Extension!$R:$R,MATCH("{y}",Extension!$A:$A,0))'
        for col in "FGHIJ":
            ws[f"{col}{r}"].number_format = "#,##0.0"
    ws.freeze_panes = "A6"


NOTES = [
    "Termsheet: Brent_linked_GEL_TS_BGN_with_options.docx, tracked changes accepted. BGN = Seller, GEL = Buyer.",
    "Supply Jan-2028..Dec-2037, Alternative 2: 24 cargoes per Contract Year (2 per month), Contract Quantity 3.20-3.80 TBtu",
    "   (+/-5% tolerance); valued at Summary cargo size (3.5 TBtu). Quantity optionality is not valued.",
    "Contract Price = B% x ICE Brent, ICE Brent = mean of BRICE over the 3 months before delivery; BRICE(k) = front ICE",
    "   Brent in month k = contract k+2, so delivery m uses the mean of contracts m-1, m, m+1 (Curves is by contract month).",
    "   Slopes are inputs (18% CY2028, 13.3% after); the accepted redline leaves the price clause blank.",
    "BGN margin on a delivered cargo = B% x Brent3m - (JKM - 0.2): JKM - 0.2 is what a cancelled cargo fetches and what",
    "   an extra cargo costs (same as the DeliveryOptionModel M/M+1 trades).",
    "Cancellation (DQT): up to 8 cargoes in the Oct-Mar period of each CY (read as Jan-Mar + Oct-Dec of that CY, as in the",
    "   original termsheet), notice 45 days before the delivery month, no payment, no 'consecutive' restriction any more.",
    "Optional Cargoes: up to 8 extra cargoes Apr-Sep, max 2 a month, notice 45 days before the month, at the Contract Price.",
    "Both: each slot is a Kirk spread call expiring 45 days before its month. The cap (8 of 12 slots) makes the right a",
    "   swing option; the tabs show a lower bound (commit to the 8 most valuable slots, each still an option) and an",
    "   upper bound (all 12 slots). The sequential value lies between.",
    "Early termination: with effect from 31-Dec-2032 on >= 24 months' notice (by 31-Dec-2030), no liability, read as a",
    "   one-off right. Value = E[max(-PV margin 2033-37, 0)] at the notice date.",
    "Extension: notice by 31-Dec-2035, up to 5 more Contract Years (2038-42) on the same terms incl. the Contract Price",
    "   (13.3% input). Lower bound: extend all 5 years or none; upper: each year separately. DQT and Optional Cargoes in the",
    "   extension years are not valued.",
    "Strips: collapsed into PV-weighted forwards (weight = cargoes x DF). A leg's strip vol = sqrt(rho*(sum wF sigma)^2 +",
    "   (1-rho)*sum (wF sigma)^2) / sum wF, rho = 'Intra-strip month corr' (1 = months move together: highest vol).",
    "Curves: Bloomberg CO / JKL snapshot, flat year on year past the last quote; from Summary 'Platts LT curves from year'",
    "   (2031) the Platts view: JKM = annual x 2028 monthly shape, Brent = annual flat by BRICE month (phases in over Q1).",
    "Vols: DeliveryOptionModel calibration; JKM vol = TTF vol; months past it use the model's Samuelson fill. Rescaled",
    "   with vols.horizon_vol to [today, decision] (45 days before the month, 31-Dec-2030, 31-Dec-2035). Static values:",
    "   changing a notice input moves the expiry but not the horizon vol - rebuild to recompute them.",
    "Correlation: JKM/Brent = calibrated TTF_M/Brent_M; 2032+ repeat 2031 month by month. Haircuts: Summary inputs.",
    "Options are valued separately: termination and extension interact, and the cargo options in 2033-37 vanish on termination.",
    "Rebuild: python BGN_LNG/adhoc_scripts/build_india_options_xlsm.py (needs Bloomberg).",
]


def main():
    built = pd.Timestamp(date.today())
    can = [pd.Period(f"{y}-{m:02d}", "M") for y in range(FIRST_CY, LAST_CY + 1) for m in OCT_MAR]
    opt = [pd.Period(f"{y}-{m:02d}", "M") for y in range(FIRST_CY, LAST_CY + 1) for m in APR_SEP]
    term = list(pd.period_range(f"{TERM_YEARS[0]}-01", f"{TERM_YEARS[-1]}-12", freq="M"))
    ext = list(pd.period_range(f"{EXT_YEARS[0]}-01", f"{EXT_YEARS[-1]}-12", freq="M"))
    all_months = list(pd.period_range(f"{FIRST_CY}-01", f"{EXT_YEARS[-1]}-12", freq="M"))
    curve_months = list(pd.period_range(all_months[0] - 4, all_months[-1] + 1, freq="M"))

    bbg = fetch_bloomberg(curve_months, [m for m in curve_months if m <= LAST_JKM], all_months)
    legs = Legs(bbg, built)
    vc = build_volcorr(legs, all_months)

    wb = load_workbook(TEMPLATE, keep_vba=True)
    summary = wb.worksheets[0]
    clear_sheet(summary)
    summary.title = "Summary"
    sheets = {n: wb.create_sheet(n) for n in ("Cancellation", "OptionalCargoes", "Termination", "Extension",
                                              "Curves", "LT_CURVES", "VolCorr", "Notes")}
    cfirst, clast = write_curves(sheets["Curves"], bbg, curve_months, built)
    write_lt(sheets["LT_CURVES"])
    vfirst, vlast = write_volcorr(sheets["VolCorr"], vc, built)
    R = Refs(cfirst, clast, vfirst, vlast)
    refs = {"cancel": write_slot_tab(sheets["Cancellation"], "cancel", can, R),
            "opt": write_slot_tab(sheets["OptionalCargoes"], "opt", opt, R),
            "term": write_strip_tab(sheets["Termination"], "term", term, R),
            "ext": write_strip_tab(sheets["Extension"], "ext", ext, R)}
    write_summary(summary, refs, built)
    n = sheets["Notes"]
    title(n, "Notes and assumptions", f"Built {built:%d-%b-%Y} by build_india_options_xlsm.py")
    for i, line in enumerate(NOTES):
        n.cell(4 + i, 1, line)
    n.column_dimensions["A"].width = 140
    wb.active = 0
    wb.save(OUTPUT)
    print(f"wrote {OUTPUT}")
    # USD/MMBtu columns are added through Excel, the same step used on a live workbook.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from add_usd_mmbtu_views import main as add_usd_mmbtu_views
    add_usd_mmbtu_views()


if __name__ == "__main__":
    main()
