"""Is a DES JKTC purchase (or sale) at 12.5% Brent fair against the JKM forward curve?

    python LNGDesk/deals/2026-11-23_des-jktc-12.5pct-brent/value.py            # pull, value, Excel check
    python LNGDesk/deals/2026-11-23_des-jktc-12.5pct-brent/value.py --no-excel

Per quarter (one cargo, delivery month unknown, so the quarter's three months):
    deal price  = slope x Brent(formula) + constant          Brent(formula) for month M = average
                                                              of Brent over the averaging window
    JKM         = average JKM settlement of the quarter + differential
    fair slope  = (JKM - constant) / Brent(formula)           the slope at which the deal = JKM
    P&L         = BGN margin x delivered TBtu                 M$ per cargo, undiscounted. BGN margin
                                                              = JKM - deal price when BGN buys (side:
                                                              buy), deal price - JKM when it sells,
                                                              less the finance and hedging costs
    costs       = (JKM + deal price) x days/365 x finance rate  finance, sale and purchase sides
                + fee per leg x legs                            hedging fees (Brent and JKM legs)
                + (deal price + JKM) x IM % x funding x months/12   IM on both legs
    net fair slope = the slope at which the P&L after costs is 0
Finance and hedging follow the Turkey LT deal (trader, 04-Dec-26); "Finance & Hedging" blocks under the deal.
Brent for calendar month M is the ICE Brent futures contract M+2 (the front month during M).

The workbook is laid out like the desk's FOB template (same styles). Two tabs, same layout:
"DES JKTC - Brent" on the last settlements (Bloomberg Brent futures, JKM settlement master) and
"DES JKTC-Brent LT Platts" on Platts' long-term nominal curves (annual Brent and an Asia row).
Each has the deal and the market value for the quarter in D3, the Market block with sources,
and a What-If data table over D3, one row per quarter. On the LT tab a toggle at the top (C1)
picks the Asia row, Asia Term or Asia Spot (trader, 24-Nov-26, Q19); the annual Platts table
under its Market block holds both. Excel is checked against this script, for every Asia row.
"""

from __future__ import annotations

import argparse
import sys
from copy import copy
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Side  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation, DataValidationList  # noqa: E402
from openpyxl.worksheet.formula import DataTableFormula  # noqa: E402

from LNGDesk import market_data as md  # noqa: E402
from LNGDesk.csv_out import write_csv  # noqa: E402

SHEET = "DES JKTC - Brent"              # forward settlements
LT_SHEET = "DES JKTC-Brent LT Platts"    # Platts long-term view (nominal)
TEMPLATE_SHEET = "Fair Value - FOB US"
ASIA_TOGGLE = "C1"                       # LT tab: the Platts Asia row in use (merged C1:D1)
ASIA_REF = "$C$1"
ASIA_ROWS = {   # what each Platts LT Asia row is (Platts file, "Forecast prices (annual, nom.)")
    "Asia Term": "oil-linked term contract average",
    "Asia Spot": "S&P Global Energy Asia spot price, the JKM",
}
FIRST_ROW = 7
# Net fair slope (K17): the deal price at which the margin after costs is 0, as a slope of Brent.
# f = C21/365*C22 (finance), g = C28 (IM rate per leg), h = C23*C24 (fees); G18 = JKM, C14 constant, C17 Brent.
FAIR_NET_BUY = "=((G18*(1-C21/365*C22-C28)-C23*C24)/(1+C21/365*C22+C28)-C14)/C17"
FAIR_NET_SELL = "=((G18*(1+C21/365*C22+C28)+C23*C24)/(1-C21/365*C22-C28)-C14)/C17"
TOLERANCE = 1e-9
THIN = Side(style="thin")

# Template cells whose formats this sheet reuses (FOB template, "Fair Value - FOB US").
STYLE_REFS = {
    "title": "B2", "bar": "B3", "bar_mid": "C3", "bar_date": "D3", "below_bar": "D4",
    "pnl_label": "B5", "pnl_value": "C5", "pnl_unit": "D5",
    "kpi_label": "J7", "kpi_value": "K7", "kpi_unit": "L7",
    "hdr": "B10", "hdr_mid": "C10", "hdr_end": "D10",
    "label": "B11", "input": "C11", "unit": "D11", "input_text": "C12", "unit_date": "D12",
    "value": "C13", "pct_input": "C44", "value_1dp": "C39",
    "bar_label": "B35", "bar_value": "C35", "bar_unit": "D35",
    "box_label": "N10", "box_value": "N11", "box_unit": "O11",
    "mkt_title": "Q2", "date_label": "Q3", "date_value": "R3", "hdr_month": "Q5", "mkt_hdr": "R5",
    "unit_month": "Q6", "mkt_unit": "R6", "mkt_month": "Q20", "mkt_value": "R30",
    "tbl_title": "Z2", "tbl_title_line": "AA2", "tbl_date_label": "Z3", "tbl_date_value": "AA3",
    "tbl_unit": "AB4", "tbl_hdr_month": "Z5", "tbl_hdr": "AB5", "tbl_row6": "AB6", "tbl_month": "Z8",
    "tbl_first": "AA8", "tbl_value": "AB8", "src_item": "B63", "src_text": "B64",
    "pick_label": "F7", "pick_value": "C12",   # as the FOB workbook's pickers (NWE Port, M+1 Blend)
}
# P&L table: column, header, unit, row-6 formula read by the data table, key in the check
TABLE = [
    ("AA", "QUARTER", "", "=D4", "quarter"),
    ("AB", "BRENT", "USD/BBL", "=C17", "brent_q"),
    ("AC", "DEAL PRICE", "USD/MMBTU", "=C18", "deal_price"),
    ("AD", "JKM", "USD/MMBTU", "=G18", "jkm_q"),
    ("AE", "DEAL - JKM", "USD/MMBTU", "=K14", "gap"),
    ("AF", "FAIR SLOPE", "% BRENT", "=K12", "fair_slope"),
    ("AG", "FIN + HEDGE", "USD/MMBTU", "=G28", "costs"),
    ("AH", "NET FAIR SLOPE", "% BRENT", "=K17", "fair_slope_net"),
    ("AI", "P&L / cargo", "MUSD", "=K18", "pnl"),
]
WIDTHS = {"A": 2, "B": 18, "C": 10.5, "D": 8.5, "E": 3, "F": 18, "G": 10.5, "H": 8.5, "I": 3, "J": 16,
          "K": 10.5, "L": 8.5, "M": 3, "N": 16, "O": 5, "P": 3, "Q": 10, "R": 10, "S": 11, "T": 12,
          "U": 10, "V": 34, "W": 3, "X": 3, "Y": 3, "Z": 11, "AA": 10.5, "AB": 9, "AC": 10, "AD": 9,
          "AE": 10, "AF": 10, "AG": 10, "AH": 10, "AI": 10}


# --- Data -----------------------------------------------------------------------------


def _months(first, last) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(str(first)), pd.Timestamp(str(last)), freq="MS"))


def _shift(month: pd.Timestamp, n: int) -> pd.Timestamp:
    return month + pd.DateOffset(months=n)


def pull_market(cfg: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    """Brent (by calendar month) and JKM, each tagged with its source. Returns market, sources, warnings."""
    from Data.lng_report.daily_market_data_reporting import resolve_jkm_master_path

    deal, mkt = cfg["deal"], cfg["market"]
    first_delivery = pd.Timestamp(str(deal["first_quarter"]))
    last_delivery = _shift(pd.Timestamp(str(deal["last_quarter"])), 2)
    months = _months(_shift(first_delivery, -mkt["months_before_first_delivery"]), last_delivery)

    b = mkt["brent"]
    offset = b["contract_offset_months"]
    contracts = [_shift(m, offset) for m in months]
    print("Pulling Brent from Bloomberg ...")
    brent = md.bbg_monthly_curve(b["root"], contracts, b["field"], b["date_field"], "ICE Brent futures",
                                 yellow_key=b["yellow_key"])
    brent_by_month = pd.Series({m: brent.values[c] for m, c in zip(months, contracts)})
    contract_code = {m: brent.per_month_id[c].split()[0] for m, c in zip(months, contracts)}

    print("Reading JKM from the settlement master ...")
    master = pd.read_csv(resolve_jkm_master_path())
    latest = master[master["settlement_date"] == master["settlement_date"].max()]
    latest = latest[latest["month_iso"].astype(str).str.match(r"^\d{4}-\d{2}$")]  # months, not "bal:Jan"
    last_quoted = pd.Timestamp(latest["month_iso"].max() + "-01")
    quoted = [m for m in months if m <= last_quoted]
    jkm, warnings = md.jkm_settlements(quoted, {"xlsx_crosscheck": mkt["jkm"].get("xlsx_crosscheck")})
    jkm_values, jkm_source = {}, {}
    for m in months:
        if m <= last_quoted:
            jkm_values[m], jkm_source[m] = jkm.values[m], f"JKM master {jkm.as_of:%d-%b-%y}"
        else:  # Q13: repeat the last 12 quoted months, same month of the year
            src = _shift(last_quoted, -((last_quoted.month - m.month) % 12))
            jkm_values[m], jkm_source[m] = jkm.values[src], f"Repeat of {src:%b-%y} (desk)"
    market = pd.DataFrame({"brent_id": pd.Series(contract_code), "brent": brent_by_month,
                           "jkm": pd.Series(jkm_values), "source": pd.Series(jkm_source)})
    if brent.as_of != jkm.as_of:
        warnings.append(f"Brent is settled {brent.as_of:%d-%b-%y} but JKM {jkm.as_of:%d-%b-%y}")
    repeated = [m for m in months if m > last_quoted]
    sources = dict(
        brent=brent, jkm=jkm, last_quoted=last_quoted,
        repeat_span=f"{repeated[0]:%b-%y}..{repeated[-1]:%b-%y}" if repeated else "",
        repeat_from=f"{_shift(last_quoted, -11):%b-%y}..{last_quoted:%b-%y}")
    return market.sort_index(), sources, warnings


def _sheet_rows(path: Path, sheet: str) -> tuple[list[tuple], list[tuple]]:
    """Cell values and formulas of one sheet. The desk folder's files are often open in Excel:
    when the file is locked, read a copy of it instead."""
    import shutil
    import tempfile

    try:
        book = load_workbook(path, read_only=True, data_only=True)
    except PermissionError:
        copy_path = Path(tempfile.mkdtemp(prefix="platts_lt_")) / path.name
        shutil.copyfile(path, copy_path)
        print(f"  {path.name} is locked (open in Excel?): reading a copy")
        path, book = copy_path, load_workbook(copy_path, read_only=True, data_only=True)
    values = list(book[sheet].iter_rows(values_only=True))
    formulas = list(load_workbook(path, read_only=True)[sheet].iter_rows(values_only=True))
    return values, formulas


def pull_platts_lt(cfg: dict, months: list[pd.Timestamp]) -> tuple[pd.DataFrame, dict]:
    """Brent and the Asia rows (Asia Term, Asia Spot) from the newest Platts long-term file:
    annual, nominal $.

    Returns the annual table (index year; columns Brent and each Asia row, in config order)
    and its source details. A row's "Date updated" that is a formula (Platts writes =TODAY()
    for the Asia rows) is not a real date and is returned as None.
    """
    import re

    lt = cfg["market"]["platts_lt"]
    asia_rows = list(lt["asia_rows"])
    if lt["asia_row_default"] not in asia_rows:
        raise ValueError(f"asia_row_default {lt['asia_row_default']!r} is not one of asia_rows {asia_rows}")
    files = sorted(Path(lt["folder"]).glob(lt["file_glob"]))
    if not files:
        raise RuntimeError(f"No Platts LT file {lt['file_glob']} in {lt['folder']}")
    path = files[-1]                                   # names end _YYYY_MM_DD, so the last is the newest
    stamp = re.search(r"(\d{4})_(\d{2})_(\d{2})", path.name)
    file_date = date(*map(int, stamp.groups())) if stamp else None
    print(f"Reading Platts LT curves from {path.name} ...")
    rows, formulas = _sheet_rows(path, lt["sheet"])
    header = next(r for r in rows if r[1] == "Importer")
    years = {int(v): i for i, v in enumerate(header) if i > 6 and v is not None and str(v).isdigit()}

    def series(name):
        at = next((k for k, r in enumerate(rows) if r[1] == name), None)
        if at is None:
            raise RuntimeError(f"{path.name} sheet {lt['sheet']!r} has no row {name!r}")
        row, updated = rows[at], formulas[at][4]
        values = {y: float(row[i]) for y, i in years.items() if isinstance(row[i], (int, float))}
        dated = not (isinstance(updated, str) and updated.startswith("="))
        return dict(values=values, units=row[3], lt_updated=row[4] if dated else None, source=row[6])

    info = {name: series(name) for name in [lt["brent_row"], *asia_rows]}
    units = {name: s["units"] for name, s in info.items()}
    if units[lt["brent_row"]] != "$/bbl" or any(units[name] != "$/MMBtu" for name in asia_rows):
        raise RuntimeError(f"Unexpected units in {path.name}: {units}")
    needed = sorted({m.year for m in months})
    missing = {name: [y for y in needed if y not in s["values"]] for name, s in info.items()}
    if any(missing.values()):
        raise RuntimeError(f"{path.name} is missing years: { {k: v for k, v in missing.items() if v} }")
    annual = pd.DataFrame({("Brent" if name == lt["brent_row"] else name): {y: s["values"][y] for y in needed}
                           for name, s in info.items()})
    annual.index.name = "year"
    return annual, dict(path=path, file_date=file_date, sheet=lt["sheet"], info=info, brent_row=lt["brent_row"],
                        asia_rows=asia_rows, default=lt["asia_row_default"])


def lt_market(annual: pd.DataFrame, months: list[pd.Timestamp], asia_row: str, tag: str) -> pd.DataFrame:
    """The monthly market of the LT tab for one Asia row: every month takes its year's value."""
    return pd.DataFrame({
        "brent_id": {m: f"Platts {m.year}" for m in months},
        "brent": {m: float(annual.at[m.year, "Brent"]) for m in months},
        "jkm": {m: float(annual.at[m.year, asia_row]) for m in months},
        "source": {m: f"Platts LT {tag}, annual {m.year}" for m in months},
    }).sort_index()


# --- Valuation ------------------------------------------------------------------------


def cost_rates(costs: dict) -> tuple[float, float, float]:
    """(f, g, h): finance share of each side's price, IM share of each leg's price, hedging fees $/MMBtu."""
    f = costs["payment_days"] / 365 * costs["finance_rate"]
    g = costs["im_pct_of_notional"] * costs["funding_rate"] * costs["hedge_months_before_delivery"] / 12
    h = costs["fee_per_leg_usd_mmbtu"] * costs["legs"]
    return f, g, h


def net_fair_slope(jkm: float, brent: float, const: float, costs: dict, buy: bool) -> float:
    """Slope at which the margin after finance and hedging costs is zero."""
    f, g, h = cost_rates(costs)
    price = (jkm * (1 - f - g) - h) / (1 + f + g) if buy else (jkm * (1 + f + g) + h) / (1 - f - g)
    return (price - const) / brent


def value_quarters(market: pd.DataFrame, deal: dict, costs: dict) -> pd.DataFrame:
    n, lag = int(deal["brent_averaging_months"]), int(deal["brent_lag_months"])
    slope, const = float(deal["slope_of_brent"]), float(deal["constant_usd_mmbtu"])
    vol, prem = float(deal["cargo_tbtu_delivered"]), float(deal["jkm_premium_usd_mmbtu"])
    buy = deal.get("side", "sell") == "buy"
    sign = 1 if buy else -1                                   # BGN margin = sign x (JKM - deal price)
    f, g, h = cost_rates(costs)

    def brent_formula(m):
        window = [_shift(m, -lag - k) for k in range(n)]
        return sum(market.at[w, "brent"] for w in window) / n

    rows = []
    for q in pd.date_range(pd.Timestamp(str(deal["first_quarter"])), pd.Timestamp(str(deal["last_quarter"])),
                           freq="3MS"):
        months = [_shift(q, i) for i in range(3)]
        brent_q = sum(brent_formula(m) for m in months) / 3
        jkm_q = sum(market.at[m, "jkm"] for m in months) / 3 + prem
        deal_price = slope * brent_q + const
        margin = sign * (jkm_q - deal_price)
        cost = (deal_price + jkm_q) * (f + g) + h   # finance on both sides, IM on both legs, fees
        rows.append(dict(quarter_start=q, quarter=f"Q{(q.month - 1) // 3 + 1}-{q.year % 100:02d}",
                         brent_q=brent_q, deal_price=deal_price, jkm_q=jkm_q, gap=margin,
                         fair_slope=(jkm_q - const) / brent_q, costs=cost,
                         fair_slope_net=net_fair_slope(jkm_q, brent_q, const, costs, buy),
                         pnl_gross=margin * vol, pnl=(margin - cost) * vol))
    return pd.DataFrame(rows).set_index("quarter_start")


# --- Workbook -------------------------------------------------------------------------


def _put(ws, ref, value, style, *, fmt=None, bottom=False, align=None):
    cell = ws[ref]
    cell._style = copy(style)
    cell.value = value
    if fmt is not None:
        cell.number_format = fmt
    if bottom:
        b = cell.border
        cell.border = Border(left=b.left, right=b.right, top=b.top, bottom=THIN)
    if align is not None:
        cell.alignment = Alignment(horizontal=align, vertical=cell.alignment.vertical)


def _block(ws, st, cols, title, rows, bar, top=10):
    """A template block: header bar (row ``top``), seven label/value/unit rows, a closing green bar."""
    lab, val, unit = cols
    _put(ws, f"{lab}{top}", title, st["hdr"])
    _put(ws, f"{val}{top}", None, st["hdr_mid"])
    _put(ws, f"{unit}{top}", None, st["hdr_end"])
    ws.merge_cells(f"{lab}{top}:{val}{top}")  # as in the template (B10:C10)
    for r in range(top + 1, top + 8):
        label, value, u, kind = rows.get(r, (None, None, None, "value"))
        _put(ws, f"{lab}{r}", label, st["label"])
        style = {"input": st["input"], "pct": st["pct_input"], "text": st["input_text"]}.get(kind, st["value"])
        _put(ws, f"{val}{r}", value, style, fmt="0.00%" if kind in ("pct", "pct_value") else None)
        _put(ws, f"{unit}{r}", u, st["unit_date"] if kind == "text" else st["unit"])
        if kind == "text":
            ws[f"{unit}{r}"].number_format = "mmm-yy"
        if kind == "int":
            ws[f"{val}{r}"]._style = copy(st["input"])
            ws[f"{val}{r}"].number_format = "0"
    label, value, u, fmt = bar
    _put(ws, f"{lab}{top + 8}", label, st["bar_label"])
    _put(ws, f"{val}{top + 8}", value, st["bar_value"], fmt=fmt)
    _put(ws, f"{unit}{top + 8}", u, st["bar_unit"])


def _write_picker(ws, st, label_ref: str, label: str, value_ref: str, value: str) -> None:
    """A label and a merged two-cell choice on row 1, as the FOB workbook's pickers."""
    hair = Side(style="hair")
    second = ws.cell(ws[value_ref].row, ws[value_ref].column + 1).coordinate
    _put(ws, label_ref, label, st["pick_label"])
    for ref, right in ((value_ref, None), (second, hair)):
        _put(ws, ref, value if ref == value_ref else None, st["pick_value"], fmt="General", align="right")
        ws[ref].border = Border(top=hair, bottom=hair, right=right)
    ws.merge_cells(f"{value_ref}:{second}")


def _write_annual_table(ws, st, annual: pd.DataFrame, top: int) -> dict:
    """LT tab: Platts' annual values (Brent and every Asia row) under the Market block, laid out
    like it (title, header, unit, one row per year). Returns the ranges the Market block reads."""
    cols = ["R", "S", "T", "U", "V"][:len(annual.columns)]
    hdr, unit_row, first = top + 2, top + 3, top + 4
    last = first + len(annual) - 1
    _put(ws, f"Q{top}", "Platts LT, annual (nominal)", st["mkt_title"])
    _put(ws, f"Q{hdr}", "Year", st["hdr_month"])
    _put(ws, f"Q{unit_row}", None, st["unit_month"])
    for col, name in zip(cols, annual.columns):
        _put(ws, f"{col}{hdr}", name, st["mkt_hdr"])
        _put(ws, f"{col}{unit_row}", "USD/bbl" if name == "Brent" else "USD/MMBtu", st["mkt_unit"])
    for i, (year, values) in enumerate(annual.iterrows()):
        r = first + i
        _put(ws, f"Q{r}", int(year), st["mkt_month"], fmt="0", bottom=r == last)
        for col, name in zip(cols, annual.columns):
            _put(ws, f"{col}{r}", float(values[name]), st["mkt_value"], fmt="0.00" if name == "Brent" else "0.000",
                 bottom=r == last)
    asia = [c for c, name in zip(cols, annual.columns) if name != "Brent"]
    return dict(years=f"$Q${first}:$Q${last}", brent=f"$R${first}:$R${last}",
                asia=f"${asia[0]}${first}:${asia[-1]}${last}", asia_names=f"${asia[0]}${hdr}:${asia[-1]}${hdr}",
                last=last)


def _write_tab(ws, st, cfg: dict, tab: dict) -> None:
    """One deal tab: blocks for the quarter in D3, Market block, Sources, What-If table.

    A tab with a ``toggle`` (the LT tab) gets the Asia row picker in B1:D1 and the annual Platts
    table under its Market block; its monthly Brent and Asia prices are formulas on that table.
    """
    deal = cfg["deal"]
    buy = deal.get("side", "sell") == "buy"
    market, quarters = tab["market"], tab["quarters"]
    toggle = tab.get("toggle")
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    for col, width in WIDTHS.items():
        ws.column_dimensions[col].width = width

    months = list(market.index)
    m_last = FIRST_ROW + len(months) - 1
    q_list = list(quarters.index)
    t_last = FIRST_ROW + len(q_list) - 1
    month_rng = f"$Q${FIRST_ROW}:$Q${m_last}"

    def named(before: str = "", after: str = "", upper: bool = False) -> str:
        """A label that names the market leg: "JKM", or on the LT tab the Asia row picked in C1."""
        if toggle is None:
            text = f"{before}JKM{after}"
            return text.upper() if upper else text
        case = str.upper if upper else str
        parts = [f'"{case(before)}"'] * bool(before) + [f"UPPER({ASIA_REF})" if upper else ASIA_REF]
        return "=" + "&".join(parts + [f'"{case(after)}"'] * bool(after))

    if toggle is not None:
        _write_picker(ws, st, "B1", toggle["label"], ASIA_TOGGLE, toggle["default"])

    def quarter_avg(col: str) -> str:
        return (f"AVERAGEIFS(${col}${FIRST_ROW}:${col}${m_last},{month_rng},\">=\"&$D$3,"
                f"{month_rng},\"<=\"&EDATE($D$3,2))")

    # Top bars and P&L lines (rows 2-7)
    for col, text in (("B", "BGN Purchase" if buy else "BGN Sale"), ("F", "Market Value" if buy else "Alternative"),
                      ("J", "Fair Value")):
        _put(ws, f"{col}2", text, st["title"])
    for (lab, mid, end), text, date_value in ((("B", "C", "D"), f"{'Buy' if buy else 'Sale'} DES JKTC - Brent",
                                               q_list[0].to_pydatetime()),
                                              (("F", "G", "H"), tab["jkm_bar"], "=$D$3"),
                                              (("J", "K", "L"), named("Deal vs "), "=$D$3")):
        _put(ws, f"{lab}3", text, st["bar"])
        _put(ws, f"{mid}3", None, st["bar_mid"])
        _put(ws, f"{end}3", date_value, st["bar_date"])
    _put(ws, "D4", '="Q"&ROUNDUP(MONTH($D$3)/3,0)&"-"&RIGHT(YEAR($D$3),2)', st["below_bar"], fmt="General",
         align="right")
    for (lab, val, unit), label, formula in ((("B", "C", "D"), "Cost" if buy else "Revenue", "=C18*C11"),
                                             (("F", "G", "H"), named("Value at ") if buy else "Revenue", "=G18*G11"),
                                             (("J", "K", "L"), "P&L (net)", "=K18")):
        _put(ws, f"{lab}5", label, st["pnl_label"])
        _put(ws, f"{val}5", formula, st["pnl_value"])
        _put(ws, f"{unit}5", "M$", st["pnl_unit"])
    _put(ws, "J7", "Fair Slope (net)", st["kpi_label"])
    _put(ws, "K7", "=K17", st["kpi_value"], fmt="0.00%")
    _put(ws, "L7", "Brent", st["kpi_unit"])

    # The three blocks (rows 10-18)
    _block(ws, st, ("B", "C", "D"), f"BGN {'buys' if buy else 'sells'} DES JKTC - Brent", {
        11: ("Delivered Qty", deal["cargo_tbtu_delivered"], "TBtu", "input"),
        12: ("Indexation", "Brent", "=$D$3", "text"),
        13: ("Slope", deal["slope_of_brent"], "of Brent", "pct"),
        14: ("Constant (+/-)", deal["constant_usd_mmbtu"], "$/MMBtu", "input"),
        15: ("Brent Averaging", deal["brent_averaging_months"], "months", "int"),
        16: ("Brent Lag", deal["brent_lag_months"], "months", "int"),
        17: ("Brent (formula)", "=" + quarter_avg("U"), "$/bbl", "value"),
    }, ("Purchase Price" if buy else "Selling Price", "=C13*C17+C14", "$/MMBtu", None))
    _block(ws, st, ("F", "G", "H"), tab["jkm_block"], {
        11: ("Delivered Qty", "=+$C$11", "TBtu", "value"),
        12: ("Indexation", named(), "=$D$3", "text"),
        13: ("Index Price", "=" + quarter_avg("T"), "$/MMBtu", "value"),
        14: ("Premium (+)/discount (-)", deal["jkm_premium_usd_mmbtu"], "$/MMBtu", "input"),
    }, (named(after=" Price") if buy else "Selling Price", "=G13+G14", "$/MMBtu", None))
    _block(ws, st, ("J", "K", "L"), "Fair Value", {
        11: ("Deal Slope", "=C13", "of Brent", "pct_value"),
        12: ("Fair Slope", "=(G18-C14)/C17", "of Brent", "pct_value"),
        13: ("Fair - Deal Slope", "=K12-K11", "of Brent", "pct_value") if buy
        else ("Deal - Fair Slope", "=K11-K12", "of Brent", "pct_value"),
        14: (named(after=" - Deal"), "=G18-C18", "$/MMBtu", "value") if buy
        else (named("Deal - "), "=C18-G18", "$/MMBtu", "value"),
        15: ("Finance & Hedging (-)", "=-G28", "$/MMBtu", "value"),
        16: ("Net Margin", "=K14+K15", "$/MMBtu", "value"),
        17: ("Fair Slope (net)", FAIR_NET_BUY if buy else FAIR_NET_SELL, "of Brent", "pct_value"),
    }, ("P&L / cargo", "=K16*C11", "M$", None))

    # Finance & hedging (rows 20-28): inputs under the deal, costs per MMBtu under the market leg
    costs = cfg["costs"]
    _block(ws, st, ("B", "C", "D"), "Finance & Hedging", {
        21: ("Payment Days", costs["payment_days"], "days", "int"),
        22: ("Finance Rate", costs["finance_rate"], "p.a.", "pct"),
        23: ("Hedge Fee per Leg", costs["fee_per_leg_usd_mmbtu"], "$/MMBtu", "input"),
        24: ("Hedge Legs", costs["legs"], "legs", "int"),
        25: ("IM per Leg", costs["im_pct_of_notional"], "of notional", "pct"),
        26: ("IM Funding Rate", costs["funding_rate"], "p.a.", "pct"),
        27: ("Hedge Months Ahead", costs["hedge_months_before_delivery"], "months", "int"),
    }, ("IM Cost Rate", "=C25*C26*C27/12", "of price", "0.00%"), top=20)
    _block(ws, st, ("F", "G", "H"), "Finance & Hedging Costs", {
        21: (named("Finance (sale @ ", ")") if buy else "Finance (sale @ deal)",
             f"={'G18' if buy else 'C18'}*C21/365*C22", "$/MMBtu", "value"),
        22: ("Finance (buy from IRH)" if buy else named("Finance (buy @ ", ")"),
             f"={'C18' if buy else 'G18'}*C21/365*C22", "$/MMBtu", "value"),
        23: ("Hedging Fees", "=C23*C24", "$/MMBtu", "value"),
        24: ("IM, Brent Leg", "=C18*C28", "$/MMBtu", "value"),
        25: (named("IM, ", " Leg"), "=G18*C28", "$/MMBtu", "value"),
    }, ("Total Costs", "=SUM(G21:G25)", "$/MMBtu", None), top=20)

    # Yearly P&L boxes (column N), as in the template
    years = sorted({q.year for q in q_list})
    used = []
    for i, year in enumerate(years):
        rows = [FIRST_ROW + j for j, q in enumerate(q_list) if q.year == year]
        _put(ws, f"N{7 + 3 * i}", f"{year} P&L ({len(rows)} cargoes)", st["box_label"])
        _put(ws, f"N{8 + 3 * i}", "=" + "+".join(f"AI{r}" for r in rows), st["box_value"])
        _put(ws, f"O{8 + 3 * i}", "M$", st["box_unit"])
        used.append(f"N{8 + 3 * i}")
    total_row = 8 + 3 * len(years)
    _put(ws, f"N{total_row}", f"Total P&L ({len(q_list)} cargoes)", st["box_label"])
    _put(ws, f"N{total_row + 1}", "=" + "+".join(used), st["box_value"])
    _put(ws, f"O{total_row + 1}", "M$", st["box_unit"])

    # Market block (Q:V)
    _put(ws, "Q2", "Market", st["mkt_title"])
    _put(ws, "Q3", tab["date_label"], st["date_label"])
    _put(ws, "R3", datetime.combine(tab["date"], datetime.min.time()), st["date_value"])
    for col, (text, unit) in tab["heads"].items():
        _put(ws, f"{col}5", text, st["hdr_month"] if col == "Q" else st["mkt_hdr"])
        _put(ws, f"{col}6", unit, st["unit_month"] if col == "Q" else st["mkt_unit"])
    annual = _write_annual_table(ws, st, toggle["annual"], m_last + 3) if toggle is not None else None
    for i, m in enumerate(months):
        r = FIRST_ROW + i
        line = m.month == 12 or r == m_last
        brent, jkm = float(market.at[m, "brent"]), float(market.at[m, "jkm"])
        if annual is not None:   # the year's Platts value; the Asia row is the one picked in C1
            year = f"MATCH(YEAR($Q{r}),{annual['years']},0)"
            brent = f"=INDEX({annual['brent']},{year})"
            jkm = f"=INDEX({annual['asia']},{year},MATCH({ASIA_REF},{annual['asia_names']},0))"
        _put(ws, f"Q{r}", m.to_pydatetime(), st["mkt_month"], bottom=line)
        _put(ws, f"R{r}", market.at[m, "brent_id"], st["mkt_value"], fmt="General", bottom=line)
        _put(ws, f"S{r}", brent, st["mkt_value"], fmt="0.00", bottom=line)
        _put(ws, f"T{r}", jkm, st["mkt_value"], fmt="0.000", bottom=line)
        start, end = f'EDATE(Q{r},-$C$16-$C$15+1)', f"EDATE(Q{r},-$C$16)"
        window = f'{month_rng},">="&{start},{month_rng},"<="&{end}'
        _put(ws, f"U{r}", f"=IF(COUNTIFS({window})<$C$15,NA(),"
                          f"AVERAGEIFS($S${FIRST_ROW}:$S${m_last},{window}))", st["mkt_value"], fmt="0.00",
             bottom=line)
        _put(ws, f"V{r}", market.at[m, "source"], st["mkt_value"], fmt="General", bottom=line, align="left")

    # Sources box under the Market block
    lines = list(tab["lines"]) + [
        ("Deal", f"{deal['slope_of_brent']:.1%} Brent + {deal['constant_usd_mmbtu']:.2f}, Brent averaged over "
                 f"{deal['brent_averaging_months']} month(s), lag {deal['brent_lag_months']}; one cargo per "
                 f"quarter {quarters['quarter'].iloc[0]}..{quarters['quarter'].iloc[-1]}, "
                 f"{deal['cargo_tbtu_delivered']:g} TBtu delivered; BGN {'buys' if buy else 'sells'} (trader, 23-Nov-26)"),
        ("Valuation", "Quarter average of both legs (delivery month not fixed); P&L undiscounted, after finance "
                      "and hedging costs, > 0 = BGN " + ("buys below" if buy else "sells above") + f" {tab['vs']}"),
        ("Costs", f"As the Turkey LT deal (trader, 04-Dec-26): finance = (JKM + deal price) x "
                  f"{cfg['costs']['payment_days']} days/365 x {cfg['costs']['finance_rate']:.1%}; hedging "
                  f"{cfg['costs']['fee_per_leg_usd_mmbtu']:.2f} $/MMBtu x {cfg['costs']['legs']} legs (Brent, JKM); IM "
                  f"{cfg['costs']['im_pct_of_notional']:.0%} of each leg funded at {cfg['costs']['funding_rate']:.1%} for "
                  f"{cfg['costs']['hedge_months_before_delivery']} months. Fee, IM % and days are defaults to confirm"),
    ] + [("Note", w) for w in tab["notes"]]
    top = (annual["last"] if annual is not None else m_last) + 3
    _put(ws, f"Q{top}", "Sources", st["mkt_title"])
    for i, (item, text) in enumerate(lines, start=1):
        _put(ws, f"Q{top + i}", item, st["src_item"])
        _put(ws, f"R{top + i}", text, st["src_text"])

    # P&L table (Z:AG): What-If data table over D3, one row per quarter
    _put(ws, "Z2", tab["table_title"], st["tbl_title"])
    for col, *_ in TABLE:
        _put(ws, f"{col}2", None, st["tbl_title_line"])
    _put(ws, "Z3", "=Q3", st["tbl_date_label"])
    _put(ws, "AA3", "=R3", st["tbl_date_value"])
    _put(ws, "Z5", "Quarter Start", st["tbl_hdr_month"])
    for col, header, unit, formula, _ in TABLE:
        if col == "AD":
            header = named(upper=True)
        if col == "AE":
            header = named(after=" - DEAL", upper=True) if buy else named("DEAL - ", upper=True)
        _put(ws, f"{col}4", unit or None, st["tbl_unit"])
        _put(ws, f"{col}5", header, st["tbl_hdr"])
        _put(ws, f"{col}6", formula, st["tbl_row6"])
    for i, q in enumerate(q_list):
        r = FIRST_ROW + i
        line = q.month == 10 or r == t_last
        _put(ws, f"Z{r}", q.to_pydatetime(), st["tbl_month"], bottom=line)
        for col, *_rest, key in TABLE:
            style = st["tbl_first"] if col == "AA" else st["tbl_value"]
            fmt = "General" if key == "quarter" else "0.00%" if key.startswith("fair_slope") else "0.00"
            _put(ws, f"{col}{r}", None, style, fmt=fmt, bottom=line, align="center" if key == "quarter" else None)
    ws["AA7"] = DataTableFormula(ref=f"AA{FIRST_ROW}:{TABLE[-1][0]}{t_last}", r1="D3")
    tot = t_last + 1
    rng = lambda c: f"{c}{FIRST_ROW}:{c}{t_last}"  # noqa: E731
    totals = {"Z": "Total", "AA": f"{len(q_list)} cargoes", "AB": f"=AVERAGE({rng('AB')})",
              "AC": f"=AVERAGE({rng('AC')})", "AD": f"=AVERAGE({rng('AD')})", "AE": f"=AVERAGE({rng('AE')})",
              "AF": f"=(AVERAGE({rng('AD')})-$C$14)/AVERAGE({rng('AB')})", "AG": f"=AVERAGE({rng('AG')})",
              "AH": ((FAIR_NET_BUY if buy else FAIR_NET_SELL).replace("G18", f"AVERAGE({rng('AD')})")
                     .replace("C17", f"AVERAGE({rng('AB')})")),
              "AI": f"=SUM({rng('AI')})"}
    for col, value in totals.items():
        style = st["bar_label"] if col in ("Z", "AA") else st["bar_value"]
        _put(ws, f"{col}{tot}", value, style, fmt="0.00%" if col in ("AF", "AH") else None)

    # D3 picks the quarter; the data table feeds it each quarter start
    ws.data_validations = DataValidationList()
    pick = DataValidation(type="list", formula1=f"$Z${FIRST_ROW}:$Z${t_last}")
    pick.add("D3")
    ws.data_validations.append(pick)
    if annual is not None:   # C1 lists the Asia rows of the annual table's header
        rows = DataValidation(type="list", formula1=annual["asia_names"])
        rows.add(ASIA_TOGGLE)
        ws.data_validations.append(rows)


def write_workbook(path: Path, cfg: dict, tabs: list[dict]) -> None:
    """One tab per entry of ``tabs`` (name, market, quarters, labels, source lines), template styles."""
    wb = load_workbook(REPO / cfg["workbook_template"])
    tpl = wb[TEMPLATE_SHEET]
    st = {k: copy(tpl[ref]._style) for k, ref in STYLE_REFS.items()}
    for tab in tabs:
        _write_tab(wb.create_sheet(tab["name"]), st, cfg, tab)
    for name in list(wb.sheetnames):
        if name not in {t["name"] for t in tabs}:
            del wb[name]
    wb.active = 0
    wb.defined_names.clear()
    wb._external_links = []
    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)


def _states(tab: dict) -> list[tuple[str | None, pd.DataFrame]]:
    """(toggle value, Python quarters) to check: one per Asia row on the LT tab, default first."""
    toggle = tab.get("toggle")
    if toggle is None:
        return [(None, tab["quarters"])]
    return [(row, toggle["quarters"][row]) for row in toggle["rows"]]


def excel_check(path: Path, tabs: list[dict]) -> tuple[bool, str]:
    """Recalculate in Excel (the data tables need Excel) and compare each tab's table with Python,
    for every value of the LT tab's toggle. Saves the book on its defaults."""
    import xlwings as xw

    blocks = {}
    app = xw.App(visible=False, add_book=False)
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.Calculation = -4105          # automatic, data tables included
        for tab in tabs:
            sheet = book.sheets[tab["name"]]
            last = FIRST_ROW + len(tab["quarters"]) - 1
            for value, _ in _states(tab):
                if value is not None:
                    sheet.range(ASIA_TOGGLE).value = value
                app.api.CalculateFull()
                blocks[(tab["name"], value)] = sheet.range(f"Z{FIRST_ROW}:{TABLE[-1][0]}{last}").value
            if tab.get("toggle") is not None:
                sheet.range(ASIA_TOGGLE).value = tab["toggle"]["default"]
        app.api.CalculateFull()
        book.sheets[0].activate()
        book.save()
        book.close()
    finally:
        app.quit()
    ok, parts = True, []
    numeric = [key for *_, key in TABLE if key != "quarter"]
    for tab in tabs:
        for value, quarters in _states(tab):
            frame = pd.DataFrame(blocks[(tab["name"], value)], columns=["quarter_start", *[key for *_, key in TABLE]])
            frame["quarter_start"] = pd.to_datetime(frame["quarter_start"])
            frame = frame.set_index("quarter_start").reindex(quarters.index)
            worst = max((frame[k].astype(float) - quarters[k]).abs().max() for k in numeric)
            labels_ok = bool((frame["quarter"] == quarters["quarter"]).all())
            ok &= bool(worst < TOLERANCE and labels_ok)
            parts.append(f"'{tab['name']}'{f' {value}' if value else ''} {len(frame)} quarters, max |Excel - Python| "
                         f"= {worst:.1e}" + ("" if labels_ok else ", quarter labels differ"))
    return ok, ("OK: " if ok else "MISMATCH: ") + "; ".join(parts)


def _output_path(stem: str, settled: date) -> Path:
    path = HERE / f"{stem}_{settled.isoformat()}.xlsx"
    version = 2
    while path.exists():
        path = HERE / f"{stem}_{settled.isoformat()}_v{version}.xlsx"
        version += 1
    return path


def _summary(title: str, quarters: pd.DataFrame, deal: dict, costs: dict, vs: str = "JKM") -> None:
    fair = (quarters["jkm_q"].mean() - deal["constant_usd_mmbtu"]) / quarters["brent_q"].mean()
    fair_net = net_fair_slope(quarters["jkm_q"].mean(), quarters["brent_q"].mean(), deal["constant_usd_mmbtu"],
                              costs, deal.get("side", "sell") == "buy")
    table = quarters.set_index("quarter")[["brent_q", "deal_price", "jkm_q", "gap", "fair_slope", "costs",
                                           "fair_slope_net", "pnl_gross", "pnl"]]
    with pd.option_context("display.width", 140, "display.float_format", lambda v: f"{v:,.3f}"):
        print(f"\n{title}: {len(quarters)} cargoes x {deal['cargo_tbtu_delivered']:g} TBtu, P&L in M$ (undiscounted)\n")
        print(table.to_string())
    print(f"Whole deal: fair slope {fair:.2%} gross, {fair_net:.2%} net of costs, vs deal {deal['slope_of_brent']:.2%}; "
          f"average BGN margin vs {vs} {quarters['gap'].mean():+.3f} $/MMBtu, costs {quarters['costs'].mean():.3f}; "
          f"total P&L {quarters['pnl_gross'].sum():+,.1f} M$ gross, {quarters['pnl'].sum():+,.1f} M$ net "
          f"({'BGN buys' if deal.get('side', 'sell') == 'buy' else 'BGN sells'}; > 0 = good for BGN)")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-excel", action="store_true", help="skip the Excel recalculation and check")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    deal = cfg["deal"]
    market, sources, warnings = pull_market(cfg)
    quarters = value_quarters(market, deal, cfg["costs"])
    lt_annual, lt = pull_platts_lt(cfg, list(market.index))
    lt_tag = f"{lt['file_date']:%d-%b-%y}" if lt["file_date"] else lt["path"].name
    default = lt["default"]
    asia_rows = [default] + [row for row in lt["asia_rows"] if row != default]   # default first
    lt_markets = {row: lt_market(lt_annual, list(market.index), row, lt_tag) for row in asia_rows}
    lt_q = {row: value_quarters(lt_markets[row], deal, cfg["costs"]) for row in asia_rows}

    brent, jkm = sources["brent"], sources["jkm"]
    fwd_lines = [
        ("Brent", f"Bloomberg {brent.identifier} {brent.field}, settled {brent.as_of:%d-%b-%y}. Month M = "
                  f"contract M+{cfg['market']['brent']['contract_offset_months']} (front month during M)"),
        ("JKM", f"JKM settlement master ({Path(jkm.identifier).name}), settlement {jkm.as_of:%d-%b-%y}, "
                f"quoted to {sources['last_quoted']:%b-%y}"),
    ]
    if sources["repeat_span"]:
        fwd_lines.append(("JKM tail", f"{sources['repeat_span']}: repeat of the {sources['repeat_from']} "
                                      "settlements (desk, 23-Nov-26)"))
    def updated(name: str) -> str:
        when = lt["info"][name]["lt_updated"]
        if hasattr(when, "strftime"):
            return f"long-term view updated {when:%d-%b-%y}"
        return f"no update date in the file (its cell is =TODAY()), so the file's: {lt_tag}"

    lt_lines = [
        ("Brent", f"Platts LT {lt['path'].name}, sheet '{lt['sheet']}', row '{lt['brent_row']}' "
                  f"($/bbl, nominal), {updated(lt['brent_row'])}"),
        ("Asia", "Same file, $/MMBtu nominal: "
                 + " or ".join(f"'{row}' ({ASIA_ROWS.get(row, 'see the Platts file')})" for row in asia_rows)
                 + f", picked in C1 (opens on {default}, trader 24-Nov-26)"),
    ] + [(f"{label} date", text[0].upper() + text[1:]) for label, text in (
        [("Asia", updated(asia_rows[0]))] if len({updated(row) for row in asia_rows}) == 1
        else [(row, updated(row)) for row in asia_rows])] + [
        ("Annual", "One value per year: every month of a year, so every quarter, uses it. Platts' values are in "
                   "the table above; edit one there to try another figure"),
    ]
    tabs = [
        dict(name=SHEET, market=market, quarters=quarters, date_label="SETTL. DATE", date=brent.as_of,
             heads={"Q": ("Month", None), "R": ("Brent Contract", "ICE"), "S": ("Brent", "USD/bbl"),
                    "T": ("JKM", "USD/MMBtu"), "U": ("Brent (formula)", "USD/bbl"), "V": ("JKM Source", None)},
             jkm_bar="DES JKTC - JKM", jkm_block="Value at JKM (JKTC)", table_title="BGN P&L vs JKM",
             vs="the JKM forward", lines=fwd_lines, notes=warnings),
        dict(name=LT_SHEET, market=lt_markets[default], quarters=lt_q[default], date_label="PLATTS LT",
             date=lt["file_date"] or brent.as_of,
             heads={"Q": ("Month", None), "R": ("Platts Year", None), "S": ("Brent", "USD/bbl nom."),
                    "T": ("=" + ASIA_REF, "USD/MMBtu nom."), "U": ("Brent (formula)", "USD/bbl"),
                    "V": ("Source", None)},
             jkm_bar=f'="DES JKTC - LT "&{ASIA_REF}', jkm_block=f'="Value at Platts "&{ASIA_REF}',
             table_title=f'="BGN P&L vs Platts "&{ASIA_REF}', vs="the Platts LT Asia row picked in C1",
             lines=lt_lines, notes=[],
             toggle=dict(label="Platts Asia Row", default=default, rows=asia_rows, annual=lt_annual,
                         quarters=lt_q)),
    ]

    path = _output_path(cfg["output_stem"], brent.as_of)
    write_workbook(path, cfg, tabs)
    message, ok = "not run (--no-excel)", True
    if not args.no_excel:
        ok, message = excel_check(path, tabs)
    write_csv(quarters, path.with_name(path.stem + "_results.csv"))  # 3 decimals at most (desk rule)
    write_csv(market, path.with_name(path.stem + "_market.csv"), index_label="month")
    lt_results = pd.concat([q.assign(platts_asia_row=row) for row, q in lt_q.items()])
    write_csv(lt_results[["platts_asia_row", *quarters.columns]], path.with_name(path.stem + "_results_platts_lt.csv"))
    lt_market_out = lt_markets[default][["brent_id", "brent"]].assign(
        **{row.lower().replace(" ", "_"): lt_markets[row]["jkm"] for row in asia_rows},
        source=lt_markets[default]["source"])
    write_csv(lt_market_out, path.with_name(path.stem + "_market_platts_lt.csv"), index_label="month")

    _summary(f"{deal['name']} - forward settlements", quarters, deal, cfg["costs"])
    for row in asia_rows:
        _summary(f"{deal['name']} - Platts LT {row} ({lt['path'].name})"
                 + (" [tab default]" if row == default else ""), lt_q[row], deal, cfg["costs"], vs=row)
    print(f"\nSources:\n  Forward tab: Brent Bloomberg {brent.identifier} {brent.field} settled {brent.as_of:%d-%b-%y}; "
          f"JKM settlement master {jkm.as_of:%d-%b-%y}, quoted to {sources['last_quoted']:%b-%y}, "
          f"{sources['repeat_span'] or 'no months'} repeated"
          f"\n  LT tab:      Platts {lt['path'].name}, '{lt['sheet']}': {lt['brent_row']} ({updated(lt['brent_row'])}); "
          + "; ".join(f"{row} ({updated(row)})" for row in asia_rows) + f"; C1 opens on {default}")
    print("\nWarnings:" if warnings else "\nWarnings: none")
    for w in warnings:
        print(f"  - {w}")
    print(f"\nExcel check: {message}\nWorkbook: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
