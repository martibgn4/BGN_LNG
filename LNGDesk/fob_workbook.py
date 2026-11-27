"""Write the refreshed FOB workbook on the desk template's own layout.

The workbook starts from a copy of the desk template (``templates/FOB_US_template.xlsx``,
copied from FOBs_2027_2029.xlsx on 23-Nov-26) and keeps its single sheet, "Fair Value -
FOB US", with the template's look and formulas:

* B1    the NWE port picker (C1:D1): the NWE block, its voyage table and the whole P&L table
        follow the port picked there, read from the NWE Ports table (row 76 on);
* F1    the M+1 blend toggle (G1:H1, YES/NO): NO zeroes the M+1 share (C41), so the NWE block
        and the P&L table price delivery month M only;
* J1    the load port picker (K1:L1, trader 25-Nov-26): every distance and the loading port
        charges come from the Load Ports table under the NWE Ports table, read through it;
* B:G   under the Load Ports table, the DES Interpolator: DES NWE (TTF + NWE discount from the
        Market block) for any delivery date typed in B, linear between mid-months (25-Nov-26);
* B:L   the three blocks for the month in D3 (Third Party - NWE, Third Party - FE, Third
        sells to BGN - FOB) and the voyage tables under them (rows 63-73);
* N     the yearly 3rd-party P&L boxes (scheduled cargo months) and the NWE build-up cells;
* Q:W   Market: TTF, JKM, TTF - NWE (M) and Charter by month, the source of every NWE and
        charter value, and the Sources box under it;
* Z:AI  3rd Party P&L: Excel's What-If data table over D3, one row per load month.

Only values and formulas change; the fixes to the template are listed in LNGDesk/README.md.
No panes are frozen (desk rule). ``excel_recalculate`` then opens the file in Excel,
recalculates it (the data table needs Excel) and returns the table for the Python check.
"""

from __future__ import annotations

from copy import copy
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation, DataValidationList
from openpyxl.worksheet.formula import DataTableFormula

from LNGDesk.fob import SALE_INDEX_JKM, SALE_INDEX_TTF_NWE, Cargo, Route

SHEET = "Fair Value - FOB US"
FIRST_ROW = 7          # first month row of the Market block and of the P&L table
PORT_PICKER = "C1"     # NWE port picker (merged C1:D1), at the very top (trader, 23-Nov-26)
PICKED = "$C$1"        # the picker in formulas
PORTS_HEADER_ROW = 76  # NWE Ports table: header row, then one row per port (B = port name)
BLEND_TOGGLE = "G1"    # M+1 blend YES/NO (merged G1:H1), next to the port picker (trader, 24-Nov-26)
BLEND_ON = '$G$1="YES"'
BLEND_CHOICES = ("YES", "NO")
LOAD_PICKER = "K1"     # load port picker (merged K1:L1), next to the blend toggle (trader, 25-Nov-26)
LOAD_PICKED = "$K$1"
# NWE Ports table columns: (column, header, Route attribute or method, number format)
PORT_COLS = [
    ("C", "Distances (miles)", "distance_nm", "#,##0"),
    ("D", "Speed (knots)", "speed", "0.0"),
    ("E", "Days at Port", "port_days", "0.00"),
    ("F", "Laden Boil Off", "laden_boiloff", "0.000%"),
    ("G", "Ballast Boil Off", "ballast_boiloff", "0.000%"),
    ("H", "Port Charges (M$)", "discharge_port_charges_musd", "0.00"),
    ("I", "EUA (M$)", "eua_cost_musd", "0.00"),
]
# Route fields every NWE port must share: the NWE block keeps one value for them.
NWE_COMMON = ("sale_index", "delivery_month_offset", "freight_months_averaged", "load_port_charges_musd",
              "canal_cost_musd", "hedging_cost_usd_mmbtu", "load_days_before_sail")
CLEAR_FROM_COL = 17    # Q: the Market block and the P&L table are rebuilt from here right
CLEAR_TO_COL = 38      # AL

MKT_HEADERS = {"Q": "Month", "R": "TTF", "S": "JKM", "T": "TTF - NWE (M)", "U": "Charter",
               "V": "NWE Source", "W": "Charter Source"}
MKT_UNITS = {"R": "USD/MMBtu", "S": "USD/MMBtu", "T": "USD/MMBtu", "U": "USD/day"}
MKT_VALUES = {"R": "ttf", "S": "jkm", "T": "nwe", "U": "freight", "V": "nwe_source", "W": "freight_source"}
MKT_WIDTHS = {"Q": 12.1, "R": 10, "S": 13, "T": 11.4, "U": 9.3, "V": 21, "W": 13, "X": 3, "Y": 3}

# P&L table: (column, header, unit, row-6 formula the data table reads, key in the Excel check).
# Column order, charter column and widths as the trader laid them out (24-Nov-26 workbook);
# the charter is the NWE leg's (C53), the rate that drives the FREIGHT $/MMBtu column.
TABLE = [
    ("AA", "FAIR FOB PRICE", "USD/MMBTU", "=K20", "fair"),
    ("AB", "BEST MARKET", "", "=G7", "best"),
    ("AC", "TTF", "USD/MMBTU", "=C24", "ttf"),
    ("AD", "NWE Discount", "USD/MMBTU", "=C25", "nwe"),
    ("AE", "BOILOFF", "USD/MMBTU", "=N25", "boiloff"),
    ("AF", "FREIGHT", "USD/MMBTU", "=N27", "freight"),
    ("AG", "FREIGHT", "USD/DAY", "=C53", "charter"),
    ("AH", "M+1 BLEND", "USD/MMBTU", "=C28", "blend"),
    ("AI", "P&L / cargo\n FOB", "MUSD", "=K7", "pnl"),
]
TABLE_KEYS = [key for *_, key in TABLE]
TABLE_FORMATS = {"AB": "General", "AG": "#,##0"}
TABLE_WIDTHS = {"Z": 12, "AA": 13, "AB": 10, "AC": 13, "AD": 10.6, "AE": 13.6, "AF": 11.6, "AG": 12.7,
                "AH": 15.4, "AI": 11}

# Cells whose text proves the template has the layout this writer expects.
LAYOUT_CHECK = {"B3": "Sale DES NWE", "F3": "Sale DES JKM", "J3": "Sale on FOB Basis",
                "B11": "Purchase Qty", "B23": "Selling Price", "B26": "Scenario for NWE",
                "B35": "Margin", "J20": "fair fob price", "B38": "Total Charter Period",
                "B50": "Average Charter", "B53": "Freight", "B54": "Freight Cost",
                "N24": "BOILOFF COST", "Q5": "Month", "Z5": "Month"}

# Template cells whose formats the rebuilt Market block, P&L table and Sources box reuse.
STYLE_REFS = {
    "title": "Q2", "title_line": "R2", "date_label": "Q3", "date_value": "R3",
    "hdr_month": "Q5", "hdr": "R5", "unit_month": "Q6", "unit": "R6",
    "mkt_month": "Q20", "mkt_value": "R30", "mkt_charter": "X20",
    "tbl_title": "Z2", "tbl_title_line": "AA2", "tbl_date_label": "Z3", "tbl_date_value": "AA3",
    "tbl_unit": "AB4", "tbl_hdr_month": "Z5", "tbl_hdr": "AB5", "tbl_row6_month": "Z6",
    "tbl_row6": "AB6", "tbl_month": "Z8", "tbl_fair": "AA8", "tbl_value": "AB8",
    "src_item": "B63", "src_text": "B64",
    "nb_label": "N24", "nb_value": "N25", "nb_unit": "O25",
    "pick_label": "F7", "pick_value": "C12",
    "port_hdr": "C63", "port_name": "B65", "port_value": "C65",
}
THIN = Side(style="thin")


def _layout_problems(ws) -> list[str]:
    return [f"{ref} is {ws[ref].value!r}, expected {text!r}" for ref, text in LAYOUT_CHECK.items()
            if str(ws[ref].value or "").strip() != text]


def _route_problems(routes: dict[str, Route], nwe_ports: dict[str, Route]) -> list[str]:
    """The template has one NWE block (TTF + NWE, M, one freight month) and one FE block.

    The NWE block reads its port's figures from the NWE Ports table, so every NWE port must
    share the block's other terms, and ``routes["NWE"]`` must be one of them (the default).
    """
    if set(routes) != {"NWE", "NEA"}:
        return [f"routes must be NWE and NEA, got {sorted(routes)}"]
    nwe, nea = routes["NWE"], routes["NEA"]
    problems = []
    if nwe_ports.get(nwe.discharge_port) != nwe:
        problems.append(f"the NWE route ({nwe.discharge_port}) must be one of the NWE ports {sorted(nwe_ports)}")
    for name, port in nwe_ports.items():
        if port.discharge_port != name:
            problems.append(f"NWE port {name!r} has discharge_port {port.discharge_port!r}")
        if port.sea_days_override is not None:
            problems.append(f"NWE port {name} has a sea-days override; the workbook takes sea days from distance")
        differ = [f for f in NWE_COMMON if getattr(port, f) != getattr(nwe, f)]
        if differ:
            problems.append(f"NWE port {name} differs from {nwe.discharge_port} in {differ}")
    if (nwe.sale_index, nwe.delivery_month_offset, nwe.freight_months_averaged) != (SALE_INDEX_TTF_NWE, 0, 1):
        problems.append("NWE must sell TTF+NWE of the load month with one month of freight")
    if nwe.load_days_before_sail is None:
        problems.append("the NWE route needs delivery_blend_load_days: the M+1 toggle's YES uses it")
    if (nea.sale_index, nea.delivery_month_offset, nea.freight_months_averaged) != (SALE_INDEX_JKM, 1, 3):
        problems.append("NEA must sell JKM of M+1 with freight averaged over M..M+2")
    if nea.load_days_before_sail is not None:
        problems.append("only the NWE block has the M/M+1 delivery blend")
    return problems


def _styled(ws, ref: str, value, style, *, fmt: str | None = None, bottom: bool = False,
            align: str | None = None) -> None:
    cell = ws[ref]
    cell._style = copy(style)
    cell.value = value
    if fmt is not None:
        cell.number_format = fmt
    if bottom:
        b = cell.border
        cell.border = Border(left=b.left, right=b.right, top=b.top, bottom=THIN)
    if align is not None:
        a = cell.alignment
        cell.alignment = Alignment(horizontal=align, vertical=a.vertical, wrap_text=a.wrap_text)


def _clear(ws, ref: str) -> None:
    ws[ref].value = None


def _as_dt(month) -> datetime:
    return pd.Timestamp(month).to_pydatetime()


def _short_via(via: str | None) -> str:
    return "" if not via or via.lower() in {"direct", "unspecified"} else f" ({via.split()[0]})"


def _write_blocks(ws, *, cargo: Cargo, routes: dict[str, Route], via: dict[str, str], load_port: str,
                  first_month, purchase_premium: float, idx, pick, load_charge: str, dist) -> None:
    """The three single-month blocks, the voyage tables and the NWE build-up cells (B:O).

    ``pick(col)`` is the formula for the picked NWE port's value in that column of the NWE
    Ports table.
    """
    nwe, nea = routes["NWE"], routes["NEA"]
    ws["D3"] = _as_dt(first_month)
    # Template scratch, not used by any result
    for ref in ("B7", "C7", "D7", "B8", "C8", "C62", "N30", "N31", "N32"):
        _clear(ws, ref)

    ws["B10"] = f'="Third Party - NWE ("&{PICKED}&")"'
    ws["F10"] = f"Third Party - FE ({nea.discharge_port})"
    ws["C11"] = cargo.purchase_qty_tbtu
    ws["C15"] = purchase_premium
    ws["C19"] = cargo.conversion_mmbtu_per_m3
    for col in "CGK":
        ws[f"{col}43"] = f"={cargo.vessel_capacity_m3:g}*{cargo.fill_ratio:g}"
        ws[f"{col}44"] = cargo.laden_boiloff_per_day
        ws[f"{col}45"] = cargo.ballast_boiloff_per_day
        ws[f"{col}48"] = cargo.fo_consumption_t_per_day
    ws["C44"], ws["C45"] = "=" + pick("F"), "=" + pick("G")     # boil-off of the picked NWE voyage
    ws["C47"] = cargo.fo_price_usd_t
    ws["K25"] = cargo.offer_vs_ttf
    ws["K29"] = 0

    # Prices from the Market block
    for col, month_cell, index_cell in (("C", "D12", "C12"), ("G", "H12", "G12"), ("K", "L12", "K12")):
        ws[f"{col}14"] = "=" + idx(month_cell, index_cell)
    for col, month_cell, index_cell in (("C", "D22", "C22"), ("G", "H22", "G22"), ("K", "L22", "K22")):
        ws[f"{col}24"] = "=" + idx(month_cell, index_cell)
    ws["C25"] = "=" + idx("$D$3", "$C$26")

    # M/M+1 delivery blend on the NWE block (desk, 23-Nov-26, Q3), switched by the G1 toggle
    for col in "BCD":
        ws[f"{col}28"]._style = copy(ws[f"{col}24"]._style)
        ws[f"{col}41"]._style = copy(ws[f"{col}39"]._style)
    ws["B28"] = "M+1 Delivery Blend"
    ws["C28"] = f"=C41*(({idx('$D$4', '$C$22')}+{idx('$D$4', '$C$26')})-(C24+C25))"
    ws["D28"] = "$/MMBtu"
    ws["C23"] = "=C24+C25+C27+C28"
    ws["B41"] = "M+1 Share"
    ws["C41"] = f"=IF({BLEND_ON},MIN(1,(F65+{nwe.load_days_before_sail:g})/DAY(EOMONTH($D$3,0))),0)"
    ws["C41"].number_format = "0%"
    ws["D41"] = "of month"

    # Costs, with the template's signs (costs negative)
    for col, route in (("C", nwe), ("G", nea)):
        ws[f"{col}30"] = -route.hedging_cost_usd_mmbtu or None
        ws[f"{col}32"] = -route.eua_cost_musd or None
        ws[f"{col}37"] = f"=-({route.load_port_charges_musd:g}+{route.discharge_port_charges_musd:g})"
        ws[f"{col}46"] = route.canal_cost_musd
    # NWE: EUA and discharge port charges of the picked port; loading charges of the picked load port
    ws["C32"] = "=-" + pick("I")
    ws["C37"] = f"=-({load_charge}+{pick('H')})"
    ws["G37"] = f"=-({load_charge}+{nea.discharge_port_charges_musd:g})"

    # Charter rates from the Market block
    ws["C53"] = "=" + idx("$C$50", "$C$42")
    ws["G53"] = "=(" + "+".join(idx(f"$G${r}", "$G$42") for r in (50, 51, 52)) + ")/3"
    ws["K53"] = f"=({idx('$K$51', '$K$42')}+{idx('$K$50', '$K$42')})/2"
    ws["G54"] = "=G53*G38/1000000+G49+G46"

    # Voyage tables (port database). The NWE one follows the port picked in C1.
    for top, route in ((64, nwe), (70, nea)):
        ws[f"B{top}"] = load_port
        ws[f"B{top + 1}"] = route.discharge_port + _short_via(via.get(route.key))
        ws[f"C{top + 1}"] = route.distance_nm
        ws[f"D{top + 1}"] = route.speed(cargo)
        ws[f"F{top + 1}"] = (f"=+C{top + 1}/D{top + 1}/24" if route.sea_days_override is None
                             else f"={route.sea_days_override:g}")
        ws[f"F{top + 2}"] = route.port_days
    ws["B65"] = "=" + PICKED
    ws["C65"], ws["D65"], ws["F66"] = "=" + pick("C"), "=" + pick("D"), "=" + pick("E")
    ws["B64"] = ws["B70"] = "=" + LOAD_PICKED
    ws["C71"] = "=" + dist(f'"{nea.discharge_port}"')


def _write_picker(ws, st, label_ref: str, label: str, value_ref: str, value: str) -> None:
    """A label and a merged two-cell choice on row 1, styled like the template's index pickers."""
    hair = Side(style="hair")
    second = ws.cell(ws[value_ref].row, ws[value_ref].column + 1).coordinate
    _styled(ws, label_ref, label, st["pick_label"])
    for ref, right in ((value_ref, None), (second, hair)):
        _styled(ws, ref, value if ref == value_ref else None, st["pick_value"], fmt="General", align="right")
        ws[ref].border = Border(top=hair, bottom=hair, right=right)
    ws.merge_cells(f"{value_ref}:{second}")


def _write_port_picker(ws, st, default: str) -> None:
    """B1:D1, at the very top: 'NWE Port' and the picked port (a list of the NWE Ports table)."""
    _write_picker(ws, st, "B1", "NWE Port", PORT_PICKER, default)


def _write_load_picker(ws, st, default: str) -> None:
    """J1:L1, next to the blend toggle: 'Load Port' and the picked load port (trader, 25-Nov-26)."""
    _write_picker(ws, st, "J1", "Load Port", LOAD_PICKER, default)


def _write_blend_toggle(ws, st, default: str) -> None:
    """F1:H1, next to the port picker: 'M+1 Blend' YES/NO (trader, 24-Nov-26)."""
    _write_picker(ws, st, "F1", "M+1 Blend", BLEND_TOGGLE, default)


def _clear_under_voyages(ws) -> None:
    """The template's empty leftovers under the voyage tables: merged cells (I63:M63 ... I82:M82)
    and the outline of an unused third voyage table (lines on rows 81 and 90)."""
    for rng in [r for r in ws.merged_cells.ranges if r.min_row >= 60]:
        if all(ws.cell(row, col).value is None for row, col in rng.cells):
            ws.unmerge_cells(str(rng))
    for row in ws.iter_rows(min_row=PORTS_HEADER_ROW - 2, max_row=95, min_col=2, max_col=13):
        for cell in row:
            if cell.value is None:
                cell.border = Border()


def _write_port_table(ws, st, nwe_ports: dict[str, Route], cargo: Cargo, dist=None) -> tuple[int, int]:
    """NWE Ports table under the voyage tables; returns its first and last port rows.
    ``dist(name_ref)``: formula for the distance from the picked load port (Load Ports table)."""
    _clear_under_voyages(ws)
    top = PORTS_HEADER_ROW
    first, last = top + 1, top + len(nwe_ports)
    _styled(ws, f"B{top}", "NWE Ports", st["port_hdr"], bottom=True)
    for col, header, *_ in PORT_COLS:
        _styled(ws, f"{col}{top}", header, st["port_hdr"], bottom=True)
        ws[f"{col}{top}"].alignment = Alignment(horizontal="right", vertical="bottom", wrap_text=True)
    ws.row_dimensions[top].height = 33
    for r, (name, route) in enumerate(nwe_ports.items(), start=first):
        _styled(ws, f"B{r}", name, st["port_name"], bottom=r == last)
        for col, _, attr, fmt in PORT_COLS:
            value = getattr(route, attr)
            value = float(value(cargo) if callable(value) else value)
            if attr == "distance_nm" and dist is not None:
                value = "=" + dist(f"$B{r}")
            _styled(ws, f"{col}{r}", value, st["port_value"], fmt=fmt, bottom=r == last)
    return first, last


def load_table_rows(n_nwe_ports: int, n_load_ports: int) -> tuple[int, int, int]:
    """Load Ports table: header row, first and last load port rows (two rows under the NWE Ports)."""
    top = PORTS_HEADER_ROW + n_nwe_ports + 3
    return top, top + 1, top + n_load_ports


def _write_load_table(ws, st, load_ports: dict[str, dict], dests: list[str], n_nwe_ports: int) -> None:
    """Load Ports table: loading port charges and the distance (nm) to every discharge port.
    The headers of D.. are the discharge port names, which the distance formulas MATCH."""
    top, first, last = load_table_rows(n_nwe_ports, len(load_ports))
    cols = [chr(ord("D") + i) for i in range(len(dests))]
    _styled(ws, f"B{top}", "Load Ports", st["port_hdr"], bottom=True)
    _styled(ws, f"C{top}", "Port Charges (M$)", st["port_hdr"], bottom=True)
    for col, dest in zip(cols, dests):
        _styled(ws, f"{col}{top}", dest, st["port_hdr"], bottom=True)
    for col in ["C", *cols]:
        ws[f"{col}{top}"].alignment = Alignment(horizontal="right", vertical="bottom", wrap_text=True)
    ws.row_dimensions[top].height = 33
    _styled(ws, f"B{top - 1}", "Distances in miles, from the load port to each discharge port", st["src_text"])
    for r, (name, lp) in enumerate(load_ports.items(), start=first):
        _styled(ws, f"B{r}", name, st["port_name"], bottom=r == last)
        _styled(ws, f"C{r}", float(lp["charges"]), st["port_value"], fmt="0.00", bottom=r == last)
        for col, dest in zip(cols, dests):
            _styled(ws, f"{col}{r}", float(lp["distances"][dest]), st["port_value"], fmt="#,##0", bottom=r == last)


def _write_buildup(ws, st) -> None:
    """NWE route, $/MMBtu bought: NWE discount + M+1 blend - these three = the NWE netback."""
    ws["N25"] = "=(C11-C21)*(C23+C29+C30)/C11"
    for label_row, label, formula in ((26, "FREIGHT COST", "=C54/C11"),
                                      (28, "PORT & EUA COST", "=-(C32+C37)/C11-(C16+C27+C29+C30)")):
        _styled(ws, f"N{label_row}", label, st["nb_label"])
        _styled(ws, f"N{label_row + 1}", formula, st["nb_value"])
        _styled(ws, f"O{label_row + 1}", "USD/mmbtu", st["nb_unit"])


def _write_yearly_pnl(ws, load_months, schedule, row_of) -> None:
    """The template's 'Third 20xx FOBS PnL' boxes: 3rd-party P&L of the scheduled cargoes, M$."""
    years = sorted({m.year for m in load_months})
    if len(years) > 3:
        raise ValueError(f"The template has three yearly P&L boxes; the load months span {years}")
    used = []
    for i in range(3):
        label, value = f"N{7 + 3 * i}", f"N{8 + 3 * i}"
        if i >= len(years):
            for ref in (label, value, f"O{8 + 3 * i}"):
                _clear(ws, ref)
            continue
        cells = [f"AI{row_of[m]}" for m in load_months if m.year == years[i] and m.month in schedule]
        ws[label] = f"Third {years[i]} FOBS PnL"
        ws[value] = "=" + ("+".join(cells) if cells else "0")
        used.append(value)
    ws["N17"] = "=" + "+".join(used)


def _write_market(ws, st, market: pd.DataFrame, months, info: dict) -> int:
    """Market block from Q2; returns its last row."""
    last = FIRST_ROW + len(months) - 1
    _styled(ws, "Q2", "Market", st["title"])
    for col in "RSTUVW":
        _styled(ws, f"{col}2", None, st["title_line"])
    _styled(ws, "Q3", "SETTL. DATE" if info["mode"] == "settle" else "LIVE AS OF", st["date_label"])
    _styled(ws, "R3", _as_dt(info["as_of"]), st["date_value"])
    for col, text in MKT_HEADERS.items():
        _styled(ws, f"{col}5", text, st["hdr_month"] if col == "Q" else st["hdr"])
        _styled(ws, f"{col}6", MKT_UNITS.get(col), st["unit_month"] if col == "Q" else st["unit"])
    for i, month in enumerate(months):
        r = FIRST_ROW + i
        line = month.month == 12 or r == last
        _styled(ws, f"Q{r}", _as_dt(month), st["mkt_month"], bottom=line)
        for col, key in MKT_VALUES.items():
            value = market.at[month, key]
            value = None if pd.isna(value) else (float(value) if col in "RSTU" else str(value))
            if col == "U":
                _styled(ws, f"{col}{r}", value, st["mkt_charter"], bottom=line)
            elif col in "VW":
                _styled(ws, f"{col}{r}", value, st["mkt_value"], fmt="General", bottom=line, align="left")
            else:
                _styled(ws, f"{col}{r}", value, st["mkt_value"], fmt="0.00", bottom=line)
    return last


def _write_sources(ws, st, first_row: int, sources: list[tuple[str, str]], notes: list[str]) -> None:
    _styled(ws, f"Q{first_row}", "Sources", st["title"])
    for col in "RSTUVW":
        _styled(ws, f"{col}{first_row}", None, st["title_line"])
    rows = list(sources) + [("Note", n) for n in notes]
    for i, (item, text) in enumerate(rows, start=1):
        _styled(ws, f"Q{first_row + i}", item, st["src_item"])
        _styled(ws, f"R{first_row + i}", text, st["src_text"])


def _write_table(ws, st, load_months) -> dict:
    """3rd Party P&L: the template's What-If data table over D3. Returns month -> row."""
    last = FIRST_ROW + len(load_months) - 1
    _styled(ws, "Z2", "3rd Party P&L", st["tbl_title"])
    for col, *_ in TABLE:
        _styled(ws, f"{col}2", None, st["tbl_title_line"])
    _styled(ws, "Z3", "=Q3", st["tbl_date_label"])
    _styled(ws, "AA3", "=R3", st["tbl_date_value"])
    _styled(ws, "Z5", "Month", st["tbl_hdr_month"])
    _styled(ws, "Z6", None, st["tbl_row6_month"])
    for col, header, unit, formula, _ in TABLE:
        _styled(ws, f"{col}4", unit or None, st["tbl_unit"])
        _styled(ws, f"{col}5", header, st["tbl_hdr"])
        _styled(ws, f"{col}6", formula, st["tbl_row6"])
    row_of = {}
    for i, month in enumerate(load_months):
        r = FIRST_ROW + i
        row_of[month] = r
        line = month.month == 12 or r == last
        _styled(ws, f"Z{r}", _as_dt(month), st["tbl_month"], bottom=line)
        for col, *_ in TABLE:
            style = st["tbl_fair"] if col == "AA" else st["tbl_value"]
            _styled(ws, f"{col}{r}", None, style, fmt=TABLE_FORMATS.get(col), bottom=line)
    ws["AA7"] = DataTableFormula(ref=f"AA{FIRST_ROW}:{TABLE[-1][0]}{last}", r1="D3")
    return row_of


INTERP_ROWS = 6        # DES Interpolator: date rows
INTERP_COLS = [        # (column, header, unit, number format)
    ("B", "Delivery Date", None, "dd-mmm-yy"),
    ("C", "Month 1", None, "mmm-yy"),
    ("D", "Weight M1", "%", "0%"),
    ("E", "TTF", "$/MMBtu", "0.00"),
    ("F", "NWE Discount", "$/MMBtu", "0.00"),
    ("G", "DES NWE", "$/MMBtu", "0.00"),
]


def interpolator_rows(n_nwe_ports: int, n_load_ports: int) -> tuple[int, int, int]:
    """DES Interpolator: title row, first and last date rows (two rows under the Load Ports)."""
    top = load_table_rows(n_nwe_ports, n_load_ports)[2] + 3
    return top, top + 3, top + 2 + INTERP_ROWS


def default_interpolator_dates(first_month) -> list:
    """The 5th and the 25th of the first three load months."""
    first = pd.Timestamp(first_month)
    return [first + pd.DateOffset(months=i, days=d) for i in range(3) for d in (4, 24)][:INTERP_ROWS]


def _write_interpolator(ws, st, top: int, dates: list, mkt_last: int) -> None:
    """DES NWE for a delivery date: TTF and NWE discount of the Market block, each month on its
    15th, linear in between, flat beyond the curve. Month 1 = the month whose 15th is on or
    before the date (clamped to the curve); D = its weight. Python twin: fob.des_interpolate."""
    first_row = top + 3
    q = f"$Q${FIRST_ROW}:$Q${mkt_last}"
    _styled(ws, f"B{top}", "DES Interpolator", st["title"])
    for col, *_ in INTERP_COLS[1:]:
        _styled(ws, f"{col}{top}", None, st["title_line"])
    for col, header, unit, _ in INTERP_COLS:
        _styled(ws, f"{col}{top + 1}", header, st["hdr_month"] if col == "B" else st["hdr"])
        _styled(ws, f"{col}{top + 2}", unit, st["unit_month"] if col == "B" else st["unit"])
    last = first_row + INTERP_ROWS - 1
    for i in range(INTERP_ROWS):
        r = first_row + i
        line = r == last
        date = dates[i] if i < len(dates) else None
        _styled(ws, f"B{r}", _as_dt(date) if date is not None else None, st["pick_value"], fmt="dd-mmm-yy",
                bottom=line, align="right")
        m1 = (f"=MIN(MAX(EOMONTH(B{r},IF(DAY(B{r})>=15,-1,-2))+1,$Q${FIRST_ROW}),"
              f"EOMONTH($Q${mkt_last},-2)+1)")
        w1 = f"=1-MIN(1,MAX(0,(B{r}-(C{r}+14))/((EOMONTH(C{r},0)+15)-(C{r}+14))))"

        def blend(col: str) -> str:
            data = f"${col}${FIRST_ROW}:${col}${mkt_last}"
            return (f"=D{r}*INDEX({data},MATCH(C{r},{q},0))"
                    f"+(1-D{r})*INDEX({data},MATCH(EOMONTH(C{r},0)+1,{q},0))")

        formulas = {"C": m1, "D": w1, "E": blend("R"), "F": blend("T"), "G": f"=E{r}+F{r}"}
        for col, _, _, fmt in INTERP_COLS[1:]:
            value = f'=IF(B{r}="","",{formulas[col][1:]})'
            _styled(ws, f"{col}{r}", value, st["mkt_month"] if col == "C" else st["mkt_value"], fmt=fmt, bottom=line)
    _styled(ws, f"B{last + 1}", "Type any delivery date in B. DES NWE = TTF + NWE discount (Market block); each "
                                "month priced on its 15th, linear in between, flat beyond the curve.", st["src_text"])


def write_workbook(path: Path, *, template: Path, info: dict, cargo: Cargo, routes: dict[str, Route],
                   via: dict[str, str], market: pd.DataFrame, load_months: list, schedule: list[int],
                   purchase_premium: float, sources: list[tuple[str, str]], notes: list[str],
                   nwe_ports: dict[str, Route] | None = None, blend: str = "YES",
                   load_ports: dict[str, dict] | None = None, interpolator_dates: list | None = None) -> Path:
    """Fill a copy of the template with today's data and save it to ``path``.

    ``info``: load_port, as_of (date of the TTF prices) and mode ('settle' or 'live').
    ``market``: indexed by month, columns ttf, jkm, nwe, freight, nwe_source, freight_source.
    ``sources``: (item, text) lines for the Sources box; ``notes``: warnings shown under them.
    ``nwe_ports``: port name -> NWE route, the choices of the NWE port picker (C1). The picker
    opens on ``routes["NWE"]``, which must be one of them. Default: that route alone.
    ``blend``: what the M+1 blend toggle (G1) opens on, "YES" or "NO".
    ``interpolator_dates``: the DES Interpolator's prefilled delivery dates (default: the 5th and
    25th of the first three load months).
    ``load_ports``: load port -> {"charges": M$ per cargo, "distances": {discharge port: nm}}, the
    choices of the load port picker (K1), which opens on ``info["load_port"]``. Every discharge
    port (each NWE port and the NEA one) needs a distance. Default: that load port alone, with
    the routes' own figures.
    """
    nwe_ports = dict(nwe_ports or {routes["NWE"].discharge_port: routes["NWE"]})
    nea_port = routes["NEA"].discharge_port
    dests = [*nwe_ports, nea_port]
    if load_ports is None:
        load_ports = {info["load_port"]: {
            "charges": routes["NWE"].load_port_charges_musd,
            "distances": {**{n: r.distance_nm for n, r in nwe_ports.items()}, nea_port: routes["NEA"].distance_nm}}}
    problems = _route_problems(routes, nwe_ports)
    if info["load_port"] not in load_ports:
        problems.append(f"load port {info['load_port']!r} is not one of {sorted(load_ports)}")
    for name, lp in load_ports.items():
        missing = [d for d in dests if d not in lp["distances"]]
        if missing:
            problems.append(f"load port {name} has no distance to {missing}")
    if blend not in BLEND_CHOICES:
        problems.append(f"blend must be one of {BLEND_CHOICES}, got {blend!r}")
    wb = load_workbook(template)
    if SHEET not in wb.sheetnames:
        raise ValueError(f"{template} has no sheet {SHEET!r}")
    ws = wb[SHEET]
    problems += _layout_problems(ws)
    if problems:
        raise ValueError(f"Cannot fill {template.name}: " + "; ".join(problems))

    # One sheet, no stale names, links or validations
    for name in wb.sheetnames:
        if name != SHEET:
            del wb[name]
    wb.defined_names.clear()
    ws.defined_names.clear()
    wb._external_links = []
    st = {key: copy(ws[ref]._style) for key, ref in STYLE_REFS.items()}
    for row in ws.iter_rows(min_row=1, max_row=max(ws.max_row, 130),
                            min_col=CLEAR_FROM_COL, max_col=CLEAR_TO_COL):
        for cell in row:
            cell.value = None
            cell.style = "Normal"

    load_months = [pd.Timestamp(m) for m in load_months]
    months = list(market.index)
    mkt_last = FIRST_ROW + len(months) - 1
    data, month_col, head = f"$R${FIRST_ROW}:$U${mkt_last}", f"$Q${FIRST_ROW}:$Q${mkt_last}", "$R$5:$U$5"

    def idx(month_ref: str, name_ref: str) -> str:
        return f"INDEX({data},MATCH({month_ref},{month_col},0),MATCH({name_ref},{head},0))"

    _write_port_picker(ws, st, routes["NWE"].discharge_port)
    _write_blend_toggle(ws, st, blend)
    _write_load_picker(ws, st, info["load_port"])
    l_top, l_first, l_last = load_table_rows(len(nwe_ports), len(load_ports))
    l_names = f"$B${l_first}:$B${l_last}"
    l_end = chr(ord("D") + len(dests) - 1)
    l_row = f"MATCH({LOAD_PICKED},{l_names},0)"
    load_charge = f"INDEX($C${l_first}:$C${l_last},{l_row})"

    def dist(dest_ref: str) -> str:
        return f"INDEX($D${l_first}:${l_end}${l_last},{l_row},MATCH({dest_ref},$D${l_top}:${l_end}${l_top},0))"

    p_first, p_last = _write_port_table(ws, st, nwe_ports, cargo, dist=dist)
    _write_load_table(ws, st, load_ports, dests, len(nwe_ports))
    port_names = f"$B${p_first}:$B${p_last}"

    def pick(col: str) -> str:
        return f"INDEX(${col}${p_first}:${col}${p_last},MATCH({PICKED},{port_names},0))"

    _write_blocks(ws, cargo=cargo, routes=routes, via=via, load_port=info["load_port"],
                  first_month=load_months[0], purchase_premium=purchase_premium, idx=idx, pick=pick,
                  load_charge=load_charge, dist=dist)
    _write_buildup(ws, st)
    last = _write_market(ws, st, market, months, info)
    _write_sources(ws, st, last + 3, sources, notes)
    _write_interpolator(ws, st, interpolator_rows(len(nwe_ports), len(load_ports))[0],
                        list(interpolator_dates or default_interpolator_dates(load_months[0])), last)
    row_of = _write_table(ws, st, load_months)
    _write_yearly_pnl(ws, load_months, schedule, row_of)
    for col, width in {**MKT_WIDTHS, **TABLE_WIDTHS}.items():
        ws.column_dimensions[col].width = width

    ws.data_validations = DataValidationList()
    port_list = DataValidation(type="list", formula1=port_names)
    port_list.add(PORT_PICKER)
    ws.data_validations.append(port_list)
    load_list = DataValidation(type="list", formula1=l_names)
    load_list.add(LOAD_PICKER)
    ws.data_validations.append(load_list)
    blend_list = DataValidation(type="list", formula1='"' + ",".join(BLEND_CHOICES) + '"')
    blend_list.add(BLEND_TOGGLE)
    ws.data_validations.append(blend_list)
    month_list = DataValidation(type="list", formula1=f"$Z${FIRST_ROW}:$Z${FIRST_ROW + len(load_months) - 1}")
    month_list.add("D3")
    index_list = DataValidation(type="list", formula1="$R$5:$S$5")
    for ref in ("C12", "C22", "G12", "G22", "K12", "K22"):
        index_list.add(ref)
    ws.data_validations.append(month_list)
    ws.data_validations.append(index_list)

    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def excel_recalculate(path: Path, n_months: int, checks: dict[tuple[str, str], Callable[[pd.DataFrame], str]]
                      ) -> dict[tuple[str, str], tuple[pd.DataFrame, str]]:
    """Open in Excel and, for each (NWE port, M+1 blend) or (load port, NWE port, M+1 blend) in
    ``checks``, set K1, C1 and G1,
    recalculate (data table included) and run its check on the P&L table. Saves with the
    FIRST pair set, so list the defaults first.

    ``check(frame) -> str`` compares Excel with the Python model for that pair. The frame is
    indexed by month with the columns in ``TABLE_KEYS``. Returns pair -> (frame, message).
    """
    import xlwings as xw

    app = xw.App(visible=False, add_book=False)
    out = {}
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        sheet = book.sheets[SHEET]
        app.api.Calculation = -4105          # xlCalculationAutomatic: data tables too
        last = FIRST_ROW + n_months - 1
        def pick_state(key):
            *load, port, blend = key
            if load:
                sheet.range(LOAD_PICKER).value = load[0]
            sheet.range(PORT_PICKER).value = port
            sheet.range(BLEND_TOGGLE).value = blend

        for key, check in checks.items():
            pick_state(key)
            app.api.CalculateFull()
            block = sheet.range(f"Z{FIRST_ROW}:{TABLE[-1][0]}{last}").value
            frame = pd.DataFrame(block, columns=["month", *TABLE_KEYS])
            frame["month"] = pd.to_datetime(frame["month"])
            frame = frame.set_index("month")
            out[key] = (frame, check(frame))
        pick_state(next(iter(checks)))
        app.api.CalculateFull()
        book.save()
        book.close()
    finally:
        app.quit()
    return out
