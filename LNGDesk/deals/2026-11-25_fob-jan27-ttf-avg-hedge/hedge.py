"""FOB Jan-27 bought on the TTF front-month average while Jan-27 is front: hedge plan and tracker.

    python LNGDesk/deals/2026-11-25_fob-jan27-ttf-avg-hedge/hedge.py            # pull, write, Excel check
    python LNGDesk/deals/2026-11-25_fob-jan27-ttf-avg-hedge/hedge.py --no-excel

Purchase price ($/MMBtu) = average over the N pricing days of TTF Jan-27 settle (EUR/MWh) x EUR/USD
of that day / 3.412141633, + premium. Each day fixes 1/N of the purchase quantity, so the hedge
sells, on that day, ratio x Q(MWh)/N of the hedge month (TAS). Lots per day are rounded on the
cumulative target, so the daily lots add up to round(ratio x Q / lot size) exactly.

Days not yet priced use the current Jan-27 settle and the 1M EUR/USD forward (expected price).
Hedge sell price per day: fill price typed in the sheet, else that day's hedge-month settle
(TAS), else the current hedge-month settle.

Purchase = TTF <hedge month> + x, with x = purchase price - avg sell price x avg EUR/USD / 3.412:
what the cargo costs against the month that carries the hedge, until a sale is fixed.

The workbook (one tab, desk FOB template styles) holds the same arithmetic as live formulas; this
script recalculates it in Excel and checks it against Python for each hedge month in C1.
"""

from __future__ import annotations

import argparse
import sys
from copy import copy
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, Side  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation, DataValidationList  # noqa: E402

from LNGDesk.csv_out import write_csv  # noqa: E402

SHEET = "FOB Jan-27 Hedge"
TEMPLATE_SHEET = "Fair Value - FOB US"
MMBTU_PER_MWH = 3.412141633
TOLERANCE = 1e-9
THIN = Side(style="thin")
HAIR = Side(style="hair")
MKT_FIRST = 7
SCH_TOP = 24            # schedule header row

STYLE_REFS = {   # FOB template cells whose formats this sheet reuses (as the other desk deals)
    "title": "B2", "bar": "B3", "bar_mid": "C3", "bar_date": "D3", "below_bar": "D4",
    "pnl_label": "B5", "pnl_value": "C5", "pnl_unit": "D5",
    "kpi_label": "J7", "kpi_value": "K7", "kpi_unit": "L7",
    "hdr": "B10", "hdr_mid": "C10", "hdr_end": "D10",
    "label": "B11", "input": "C11", "unit": "D11", "input_text": "C12", "unit_date": "D12",
    "value": "C13", "pct_input": "C44",
    "bar_label": "B35", "bar_value": "C35", "bar_unit": "D35",
    "mkt_title": "Q2", "date_label": "Q3", "date_value": "R3", "hdr_month": "Q5", "mkt_hdr": "R5",
    "unit_month": "Q6", "mkt_unit": "R6", "mkt_month": "Q20", "mkt_value": "R30",
    "src_item": "B63", "src_text": "B64", "pick_label": "F7", "pick_value": "C12",
    "voy_hdr": "C63", "voy_label": "B65", "voy_value": "C65",
}
# Column widths: C, D, H, L, O-R and T as the trader set them in the 25-Nov-26 workbook.
WIDTHS = {"A": 2, "B": 27, "C": 15.71, "D": 9.43, "E": 10, "F": 22, "G": 11, "H": 13.29, "I": 9, "J": 26, "K": 11,
          "L": 12.14, "M": 9, "N": 10, "O": 13, "P": 13, "Q": 13, "R": 11.14, "S": 10, "T": 13, "U": 9, "V": 11,
          "W": 15}
INPUT_HEADS = {"Pricing Day": {"J": "lots", "K": "fill"}, "FX Day": {"F": "eur", "K": "fx_fill"}}


def _m(value) -> pd.Timestamp:
    return pd.Timestamp(str(value)[:7] + "-01")


def _label(month: pd.Timestamp) -> str:
    return f"{month:%b-%y}"


def _ticker(root: str, month: pd.Timestamp) -> str:
    return f"{root}{'FGHJKMNQUVXZ'[month.month - 1]}{month:%y} Comdty"


# --- Market ---------------------------------------------------------------------------


def pull_market(cfg: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    from xbbg import blp

    mk = cfg["market"]
    months = list(pd.date_range(_m(mk["months"]["first"]), _m(mk["months"]["last"]), freq="MS"))
    tzt = {m: _ticker(cfg["hedge"]["instrument"], m) for m in months}
    tmr = {m: _ticker("TMR", m) for m in months}
    print("Pulling TTF (TZT, TMR) and EUR/USD from Bloomberg ...")
    q = blp.bdp(list(tzt.values()) + list(tmr.values()),
                ["px_settle", "px_settle_last_dt", "fut_last_trade_dt", "fut_cont_size"])
    q = q.reindex(list(tzt.values()) + list(tmr.values()))
    expired = {m for m in months if pd.notna(q.loc[tzt[m], "fut_last_trade_dt"])
               and pd.Timestamp(q.loc[tzt[m], "fut_last_trade_dt"]).date() < date.today()}
    missing = [t for m in months if m not in expired for t in (tzt[m], tmr[m]) if pd.isna(q.loc[t, "px_settle"])]
    if missing:
        raise RuntimeError(f"Bloomberg returned no PX_SETTLE for {missing}")
    if q["fut_last_trade_dt"].reindex(list(tzt.values())).isna().any() or q["fut_cont_size"].reindex(list(tzt.values())).isna().any():
        raise RuntimeError("Bloomberg returned no FUT_LAST_TRADE_DT / FUT_CONT_SIZE for some TZT months")
    num = lambda t: None if pd.isna(q.loc[t, "px_settle"]) else float(q.loc[t, "px_settle"])  # noqa: E731
    market = pd.DataFrame({
        "label": [_label(m) for m in months],
        "ttf_eur": [num(tzt[m]) for m in months],     # expired months have no settle: left blank
        "ttf_usd_tmr": [num(tmr[m]) for m in months],
        "lot_mwh": [float(q.loc[tzt[m], "fut_cont_size"]) for m in months],
        "last_trade": [pd.Timestamp(q.loc[tzt[m], "fut_last_trade_dt"]) for m in months],
        "ticker": [tzt[m] for m in months],
    }, index=pd.DatetimeIndex(months))
    settled = {pd.Timestamp(q.loc[t, "px_settle_last_dt"]).date() for m in months if m not in expired
               for t in (tzt[m], tmr[m])}
    warnings = []
    if len(settled) > 1:
        warnings.append(f"TTF settles carry different dates: {sorted(settled)}")
    tenors = cfg["fx_hedge"]["tenors"]
    fx_tickers = list(dict.fromkeys([mk["eurusd"]["spot"], mk["eurusd"]["fwd_1m"], *[t for t, _ in tenors]]))
    fx = blp.bdp(fx_tickers, ["px_last", "last_update_dt"])
    if any(t not in fx.index or pd.isna(fx.loc[t, "px_last"]) for t in [mk["eurusd"]["spot"], *[t for t, _ in tenors]]):
        raise RuntimeError(f"Bloomberg returned no EUR/USD spot or forward pips: {fx}")
    spot = float(fx.loc[mk["eurusd"]["spot"], "px_last"])
    pips = float(fx.loc[mk["eurusd"]["fwd_1m"], "px_last"])
    as_of = pd.Timestamp(fx.loc[mk["eurusd"]["spot"], "last_update_dt"]).date()
    tenor_pips = {n: float(fx.loc[t, "px_last"]) for t, n in tenors}
    value_date = pd.Timestamp(str(cfg["fx_hedge"]["value_date"])).date()
    src = dict(settled=max(settled), fx_spot=spot, fx_pips=pips, fx_as_of=as_of, tenor_pips=tenor_pips,
               pts_now=fwd_points(as_of, value_date, tenor_pips))
    return market, src, warnings


def fwd_points(trade: date, value_date: date, tenor_pips: dict) -> float:
    """EUR/USD forward pips from ``trade`` to ``value_date``: spot date = trade + 2 business days,
    tenor n settles spot + n months, linear in calendar days between (spot, 0) and the tenors, flat
    beyond the last one."""
    spot = (pd.Timestamp(trade) + pd.offsets.BDay(2)).date()
    xs = [0.0] + [((pd.Timestamp(spot) + pd.DateOffset(months=n)).date() - spot).days for n in sorted(tenor_pips)]
    ys = [0.0] + [tenor_pips[n] for n in sorted(tenor_pips)]
    return float(np.interp((value_date - spot).days, xs, ys))


def pricing_days(cfg: dict, market: pd.DataFrame) -> list[date]:
    """Trading days on which the index contract is the front month (DEFAULT Q33)."""
    idx = _m(cfg["deal"]["purchase"]["index_contract"])
    prev = idx - pd.DateOffset(months=1)
    start = market.loc[prev, "last_trade"] + timedelta(days=1)
    end = market.loc[idx, "last_trade"]
    holidays = {pd.Timestamp(str(h)) for h in cfg["pricing_window"]["holidays"]}
    return [d.date() for d in pd.bdate_range(start, end) if d not in holidays]


def pull_fixings(cfg: dict, market: pd.DataFrame, days: list[date]) -> tuple[pd.DataFrame, list[str]]:
    """Settles and EUR/USD already published for the pricing days (blank for days still to come)."""
    idx = _m(cfg["deal"]["purchase"]["index_contract"])
    hedge_months = [_m(m) for m in cfg["hedge"]["months"]]
    cols = {"ttf_fix": market.loc[idx, "ticker"], **{f"h_{_label(m)}": market.loc[m, "ticker"] for m in hedge_months}}
    fix = pd.DataFrame(index=pd.DatetimeIndex(days), columns=[*cols, "fx", "pts"], dtype=float)
    warnings: list[str] = []
    if days[0] > date.today():
        return fix, warnings
    from xbbg import blp

    end = min(days[-1], date.today())
    for col, ticker in cols.items():
        h = blp.bdh(ticker, "PX_SETTLE", days[0], end)
        if not h.empty:
            s = h.iloc[:, 0]
            s.index = pd.DatetimeIndex(s.index)
            extra = [d for d in s.index if d.date() not in days]
            if extra and col == "ttf_fix":
                warnings.append(f"{ticker} settled on days missing from the pricing calendar: "
                                f"{[f'{d:%d-%b-%y}' for d in extra]} (check holidays, Q33)")
            fix[col] = s.reindex(fix.index)
    h = blp.bdh(cfg["market"]["eurusd"]["spot"], "PX_LAST", days[0], end)
    if not h.empty:
        s = h.iloc[:, 0]
        s.index = pd.DatetimeIndex(s.index)
        fix["fx"] = s.reindex(fix.index).where(fix["ttf_fix"].notna())   # only days already fixed
    tenors = cfg["fx_hedge"]["tenors"]
    h = blp.bdh([t for t, _ in tenors], "PX_LAST", days[0], end)
    value_date = pd.Timestamp(str(cfg["fx_hedge"]["value_date"])).date()
    for d in fix.index[fix["ttf_fix"].notna()]:
        row = h.loc[h.index.astype(str) == str(d.date())] if not h.empty else h
        if row.empty or row.isna().any(axis=None):
            warnings.append(f"No EUR/USD forward pips on {d:%d-%b-%y}: today's curve used")
            continue
        fix.loc[d, "pts"] = fwd_points(d.date(), value_date, {n: float(row.iloc[0, i]) for i, (_, n) in
                                                               enumerate(tenors)})
    gaps = [d for d in fix.index if d.date() < date.today() and pd.isna(fix.loc[d, "ttf_fix"])]
    if gaps:
        warnings.append(f"No Jan-27 settle on past pricing days {[f'{d:%d-%b-%y}' for d in gaps]} "
                        "(holiday not listed, or Bloomberg gap): they are valued at the current settle")
    # A fixed day needs its FX; one without is left on the forward and flagged.
    no_fx = [d for d in fix.index if pd.notna(fix.loc[d, "ttf_fix"]) and pd.isna(fix.loc[d, "fx"])]
    if no_fx:
        warnings.append(f"No EUR/USD close for fixed days {[f'{d:%d-%b-%y}' for d in no_fx]}: 1M forward used")
    return fix, warnings


def read_hand_inputs(path: Path | None) -> dict:
    """Inputs typed by hand in an earlier workbook (lots sold, fill prices, EUR sold, FX fill rates), by
    pricing date, so a refresh keeps them. Sections are found by their header in column B."""
    if path is None:
        return {}
    ws = load_workbook(path)[SHEET]
    dates, out = [], {}
    for r in range(1, ws.max_row + 1):
        head = ws[f"B{r}"].value
        if head not in INPUT_HEADS:
            continue
        i, rr = 0, r + 1
        while isinstance(ws[f"B{rr}"].value, (int, float)):
            if head == "Pricing Day":
                dates.append(pd.Timestamp(ws[f"C{rr}"].value).date())
            if i < len(dates):
                for col, key in INPUT_HEADS[head].items():
                    v = ws[f"{col}{rr}"].value
                    if isinstance(v, (int, float)):
                        out.setdefault(dates[i], {})[key] = float(v)
            i, rr = i + 1, rr + 1
    return out


# --- Model (Python twin of the sheet) -------------------------------------------------


def value(cfg: dict, market: pd.DataFrame, src: dict, fix: pd.DataFrame, hedge_label: str,
          hand: dict | None = None) -> dict:
    p = cfg["deal"]["purchase"]
    idx = _m(p["index_contract"])
    hm = market.index[market["label"] == hedge_label][0]
    n = len(fix)
    q_mwh = p["qty_tbtu"] * 1e6 / MMBTU_PER_MWH
    ratio, lot = cfg["hedge"]["ratio"], market.loc[hm, "lot_mwh"]
    fx_fwd = src["fx_spot"] + src["fx_pips"] / cfg["market"]["eurusd"]["pips_per_unit"]
    jan_fwd, h_fwd = market.loc[idx, "ttf_eur"], market.loc[hm, "ttf_eur"]
    fixed = fix["ttf_fix"].notna().to_numpy()
    ttf = fix["ttf_fix"].fillna(jan_fwd).to_numpy()
    fx = fix["fx"].fillna(fx_fwd).to_numpy()
    usd = ttf * fx / MMBTU_PER_MWH
    mwh = np.full(n, q_mwh / n)
    cum = np.round(ratio * np.cumsum(mwh) / lot + 0.0)   # Excel ROUND is half away from zero; no .5 ties here
    plan = np.diff(np.concatenate([[0.0], cum]))
    hd = [(hand or {}).get(d.date(), {}) for d in fix.index]
    lots = np.array([hd[i].get("lots", plan[i]) for i in range(n)], dtype=float)
    settle = fix[f"h_{hedge_label}"].to_numpy(dtype=float)
    sell = np.array([hd[i].get("fill", settle[i] if not np.isnan(settle[i]) else h_fwd) for i in range(n)])
    sold = lots[fixed].sum()
    avg_fx = fx.mean()
    price = usd.mean() + p["premium_usd_mmbtu"]
    avg_sell = (lots * sell).sum() / lots.sum()
    x = price - avg_sell * avg_fx / MMBTU_PER_MWH
    # FX hedge: sell the EUR the TTF lots bring in, forward to one value date
    eur_plan = cfg["fx_hedge"]["ratio"] * lots * lot * sell
    eur = np.array([hd[i].get("eur", eur_plan[i]) for i in range(n)])
    spot = fix["fx"].fillna(src["fx_spot"]).to_numpy()
    pts = fix["pts"].fillna(src["pts_now"]).to_numpy()
    rate = np.array([hd[i].get("fx_fill", spot[i] + pts[i] / 1e4) for i in range(n)])
    usd_fx = eur * rate
    usd_buy = mwh * usd * MMBTU_PER_MWH
    fwd_now = src["fx_spot"] + src["pts_now"] / 1e4
    return dict(
        eur_plan_total=eur_plan.sum(), eur_sold=float(eur[fixed].sum()), eur_left=float(eur.sum() - eur[fixed].sum()),
        eur_next=float(eur[~fixed][0]) if (~fixed).any() else 0.0, fx_avg=usd_fx.sum() / eur.sum(), fwd_now=fwd_now,
        usd_fx=usd_fx.sum() / 1e6, usd_vs_buy=(usd_fx - usd_buy).sum() / 1e6,
        fx_mtm=float((eur[fixed] * (rate[fixed] - fwd_now)).sum() / 1e6), eur_rows=eur_plan, pts=pts,
        q_mwh=q_mwh, n=n, n_fixed=int(fixed.sum()), avg_fixed=float(ttf[fixed].mean()) if fixed.any() else None,
        exp_avg_eur=ttf.mean(), exp_avg_usd=usd.mean(), price=price, cost=price * p["qty_tbtu"],
        to_hedge=ratio * q_mwh, lot=lot, total_lots=plan.sum(), lots_sold=sold, lots_left=lots.sum() - sold,
        avg_sold=float((lots[fixed] * sell[fixed]).sum() / sold) if sold else None, avg_sell=avg_sell, h_fwd=h_fwd,
        mtm=float((lots[fixed] * (sell[fixed] - h_fwd)).sum() * lot / 1e6), spread=avg_sell - ttf.mean(),
        avg_fx=avg_fx, x=x, spread_usd=p["premium_usd_mmbtu"] - x, mwh_fixed=float(mwh[fixed].sum()),
        mwh_hedged=sold * lot, open_mwh=ratio * float(mwh[fixed].sum()) - sold * lot,
        plan=plan, usd=usd, sell=sell, fx_fwd=fx_fwd, jan_fwd=jan_fwd,
        next_lots=float(lots[~fixed][0]) if (~fixed).any() else 0.0,
    )


# --- Workbook -------------------------------------------------------------------------


def _put(ws, ref, value, style, *, fmt=None, bottom=False, align=None, bold=None):
    cell = ws[ref]
    cell._style = copy(style)
    cell.value = value
    if fmt is not None:
        cell.number_format = fmt
    if bottom:
        b = cell.border
        cell.border = Border(left=b.left, right=b.right, top=b.top, bottom=THIN)
    if align is not None:
        cell.alignment = Alignment(horizontal=align, vertical=cell.alignment.vertical, wrap_text=cell.alignment.wrap_text)
    if bold is not None:
        f = cell.font
        cell.font = Font(name=f.name, size=f.size, color=f.color, bold=bold, italic=f.italic)


def _block(ws, st, cols, title, top, rows, bar, last_row):
    """Header bar at ``top``, label/value/unit rows, a closing bar at ``last_row`` (as the other deals)."""
    lab, val, unit = cols
    _put(ws, f"{lab}{top}", title, st["hdr"])
    _put(ws, f"{val}{top}", None, st["hdr_mid"])
    _put(ws, f"{unit}{top}", None, st["hdr_end"])
    ws.merge_cells(f"{lab}{top}:{val}{top}")
    for r in range(top + 1, last_row):
        label, value, u, kind, fmt = rows.get(r, (None, None, None, "value", None))
        _put(ws, f"{lab}{r}", label, st["label"])
        style = {"input": st["input"], "pct": st["pct_input"], "text": st["input_text"]}.get(kind, st["value"])
        _put(ws, f"{val}{r}", value, style, fmt=fmt)
        if kind == "text":
            ws[f"{val}{r}"].alignment = Alignment(horizontal="right")
        if isinstance(u, datetime):
            _put(ws, f"{unit}{r}", u, st["unit_date"], fmt="mmm-yy")
        else:
            _put(ws, f"{unit}{r}", u, st["unit"])
    label, value, u, fmt = bar
    _put(ws, f"{lab}{last_row}", label, st["bar_label"])
    _put(ws, f"{val}{last_row}", value, st["bar_value"], fmt=fmt)
    _put(ws, f"{unit}{last_row}", u, st["bar_unit"])


def write_workbook(path: Path, cfg: dict, market: pd.DataFrame, src: dict, fix: pd.DataFrame,
                   lines: list[tuple[str, str]], hand: dict | None = None) -> dict:
    wb = load_workbook(REPO / cfg["workbook_template"])
    st = {k: copy(wb[TEMPLATE_SHEET][ref]._style) for k, ref in STYLE_REFS.items()}
    ws = wb.create_sheet(SHEET)
    for name in list(wb.sheetnames):
        if name != SHEET:
            del wb[name]
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    for col, width in WIDTHS.items():
        ws.column_dimensions[col].width = width

    p = cfg["deal"]["purchase"]
    idx = _m(p["index_contract"])
    hedge_labels = [_label(_m(m)) for m in cfg["hedge"]["months"]]
    default_label = _label(_m(cfg["hedge"]["default_month"]))
    m_last = MKT_FIRST + len(market) - 1
    mrng = lambda col: f"${col}${MKT_FIRST}:${col}${m_last}"  # noqa: E731
    pick = lambda col: f"INDEX({mrng(col)},MATCH($C$1,{mrng('R')},0))"  # noqa: E731
    s0 = SCH_TOP + 1
    s1 = s0 + len(fix) - 1
    srng = lambda col: f"${col}${s0}:${col}${s1}"  # noqa: E731
    fx_fwd = "$S$14"
    jan_fwd = f"INDEX({mrng('S')},MATCH($D$13,{mrng('Q')},0))"

    # Row 1: hedge month picker (merged C1:F1), as the FOB workbook's pickers
    _put(ws, "B1", "Hedge month (TTF)", st["pick_label"])
    _put(ws, "C1", default_label, st["hdr"], fmt="@", align="center", bold=True)   # trader's style, 25-Nov-26
    ws.merge_cells("C1:F1")

    # Rows 2-7: bars, headline numbers
    for col, text in (("B", "BGN Purchase"), ("F", "Hedge"), ("J", "Locked")):
        _put(ws, f"{col}2", text, st["title"])
    for (lab, mid, end), text, dv in ((("B", "C", "D"), "Buy FOB, avg TTF Jan-27 front", idx.to_pydatetime()),
                                      (("F", "G", "H"), '="Sell TTF "&$C$1&" (TAS)"', f"=MAX({srng('C')})"),
                                      (("J", "K", "L"), "Purchase vs Hedge Month", "=$R$3")):
        _put(ws, f"{lab}3", text, st["bar"])
        _put(ws, f"{mid}3", None, st["bar_mid"])
        _put(ws, f"{end}3", dv, st["bar_date"], fmt="dd-mmm-yy")
    ws["D3"].number_format = "mmm-yy"
    _put(ws, "D4", "load month", st["below_bar"], align="right")
    _put(ws, "H4", "last pricing day", st["below_bar"], align="right")
    _put(ws, "L4", "market date", st["below_bar"], align="right")
    for (lab, val, unit), label, formula, u in ((("B", "C", "D"), "Purchase Cost (exp.)", "=C21", "M$"),
                                                (("F", "G", "H"), "Hedge MtM (sold lots)", "=G21", "M EUR"),
                                                (("J", "K", "L"), "Fixed, not hedged", "=K20", "MWh")):
        _put(ws, f"{lab}5", label, st["pnl_label"])
        _put(ws, f"{val}5", formula, st["pnl_value"], fmt="#,##0" if u == "MWh" else None)
        _put(ws, f"{unit}5", u, st["pnl_unit"])
    _put(ws, "B7", "Next Pricing Day", st["kpi_label"])
    _put(ws, "C7", f'=IFERROR(INDEX({srng("C")},MATCH("Open",{srng("D")},0)),"done")', st["kpi_value"],
         fmt="dd-mmm-yy")
    _put(ws, "F7", "Lots to Sell That Day", st["kpi_label"])
    _put(ws, "G7", f'=IFERROR(INDEX({srng("M")},MATCH("Open",{srng("D")},0)),0)', st["kpi_value"], fmt="#,##0")
    _put(ws, "H7", "lots", st["kpi_unit"])
    _put(ws, "J7", '="Purchase = TTF "&$C$1&" +"', st["kpi_label"])
    _put(ws, "K7", "=K21", st["kpi_value"], fmt="0.000")
    _put(ws, "L7", "$/MMBtu", st["kpi_unit"])

    # Rows 10-21: the three blocks
    _block(ws, st, ("B", "C", "D"), "BGN buys FOB (floating)", 10, {
        11: ("Purchase Qty (loaded)", p["qty_tbtu"], "TBtu", "input", "0.000"),
        12: ("Purchase Qty", f"=C11*1000000/{MMBTU_PER_MWH}", "MWh", "value", "#,##0"),
        13: ("Indexation", "TTF front", idx.to_pydatetime(), "text", None),
        14: ("Pricing Days", f"=COUNT({srng('C')})", "days", "value", "0"),
        15: ("Days Fixed", f"=COUNT({srng('E')})", "days", "value", "0"),
        16: ("Avg TTF Fixed So Far", f'=IF(C15=0,"",AVERAGE({srng("E")}))', "EUR/MWh", "value", "0.000"),
        17: ("Exp. Avg TTF (fixed + fwd)", f"=(SUM({srng('E')})+(C14-C15)*{jan_fwd})/C14", "EUR/MWh", "value",
             "0.000"),
        18: ("Exp. Avg TTF in USD", f"=AVERAGE({srng('G')})", "$/MMBtu", "value", "0.000"),
        19: ("Premium (+)/discount (-)", p["premium_usd_mmbtu"], "$/MMBtu", "input", "0.00"),
        20: ("Purchase Price (exp.)", "=C18+C19", "$/MMBtu", "value", "0.000"),
    }, ("Purchase Cost (exp.)", "=C20*C11", "M$", "0.00"), 21)
    _block(ws, st, ("F", "G", "H"), "Hedge: sell TTF futures", 10, {
        11: ("Hedge Month", f"={pick('Q')}", None, "value", "mmm-yy"),
        12: ("Hedge Ratio", cfg["hedge"]["ratio"], "of buy", "pct", "0%"),
        13: ("Volume to Hedge", "=C12*G12", "MWh", "value", "#,##0"),
        14: ("Lot Size (1 MW x hours)", f"={pick('U')}", "MWh", "value", "#,##0"),
        15: ("Total Lots (plan)", f"=SUM({srng('I')})", "lots", "value", "#,##0"),
        16: ("Lots Sold (fixed days)", f'=SUMIF({srng("D")},"Fixed",{srng("M")})', "lots", "value", "#,##0"),
        17: ("Lots Left", f"=SUM({srng('M')})-G16", "lots", "value", "#,##0"),
        18: ("Avg Sell Price So Far", f'=IF(G16=0,"",SUMPRODUCT(({srng("D")}="Fixed")*{srng("M")}*{srng("N")})/G16)',
             "EUR/MWh", "value", "0.000"),
        19: ("Exp. Avg Sell Price", f"=SUMPRODUCT({srng('M')},{srng('N')})/SUM({srng('M')})", "EUR/MWh", "value",
             "0.000"),
        20: ("Hedge Month Now", f"={pick('S')}", "EUR/MWh", "value", "0.000"),
    }, ("Hedge MtM (sold lots)", f'=SUMPRODUCT(({srng("D")}="Fixed")*{srng("M")}*({srng("N")}-G20))*G14/1000000',
        "M EUR", "0.00"), 21)
    _block(ws, st, ("J", "K", "L"), "Purchase vs hedge", 10, {
        11: ("Exp. Avg TTF Jan-27 (buy)", "=C17", "EUR/MWh", "value", "0.000"),
        12: ("Exp. Avg Sell (hedge)", "=G19", "EUR/MWh", "value", "0.000"),
        13: ("Spread Captured (sell - buy)", "=K12-K11", "EUR/MWh", "value", "0.000"),
        14: ("Avg EUR/USD (fixed + fwd)", f"=(SUM({srng('F')})+(C14-COUNT({srng('F')}))*{fx_fwd})/C14", "USD/EUR",
             "value", "0.0000"),
        15: ("Spread Captured in USD", "=C19-K21", "$/MMBtu", "value", "0.000"),
        16: ("Premium", "=C19", "$/MMBtu", "value", "0.00"),
        17: ("Purchase Price (exp.)", "=C20", "$/MMBtu", "value", "0.000"),
        18: ("Purchase Fixed", f'=SUMIF({srng("D")},"Fixed",{srng("H")})', "MWh", "value", "#,##0"),
        19: ("Hedged (sold lots)", "=G16*G14", "MWh", "value", "#,##0"),
        20: ("Fixed, not hedged (+ long)", "=G12*K18-K19", "MWh", "value", "#,##0"),
    }, ('="Purchase = TTF "&$C$1&" +"', f"=C20-G19*K14/{MMBTU_PER_MWH}", "$/MMBtu", "0.000"), 21)
    ws["H3"]._style = copy(st["bar_date"])
    ws["H3"].number_format = "dd-mmm-yy"
    ws["J21"].alignment = Alignment(horizontal="left")

    # Schedule: one row per pricing day
    heads = ["Pricing Day", "Date", "Status", "TTF Jan-27 Settle", "EUR/USD", "Fixing $/MMBtu", "MWh Priced",
             "Plan Lots", "Lots Sold (input)", "Fill Price (input)", "Hedge Month Settle", "Lots Used",
             "Sell Price Used"] + [f"TTF {lab}" for lab in hedge_labels]
    cols = ["B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"][:len(heads)]
    for col, h in zip(cols, heads):
        _put(ws, f"{col}{SCH_TOP}", h, st["voy_hdr"], align="left" if col == "B" else "center")
        ws[f"{col}{SCH_TOP}"].alignment = Alignment(horizontal="left" if col == "B" else "center", wrap_text=True,
                                                    vertical="center")
    ws.row_dimensions[SCH_TOP].height = 30
    h_cols = cols[13:]
    h_rng = lambda r: f"${h_cols[0]}{r}:${h_cols[-1]}{r}"  # noqa: E731
    h_hdr = f"${h_cols[0]}${SCH_TOP}:${h_cols[-1]}${SCH_TOP}"
    for i, (d, row) in enumerate(fix.iterrows()):
        r = s0 + i
        known = lambda v: None if pd.isna(v) else float(v)  # noqa: E731
        _put(ws, f"B{r}", i + 1, st["voy_label"], fmt="0", align="left")
        _put(ws, f"C{r}", d.to_pydatetime(), st["input"], fmt="ddd dd-mmm-yy")
        _put(ws, f"D{r}", f'=IF(E{r}<>"","Fixed","Open")', st["voy_value"], fmt="General", align="center")
        _put(ws, f"E{r}", known(row["ttf_fix"]), st["input"], fmt="0.000")
        _put(ws, f"F{r}", known(row["fx"]), st["input"], fmt="0.0000")
        _put(ws, f"G{r}", f'=IF(E{r}="",{jan_fwd},E{r})*IF(F{r}="",{fx_fwd},F{r})/{MMBTU_PER_MWH}', st["voy_value"],
             fmt="0.000")
        _put(ws, f"H{r}", f"=$C$12/$C$14", st["voy_value"], fmt="#,##0")
        prev = f"-ROUND($G$12*SUM($H${s0}:H{r - 1})/$G$14,0)" if i else ""
        _put(ws, f"I{r}", f"=ROUND($G$12*SUM($H${s0}:H{r})/$G$14,0){prev}", st["voy_value"], fmt="#,##0")
        h_in = (hand or {}).get(d.date(), {})
        _put(ws, f"J{r}", h_in.get("lots"), st["input"], fmt="#,##0")
        _put(ws, f"K{r}", h_in.get("fill"), st["input"], fmt="0.000")
        pick_h = f"INDEX({h_rng(r)},MATCH(\"TTF \"&$C$1,{h_hdr},0))"
        _put(ws, f"L{r}", f'=IF({pick_h}="","",{pick_h})', st["voy_value"], fmt="0.000")
        _put(ws, f"M{r}", f'=IF(J{r}="",I{r},J{r})', st["voy_value"], fmt="#,##0")
        _put(ws, f"N{r}", f'=IF(K{r}<>"",K{r},IF(L{r}<>"",L{r},$G$20))', st["voy_value"], fmt="0.000")
        for col, lab in zip(h_cols, hedge_labels):
            _put(ws, f"{col}{r}", known(row[f"h_{lab}"]), st["input"], fmt="0.000")
    tot = s1 + 1
    _put(ws, f"B{tot}", "Total / average", st["bar_label"])
    for col in cols[1:]:
        _put(ws, f"{col}{tot}", None, st["bar_value"])
    ws[f"G{tot}"].value, ws[f"G{tot}"].number_format = f"=AVERAGE({srng('G')})", "0.000"
    ws[f"H{tot}"].value, ws[f"H{tot}"].number_format = f"=SUM({srng('H')})", "#,##0"
    ws[f"I{tot}"].value, ws[f"I{tot}"].number_format = f"=SUM({srng('I')})", "#,##0"
    ws[f"M{tot}"].value, ws[f"M{tot}"].number_format = f"=SUM({srng('M')})", "#,##0"
    ws[f"N{tot}"].value, ws[f"N{tot}"].number_format = f"=G19", "0.000"
    notes = [
        "Blue cells are inputs. The refresh fills E, F and the TTF hedge-month columns from Bloomberg settles; type "
        "the lots actually sold (J) and fill prices (K) by hand.",
        "Open days use the current Jan-27 settle (Market) and the 1M EUR/USD forward. Plan lots are rounded on the "
        "cumulative target, so they add up to Volume to Hedge / Lot Size.",
        "A day is Fixed once its Jan-27 settle is in E; its lots count as sold. Sell price: fill (K), else that day's "
        "hedge-month settle (TAS), else the current settle.",
    ]
    for i, text in enumerate(notes):
        _put(ws, f"B{tot + 2 + i}", text, st["src_text"])

    # EUR/USD hedge: block, then one row per pricing day (row i here = pricing day i above)
    fx_cfg = cfg["fx_hedge"]
    ft = tot + 6
    f0 = ft + 14
    f1 = f0 + len(fix) - 1
    frng = lambda col: f"${col}${f0}:${col}${f1}"  # noqa: E731
    value_date = pd.Timestamp(str(fx_cfg["value_date"])).to_pydatetime()
    _block(ws, st, ("B", "C", "D"), "EUR/USD hedge: sell EUR fwd", ft, {
        ft + 1: ("Value Date (inputs.yaml)", value_date, None, "value", "dd-mmm-yy"),
        ft + 2: ("Hedge Ratio (of EUR from TTF)", fx_cfg["ratio"], None, "pct", "0%"),
        ft + 3: ("EUR to Sell (plan)", f"=SUM({frng('E')})", "EUR", "value", "#,##0"),
        ft + 4: ("EUR Sold (fixed days)", f'=SUMIF({frng("D")},"Fixed",{frng("G")})', "EUR", "value", "#,##0"),
        ft + 5: ("EUR Left", f"=SUM({frng('G')})-C{ft + 4}", "EUR", "value", "#,##0"),
        ft + 6: ("EUR to Sell Next Pricing Day", f'=IFERROR(INDEX({frng("G")},MATCH("Open",{frng("D")},0)),0)', "EUR",
                 "value", "#,##0"),
        ft + 7: ("Avg Fwd Rate (exp.)", f"=SUM({frng('M')})/SUM({frng('G')})", "USD/EUR", "value", "0.0000"),
        ft + 8: ("Fwd Rate Now (to value date)", "=$S$15", "USD/EUR", "value", "0.0000"),
        ft + 9: ("USD Bought (exp.)", f"=SUM({frng('M')})/1000000", "M$", "value", "0.00"),
        ft + 10: ("USD Bought - Purchase (ex prem.)", f"=SUM({frng('O')})/1000000", "M$", "value", "0.00"),
    }, ("FX MtM (sold EUR)", f'=SUMPRODUCT(({frng("D")}="Fixed")*{frng("G")}*({frng("L")}-$S$15))/1000000', "M$",
        "0.00"), ft + 11)
    _put(ws, f"F{ft + 1}", "Sell EUR, buy USD. Size each day = EUR the TTF lots sold that day bring in (lots x lot MWh "
                           "x sell price); the Jan-27 short is delivered, so that EUR is received.", st["src_text"])
    _put(ws, f"F{ft + 2}", "Rate = that day's EUR/USD fixing (same rate as the purchase conversion, column F above) + "
                           "forward points to the value date. Open days: today's spot and points.", st["src_text"])
    _put(ws, f"F{ft + 3}", "Blue cells: points filled by the refresh from Bloomberg; type the EUR actually sold (F) "
                           "and the dealt rate (K) by hand. A refresh keeps hand inputs.", st["src_text"])
    heads = ["FX Day", "Date", "Status", "EUR to Sell", "EUR Sold (input)", "EUR Used", "Spot Fixing", "Fwd Points",
             "Fwd Rate", "Dealt Rate (input)", "Rate Used", "USD Bought", "Purchase USD (ex prem.)", "USD - Purchase"]
    fcols = ["B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O"]
    for col, h in zip(fcols, heads):
        _put(ws, f"{col}{f0 - 1}", h, st["voy_hdr"])
        ws[f"{col}{f0 - 1}"].alignment = Alignment(horizontal="left" if col == "B" else "center", wrap_text=True,
                                                   vertical="center")
    ws.row_dimensions[f0 - 1].height = 30
    for i, (d, row) in enumerate(fix.iterrows()):
        r, t = f0 + i, s0 + i
        h_in = (hand or {}).get(d.date(), {})
        _put(ws, f"B{r}", i + 1, st["voy_label"], fmt="0", align="left")
        _put(ws, f"C{r}", f"=C{t}", st["voy_value"], fmt="ddd dd-mmm-yy")
        _put(ws, f"D{r}", f"=D{t}", st["voy_value"], fmt="General", align="center")
        _put(ws, f"E{r}", f"=$C${ft + 2}*M{t}*$G$14*N{t}", st["voy_value"], fmt="#,##0")
        _put(ws, f"F{r}", h_in.get("eur"), st["input"], fmt="#,##0")
        _put(ws, f"G{r}", f'=IF(F{r}="",E{r},F{r})', st["voy_value"], fmt="#,##0")
        _put(ws, f"H{r}", f'=IF(F{t}="",$S$13,F{t})', st["voy_value"], fmt="0.0000")
        _put(ws, f"I{r}", float(row["pts"]) if pd.notna(row["pts"]) else src["pts_now"], st["input"], fmt="0.00")
        _put(ws, f"J{r}", f"=H{r}+I{r}/{cfg['market']['eurusd']['pips_per_unit']}", st["voy_value"], fmt="0.0000")
        _put(ws, f"K{r}", h_in.get("fx_fill"), st["input"], fmt="0.0000")
        _put(ws, f"L{r}", f'=IF(K{r}="",J{r},K{r})', st["voy_value"], fmt="0.0000")
        _put(ws, f"M{r}", f"=G{r}*L{r}", st["voy_value"], fmt="#,##0")
        _put(ws, f"N{r}", f"=H{t}*G{t}*{MMBTU_PER_MWH}", st["voy_value"], fmt="#,##0")
        _put(ws, f"O{r}", f"=M{r}-N{r}", st["voy_value"], fmt="#,##0")
    ftot = f1 + 1
    _put(ws, f"B{ftot}", "Total / average", st["bar_label"])
    for col in fcols[1:]:
        _put(ws, f"{col}{ftot}", None, st["bar_value"])
    for col in ("E", "G", "M", "N", "O"):
        ws[f"{col}{ftot}"].value, ws[f"{col}{ftot}"].number_format = f"=SUM({frng(col)})", "#,##0"
    ws[f"L{ftot}"].value, ws[f"L{ftot}"].number_format = f"=C{ft + 7}", "0.0000"

    # Market block (Q:W)
    _put(ws, "Q2", "Market", st["mkt_title"])
    _put(ws, "Q3", "SETTL. DATE", st["date_label"])
    _put(ws, "R3", datetime.combine(src["settled"], datetime.min.time()), st["date_value"])
    for col, h, u in [("Q", "Month", None), ("R", "Label", None), ("S", "TTF", "EUR/MWh"), ("T", "TTF", "USD/MMBtu"),
                      ("U", "Lot", "MWh"), ("V", "Last Trade", None), ("W", "Ticker", None)]:
        _put(ws, f"{col}5", h, st["hdr_month"] if col == "Q" else st["mkt_hdr"])
        _put(ws, f"{col}6", u, st["unit_month"] if col == "Q" else st["mkt_unit"])
    for i, (m, row) in enumerate(market.iterrows()):
        r, line = MKT_FIRST + i, MKT_FIRST + i == m_last
        _put(ws, f"Q{r}", m.to_pydatetime(), st["mkt_month"], bottom=line)
        _put(ws, f"R{r}", row["label"], st["mkt_value"], fmt="@", bottom=line, align="center")
        _put(ws, f"S{r}", None if pd.isna(row["ttf_eur"]) else float(row["ttf_eur"]), st["mkt_value"], fmt="0.000",
             bottom=line)
        _put(ws, f"T{r}", None if pd.isna(row["ttf_usd_tmr"]) else float(row["ttf_usd_tmr"]), st["mkt_value"],
             fmt="0.000", bottom=line)
        _put(ws, f"U{r}", float(row["lot_mwh"]), st["mkt_value"], fmt="#,##0", bottom=line)
        _put(ws, f"V{r}", row["last_trade"].to_pydatetime(), st["mkt_value"], fmt="dd-mmm-yy", bottom=line)
        _put(ws, f"W{r}", row["ticker"], st["mkt_value"], fmt="General", bottom=line, align="left")
    _put(ws, "Q12", "EUR/USD", st["hdr_month"])
    _put(ws, "R12", None, st["mkt_hdr"])
    _put(ws, "S12", None, st["mkt_hdr"])
    _put(ws, "Q13", "Spot", st["mkt_month"])
    _put(ws, "S13", src["fx_spot"], st["mkt_value"], fmt="0.0000")
    _put(ws, "Q14", "1M fwd", st["mkt_month"], bottom=True)
    _put(ws, "R14", src["fx_pips"], st["mkt_value"], fmt="0.00", bottom=True)
    _put(ws, "S14", f"=S13+R14/{cfg['market']['eurusd']['pips_per_unit']}", st["mkt_value"], fmt="0.0000", bottom=True)
    _put(ws, "Q15", "To value date", st["mkt_month"], bottom=True)
    _put(ws, "R15", src["pts_now"], st["mkt_value"], fmt="0.00", bottom=True)
    _put(ws, "S15", f"=S13+R15/{cfg['market']['eurusd']['pips_per_unit']}", st["mkt_value"], fmt="0.0000", bottom=True)
    ws["Q14"].border = Border()
    ws["R14"]._style = copy(st["mkt_value"])
    ws["R14"].number_format = "0.00"
    ws["S14"]._style = copy(st["mkt_value"])
    ws["S14"].number_format = "0.0000"
    _put(ws, "T13", "R = pips", st["src_text"])
    top = 17
    _put(ws, f"Q{top}", "Sources", st["mkt_title"])
    for i, (item, text) in enumerate(lines, start=1):
        _put(ws, f"Q{top + i}", item, st["src_item"])
        _put(ws, f"R{top + i}", text, st["src_text"])

    ws.data_validations = DataValidationList()
    dv = DataValidation(type="list", formula1='"' + ",".join(hedge_labels) + '"')
    dv.add("C1")
    ws.data_validations.append(dv)
    wb.active = 0
    wb.defined_names.clear()
    wb._external_links = []
    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)
    return dict(s0=s0, s1=s1, hedge_labels=hedge_labels, default_label=default_label, ft=ft, f0=f0, f1=f1)


CHECK = {"C12": "q_mwh", "C14": "n", "C15": "n_fixed", "C17": "exp_avg_eur", "C18": "exp_avg_usd", "C20": "price",
         "C21": "cost", "G13": "to_hedge", "G14": "lot", "G15": "total_lots", "G16": "lots_sold", "G17": "lots_left",
         "G19": "avg_sell", "G20": "h_fwd", "G21": "mtm", "K13": "spread", "K14": "avg_fx", "K15": "spread_usd",
         "K18": "mwh_fixed", "K19": "mwh_hedged", "K20": "open_mwh", "K21": "x", "G7": "next_lots"}


FX_CHECK = {3: "eur_plan_total", 4: "eur_sold", 5: "eur_left", 6: "eur_next", 7: "fx_avg", 8: "fwd_now", 9: "usd_fx",
            10: "usd_vs_buy", 11: "fx_mtm"}   # row offset in the FX block -> model key


def excel_check(path: Path, cfg, market, src, fix, cells, hand=None) -> tuple[bool, str, dict]:
    """Excel against Python for each hedge month; amounts compared relative to their size (EUR in 1e8s)."""
    import xlwings as xw

    app = xw.App(visible=False, add_book=False)
    worst, by_month = 0.0, {}
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.Calculation = -4105
        sh = book.sheets[SHEET]
        for lab in cells["hedge_labels"]:
            sh.range("C1").value = lab
            app.api.CalculateFull()
            r = value(cfg, market, src, fix, lab, hand)
            by_month[lab] = r
            gap = lambda xl, py: abs(float(xl) - float(py)) / max(1.0, abs(float(py)))  # noqa: E731
            for ref, key in CHECK.items():
                worst = max(worst, gap(sh.range(ref).value, r[key]))
            for off, key in FX_CHECK.items():
                worst = max(worst, gap(sh.range(f"C{cells['ft'] + off}").value, r[key]))
            plan = np.array(sh.range(f"I{cells['s0']}:I{cells['s1']}").value, dtype=float)
            worst = max(worst, float(np.abs(plan - r["plan"]).max()))
            eur = np.array(sh.range(f"E{cells['f0']}:E{cells['f1']}").value, dtype=float)
            worst = max(worst, float((np.abs(eur - r["eur_rows"]) / np.maximum(1.0, np.abs(r["eur_rows"]))).max()))
        sh.range("C1").value = cells["default_label"]
        app.api.CalculateFull()
        book.save()
        book.close()
    finally:
        app.quit()
    ok = worst < TOLERANCE
    n = len(CHECK) + len(FX_CHECK) + 2 * len(fix)
    return ok, f"{'OK' if ok else 'MISMATCH'}: {n} cells x {len(cells['hedge_labels'])} hedge months, " \
               f"max relative |Excel - Python| {worst:.1e}", by_month


def _output_path(stem: str, settled: date) -> Path:
    path = HERE / f"{stem}_{settled.isoformat()}.xlsx"
    version = 2
    while path.exists():
        path = HERE / f"{stem}_{settled.isoformat()}_v{version}.xlsx"
        version += 1
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-excel", action="store_true", help="skip the Excel recalculation and check")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    market, src, warnings = pull_market(cfg)
    days = pricing_days(cfg, market)
    fix, w2 = pull_fixings(cfg, market, days)
    warnings += w2
    idx = _m(cfg["deal"]["purchase"]["index_contract"])
    prev = idx - pd.DateOffset(months=1)
    lines = [
        ("TTF", f"Bloomberg TZT<m><yy> Comdty PX_SETTLE (ICE Endex, EUR/MWh), settled {src['settled']:%d-%b-%y}; "
                "TMR<m><yy> PX_SETTLE (USD/MMBtu) as a cross-check"),
        ("Lots, expiry", "Bloomberg FUT_CONT_SIZE (MWh per lot), FUT_LAST_TRADE_DT"),
        ("Window", f"Jan-27 front: day after {market.loc[prev, 'ticker'].split()[0]} last trade "
                   f"({market.loc[prev, 'last_trade']:%d-%b-%y}) to {market.loc[idx, 'ticker'].split()[0]} last trade "
                   f"({market.loc[idx, 'last_trade']:%d-%b-%y}), {len(days)} trading days; exchange holidays "
                   f"{', '.join(pd.Timestamp(str(h)).strftime('%d-%b') for h in cfg['pricing_window']['holidays'])} "
                   "(28-Dec a pricing day: trader 25-Nov-26; last trading day counted: Q33)"),
        ("Fixings", "Bloomberg TZTF27 / hedge months PX_SETTLE history and EUR BGN Curncy PX_LAST per pricing day, "
                    "filled by the refresh"),
        ("EUR/USD", f"Bloomberg EUR BGN Curncy {src['fx_spot']:.4f} + EUR1M BGN Curncy {src['fx_pips']:.2f} pips, "
                    f"{src['fx_as_of']:%d-%b-%y} (open days)"),
        ("FX hedge", "Forward points: Bloomberg " + ", ".join(f"{t} {src['tenor_pips'][n]:.2f}" for t, n in
                     cfg["fx_hedge"]["tenors"]) + f" pips on {src['fx_as_of']:%d-%b-%y} (same tickers' PX_LAST history "
                     f"for fixed days), linear in days from spot to {pd.Timestamp(str(cfg['fx_hedge']['value_date'])):%d-%b-%y}"
                     " (value date, desk default Q38)"),
        ("Purchase", f"{cfg['deal']['purchase']['qty_tbtu']} TBtu, TTF + ({cfg['deal']['purchase']['premium_usd_mmbtu']})"
                     " $/MMBtu: 3.6 TBtu typed by the trader 25-Nov-26; premium the Senegal cargo's, desk default (Q32)"),
        ("Trader", "25-Nov-26: FOB in January, paid at the average TTF while Jan-27 is front month, no sale fixed. "
                   "Workbook edits 25-Nov-26: 3.6 TBtu, 28-Dec priced, hedge in Jan-27, layout"),
        ("Open", "Q32 premium, Q33 last day, Q34 EUR->USD conversion, Q37 TAS execution, Q38 FX value date and "
                 "size (questions.md)"),
    ] + [("Note", w) for w in warnings]

    path = _output_path(cfg["output_stem"], src["settled"])
    earlier = sorted((p for p in HERE.glob(f"{cfg['output_stem']}_*.xlsx") if not p.name.startswith("~$")),
                     key=lambda p: p.stat().st_mtime)
    prev_book = earlier[-1] if earlier else None
    hand = read_hand_inputs(prev_book)
    cells = write_workbook(path, cfg, market, src, fix, lines, hand)
    msg, ok = "not run (--no-excel)", True
    res = {lab: value(cfg, market, src, fix, lab, hand) for lab in cells["hedge_labels"]}
    if not args.no_excel:
        ok, msg, _ = excel_check(path, cfg, market, src, fix, cells, hand)

    sched = pd.DataFrame({"date": [d.date() for d in fix.index], "ttf_jan27_fix": fix["ttf_fix"].values,
                          "eurusd": fix["fx"].values, "fwd_points": fix["pts"].values,
                          **{f"plan_lots_{lab}": r["plan"] for lab, r in res.items()}})
    write_csv(sched, path.with_name(path.stem + "_schedule.csv"), index=False)
    rows = [(f"{k}[{lab}]", float(r[k])) for lab, r in res.items()
            for k in ("q_mwh", "n", "n_fixed", "exp_avg_eur", "exp_avg_usd", "price", "cost", "lot", "total_lots",
                      "lots_sold", "avg_sell", "h_fwd", "mtm", "spread", "avg_fx", "x", "eur_plan_total", "eur_sold",
                      "fx_avg", "fwd_now", "usd_fx", "usd_vs_buy", "fx_mtm")]
    write_csv(pd.DataFrame(rows, columns=["item", "value"]), path.with_name(path.stem + "_results.csv"), index=False)

    print(f"\n{cfg['deal']['name']}  (settled {src['settled']:%d-%b-%y})")
    print(f"  Pricing window {days[0]:%a %d-%b-%y} .. {days[-1]:%a %d-%b-%y}: {len(days)} days, "
          f"{int(fix['ttf_fix'].notna().sum())} fixed")
    print(market.to_string())
    for lab, r in res.items():
        print(f"  Hedge {lab}: lot {r['lot']:.0f} MWh, {r['total_lots']:.0f} lots, per day "
              f"{sorted(set(r['plan'].astype(int)))}; exp. buy {r['exp_avg_eur']:.3f} EUR/MWh = {r['exp_avg_usd']:.3f} "
              f"$/MMBtu; purchase {r['price']:.3f} $/MMBtu, {r['cost']:.2f} M$; = TTF {lab} + {r['x']:.3f}")
        print(f"     FX: sell {r['eur_plan_total'] / 1e6:.2f} M EUR (per day {r['eur_rows'].min() / 1e6:.2f}-"
              f"{r['eur_rows'].max() / 1e6:.2f}) at {r['fx_avg']:.4f} exp. = {r['usd_fx']:.2f} M$; vs purchase USD "
              f"{r['usd_vs_buy']:+.3f} M$")
    print(f"  Hand inputs carried from {prev_book.name if prev_book else 'none'}: "
          f"{sum(len(v) for v in hand.values())} cells on {len(hand)} days")
    print("\nWarnings:" if warnings else "\nWarnings: none")
    for w in warnings:
        print(f"  - {w}")
    print(f"\nExcel check: {msg}\nWorkbook: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
