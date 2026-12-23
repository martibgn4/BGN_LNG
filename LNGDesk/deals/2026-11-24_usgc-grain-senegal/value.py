"""USGC FOB cargo, part sold DES Isle of Grain on NBP, rest DES Senegal: breakeven Senegal price.

    python LNGDesk/deals/2026-11-24_usgc-grain-senegal/value.py            # pull, value, Excel check
    python LNGDesk/deals/2026-11-24_usgc-grain-senegal/value.py --no-excel

Voyage P&L (M$, undiscounted), BGN pays every cost:
    purchase      = Q_buy x (TTF(purchase month) + premium)
    Grain revenue = Q_grain x (slope x (NBP $/MMBtu + adj) + constant),  NBP $ = GBp/th x GBPUSD / 10
    voyage costs  = charter $/d x charter days + FO $/t x t/day x charter days + port charges + EUA + canal
                    charter days = Sabine -> Grain -> Dakar sea days + 3 port calls; ballast Dakar -> Sabine
    Q_senegal     = Q_buy - Q_grain - laden boil-off (Sabine departure -> Dakar discharge) - ballast heel
                    (Dakar -> Sabine): Senegal takes everything left (trader, 24-Nov-26)
    breakeven     = (purchase + voyage costs - Grain revenue) / Q_senegal   $/MMBtu, quoted as TTF Jan-27 + x

Opportunity cost: the same cargo sent whole to NWE (picker C1). For the "FOB model" rows the
netback is LNGDesk.fob.route_netback (TTF + Spark NWE discount, M/M+1 blend, round-trip voyage);
the "NBP formula" row sells the whole cargo at Grain at the Grain buyer's formula.
    breakeven vs alternative = breakeven + P&L(alternative) / Q_senegal

The workbook (one tab, laid out like the desk FOB template) carries the same arithmetic as live
formulas; this script recalculates it in Excel and checks it against Python, for every
alternative in C1.
"""

from __future__ import annotations

import argparse
import math
import sys
from copy import copy
from dataclasses import replace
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
from openpyxl.worksheet.formula import DataTableFormula  # noqa: E402

from LNGDesk import market_data as md  # noqa: E402
from LNGDesk import ports  # noqa: E402
from LNGDesk.csv_out import write_csv  # noqa: E402
from LNGDesk.fob import Cargo, nwe_port_config, route_from_config, route_netback  # noqa: E402

SHEET = "USGC-Grain-Senegal"
TEMPLATE_SHEET = "Fair Value - FOB US"
FOB_CONFIG = REPO / "LNGDesk" / "config" / "fob_us.yaml"
TOLERANCE = 1e-9
THIN = Side(style="thin")
HAIR = Side(style="hair")
MKT_FIRST = 7
VOY_TOP = 43            # voyage table header row
ALT_TOP = 53            # alternatives table header row

STYLE_REFS = {   # FOB template cells whose formats this sheet reuses (as the DES JKTC deal)
    "title": "B2", "bar": "B3", "bar_mid": "C3", "bar_date": "D3", "below_bar": "D4",
    "pnl_label": "B5", "pnl_value": "C5", "pnl_unit": "D5",
    "kpi_label": "J7", "kpi_value": "K7", "kpi_unit": "L7",
    "hdr": "B10", "hdr_mid": "C10", "hdr_end": "D10",
    "label": "B11", "input": "C11", "unit": "D11", "input_text": "C12", "unit_date": "D12",
    "value": "C13", "pct_input": "C44",
    "bar_label": "B35", "bar_value": "C35", "bar_unit": "D35",
    "mkt_title": "Q2", "date_label": "Q3", "date_value": "R3", "hdr_month": "Q5", "mkt_hdr": "R5",
    "unit_month": "Q6", "mkt_unit": "R6", "mkt_month": "Q20", "mkt_value": "R30",
    "tbl_title": "Z2", "tbl_title_line": "AA2", "tbl_hdr_month": "Z5", "tbl_hdr": "AB5", "tbl_month": "Z8",
    "tbl_first": "AA8", "tbl_value": "AB8", "src_item": "B63", "src_text": "B64",
    "pick_label": "F7", "pick_value": "C12",
    "voy_hdr": "C63", "voy_label": "B65", "voy_value": "C65",
}
WIDTHS = {"A": 2, "B": 27, "C": 11, "D": 9.5, "E": 7, "F": 18, "G": 11, "H": 9.5, "I": 7, "J": 19, "K": 11,
          "L": 9.5, "M": 9, "N": 9, "O": 9, "P": 9, "Q": 10, "R": 10, "S": 10, "T": 10, "U": 10, "V": 11, "W": 10,
          "X": 24, "Y": 24, "Z": 3, "AA": 3, "AB": 3, "AC": 14, "AD": 11, "AE": 11, "AF": 11, "AG": 11, "AH": 11}


def _m(value) -> pd.Timestamp:
    return pd.Timestamp(str(value)[:7] + "-01")


def _shift(month: pd.Timestamp, n: int) -> pd.Timestamp:
    return month + pd.DateOffset(months=n)


# --- Market data ----------------------------------------------------------------------


def gbpusd_forwards(months: list[pd.Timestamp], cfg: dict) -> md.Sourced:
    """Outright GBP/USD per month: Bloomberg spot + forward pips, linear in time to each month's
    15th, as the daily settlement mail does for EUR/USD. Live quotes (FX has no settlement)."""
    from xbbg import blp

    tenors = {f"GBP{t} BGN Curncy": float(n) for t, n in cfg["tenors"]}
    tickers = [cfg["spot"], *tenors]
    q = blp.bdp(tickers=tickers, flds=["px_last", "last_update_dt"])
    missing = [t for t in tickers if t not in q.index or pd.isna(q.at[t, "px_last"])]
    if cfg["spot"] in missing:
        raise RuntimeError(f"Bloomberg returned no px_last for {cfg['spot']}")
    spot = float(q.at[cfg["spot"], "px_last"])
    as_of = pd.Timestamp(q["last_update_dt"].dropna().mode().iloc[0]).date()
    grid = [(0.0, spot)] + [(n, spot + float(q.at[t, "px_last"]) / cfg["pips_per_unit"])
                            for t, n in tenors.items() if t not in missing]
    grid.sort()
    x, y = np.array([g[0] for g in grid]), np.array([g[1] for g in grid])
    vals = {m: float(np.interp((date(m.year, m.month, 15) - as_of).days / 365.25 * 12, x, y)) for m in months}
    pips = ", ".join(f"{t.split()[0]} {float(q.at[t, 'px_last']):g}" for t in tenors if t not in missing)
    notes = f"GBP/USD spot {spot:.4f} + forward pips ({pips}), linear in time to the 15th of the month"
    return md.Sourced(pd.Series(vals), "Bloomberg", "GBP BGN Curncy + GBP<tenor> BGN Curncy", "PX_LAST (live)",
                      as_of, notes=notes, warnings=[f"GBP forward not quoted: {missing}"] if missing else [])


def nbp_live(months: list[pd.Timestamp], max_spread_pct: float = 5.0) -> md.Sourced:
    """ICE NBP GBp/therm, live, same rule as the desk's live TTF (questions.md Q4): bid/ask mid where
    both sides are quoted and the spread is within ``max_spread_pct`` of mid, else a trade from today,
    else the last settle (warned). PX_LAST alone is not live for months that did not trade today."""
    from xbbg import blp

    tickers = {m: md.bbg_month_ticker("FN", m) for m in months}
    q = blp.bdp(tickers=list(tickers.values()),
                flds=["px_bid", "px_ask", "px_last", "last_update_dt", "px_settle", "px_settle_last_dt"])
    today = date.today()
    vals, basis, stale = {}, {}, []
    for m, t in tickers.items():
        row = q.loc[t] if t in q.index else pd.Series(dtype=object)
        bid, ask, last = row.get("px_bid"), row.get("px_ask"), row.get("px_last")
        if pd.notna(bid) and pd.notna(ask) and float(ask) >= float(bid) > 0:
            mid = (float(bid) + float(ask)) / 2
            if 100 * (float(ask) - float(bid)) / mid <= max_spread_pct:
                vals[m], basis[m] = mid, "mid"
                continue
        if pd.notna(last) and md._as_date(row.get("last_update_dt")) == today:
            vals[m], basis[m] = float(last), "trade today"
        elif pd.notna(row.get("px_settle")):
            vals[m], basis[m] = float(row["px_settle"]), "settle"
            stale.append(m)
        else:
            raise RuntimeError(f"Bloomberg returned no bid/ask, trade or settle for {t}")
    counts = pd.Series(basis).value_counts().to_dict()
    warnings = ([f"Live NBP: no usable quote and no trade today for {[f'{m:%b-%y}' for m in stale]}; "
                 "last settle used"] if stale else [])
    return md.Sourced(pd.Series(vals).sort_index(), "Bloomberg", "FN<m><yy> Comdty", "PX_MID/PX_LAST/PX_SETTLE",
                      today, notes=f"Live: ICE NBP GBp/therm bid/ask mid, else today's trade, else last settle ({counts})",
                      per_month_id={m: f"{t} ({basis[m]})" for m, t in tickers.items()}, warnings=warnings)


def pull_market(cfg: dict, fob_cfg: dict, live: bool = False) -> tuple[pd.DataFrame, dict, list[str]]:
    mk = cfg["market"]
    months = list(pd.date_range(_m(mk["months"]["first"]), _m(mk["months"]["last"]), freq="MS"))
    src_cfg = fob_cfg["sources"]
    warnings: list[str] = []
    print("Pulling TTF, NBP, BLNG2, fuel oil and GBP/USD from Bloomberg ...")
    ttf = md.ttf_usd(months, src_cfg["ttf"], mode="live" if live else "settle")
    if live:
        nbp = nbp_live(months, float(src_cfg["ttf"].get("live_max_spread_pct", 5.0)))
        warnings += ttf.warnings + nbp.warnings
    else:
        nbp = md.bbg_monthly_curve("FN", months, "px_settle", "px_settle_last_dt",
                                   "ICE NBP futures, GBp/therm, settlement")
    fx = gbpusd_forwards(months, mk["gbpusd"])
    warnings += fx.warnings
    fuel = md.fuel_oil_price(src_cfg["fuel_oil"])

    print("Pulling Spark NWE discount and Spark30FFA ...")
    token = md.spark_token()
    nwe_cfg, frt_cfg = src_cfg["nwe_discount"], src_cfg["freight"]
    nwe_chain = [md.spark_curve(token, c["contract"], nwe_cfg["price_key"], c["label"]) for c in nwe_cfg["chain"]]
    frt_chain = []
    for c in frt_cfg["chain"]:
        if c.get("system", "spark") == "spark":
            frt_chain.append(md.spark_curve(token, c["contract"], frt_cfg["price_key"], c["label"],
                                            vessel_type=frt_cfg["vessel_type"]))
        else:
            full = md.bbg_monthly_curve(c["root"], months, "px_settle", "px_settle_last_dt", c["label"],
                                        require_all=False)
            cutoff = pd.Timestamp(str(c["use_until"]))
            frt_chain.append(replace(full, values=full.values[full.values.index <= cutoff],
                                     notes=f"{c['label']}; used up to {cutoff:%b-%y}; {full.notes}"))
    nwe, nwe_src = md.first_available(months, nwe_chain, nwe_cfg["beyond_curve"]["value"], nwe_cfg["beyond_curve"]["label"])
    frt, frt_src = md.first_available(months, frt_chain, frt_cfg["beyond_curve"]["value"], frt_cfg["beyond_curve"]["label"])

    market = pd.DataFrame({
        "ttf": ttf.values.reindex(months), "nbp_pth": nbp.values.reindex(months), "gbpusd": fx.values.reindex(months),
        "nwe": nwe, "charter": frt,
        "nwe_source": nwe_src, "charter_source": frt_src,
    }, index=pd.DatetimeIndex(months))
    market["nbp_usd"] = market["nbp_pth"] * market["gbpusd"] / 10
    dated = {"TTF": ttf.as_of, "NBP": nbp.as_of, "GBP/USD": fx.as_of,
             **{f"{s.identifier}": s.as_of for s in nwe_chain + frt_chain}}
    newest = max(d for d in dated.values() if d)
    for name, as_of in dated.items():
        if as_of and as_of < newest:
            warnings.append(f"{name} is dated {as_of:%d-%b-%y}, older than the newest source ({newest:%d-%b-%y})")
    sources = dict(ttf=ttf, nbp=nbp, fx=fx, fuel=fuel, nwe_chain=nwe_chain, frt_chain=frt_chain)
    return market, sources, warnings


# --- Inputs ---------------------------------------------------------------------------


def build_inputs(cfg: dict, fob_cfg: dict, market: pd.DataFrame, fo_price: float) -> tuple[dict, dict]:
    """Every number the valuation uses (the workbook's input cells), plus where each came from."""
    deal, voy = cfg["deal"], cfg["voyage"]
    prov: dict = {}
    estimates = {(e["from"], e["to"]): e for e in voy["distance_estimates"]}
    legs = []
    for leg in voy["legs"]:
        try:
            row = ports.distance(leg["from"], leg["to"])
            nm, src = float(row["distance_nm"]), (f"Port DB line {row['row_number']}: {row['source']}, "
                                                    f"{row['valid_from']}")
        except LookupError:
            est = estimates.get((leg["from"], leg["to"])) or estimates.get((leg["to"], leg["from"]))
            if est is None:
                raise
            nm, src = float(est["nm"]), f"ANALYST ESTIMATE, not desk data (Q22): {est['method']}"
        legs.append(dict(leg, nm=nm, source=src))
    pc = {}
    for port, how in cfg["port_charges"].items():
        if how == "db":
            row = ports.port_cost(port)
            pc[port] = float(row["amount"])
            prov[f"port {port}"] = f"Port DB line {row['row_number']}: {row['source']}"
        else:
            pc[port] = float(how)
            prov[f"port {port}"] = "DESK DEFAULT pending Q23 (not in the port DB)"
    load = _m(deal["laycan_date_used"])
    inp = dict(
        laycan=pd.Timestamp(str(deal["laycan_date_used"])), load_month=load,
        q_buy=deal["purchase"]["qty_tbtu"], ttf_month=_m(deal["purchase"]["index_month"]),
        premium=deal["purchase"]["premium_usd_mmbtu"],
        q_grain=deal["grain"]["qty_tbtu"], nbp_month=_m(deal["grain"]["nbp_month"]), nbp_adj=0.0,
        slope=deal["grain"]["slope_of_nbp"], const=deal["grain"]["constant_usd_mmbtu"],
        expr_ttf_month=_m(deal["price_expressions"]["ttf_month"]),
        charter_override=None, fo=fo_price, cons=voy["fo_consumption_t_per_day"],
        port_sabine=pc[deal["load_port"]], port_grain=pc[deal["grain"]["port"]], port_dakar=pc[deal["senegal"]["port"]],
        canal=voy["canal_cost_musd"], speed=voy["speed_knots"], call_days=voy["days_per_port_call"],
        legs=legs, eua_legs={int(k): float(v) for k, v in (voy.get("eu_ets_legs") or {}).items()},
        vessel_m3=voy["vessel_capacity_m3"] * voy["fill_ratio"], cf=voy["conversion_mmbtu_per_m3"],
        bo_laden=voy["laden_boiloff_per_day"], bo_ballast=voy["ballast_boiloff_per_day"],
    )
    # Alternatives: the FOB model's NWE ports (config/fob_us.yaml nwe_ports), whole cargo.
    alts = {}
    gate_cost = ports.port_cost("Gate")
    for name, a in cfg["alternatives"]["rows"].items():
        rc = nwe_port_config(fob_cfg, a["port"])
        dist = ports.distance(deal["load_port"], a["port"], via=rc.get("route_via"))
        disch = pc.get(a["port"]) if a["port"] in pc else float(ports.port_cost(a["port"])["amount"])
        route = route_from_config("NWE", rc, dist["distance_nm"], pc[deal["load_port"]], disch)
        if not a["blend"]:
            route = replace(route, load_days_before_sail=None)
        c = fob_cfg["cargo"]
        alts[name] = dict(
            port=a["port"], sale=a["sale"], blend=bool(a["blend"]), route=route, distance=float(dist["distance_nm"]),
            speed=route.speed_knots if route.speed_knots is not None else c["speed_knots"],
            port_days=float(route.port_days),
            bo_laden=route.laden_boiloff_per_day if route.laden_boiloff_per_day is not None else c["laden_boiloff_per_day"],
            bo_ballast=(route.ballast_boiloff_per_day if route.ballast_boiloff_per_day is not None
                        else c["ballast_boiloff_per_day"]),
            eua=float(route.eua_cost_musd), disch_port_cost=disch,
            source=f"FOB config nwe_ports '{a['port']}' ({rc.get('source', '')}); distance Port DB line {dist['row_number']}")
    prov["gate cost"] = gate_cost
    inp["alts"] = alts
    inp["alt_default"] = cfg["alternatives"]["default"]
    return inp, prov


# --- Valuation ------------------------------------------------------------------------


def _mkt(market: pd.DataFrame, month: pd.Timestamp, col: str) -> float:
    if month not in market.index or pd.isna(market.at[month, col]):
        raise ValueError(f"Market has no {col} for {month:%b-%y}")
    return float(market.at[month, col])


def schedule(inp: dict) -> pd.DataFrame:
    """The voyage table: port calls and sea legs in order, with days and dates."""
    rows, t = [], inp["laycan"]
    ports_in_order = [inp["legs"][0]["from"]] + [leg["to"] for leg in inp["legs"][:-1]]
    for i, leg in enumerate(inp["legs"]):
        call = ports_in_order[i]
        kind = "loading" if i == 0 else ("partial discharge" if i < len(inp["legs"]) - 1 else "discharge")
        rows.append(dict(item=f"{call} ({kind})", nm=None, speed=None, days=inp["call_days"],
                         state="Loading" if i == 0 else "Laden",
                         start=t, eua=0.0, source="Days per port call (Q29)"))
        t = t + timedelta(days=inp["call_days"])
        days = leg["nm"] / inp["speed"] / 24
        rows.append(dict(item=f"{leg['from']} -> {leg['to']}", nm=leg["nm"], speed=inp["speed"], days=days,
                         state=leg["state"], start=t, eua=inp["eua_legs"].get(i, 0.0), source=leg["source"]))
        t = t + timedelta(days=days)
    frame = pd.DataFrame(rows)
    frame["end"] = frame["start"] + pd.to_timedelta(frame["days"], unit="D")
    return frame


def alternative_pnl(inp: dict, market: pd.DataFrame, a: dict, charter: float, purchase_musd: float,
                    grain_price: float) -> dict:
    rt = 2 * a["distance"] / a["speed"] / 24 + a["port_days"]
    share = min(1.0, (a["distance"] / a["speed"] / 24 + 1) / inp["load_month"].days_in_month) if a["blend"] else 0.0
    if a["sale"] == "NBP formula":
        price = grain_price
    else:
        m0, m1 = inp["load_month"], _shift(inp["load_month"], 1)
        p0 = _mkt(market, m0, "ttf") + _mkt(market, m0, "nwe")
        p1 = _mkt(market, m1, "ttf") + _mkt(market, m1, "nwe")
        price = (1 - share) * p0 + share * p1
    delivered = inp["q_buy"] - (a["bo_laden"] * inp["vessel_m3"] * rt / 2
                                + a["bo_ballast"] * inp["vessel_m3"] * rt / 2) * inp["cf"] / 1e6
    fixed = inp["port_sabine"] + a["disch_port_cost"] + a["eua"]
    voyage = (charter + inp["fo"] * inp["cons"]) * rt / 1e6
    pnl = price * delivered - fixed - voyage - purchase_musd
    return dict(round_trip_days=rt, share=share, price=price, delivered=delivered, fixed=fixed, voyage=voyage, pnl=pnl)


def value(inp: dict, market: pd.DataFrame, alt: str | None = None) -> dict:
    sch = schedule(inp)
    ttf_buy = _mkt(market, inp["ttf_month"], "ttf")
    purchase = inp["q_buy"] * (ttf_buy + inp["premium"])
    nbp_usd = _mkt(market, inp["nbp_month"], "nbp_usd")
    grain_price = inp["slope"] * (nbp_usd + inp["nbp_adj"]) + inp["const"]
    grain_rev = grain_price * inp["q_grain"]
    charter_mkt = _mkt(market, inp["load_month"], "charter")
    charter = charter_mkt if inp["charter_override"] is None else float(inp["charter_override"])
    days = float(sch["days"].sum())
    laden = float(sch.loc[sch["state"] == "Laden", "days"].sum())
    ballast = float(sch.loc[sch["state"] == "Ballast", "days"].sum())
    charter_cost = charter * days / 1e6
    fuel = inp["fo"] * inp["cons"] * days / 1e6
    eua = float(sch["eua"].sum())
    ports_total = inp["port_sabine"] + inp["port_grain"] + inp["port_dakar"]
    voyage = charter_cost + fuel + ports_total + eua + inp["canal"]
    bo_laden = inp["bo_laden"] * inp["vessel_m3"] * laden * inp["cf"] / 1e6
    bo_ballast = inp["bo_ballast"] * inp["vessel_m3"] * ballast * inp["cf"] / 1e6
    q_sen = inp["q_buy"] - inp["q_grain"] - bo_laden - bo_ballast
    be = (purchase + voyage - grain_rev) / q_sen
    ttf_expr = _mkt(market, inp["expr_ttf_month"], "ttf")
    alts = {name: alternative_pnl(inp, market, a, charter, purchase, grain_price) for name, a in inp["alts"].items()}
    pick = alt or inp["alt_default"]
    opp = be + alts[pick]["pnl"] / q_sen
    return dict(schedule=sch, ttf_buy=ttf_buy, purchase_price=ttf_buy + inp["premium"], purchase=purchase,
                nbp_usd=nbp_usd, grain_price=grain_price, grain_vs_ttf=grain_price - _mkt(market, inp["nbp_month"], "ttf"),
                grain_rev=grain_rev, charter_mkt=charter_mkt, charter=charter, days=days, laden_days=laden,
                ballast_days=ballast, charter_cost=charter_cost, fuel=fuel, ports=ports_total, eua=eua,
                voyage=voyage, bo_laden=bo_laden, bo_ballast=bo_ballast, bo_total=bo_laden + bo_ballast,
                q_sen=q_sen, to_recover=purchase + voyage - grain_rev,
                be=be, be_vs_ttf=be - ttf_expr, ttf_expr=ttf_expr,
                alts=alts, alt=pick, opp_be=opp, opp_vs_ttf=opp - ttf_expr,
                senegal_arrival=sch["start"].iloc[-2], grain_arrival=sch["start"].iloc[2])


def check_alts_against_fob(inp: dict, market: pd.DataFrame, res: dict) -> float:
    """The FOB-model alternatives must equal LNGDesk.fob.route_netback: P&L = (netback - premium) x Q
    when the purchase month is the load month. Returns the worst gap (M$)."""
    if inp["ttf_month"] != inp["load_month"] or inp["charter_override"] is not None:
        return 0.0
    cargo = Cargo(purchase_qty_tbtu=inp["q_buy"], conversion_mmbtu_per_m3=inp["cf"], vessel_capacity_m3=inp["vessel_m3"],
                  fill_ratio=1.0, laden_boiloff_per_day=0.0, ballast_boiloff_per_day=0.0, speed_knots=0.0,
                  fo_price_usd_t=inp["fo"], fo_consumption_t_per_day=inp["cons"], offer_vs_ttf=0.0)
    mkt = market.rename(columns={"charter": "freight"}).assign(jkm=np.nan)
    worst = 0.0
    for name, a in inp["alts"].items():
        if a["sale"] == "NBP formula":
            continue
        r = replace(a["route"], speed_knots=a["speed"], laden_boiloff_per_day=a["bo_laden"],
                    ballast_boiloff_per_day=a["bo_ballast"])
        nb = route_netback(r, cargo, mkt, inp["load_month"])["netback"]
        worst = max(worst, abs((nb - inp["premium"]) * inp["q_buy"] - res["alts"][name]["pnl"]))
    return worst


def sensitivities(inp: dict, market: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[float], list[float]]:
    charters = [float(c) for c in cfg["charter"]["sensitivity_usd_day"]]
    shifts = [float(s) for s in cfg["nbp_sensitivity_usd_mmbtu"]]
    grid = pd.DataFrame(index=shifts, columns=charters, dtype=float)
    for s in shifts:
        for c in charters:
            grid.at[s, c] = value({**inp, "nbp_adj": s, "charter_override": c}, market)["be_vs_ttf"]
    grid.index.name = "nbp_adj_usd_mmbtu"
    return grid, charters, shifts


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


def _mk(col: str, month_ref: str, last: int) -> str:
    return f"INDEX(${col}${MKT_FIRST}:${col}${last},MATCH({month_ref},$Q${MKT_FIRST}:$Q${last},0))"


def _block(ws, st, cols, title, top, rows, bar, last_row):
    """Header bar at ``top``, label/value/unit rows, a closing bar at ``last_row``.
    rows: {row: (label, value, unit, kind)}; kind in input, value, text, date, pct, pct_value, int."""
    lab, val, unit = cols
    _put(ws, f"{lab}{top}", title, st["hdr"])
    _put(ws, f"{val}{top}", None, st["hdr_mid"])
    _put(ws, f"{unit}{top}", None, st["hdr_end"])
    ws.merge_cells(f"{lab}{top}:{val}{top}")
    for r in range(top + 1, last_row):
        label, value, u, kind = rows.get(r, (None, None, None, "value"))
        _put(ws, f"{lab}{r}", label, st["label"])
        style = {"input": st["input"], "pct": st["pct_input"], "text": st["input_text"], "date": st["input"],
                 "text_value": st["value"]}.get(kind, st["value"])
        fmt = {"pct": "0.000%", "pct_value": "0.00%", "date": "mmm-yy", "date_value": "mmm-yy", "int": "#,##0",
               "int_value": "#,##0", "money": "#,##0", "bo": "0.000%", "tbtu": "0.000"}.get(kind)
        if kind == "int":
            style = st["input"]
        if kind == "bo":
            style = st["pct_input"]
        _put(ws, f"{val}{r}", value, style, fmt=fmt)
        if kind in ("text", "text_value"):
            ws[f"{val}{r}"].alignment = Alignment(horizontal="right")
        if isinstance(u, str) and u.startswith("="):
            _put(ws, f"{unit}{r}", u, st["unit_date"], fmt="mmm-yy")
        elif isinstance(u, datetime):
            _put(ws, f"{unit}{r}", u, st["input"], fmt="mmm-yy")
        else:
            _put(ws, f"{unit}{r}", u, st["unit"])
    label, value, u, fmt = bar
    _put(ws, f"{lab}{last_row}", label, st["bar_label"])
    _put(ws, f"{val}{last_row}", value, st["bar_value"], fmt=fmt)
    _put(ws, f"{unit}{last_row}", u, st["bar_unit"])


def write_workbook(path: Path, cfg: dict, inp: dict, res: dict, market: pd.DataFrame, sens: tuple,
                   lines: list[tuple[str, str]], settled: date, date_label: str = "SETTL. DATE") -> dict:
    """One tab, desk FOB template styles. Returns the cell map the Excel check reads."""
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

    months = list(market.index)
    last = MKT_FIRST + len(months) - 1
    mk = lambda col, ref: _mk(col, ref, last)  # noqa: E731
    sch = res["schedule"]
    v_first = VOY_TOP + 1
    v_last = v_first + len(sch) - 1
    v_tot = v_last + 1
    alt_names = list(inp["alts"])
    a_first = ALT_TOP + 1
    a_last = a_first + len(alt_names) - 1
    alt_rng = lambda col: f"${col}${a_first}:${col}${a_last}"  # noqa: E731
    alt_pick = lambda col: f"INDEX({alt_rng(col)},MATCH($C$1,{alt_rng('B')},0))"  # noqa: E731
    deal = cfg["deal"]

    # Row 1: the alternative picker (merged C1:F1), as the FOB workbook's NWE port picker
    _put(ws, "B1", "Alternative (whole cargo)", st["pick_label"])
    for ref in ("C1", "D1", "E1", "F1"):
        _put(ws, ref, inp["alt_default"] if ref == "C1" else None, st["pick_value"], fmt="General", align="right")
        ws[ref].border = Border(top=HAIR, bottom=HAIR, right=HAIR if ref == "F1" else None)
    ws.merge_cells("C1:F1")

    # Rows 2-7: bars, P&L lines, KPIs (Senegal is quoted TTF Jan-27 + x, trader 24-Nov-26)
    for col, text in (("B", "BGN Purchase"), ("F", "BGN Sales"), ("J", "Breakeven")):
        _put(ws, f"{col}2", text, st["title"])
    for (lab, mid, end), text, dv in ((("B", "C", "D"), "Buy FOB Sabine Pass", inp["laycan"].to_pydatetime()),
                                      (("F", "G", "H"), "DES Grain + Senegal", f"=G{v_first + 2}"),
                                      (("J", "K", "L"), "DES Senegal (Dakar)", f"=G{v_first + 4}")):
        _put(ws, f"{lab}3", text, st["bar"])
        _put(ws, f"{mid}3", None, st["bar_mid"])
        _put(ws, f"{end}3", dv, st["bar_date"], fmt="dd-mmm-yy")
    ws["D3"]._style = copy(st["input"])
    ws["D3"].number_format = "dd-mmm-yy"
    _put(ws, "D4", f"laycan {pd.Timestamp(str(deal['laycan']['first'])):%d}-"
                   f"{pd.Timestamp(str(deal['laycan']['last'])):%d %b %y}", st["below_bar"], align="right")
    _put(ws, "H4", "Grain arrival", st["below_bar"], align="right")
    _put(ws, "L4", "Senegal arrival", st["below_bar"], align="right")
    for (lab, val, unit), label, formula in ((("B", "C", "D"), "Purchase + Voyage", "=C21+C40"),
                                             (("F", "G", "H"), "Grain Revenue", "=G21"),
                                             (("J", "K", "L"), "P&L at Ask", "=K21")):
        _put(ws, f"{lab}5", label, st["pnl_label"])
        _put(ws, f"{val}5", formula, st["pnl_value"])
        _put(ws, f"{unit}5", "M$", st["pnl_unit"])
    _put(ws, "F7", "Beat Alternative: TTF +", st["kpi_label"])
    _put(ws, "G7", "=K35", st["kpi_value"], fmt="0.000")
    _put(ws, "H7", "$/MMBtu", st["kpi_unit"])
    _put(ws, "J7", "Breakeven: TTF +", st["kpi_label"])
    _put(ws, "K7", "=K18", st["kpi_value"], fmt="0.000")
    _put(ws, "L7", "$/MMBtu", st["kpi_unit"])

    # Rows 10-21: purchase, Grain sale, Senegal breakeven
    _block(ws, st, ("B", "C", "D"), "BGN buys FOB Sabine Pass", 10, {
        11: ("Purchase Qty (loaded)", inp["q_buy"], "TBtu", "input"),
        12: ("Indexation", "TTF", inp["ttf_month"].to_pydatetime(), "text"),
        13: ("Index Price", "=" + mk("R", "$D$12"), "$/MMBtu", "value"),
        14: ("Premium (+)/discount (-)", inp["premium"], "$/MMBtu", "input"),
        15: ("Purchase Price", "=C13+C14", "$/MMBtu", "value"),
        16: ("Load Port", deal["load_port"], None, "text_value"),
        17: ("Load Month", "=EOMONTH($D$3,-1)+1", None, "date_value"),
    }, ("Purchase Cost", "=C15*C11", "M$", None), 21)
    _block(ws, st, ("F", "G", "H"), "Sale DES Isle of Grain (partial)", 10, {
        11: ("Delivered Qty", inp["q_grain"], "TBtu", "input"),
        12: ("Indexation", "NBP", inp["nbp_month"].to_pydatetime(), "text"),
        13: ("NBP", "=" + mk("S", "$H$12"), "GBp/th", "value"),
        14: ("GBP/USD Forward", "=" + mk("T", "$H$12"), "USD/GBP", "value"),
        15: ("NBP in USD", "=G13*G14/10", "$/MMBtu", "value"),
        16: ("NBP adj. (+/-)", inp["nbp_adj"], "$/MMBtu", "input"),
        17: ("Slope", inp["slope"], "of NBP", "pct"),
        18: ("Constant (+/-)", inp["const"], "$/MMBtu", "input"),
        19: ("Selling Price", "=G17*(G15+G16)+G18", "$/MMBtu", "value"),
        20: ("Selling Price vs TTF", "=G19-" + mk("R", "$H$12"), "$/MMBtu", "value"),
    }, ("Grain Revenue", "=G19*G11", "M$", None), 21)
    _block(ws, st, ("J", "K", "L"), "Sale DES Senegal - breakeven", 10, {
        11: ("Delivered Qty (all that is left)", "=G40", "TBtu", "tbtu"),
        12: ("Purchase Cost", "=C21", "M$", "value"),
        13: ("Voyage Costs", "=C40", "M$", "value"),
        14: ("Grain Revenue (-)", "=-G21", "M$", "value"),
        15: ("To Recover in Senegal", "=SUM(K12:K14)", "M$", "value"),
        16: ("Breakeven Price", "=K15/K11", "$/MMBtu", "value"),
        17: ("TTF", "=" + mk("R", "$L$17"), inp["expr_ttf_month"].to_pydatetime(), "value"),
        18: ("Breakeven = TTF +", "=K16-K17", "$/MMBtu", "value"),
        19: ("Asking: TTF +", None, "$/MMBtu", "input"),
        20: ("Asking Price", "=K17+K19", "$/MMBtu", "value"),
    }, ("P&L at Ask", "=(K20-K16)*K11", "M$", None), 21)
    ws["K19"].value = math.ceil(round(res["be_vs_ttf"] * 10, 9)) / 10 + 0.5
    for ref in ("K16", "K17", "K18", "K20", "G15", "G19", "G20", "C13", "C15"):
        ws[ref].number_format = "0.000"

    # Rows 24-40: voyage costs, volumes, alternative
    _block(ws, st, ("B", "C", "D"), "Voyage Costs (BGN)", 24, {
        25: ("Charter Month", "=C17", None, "date_value"),
        26: ("Charter (market)", "=" + mk("W", "$C$25"), "USD/d", "money"),
        27: ("Charter Override (blank = market)", None, "USD/d", "int"),
        28: ("Charter Used", '=IF(C27="",C26,C27)', "USD/d", "money"),
        29: ("Charter Period", f"=E{v_tot}", "days", "value"),
        30: ("Charter Cost", "=C28*C29/1000000", "M$", "value"),
        31: ("FO Cost", inp["fo"], "USD/MT", "input"),
        32: ("Consumption", inp["cons"], "MT/Day", "input"),
        33: ("Fuel Cost", "=C31*C32*C29/1000000", "M$", "value"),
        34: ("Port Charges Sabine Pass", inp["port_sabine"], "M$", "input"),
        35: ("Port Charges Isle of Grain", inp["port_grain"], "M$", "input"),
        36: ("Port Charges Dakar", inp["port_dakar"], "M$", "input"),
        37: ("EUA Costs", f"=J{v_tot}", "M$", "value"),
        38: ("Canal Cost", inp["canal"], "M$", "input"),
    }, ("Total Voyage Costs", "=C30+C33+SUM(C34:C38)", "M$", None), 40)
    _block(ws, st, ("F", "G", "H"), "Volumes and Boil-off", 24, {
        25: ("Loaded", "=C11", "TBtu", "tbtu"),
        26: ("Sold at Grain", "=G11", "TBtu", "tbtu"),
        27: ("Vessel Size", f"={cfg['voyage']['vessel_capacity_m3']}*{cfg['voyage']['fill_ratio']}", "cbm", "int_value"),
        28: ("CF Value", inp["cf"], "MMBtu/m3", "input"),
        29: ("Laden Boil Off", inp["bo_laden"], "/day", "bo"),
        30: ("Ballast Boil Off", inp["bo_ballast"], "/day", "bo"),
        31: ("Laden Days (Sabine-Dakar)", f'=SUMIF($F${v_first}:$F${v_last},"Laden",$E${v_first}:$E${v_last})', "days",
             "value"),
        32: ("Ballast Days (Dakar-Sabine)", f'=SUMIF($F${v_first}:$F${v_last},"Ballast",$E${v_first}:$E${v_last})',
             "days", "value"),
        33: ("Boil-off Laden", "=G29*G27*G31*G28/1000000", "TBtu", "tbtu"),
        34: ("Heel for Ballast Leg", "=G30*G27*G32*G28/1000000", "TBtu", "tbtu"),
        35: ("Boil-off + Heel", "=G33+G34", "TBtu", "tbtu"),
    }, ("Delivered to Senegal", "=G25-G26-G35", "TBtu", "0.000"), 40)
    _block(ws, st, ("J", "K", "L"), "Alternative: whole cargo to NWE", 24, {
        25: ("Alternative", "=$C$1", None, "text_value"),
        26: ("Sale Price", "=" + alt_pick("N"), "$/MMBtu", "value"),
        27: ("Delivered Qty", "=" + alt_pick("O"), "TBtu", "tbtu"),
        28: ("Revenue", "=K26*K27", "M$", "value"),
        29: ("Charter Period", "=" + alt_pick("L"), "days", "value"),
        30: ("Charter + Fuel", "=(C28+C31*C32)*K29/1000000", "M$", "value"),
        31: ("Port Charges + EUA", f"={alt_pick('H')}+{alt_pick('I')}", "M$", "value"),
        32: ("Purchase Cost", "=C21", "M$", "value"),
        33: ("P&L Alternative", "=K28-K30-K31-K32", "M$", "value"),
        34: ("Senegal Price to Beat It", "=K16+K33/K11", "$/MMBtu", "value"),
        35: ("Price to Beat = TTF +", "=K34-K17", "$/MMBtu", "value"),
        36: ("P&L vs Alternative at Ask", "=(K20-K34)*K11", "M$", "value"),
    }, ("Beat Alternative: TTF +", "=K35", "$/MMBtu", "0.000"), 40)
    for ref in ("K26", "K34", "K35"):
        ws[ref].number_format = "0.000"
    ws["K25"].alignment = Alignment(horizontal="left")    # the alternative's name runs on into L

    # Voyage table
    heads = ["Voyage", "Distance (nm)", "Speed (kn)", "Days", "State", "Start", "End", "EU ETS", "EUA (M$)",
             "Distance source"]
    for col, h in zip("BCDEFGHIJK", heads):
        _put(ws, f"{col}{VOY_TOP}", h, st["voy_hdr"], align="left" if col in "BK" else "center")
    for i, row in sch.iterrows():
        r = v_first + i
        is_leg = row["nm"] is not None and not pd.isna(row["nm"])
        _put(ws, f"B{r}", row["item"], st["voy_label"])
        _put(ws, f"C{r}", float(row["nm"]) if is_leg else None, st["input"] if is_leg else st["voy_value"], fmt="#,##0")
        if is_leg:
            _put(ws, f"D{r}", inp["speed"] if i == 1 else f"=$D${v_first + 1}", st["input"] if i == 1 else st["voy_value"],
                 fmt="0.0")
            _put(ws, f"E{r}", f"=C{r}/D{r}/24", st["voy_value"], fmt="0.00")
        else:
            _put(ws, f"D{r}", None, st["voy_value"])
            _put(ws, f"E{r}", inp["call_days"] if i == 0 else f"=$E${v_first}", st["input"] if i == 0 else st["voy_value"],
                 fmt="0.00")
        _put(ws, f"F{r}", row["state"], st["voy_value"], fmt="General", align="center")
        _put(ws, f"G{r}", "=$D$3" if i == 0 else f"=H{r - 1}", st["voy_value"], fmt="dd-mmm-yy")
        _put(ws, f"H{r}", f"=G{r}+E{r}", st["voy_value"], fmt="dd-mmm-yy")
        _put(ws, f"I{r}", "No" if is_leg else None, st["voy_value"], fmt="General", align="center")
        _put(ws, f"J{r}", float(row["eua"]) if is_leg else None, st["input"] if is_leg else st["voy_value"], fmt="0.00")
        _put(ws, f"K{r}", row["source"] if is_leg else None, st["src_text"])
    _put(ws, f"B{v_tot}", "Total (charter period)", st["bar_label"])
    _put(ws, f"C{v_tot}", f"=SUM(C{v_first}:C{v_last})", st["bar_value"], fmt="#,##0")
    _put(ws, f"D{v_tot}", None, st["bar_value"])
    _put(ws, f"E{v_tot}", f"=SUM(E{v_first}:E{v_last})", st["bar_value"], fmt="0.00")
    for col in "FGHI":
        _put(ws, f"{col}{v_tot}", None, st["bar_value"])
    _put(ws, f"J{v_tot}", f"=SUM(J{v_first}:J{v_last})", st["bar_value"], fmt="0.00")

    # Alternatives table (whole cargo, FOB model conventions: round trip, half laden / half ballast)
    heads = ["Alternatives (whole cargo)", "Distance (nm)", "Speed (kn)", "Days at Port", "Laden BO", "Ballast BO",
             "Port Ch. (M$)", "EUA (M$)", "Sale Basis", "M+1 Blend", "Round Trip (d)", "M+1 Share", "Sale Price",
             "Delivered", "P&L (M$)"]
    for col, h in zip(["B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"], heads):
        _put(ws, f"{col}{ALT_TOP}", h, st["voy_hdr"], align="left" if col == "B" else "center")
        ws[f"{col}{ALT_TOP}"].alignment = Alignment(horizontal="left" if col == "B" else "center", wrap_text=True)
    ws.row_dimensions[ALT_TOP].height = 30
    m0, m1 = "$C$17", "EDATE($C$17,1)"
    for i, name in enumerate(alt_names):
        a, r = inp["alts"][name], a_first + i
        port_cell = {"Isle of Grain": "$C$35", "Sabine Pass": "$C$34"}.get(a["port"])
        _put(ws, f"B{r}", name, st["voy_label"])
        _put(ws, f"C{r}", a["distance"], st["input"], fmt="#,##0")
        _put(ws, f"D{r}", a["speed"], st["input"], fmt="0.0")
        _put(ws, f"E{r}", a["port_days"], st["input"], fmt="0.0")
        _put(ws, f"F{r}", a["bo_laden"], st["pct_input"], fmt="0.000%")
        _put(ws, f"G{r}", a["bo_ballast"], st["pct_input"], fmt="0.000%")
        _put(ws, f"H{r}", f"=$C$34+{port_cell}" if port_cell else f"=$C$34+{a['disch_port_cost']}", st["voy_value"],
             fmt="0.00")
        _put(ws, f"I{r}", a["eua"], st["input"], fmt="0.00")
        _put(ws, f"J{r}", a["sale"], st["voy_value"], fmt="General", align="center")
        _put(ws, f"K{r}", "YES" if a["blend"] else "NO", st["input"], fmt="General", align="center")
        _put(ws, f"L{r}", f"=2*C{r}/D{r}/24+E{r}", st["voy_value"], fmt="0.00")
        _put(ws, f"M{r}", f'=IF(K{r}="YES",MIN(1,(C{r}/D{r}/24+1)/DAY(EOMONTH({m0},0))),0)', st["voy_value"],
             fmt="0.0%")
        _put(ws, f"N{r}", f'=IF(J{r}="NBP formula",$G$19,(1-M{r})*({mk("R", m0)}+{mk("V", m0)})'
                          f'+M{r}*({mk("R", m1)}+{mk("V", m1)}))', st["voy_value"], fmt="0.000")
        _put(ws, f"O{r}", f"=$C$11-(F{r}*$G$27*L{r}/2+G{r}*$G$27*L{r}/2)*$G$28/1000000", st["voy_value"], fmt="0.000")
        _put(ws, f"P{r}", f"=N{r}*O{r}-H{r}-I{r}-($C$28+$C$31*$C$32)*L{r}/1000000-$C$21", st["voy_value"], fmt="0.00")
    _put(ws, f"B{a_last + 1}", "Port charges = Sabine + discharge port; sale price TTF+NWE = (1-share) x (TTF+NWE)(load "
                              "month) + share x (TTF+NWE)(M+1), as the FOB model; NBP formula = the Grain buyer's price "
                              "(G19) for the whole cargo.", st["src_text"])

    # Market block (Q:Y)
    _put(ws, "Q2", "Market", st["mkt_title"])
    _put(ws, "Q3", date_label, st["date_label"])
    _put(ws, "R3", datetime.combine(settled, datetime.min.time()), st["date_value"])
    cols = [("Q", "Month", None), ("R", "TTF", "USD/MMBtu"), ("S", "NBP", "GBp/th"), ("T", "GBP/USD", "fwd"),
            ("U", "NBP", "USD/MMBtu"), ("V", "TTF - NWE (M)", "USD/MMBtu"), ("W", "Charter", "USD/day"),
            ("X", "NWE Source", None), ("Y", "Charter Source", None)]
    for col, h, u in cols:
        _put(ws, f"{col}5", h, st["hdr_month"] if col == "Q" else st["mkt_hdr"])
        _put(ws, f"{col}6", u, st["unit_month"] if col == "Q" else st["mkt_unit"])
    for i, m in enumerate(months):
        r, line = MKT_FIRST + i, MKT_FIRST + i == last
        row = market.loc[m]
        _put(ws, f"Q{r}", m.to_pydatetime(), st["mkt_month"], bottom=line)
        _put(ws, f"R{r}", float(row["ttf"]), st["mkt_value"], fmt="0.000", bottom=line)
        _put(ws, f"S{r}", float(row["nbp_pth"]), st["mkt_value"], fmt="0.00", bottom=line)
        _put(ws, f"T{r}", float(row["gbpusd"]), st["mkt_value"], fmt="0.0000", bottom=line)
        _put(ws, f"U{r}", f"=S{r}*T{r}/10", st["mkt_value"], fmt="0.000", bottom=line)
        _put(ws, f"V{r}", float(row["nwe"]), st["mkt_value"], fmt="0.000", bottom=line)
        _put(ws, f"W{r}", float(row["charter"]), st["mkt_value"], fmt="#,##0", bottom=line)
        _put(ws, f"X{r}", row["nwe_source"], st["mkt_value"], fmt="General", bottom=line, align="left")
        _put(ws, f"Y{r}", row["charter_source"], st["mkt_value"], fmt="General", bottom=line, align="left")
    top = last + 3
    _put(ws, f"Q{top}", "Sources", st["mkt_title"])
    for i, (item, text) in enumerate(lines, start=1):
        _put(ws, f"Q{top + i}", item, st["src_item"])
        _put(ws, f"R{top + i}", text, st["src_text"])

    # Sensitivity: 2-D What-If data table, Senegal breakeven vs NBP adj (G16) and charter (C27)
    grid, charters, shifts = sens
    _put(ws, "AC2", "Senegal Breakeven: TTF Jan-27 + x ($/MMBtu)", st["tbl_title"])
    for col in ("AD", "AE", "AF", "AG", "AH"):
        _put(ws, f"{col}2", None, st["tbl_title_line"])
    _put(ws, "AC3", "Rows: NBP adj. (G16, $/MMBtu); columns: charter (C27, $/day)", st["src_text"])
    _put(ws, "AC5", "NBP adj. \\ Charter", st["tbl_hdr_month"])
    _put(ws, "AC6", "=K18", st["tbl_first"], fmt="0.000")
    s_cols = ["AD", "AE", "AF", "AG", "AH"][:len(charters)]
    for col, c in zip(s_cols, charters):
        _put(ws, f"{col}5", None, st["tbl_hdr"])
        _put(ws, f"{col}6", c, st["tbl_hdr"], fmt="#,##0")
    s_first = 7
    s_last = s_first + len(shifts) - 1
    for i, s in enumerate(shifts):
        r = s_first + i
        _put(ws, f"AC{r}", s, st["tbl_month"], fmt="+0.00;-0.00;0.00", bottom=r == s_last)
        for col in s_cols:
            _put(ws, f"{col}{r}", None, st["tbl_value"], fmt="0.000", bottom=r == s_last)
    ws[f"{s_cols[0]}{s_first}"] = DataTableFormula(ref=f"{s_cols[0]}{s_first}:{s_cols[-1]}{s_last}", dt2D=True,
                                                   dtr=True, r1="C27", r2="G16")
    # P&L at asking prices
    p_top = s_last + 3
    _put(ws, f"AC{p_top}", "P&L at Asking Prices (M$)", st["tbl_title"])
    for col in ("AD", "AE", "AF"):
        _put(ws, f"{col}{p_top}", None, st["tbl_title_line"])
    for col, h in zip(["AC", "AD", "AE", "AF"], ["Ask: TTF +", "Ask ($/MMBtu)", "P&L (M$)", "vs Altern. (M$)"]):
        _put(ws, f"{col}{p_top + 2}", h, st["tbl_hdr"] if col != "AC" else st["tbl_hdr_month"])
    steps = list(cfg["deal"]["senegal"]["asking_x_steps"])
    for i, step in enumerate(steps):
        r = p_top + 3 + i
        line = i == len(steps) - 1
        _put(ws, f"AC{r}", f"=ROUNDUP($K$18,1)+{step}", st["tbl_month"], fmt="0.00", bottom=line)
        _put(ws, f"AD{r}", f"=$K$17+AC{r}", st["tbl_value"], fmt="0.000", bottom=line)
        _put(ws, f"AE{r}", f"=(AD{r}-$K$16)*$K$11", st["tbl_value"], fmt="0.00", bottom=line)
        _put(ws, f"AF{r}", f"=(AD{r}-$K$34)*$K$11", st["tbl_value"], fmt="0.00", bottom=line)

    ws.data_validations = DataValidationList()
    pick = DataValidation(type="list", formula1=f"$B${a_first}:$B${a_last}")
    pick.add("C1")
    ws.data_validations.append(pick)
    wb.active = 0
    wb.defined_names.clear()
    wb._external_links = []
    wb.calculation.calcMode = "auto"
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)
    return dict(grid=f"{s_cols[0]}{s_first}:{s_cols[-1]}{s_last}", ask_rows=(p_top + 3, p_top + 2 + len(steps)),
                alt_rows=(a_first, a_last), steps=steps)


CHECK_CELLS = {"C21": "purchase", "G15": "nbp_usd", "G19": "grain_price", "G21": "grain_rev", "C26": "charter_mkt",
               "C29": "days", "C30": "charter_cost", "C33": "fuel", "C40": "voyage", "G31": "laden_days",
               "G32": "ballast_days", "G33": "bo_laden", "G34": "bo_ballast", "G35": "bo_total", "G40": "q_sen",
               "K11": "q_sen", "K15": "to_recover", "K16": "be", "K17": "ttf_expr", "K18": "be_vs_ttf",
               "K34": "opp_be", "K35": "opp_vs_ttf"}


def excel_check(path: Path, inp: dict, res: dict, market: pd.DataFrame, cells: dict, grid: pd.DataFrame,
                cfg: dict) -> tuple[bool, str]:
    """Recalculate in Excel (the data table needs Excel) and compare with Python, for every
    alternative in C1. Saves the book on its defaults."""
    import xlwings as xw

    app = xw.App(visible=False, add_book=False)
    worst, parts = 0.0, []
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.Calculation = -4105
        sh = book.sheets[SHEET]
        for name in inp["alts"]:
            sh.range("C1").value = name
            app.api.CalculateFull()
            r = value(inp, market, alt=name)
            for ref, key in CHECK_CELLS.items():
                worst = max(worst, abs(float(sh.range(ref).value) - r[key]))
            a0, a1 = cells["alt_rows"]
            for i, alt in enumerate(inp["alts"]):
                worst = max(worst, abs(float(sh.range(f"P{a0 + i}").value) - r["alts"][alt]["pnl"]))
            worst = max(worst, abs(float(sh.range("K33").value) - r["alts"][name]["pnl"]))
            ask = float(sh.range("K20").value)
            worst = max(worst, abs(ask - (r["ttf_expr"] + float(sh.range("K19").value))),
                        abs(float(sh.range("K21").value) - (ask - r["be"]) * r["q_sen"]))
        sh.range("C1").value = inp["alt_default"]
        app.api.CalculateFull()
        xl_grid = np.array(sh.range(cells["grid"]).value, dtype=float)
        gap_grid = float(np.abs(xl_grid - grid.to_numpy()).max())
        r0, r1 = cells["ask_rows"]
        asks = sh.range(f"AC{r0}:AF{r1}").value
        gap_ask = 0.0
        for row, step in zip(asks, cells["steps"]):
            want_x = math.ceil(round(res["be_vs_ttf"] * 10, 9)) / 10 + step
            want_ask = res["ttf_expr"] + want_x
            gap_ask = max(gap_ask, abs(row[0] - want_x), abs(row[1] - want_ask),
                          abs(row[2] - (want_ask - res["be"]) * res["q_sen"]),
                          abs(row[3] - (want_ask - res["opp_be"]) * res["q_sen"]))
        try:
            book.sheets[0].activate()
        except Exception:  # hidden Excel can't take focus (e.g. screen locked); the sheet is single-tab anyway
            pass
        book.save()
        book.close()
    finally:
        app.quit()
    ok = worst < TOLERANCE and gap_grid < TOLERANCE and gap_ask < TOLERANCE
    parts = [f"{len(CHECK_CELLS) + len(inp['alts']) + 2} cells x {len(inp['alts'])} alternatives: max |Excel - Python| "
             f"{worst:.1e}", f"sensitivity grid {grid.size} cells {gap_grid:.1e}", f"ask table {gap_ask:.1e}"]
    return ok, ("OK: " if ok else "MISMATCH: ") + "; ".join(parts)


# --- Main -----------------------------------------------------------------------------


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
    parser.add_argument("--live", action="store_true",
                        help="live TTF and NBP (bid/ask mid, desk rule Q4) instead of settlements")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    fob_cfg = yaml.safe_load(FOB_CONFIG.read_text(encoding="utf-8"))
    market, src, warnings = pull_market(cfg, fob_cfg, live=args.live)
    stamp = datetime.now().strftime("%d-%b-%y %H:%M") if args.live else None
    inp, prov = build_inputs(cfg, fob_cfg, market, float(src["fuel"].values))
    res = value(inp, market)
    fob_gap = check_alts_against_fob(inp, market, res)
    if fob_gap > 1e-9:
        raise RuntimeError(f"FOB-model alternatives differ from LNGDesk.fob.route_netback by {fob_gap:.2e} M$")
    grid, charters, shifts = sensitivities(inp, market, cfg)

    ttf, nbp, fx, fuel = src["ttf"], src["nbp"], src["fx"], src["fuel"]
    used = lambda chain, labels: "; ".join(  # noqa: E731
        f"{s.notes.split(';')[0]} {s.as_of:%d-%b-%y}" for s in chain
        if any(lbl == f"{s.notes.split(';')[0]} {s.as_of:%d-%b-%y}" for lbl in labels))
    sch = res["schedule"]
    leg_src = "; ".join(f"{r['item']} {r['nm']:,.0f} nm ({r['source']})" for _, r in sch.iterrows()
                        if r["nm"] is not None and not pd.isna(r["nm"]))
    lines = [
        ("TTF", f"{ttf.notes}; live {stamp}" if args.live else
                f"Bloomberg {ttf.identifier} {ttf.field}, settled {ttf.as_of:%d-%b-%y}"),
        ("NBP", f"{nbp.notes}; live {stamp}" if args.live else
                f"Bloomberg FN<m><yy> Comdty PX_SETTLE (GBp/therm), settled {nbp.as_of:%d-%b-%y}"),
        ("GBP/USD", f"{fx.notes}; Bloomberg live, {fx.as_of:%d-%b-%y}. NBP $/MMBtu = p/th x GBPUSD / 10"),
        ("NWE discount", f"{used(src['nwe_chain'], market['nwe_source'])} (desk chain Q1); alternatives only"),
        ("Charter", f"{used(src['frt_chain'], market['charter_source'])} (desk chain Q2a/b), load month"),
        ("FO Cost", f"Bloomberg {fuel.identifier} {fuel.field}, {fuel.as_of:%d-%b-%y}"),
        ("Distances", leg_src),
        ("Port charges", f"Sabine {inp['port_sabine']:g} ({prov['port Sabine Pass']}); Grain {inp['port_grain']:g} "
                         f"({prov['port Isle of Grain']}; kept for this deal, trader 24-Nov-26); Dakar "
                         f"{inp['port_dakar']:g} ({prov['port Dakar']})"),
        ("Voyage", f"{inp['speed']:g} kn, boil-off {inp['bo_laden']:.3%}/day laden and ballast, "
                   f"{inp['call_days']:g} days per port call (FOB config Isle of Grain voyage, trader v3; Q29)"),
        ("EUA", "0: no leg touches an EU/EEA port (Sabine, Isle of Grain UK, Dakar). Q16a for Sabine-Grain"),
        ("Volumes", "Grain 1.5 TBtu fixed; Senegal takes all that is left after laden boil-off (Sabine departure to "
                    "Dakar discharge) and the heel for the ballast leg (trader, 24-Nov-26, Q26/Q27)"),
        ("Trader", "24-Nov-26: TTF Jan-27 purchase (Q20), NBP Jan-27 (Q21), Dakar FSRU 0.34 M$ (Q22/Q23), spot "
                   "charter Spark30FFA Jan-27, ballast to USGC (Q24), Senegal quoted TTF Jan-27 + x (Q28)"),
        ("Open", "Distances Grain-Dakar and Dakar-Sabine (Q22), laycan date 09-Jan (Q25), 1.5 port days per call "
                 "(Q29), alternative in C1 (Q30)"),
    ] + [("Note", w) for w in warnings]

    path = _output_path(cfg["output_stem"] + ("_live" if args.live else ""), ttf.as_of)
    cells = write_workbook(path, cfg, inp, res, market, (grid, charters, shifts), lines, ttf.as_of,
                           date_label="LIVE AS OF" if args.live else "SETTL. DATE")
    message, ok = "not run (--no-excel)", True
    if not args.no_excel:
        ok, message = excel_check(path, inp, res, market, cells, grid, cfg)

    results = [
        ("purchase_cost", res["purchase"], "MUSD"), ("ttf_purchase", res["ttf_buy"], "USD/MMBtu"),
        ("grain_price", res["grain_price"], "USD/MMBtu"), ("grain_revenue", res["grain_rev"], "MUSD"),
        ("nbp_usd", res["nbp_usd"], "USD/MMBtu"), ("charter_usd_day", res["charter"], "USD/day"),
        ("charter_days", res["days"], "days"), ("charter_cost", res["charter_cost"], "MUSD"),
        ("fuel_cost", res["fuel"], "MUSD"), ("port_charges", res["ports"], "MUSD"), ("eua", res["eua"], "MUSD"),
        ("voyage_costs", res["voyage"], "MUSD"), ("boiloff_laden", res["bo_laden"], "TBtu"),
        ("heel_ballast", res["bo_ballast"], "TBtu"), ("senegal_volume", res["q_sen"], "TBtu"),
        ("to_recover", res["to_recover"], "MUSD"), ("ttf_jan27", res["ttf_expr"], "USD/MMBtu"),
        ("breakeven_x_over_ttf", res["be_vs_ttf"], "USD/MMBtu"), ("breakeven_senegal", res["be"], "USD/MMBtu"),
        *[(f"alt_pnl[{n}]", a["pnl"], "MUSD") for n, a in res["alts"].items()],
        *[(f"beat_alt_x_over_ttf[{n}]", res["be"] + a["pnl"] / res["q_sen"] - res["ttf_expr"], "USD/MMBtu")
          for n, a in res["alts"].items()],
    ]
    write_csv(pd.DataFrame(results, columns=["item", "value", "unit"]), path.with_name(path.stem + "_results.csv"),
              index=False)
    write_csv(market, path.with_name(path.stem + "_market.csv"), index_label="month")
    write_csv(grid.rename(columns=lambda c: f"charter_{c:.0f}"), path.with_name(path.stem + "_sensitivity.csv"))

    pd.set_option("display.width", 160)
    print(f"\n{cfg['deal']['name']}  ({'live ' + stamp if args.live else 'settled ' + format(ttf.as_of, '%d-%b-%y')})")
    if args.live:
        print(f"  live {stamp}")
        for name, s in (("TTF", ttf), ("NBP", nbp)):
            print(f"  {name} per month: " + "; ".join(f"{m:%b-%y} {s.values[m]:.3f} {s.per_month_id[m]}"
                                                    for m in s.values.index))
    print(sch[["item", "nm", "days", "state", "start", "end"]].to_string(index=False))
    for key in ("ttf_buy", "purchase", "nbp_usd", "grain_price", "grain_vs_ttf", "grain_rev", "charter", "days",
                "charter_cost", "fuel", "ports", "eua", "voyage", "laden_days", "ballast_days", "bo_laden",
                "bo_ballast", "bo_total", "q_sen", "to_recover", "be", "ttf_expr", "be_vs_ttf"):
        print(f"  {key:16s} {res[key]:12.4f}")
    for n, a in res["alts"].items():
        print(f"  ALT {n:30s} price {a['price']:.3f} deliv {a['delivered']:.4f} RT {a['round_trip_days']:.2f} "
              f"share {a['share']:.3f} P&L {a['pnl']:+.3f} M$ -> beat at TTF + "
              f"{res['be'] + a['pnl'] / res['q_sen'] - res['ttf_expr']:.3f}")
    print("\nSensitivity (breakeven x over TTF Jan-27; rows NBP adj, cols charter $/d):\n" + grid.round(3).to_string())
    print("\nWarnings:" if warnings else "\nWarnings: none")
    for w in warnings:
        print(f"  - {w}")
    print(f"\nExcel check: {message}\nWorkbook: {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
