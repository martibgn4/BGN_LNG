"""Refresh FOBs: build a new FOB US fair-value workbook from the latest data.

    python -m LNGDesk.refresh_fobs                 # settlements, Excel recalc + check
    python -m LNGDesk.refresh_fobs --ttf live      # TTF on Bloomberg PX_LAST instead of PX_SETTLE
    python -m LNGDesk.refresh_fobs --no-excel      # skip the Excel recalculation
    python -m LNGDesk.refresh_fobs --load-port Soyo  # open the workbook on another load port
    python -m LNGDesk.refresh_fobs --platts-pdf latest  # Platts NWE from the newest cached LNG Daily,
                                                     # no Platts login (NWEBP00 then not API-checked)

Run from the BGN_LNG folder with the desk env
(C:\\Marti\\python_tests_2\\env_local\\Scripts\\python.exe). Needs a logged-in Bloomberg
Terminal, the Spark credentials the daily mail uses, and the JKM settlement master.

What it does, in order:
 1. TTF USD/MMBtu (Bloomberg TMR), JKM (settlement master, not Bloomberg), Spark NWE
    discount and Spark30 freight, fuel oil (Bloomberg) -- each tagged with source and date.
 2. Distances and port charges from the port database (LNGDesk/database), for every NWE
    port in the config (Gate by default, Isle of Grain) and for Tianjin.
 3. Values every load month in Python (LNGDesk/fob.py), once per NWE port.
 4. Writes a new workbook with the same arithmetic as live Excel formulas, recalculates
    it in Excel with each NWE port picked in turn and checks Excel against Python to 1e-9.
 5. Saves results and market CSVs next to it and prints a summary with every source.

Nothing is invented: a missing month or an empty pull stops the refresh with the
identifier in the error. Desk assumptions beyond the Spark curves are labelled as such
on every row they fill.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

from LNGDesk import market_data as md
from LNGDesk import platts_access
from LNGDesk import ports
from LNGDesk.csv_out import write_csv
from LNGDesk.fob import (cargo_from_config, des_interpolate, des_port_config, des_vs_fob, discharge_ports,
                         nwe_port_config, route_from_config, value_months)
from LNGDesk.fob_workbook import (SHEET, TUR_BU_ITEMS, TUR_CMP_COLS, excel_recalculate, interpolator_rows,
                                  turkey_rows, write_workbook)

LNGDESK_DIR = Path(__file__).resolve().parent
REPO_ROOT = LNGDESK_DIR.parent
DEFAULT_CONFIG = LNGDESK_DIR / "config" / "fob_us.yaml"
QUESTIONS_PATH = LNGDESK_DIR / "questions.md"
EXCEL_TOLERANCE = 1e-9



def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _month_span(months) -> str:
    """Compress months into ranges, e.g. 'Jan-27..Nov-27, Jan-28..Feb-30'."""
    months = sorted(pd.Timestamp(m) for m in months)
    if not months:
        return "-"
    spans, start, prev = [], months[0], months[0]
    for m in months[1:]:
        if (m.year - prev.year) * 12 + m.month - prev.month == 1:
            prev = m
            continue
        spans.append((start, prev))
        start = prev = m
    spans.append((start, prev))
    return ", ".join(f"{a:%b-%y}" if a == b else f"{a:%b-%y}..{b:%b-%y}" for a, b in spans)


def _questions(section: str, path: Path = QUESTIONS_PATH) -> list[str]:
    """Bullet items of one section ('Open' or 'Answered') of the desk questions log."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"^## {section}\s*$(.*?)(^## |\Z)", text, flags=re.M | re.S)
    if not match:
        return []
    items = [line[2:].strip() for line in match.group(1).splitlines() if line.startswith("- ")]
    return [re.sub(r"[*`]", "", item) for item in items]


def _open_questions(path: Path = QUESTIONS_PATH) -> list[str]:
    return _questions("Open", path)


def _previous_results(out_dir: Path, stem: str, exclude: Path, cfg: dict,
                      load_port: str | None = None) -> tuple[pd.Series | None, str]:
    """Fair FOB from the latest earlier refresh on the same load port, else from the template's
    data table (Sabine Pass). Refreshes before the load port picker (25-Nov-26) were Sabine Pass."""
    load_port = load_port or cfg["load_port"]
    candidates = sorted((p for p in out_dir.glob(f"{stem}_*_results.csv") if p != exclude),
                        key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        prev = pd.read_csv(path, parse_dates=["month"]).set_index("month")
        prev_lp = str(prev["load_port"].iloc[0]) if "load_port" in prev else "Sabine Pass"
        if prev_lp != load_port:
            continue
        stamp = str(prev["refreshed_at"].iloc[0])[:16] if "refreshed_at" in prev else path.stem
        return prev["fair_fob_vs_ttf"], f"refresh {stamp} ({load_port})"
    template = REPO_ROOT / cfg["template_path"]
    if template.is_file() and load_port == "Sabine Pass":
        import openpyxl
        ws = openpyxl.load_workbook(template, data_only=True)["Fair Value - FOB US"]
        values = {pd.Timestamp(ws.cell(r, 26).value): ws.cell(r, 27).value for r in range(7, 60)
                  if isinstance(ws.cell(r, 26).value, datetime) and isinstance(ws.cell(r, 27).value, (int, float))}
        settle = ws["R3"].value
        label = f"template {settle:%d-%b-%y}" if isinstance(settle, datetime) else "template"
        return pd.Series(values, dtype=float), label
    return None, ""


def _output_path(out_dir: Path, stem: str, valuation: date) -> Path:
    path = out_dir / f"{stem}_{valuation.isoformat()}.xlsx"
    version = 2
    while path.exists():
        path = out_dir / f"{stem}_{valuation.isoformat()}_v{version}.xlsx"
        version += 1
    return path


TUR_CHECK = ("nb", "vs_fair", "vs_fair_m", "pnl", "be_fair", "be_offer", "deliv", "price")
TUR_PY = {"nb": "netback", "vs_fair": "vs_fair", "vs_fair_m": "vs_fair_musd", "pnl": "pnl_offer_musd",
          "be_fair": "be_x_fair", "be_offer": "be_x_offer", "deliv": "delivered_tbtu", "price": "sale_price"}
# Workbook build-up / by-port items -> fob.des_vs_fob keys
TUR_BU_PY = {"bu_spread": "bu_ttf_spread", "bu_x": "bu_x", "bu_sale": "bu_sale_vs_ttf", "bu_boil": "bu_boiloff",
             "bu_charter": "bu_charter", "bu_fuel": "bu_fuel", "bu_freight": "bu_freight", "bu_ports": "bu_ports",
             "bu_eua": "bu_eua", "bu_straits": "bu_straits", "bu_port_other": "bu_port_other",
             "bu_route": "bu_route_cost", "bu_nb": "netback"}
TUR_CMP_PY = {"rt": "round_trip_days", "price": "sale_price", "sale": "bu_sale_vs_ttf", "boil": "bu_boiloff",
              "freight": "bu_freight", "ports": "bu_ports", "eua": "bu_eua", "straits": "bu_straits",
              "route": "bu_route_cost", "nb": "netback", "vs_fair": "vs_fair"}
TUR_TABLE_PY = {"tur_nb": "netback", "tur_sale": "bu_sale_vs_ttf", "tur_boil": "bu_boiloff",
                "tur_freight": "bu_freight", "tur_port_other": "bu_port_other", "tur_vs_fair": "vs_fair"}


def turkey_cells(n_nwe_ports: int, n_load_ports: int, tur_names: list[str]) -> dict:
    """Workbook cells of the Turkey block the Excel check reads: block items, build-up, by-port table."""
    lay = turkey_rows(n_nwe_ports, n_load_ports, len(tur_names))
    cells = {f"blk|{k}": f"C{lay['rows'][k]}" for k in TUR_CHECK}
    cells.update({f"bu|{k}": f"G{r}" for k, r in lay["bu_rows"].items()})
    cells.update({f"cmp|{tp}|{item}": f"{col}{r}" for tp, r in zip(tur_names, lay["cmp_rows"])
                  for col, item, *_ in TUR_CMP_COLS})
    return {"picker": lay["picker"], "cells": cells}


def turkey_months(route, cargo, market: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """DES Turkey against the fair FOB of ``results``, every load month (fob.des_vs_fob)."""
    rows = {m: des_vs_fob(route, cargo, market, m, results.at[m, "fair_fob_vs_ttf"]) for m in results.index}
    return pd.DataFrame(rows).T.astype(float)


def compare_with_excel(frame: pd.DataFrame, results: pd.DataFrame, market: pd.DataFrame,
                       turkey: pd.DataFrame | None = None,
                       turkey_all: dict[str, pd.DataFrame] | None = None) -> tuple[bool, str]:
    """Excel's 3rd Party P&L table (``fob_workbook.TABLE_KEYS``) against the Python model.
    With ``turkey`` (``turkey_months``), also the Turkey columns of the table and the Turkey block
    for the month in D3 (the first load month)."""
    nwe_m = market["nwe"].reindex(results.index)
    expected = pd.DataFrame({
        "fair": results["fair_fob_vs_ttf"], "ttf": results["ttf"], "nwe": nwe_m,
        "blend": results["NWE_bu_sale_vs_ttf"] - nwe_m, "boiloff": -results["NWE_bu_boiloff"],
        "freight": -results["NWE_bu_voyage"], "charter": results["NWE_freight_usd_day"],
        "pnl": results["third_party_pnl_at_offer_musd"],
        **({k: turkey[v] for k, v in TUR_TABLE_PY.items()} if turkey is not None else {}),
    }).reindex(frame.index)
    diffs = {k: (frame[k].astype(float) - expected[k]).abs().max() for k in expected}
    best = results["best_market"].map({"NWE": "NWE", "NEA": "JKM"}).reindex(frame.index)
    best_wrong = int((frame["best"] != best).sum())
    if turkey is not None:
        got_all = frame.attrs.get("turkey", {})

        def gap(ref_key: str, want: float) -> float:
            got = got_all.get(ref_key)
            return abs(float(got) - want) if isinstance(got, (int, float)) else float("inf")

        first = turkey.iloc[0]
        diffs["block"] = max(gap(f"blk|{k}", first[TUR_PY[k]]) for k in TUR_CHECK)
        diffs["build-up"] = max(gap(f"bu|{k}", first[v]) for k, v in TUR_BU_PY.items())
        if turkey_all:
            diffs["by port"] = max(gap(f"cmp|{tp}|{k}", t.iloc[0][v]) for tp, t in turkey_all.items()
                                   for k, v in TUR_CMP_PY.items())
    worst = max(diffs.values())
    ok = bool(worst < EXCEL_TOLERANCE and best_wrong == 0 and len(frame) == len(results))
    message = (f"{'OK' if ok else 'MISMATCH'}: {len(frame)} months recalculated in Excel {datetime.now():%d-%b-%Y %H:%M}; "
               f"max |Excel - Python| = {worst:.1e} (" + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items())
               + f"); best market differs in {best_wrong} months")
    return ok, message


def check_interpolator(path: Path, market: pd.DataFrame, n_nwe_ports: int, n_load_ports: int
                       ) -> tuple[bool, str, list[dict]]:
    """The DES Interpolator block as Excel saved it, against ``fob.des_interpolate``."""
    from openpyxl import load_workbook

    ws = load_workbook(path, data_only=True)[SHEET]
    _, first, last = interpolator_rows(n_nwe_ports, n_load_ports)
    worst, rows = 0.0, []
    for r in range(first, last + 1):
        when = ws[f"B{r}"].value
        if not isinstance(when, datetime):
            continue
        want = des_interpolate(market, when)
        got = [ws[f"{c}{r}"].value for c in "DEFG"]
        if any(not isinstance(v, (int, float)) for v in got) or pd.Timestamp(ws[f"C{r}"].value) != want["month1"]:
            return False, f"MISMATCH: row {r} ({when:%d-%b-%y}) gave {got}", rows
        worst = max(worst, *(abs(g - want[k]) for g, k in zip(got, ("weight_month1", "ttf", "nwe", "des"))))
        rows.append(want)
    ok = worst < EXCEL_TOLERANCE and bool(rows)
    return ok, f"{'OK' if ok else 'MISMATCH'}: {len(rows)} dates, max |Excel - Python| = {worst:.1e}", rows


def refresh(config_path: Path = DEFAULT_CONFIG, ttf_mode: str = "settle", run_excel: bool = True,
            out_dir: Path | None = None, load_port: str | None = None, platts_pdf: str | None = None) -> dict:
    cfg = _load_config(config_path)
    lp_default = load_port or cfg["load_port"]
    lp_names = list(dict.fromkeys([cfg["load_port"], *(cfg.get("load_ports") or []), lp_default]))
    src_cfg = cfg["sources"]
    valuation = date.today()
    refreshed_at = datetime.now().replace(microsecond=0)
    warnings: list[str] = []

    load_months = md.month_range(cfg["load_months"]["first"], cfg["load_months"]["last"])
    reach = max(max(int(r["delivery_month_offset"]) + (r.get("delivery_blend_load_days") is not None),
                    int(r["freight_months_averaged"]) - 1)
                for r in cfg["routes"].values())
    market_months = md.month_range(load_months[0], load_months[-1] + pd.DateOffset(months=reach))

    # 1. Market data
    print("Pulling TTF from Bloomberg ...")
    ttf = md.ttf_usd(market_months, src_cfg["ttf"], mode=ttf_mode)
    warnings += ttf.warnings
    print("Pulling fuel oil from Bloomberg ...")
    fuel = md.fuel_oil_price(src_cfg["fuel_oil"])
    print("Reading JKM from the settlement master ...")
    jkm, jkm_warnings = md.jkm_settlements(market_months, src_cfg["jkm"])
    warnings += jkm_warnings

    print("Pulling Spark curves ...")
    token = md.spark_token()
    nwe_cfg, frt_cfg = src_cfg["nwe_discount"], src_cfg["freight"]
    platts_month = platts_strip = None
    if any(c.get("system") == "platts" for c in nwe_cfg["chain"]):
        if platts_pdf is not None:      # offline: a PDF already on disk, no Platts login
            daily = platts_access.cached_lng_daily(None if platts_pdf == "latest" else platts_pdf)
            print(f"Reading the NWE forward curve from the cached Platts LNG Daily {daily.issue_date:%d-%b-%y} "
                  f"({daily.path.name}, no login) ...")
            platts_month, platts_strip, _ = platts_access.nwe_vs_ttf(
                market_months, use_strips=nwe_cfg.get("use_strips", True), daily=daily, check_api=False)
            warnings.append(f"Platts: LNG Daily {daily.issue_date:%d-%b-%y} read from the cache ({daily.path.name}, "
                            f"saved {daily.updated:%d-%b-%y %H:%M}); NWEBP00 NOT checked against the data API (no login)")
        else:
            print("Reading the NWE forward curve from the latest Platts LNG Daily ...")
            platts_month, platts_strip, _ = platts_access.nwe_vs_ttf(market_months, use_strips=nwe_cfg.get("use_strips", True))
        warnings += platts_month.warnings
    nwe_chain = []
    for c in nwe_cfg["chain"]:
        if c.get("system") == "platts":
            src = platts_month if c.get("kind", "month") == "month" else platts_strip
            nwe_chain.append(replace(src, notes=f"{c['label']}; {src.notes.split(';', 1)[-1].strip()}"))
        else:
            nwe_chain.append(md.spark_curve(token, c["contract"], nwe_cfg["price_key"], c["label"]))
    bbg_field, bbg_date_field = (("px_settle", "px_settle_last_dt") if ttf_mode == "settle"
                                 else ("px_last", "last_update_dt"))
    frt_chain, blng2_full = [], None
    for c in frt_cfg["chain"]:
        if c.get("system", "spark") == "spark":
            frt_chain.append(md.spark_curve(token, c["contract"], frt_cfg["price_key"], c["label"],
                                            vessel_type=frt_cfg["vessel_type"]))
            continue
        print(f"Pulling {c['label']} from Bloomberg ...")
        full = md.bbg_monthly_curve(c["root"], market_months, bbg_field, bbg_date_field, c["label"],
                                    require_all=False)
        if c["root"] == frt_cfg.get("crosscheck_bloomberg_root"):
            blng2_full = full
        cutoff = pd.Timestamp(str(c["use_until"])) if c.get("use_until") else None
        used = full.values[full.values.index <= cutoff] if cutoff is not None else full.values
        note = f"{c['label']}; used up to {cutoff:%b-%y}" if cutoff is not None else c["label"]
        frt_chain.append(replace(full, values=used, notes=f"{note}; {full.notes}"))
    if blng2_full is None and frt_cfg.get("crosscheck_bloomberg_root"):
        blng2_full = md.bbg_monthly_curve(frt_cfg["crosscheck_bloomberg_root"], market_months, bbg_field,
                                          bbg_date_field, "BLNG2", require_all=False)
    nwe, nwe_src = md.first_available(market_months, nwe_chain, nwe_cfg["beyond_curve"]["value"],
                                      nwe_cfg["beyond_curve"]["label"])
    freight, frt_src = md.first_available(market_months, frt_chain, frt_cfg["beyond_curve"]["value"],
                                          frt_cfg["beyond_curve"]["label"])
    nwe_fin = next((s for s, c in zip(nwe_chain, nwe_cfg["chain"]) if c.get("contract") == nwe_cfg["crosscheck_contract"]),
                   None) or md.spark_curve(token, nwe_cfg["crosscheck_contract"], nwe_cfg["price_key"], "x-check")
    frt_year = md.spark_curve(token, frt_cfg["crosscheck_yearly_contract"], frt_cfg["price_key"],
                              "Spark Spark30FFA yearly", period_type="year", vessel_type=frt_cfg["vessel_type"])
    try:
        nb_cfg = src_cfg["spark_netback"]
        netback = md.spark_netback_nwe(token, nb_cfg["fob_port_uuid"], nb_cfg["via_point"])
    except Exception as exc:  # a cross-check must not block the refresh
        netback = None
        warnings.append(f"Spark netback cross-check unavailable: {exc}")

    market = pd.DataFrame({
        "ttf": ttf.values.reindex(market_months),
        "ttf_ticker": pd.Series(ttf.per_month_id).reindex(market_months).str.replace(" Comdty", ""),
        "jkm": jkm.values.reindex(market_months),
        "nwe": nwe, "nwe_source": nwe_src, "freight": freight, "freight_source": frt_src,
        "xc_nwe_fin": nwe_fin.values.reindex(market_months),
        "xc_freight_year": pd.Series({m: frt_year.values.get(pd.Timestamp(m.year, 1, 1)) for m in market_months},
                                     dtype=float),
        "xc_spark_netback": netback.values.reindex(market_months) if netback is not None else float("nan"),
        "xc_blng2": blng2_full.values.reindex(market_months) if blng2_full is not None else float("nan"),
    }, index=pd.DatetimeIndex(market_months))

    # Warnings: dates out of line, fallbacks inside a quoted range
    dated = {"TTF": ttf.as_of, "JKM": jkm.as_of, **{s.identifier: s.as_of for s in nwe_chain + frt_chain}}
    newest = max(d for d in dated.values() if d)
    for name, as_of in dated.items():
        if as_of and as_of < newest:
            warnings.append(f"{name} is dated {as_of:%d-%b-%y}, older than the newest source ({newest:%d-%b-%y})")
    for label, values, src, chain in (("NWE", nwe, nwe_src, nwe_chain), ("Freight", freight, frt_src, frt_chain)):
        last_quoted = max((s.values.index.max() for s in chain if len(s.values)), default=pd.Timestamp.min)
        fallback = [m for m in market_months if src[m] not in {f"{s.notes.split(';')[0]} {s.as_of:%d-%b-%y}"
                                                               for s in chain}]
        gaps = [m for m in fallback if m <= last_quoted]
        if gaps:
            warnings.append(f"{label}: desk assumption used inside the quoted curve for {_month_span(gaps)}")
        if fallback:
            warnings.append(f"{label}: desk assumption ({src[fallback[0]]}) for {_month_span(fallback)}")

    # 2. Port database: one leg per NWE port, then the other routes
    #    One port list (trader, 03-Dec-26): every discharge port is a choice of the NWE picker AND
    #    of the DES TTF+x block's picker.
    port_names = list(discharge_ports(cfg))
    leg_cfgs = {f"NWE {port}": ("NWE", nwe_port_config(cfg, port)) for port in port_names}
    leg_cfgs.update({key: (key, rc) for key, rc in cfg["routes"].items() if key != "NWE"})
    #    DES TTF+x block (trader, 01-Dec-26): one leg per discharge port, outside the fair FOB.
    tur_cfg = cfg.get("turkey") or {}
    tur_names = list(tur_cfg.get("ports") or port_names) if tur_cfg else []
    if tur_cfg.get("in_fair_fob"):
        raise ValueError("turkey.in_fair_fob: the workbook shows Turkey beside the fair FOB, not in it")
    leg_cfgs.update({f"TUR {port}": ("TUR", des_port_config(cfg, "turkey", port)) for port in tur_names})
    #    One set of legs per load port (load port picker K1, trader 25-Nov-26).
    cost_rows = {name: ports.port_cost(rc["discharge_port"]) for name, (key, rc) in leg_cfgs.items()}
    legs_by_lp, dist_rows, load_costs = {}, {}, {}
    for lp in lp_names:
        load_costs[lp] = ports.port_cost(lp)
        legs_by_lp[lp] = {}
        for name, (key, rc) in leg_cfgs.items():
            dist_rows[(lp, name)] = ports.distance(lp, rc["discharge_port"], via=rc.get("route_via"))
            legs_by_lp[lp][name] = route_from_config(key, rc, dist_rows[(lp, name)]["distance_nm"],
                                                     load_costs[lp]["amount"], cost_rows[name]["amount"])
    default_port = nwe_port_config(cfg, cfg["routes"]["NWE"]["discharge_port"])["discharge_port"]
    nwe_ports_by_lp = {lp: {legs[f"NWE {port}"].discharge_port: legs[f"NWE {port}"] for port in port_names}
                       for lp, legs in legs_by_lp.items()}
    routes_by_lp = {lp: {key: nwe_ports_by_lp[lp][default_port] if key == "NWE" else legs_by_lp[lp][key]
                         for key in cfg["routes"]} for lp in lp_names}
    tur_by_lp = {lp: {legs[f"TUR {port}"].discharge_port: legs[f"TUR {port}"] for port in tur_names}
                 for lp, legs in legs_by_lp.items()}
    tur_default = tur_cfg.get("default_port") or (tur_names[0] if tur_names else None)
    legs, nwe_ports, route_objs = legs_by_lp[lp_default], nwe_ports_by_lp[lp_default], routes_by_lp[lp_default]
    load_cost = load_costs[lp_default]
    cargo = cargo_from_config(cfg, fo_price_usd_t=fuel.values)

    # 3. Valuation, once per NWE port and per M+1 blend state (the workbook's G1 toggle, trader
    #    24-Nov-26). The default port at the default blend gives the refresh's results.
    blend_default = "YES" if cfg["routes"]["NWE"].get("delivery_blend_default_on", True) else "NO"
    blend_other = "NO" if blend_default == "YES" else "YES"

    def with_blend(route, blend):
        return route if blend == "YES" else replace(route, load_days_before_sail=None)

    mkt = market[["ttf", "jkm", "nwe", "freight"]]
    by_state = {(lp, port, blend): value_months(load_months, mkt, cargo,
                                                {**routes_by_lp[lp], "NWE": with_blend(route, blend)})
                for lp in lp_names for port, route in nwe_ports_by_lp[lp].items()
                for blend in (blend_default, blend_other)}
    # DES Turkey against each of those states, per Turkey port (same blend as the NWE block, G1)
    tur_by_state = {(*state, tp): turkey_months(with_blend(route, state[2]), cargo, mkt, res)
                    for state, res in by_state.items() for tp, route in tur_by_lp[state[0]].items()}
    by_port = {port: by_state[(lp_default, port, blend_default)] for port in nwe_ports}
    results = by_port[default_port]
    other_ports = [port for port in nwe_ports if port != default_port]
    other_lps = [lp for lp in lp_names if lp != lp_default]

    # 4. Workbook
    out_dir = Path(out_dir) if out_dir else REPO_ROOT / cfg["output_dir"]
    stem = cfg["file_stem"].format(first_year=load_months[0].year, last_year=load_months[-1].year)
    xlsx_path = _output_path(out_dir, stem, valuation)
    results_path = xlsx_path.with_name(xlsx_path.stem + "_results.csv")
    market_path = xlsx_path.with_name(xlsx_path.stem + "_market.csv")
    previous, previous_label = _previous_results(out_dir, stem, results_path, cfg, lp_default)

    def span_of(src_labels, chain_src):
        tag = f"{chain_src.notes.split(';')[0]} {chain_src.as_of:%d-%b-%y}"
        return _month_span([m for m in market_months if src_labels[m] == tag])

    nwe_used = [(s, span_of(nwe_src, s)) for s in nwe_chain]
    frt_used = [(s, span_of(frt_src, s)) for s in frt_chain]
    nwe_desk = _month_span([m for m in market_months if nwe_src[m] == nwe_cfg["beyond_curve"]["label"]])
    frt_desk = _month_span([m for m in market_months if frt_src[m] == frt_cfg["beyond_curve"]["label"]])

    fmt = lambda d: d.strftime("%d-%b-%y") if d else "?"  # noqa: E731
    retrieved = lambda s: s.retrieved_at  # noqa: E731
    sources_rows = [
        dict(item="TTF", used_for="Purchase index; DES NWE base", system="Bloomberg",
             identifier=f"{ttf.identifier} ({_month_span(market_months)})", field=ttf.field, as_of=ttf.as_of,
             retrieved=retrieved(ttf), notes=ttf.notes),
        dict(item="JKM", used_for="NEA (Tianjin) sale price", system=jkm.system, identifier=jkm.identifier,
             field=jkm.field, as_of=jkm.as_of, retrieved=retrieved(jkm), notes=jkm.notes),
        *[dict(item="NWE discount", used_for=f"DES NWE, months {span}", system=s.system, identifier=s.identifier,
               field=s.field, as_of=s.as_of, retrieved=retrieved(s), notes=s.notes) for s, span in nwe_used if span != "-"],
        dict(item="NWE discount", used_for=f"DES NWE, months {nwe_desk}", system="Desk assumption",
             identifier="config/fob_us.yaml", field="beyond_curve", as_of=None, retrieved="",
             notes=nwe_cfg["beyond_curve"]["label"]),
        *[dict(item="Freight", used_for=f"Charter $/day, months {span}", system=s.system, identifier=s.identifier,
               field=s.field, as_of=s.as_of, retrieved=retrieved(s), notes=s.notes) for s, span in frt_used if span != "-"],
        dict(item="Freight", used_for=f"Charter $/day, months {frt_desk}", system="Desk (owned vessel)",
             identifier="config/fob_us.yaml", field="beyond_curve", as_of=None, retrieved="",
             notes=frt_cfg["beyond_curve"]["label"] + "; 10-year charter from 2028 (desk, 23-Nov-26, Q2a)"),
        dict(item="Fuel oil", used_for="Voyage fuel cost", system="Bloomberg", identifier=fuel.identifier,
             field=fuel.field, as_of=fuel.as_of, retrieved=retrieved(fuel), notes=fuel.notes),
        *[dict(item="Distance", used_for=f"{k[1]} round trip from {k[0]}", system="Port DB", identifier=str(ports.DISTANCES_PATH.name),
               field=f"line {dist_rows[k]['row_number']}", as_of=date.fromisoformat(dist_rows[k]["valid_from"]),
               retrieved="", notes=f"{dist_rows[k]['from_port']} -> {dist_rows[k]['to_port']} "
                                   f"{dist_rows[k]['distance_nm']:g} nm ({dist_rows[k]['via']}); {dist_rows[k]['source']}")
          for k in dist_rows],
        *[dict(item="Port charges", used_for=f"Load port {lp}, every route", system="Port DB",
               identifier=str(ports.COSTS_PATH.name), field=f"line {c['row_number']}",
               as_of=date.fromisoformat(c["valid_from"]), retrieved="",
               notes=f"{c['port']}: {c['amount']:g} {c['unit']}; {c['source']}") for lp, c in load_costs.items()],
        *[dict(item="Port charges", used_for=f"{k} discharge port", system="Port DB",
               identifier=str(ports.COSTS_PATH.name), field=f"line {cost_rows[k]['row_number']}",
               as_of=date.fromisoformat(cost_rows[k]["valid_from"]), retrieved="",
               notes=f"{cost_rows[k]['port']}: {cost_rows[k]['amount']:g} {cost_rows[k]['unit']}; "
                     f"{cost_rows[k]['source']}") for k in legs],
        dict(item="x-check", used_for=f"Not used: Spark NWE ({nwe_fin.identifier})", system="Spark", identifier=nwe_fin.identifier,
             field=nwe_fin.field, as_of=nwe_fin.as_of, retrieved=retrieved(nwe_fin), notes="Market data column I"),
        dict(item="x-check", used_for="Not used: freight calendar strips", system="Spark", identifier=frt_year.identifier,
             field=frt_year.field, as_of=frt_year.as_of, retrieved=retrieved(frt_year),
             notes="Market data column J; " + ", ".join(f"Cal-{d:%y} {v:,.0f}" for d, v in frt_year.values.items())),
    ]
    if blng2_full is not None:
        sources_rows.append(dict(item="x-check", used_for="BLNG2 for all months (used only to its cutoff)",
                                 system="Bloomberg", identifier=blng2_full.identifier, field=blng2_full.field,
                                 as_of=blng2_full.as_of, retrieved=retrieved(blng2_full),
                                 notes="Market data column L. US Gulf-Continent, $/charter day."))
    if netback is not None:
        sources_rows.append(dict(item="x-check", used_for="Not used: Spark's own NWE netback", system="Spark",
                                 identifier=netback.identifier, field=netback.field, as_of=netback.as_of,
                                 retrieved=retrieved(netback), notes=netback.notes))

    def used_spans(chain_used, desk_span, desk_label):
        parts = [f"{s.notes.split(';')[0]} {fmt(s.as_of)} ({span})" for s, span in chain_used if span != "-"]
        return "; ".join(parts + ([f"{desk_label} ({desk_span})"] if desk_span != "-" else []))

    wb_sources = [
        ("TTF", f"Bloomberg {ttf.identifier} {ttf.field}, {'settled' if ttf_mode == 'settle' else 'live'} "
                f"{fmt(ttf.as_of)}"),
        ("JKM", f"{jkm.system} ({Path(jkm.identifier).name}), settlement {fmt(jkm.as_of)}"),
        ("TTF - NWE (M)", used_spans(nwe_used, nwe_desk, nwe_cfg["beyond_curve"]["label"])),
        ("Charter", used_spans(frt_used, frt_desk, frt_cfg["beyond_curve"]["label"])),
        ("FO Cost", f"Bloomberg {fuel.identifier} {fuel.field}, {fmt(fuel.as_of)}"),
        ("Distances", "Port DB: " + "; ".join(f"{r['from_port']} - {r['to_port']} {r['distance_nm']:,.0f} nm "
                                              f"({r['via']})" for r in dist_rows.values())),
        ("Port Charges", "Port DB: " + ", ".join([f"{c['port']} {c['amount']:.2f}" for c in load_costs.values()]
                                                 + [f"{c['port']} {c['amount']:.2f}" for c in cost_rows.values()])
         + " M$ per cargo"),
        ("Ports", f"One Ports table for the NWE picker (C1, default {default_port}) and the DES TTF+x block. "
                  "Speed, days at port, boil-off, EUA, straits: "
                  + "; ".join(f"{port} - {discharge_ports(cfg)[port].get('source', 'config')}"
                              for port in port_names)),
        ("Load Port", f"Picked in K1 (default {cfg['load_port']}; this workbook opens on {lp_default}). "
                      "Distances and loading port charges from the Load Ports table (port DB). Purchase stays "
                      "TTF-indexed; EUA, speed, boil-off and days at port as for the NWE port picked."),
        ("M+1 Blend", f"Toggle in G1 (default {blend_default}, desk Q3). YES: DES NWE blended over delivery "
                      "months M and M+1 by the M+1 share (C41). NO: month M only."),
    ]
    if tur_names:
        wb_sources.append(("DES TTF+x", f"Block under the DES Interpolator, own port picker (default {tur_default}), "
                                        "any port of the Ports table. Sale = TTF delivery month (M/M+1 as G1) + x "
                                        "typed in; NOT in the fair FOB. Distances and port charges from the port DB; "
                                        "EUA and straits per port in the Ports table (Dardanelles 0 until given, "
                                        "questions.md T1)."))
    # The Sources lines already say which months run on desk values; keep the other warnings.
    wb_notes = [w for w in warnings if not re.match(r"(NWE|Freight): desk assumption \(", w)
                and "cross-check" not in w]
    write_workbook(xlsx_path, template=REPO_ROOT / cfg["workbook_template"],
                   info=dict(load_port=lp_default, as_of=ttf.as_of or valuation, mode=ttf_mode),
                   cargo=cargo, routes=route_objs, via={k: dist_rows[(lp_default, k)]["via"] for k in legs},
                   market=market, load_months=load_months, schedule=cfg["cargo_schedule_months"],
                   purchase_premium=cfg["cargo"]["third_party_purchase_premium_vs_ttf"],
                   sources=wb_sources, notes=wb_notes, nwe_ports=nwe_ports, blend=blend_default,
                   load_ports={lp: {"charges": load_costs[lp]["amount"],
                                    "distances": {legs_by_lp[lp][name].discharge_port: dist_rows[(lp, name)]["distance_nm"]
                                                  for name in leg_cfgs}} for lp in lp_names},
                   turkey_ports=tur_by_lp[lp_default] or None, turkey_default=tur_default)

    excel_message, excel_ok = "not run (--no-excel)", True
    if run_excel:
        oks: dict[tuple, bool] = {}
        first = (lp_default, default_port, blend_default)
        pairs = [first] + [key for key in by_state if key != first]
        turkey_xl = None
        if tur_names:
            turkey_xl = turkey_cells(len(nwe_ports), len(lp_names), tur_names)
            # every NWE state on the default Turkey port, then the other Turkey ports on the default state
            pairs = ([(*pair, tur_default) for pair in pairs]
                     + [(*first, tp) for tp in tur_names if tp != tur_default])

        def check_for(pair: tuple):
            state = pair[:3]
            def check(frame: pd.DataFrame) -> str:
                oks[pair], message = compare_with_excel(
                    frame, by_state[state], market, tur_by_state[pair] if turkey_xl else None,
                    {tp: tur_by_state[(*state, tp)] for tp in tur_names} if turkey_xl else None)
                return message
            return check

        try:
            checked = excel_recalculate(xlsx_path, len(load_months), {pair: check_for(pair) for pair in pairs},
                                        turkey=turkey_xl)
            excel_ok = len(oks) == len(pairs) and all(oks.values())
            interp_ok, interp_message, interp_rows = check_interpolator(xlsx_path, mkt, len(nwe_ports), len(lp_names))
            excel_ok = excel_ok and interp_ok
            excel_message = "\n  ".join(f"Load port {key[0]}, NWE port {key[1]}, M+1 blend {key[2]}"
                                         + (f", DES TTF+x port {key[3]}" if len(key) > 3 else "") + f": {message}"
                                         for key, (_, message) in checked.items())
            excel_message += "\n  DES Interpolator: " + interp_message + "".join(
                f"\n    {d['date']:%d-%b-%y}: {d['weight_month1']:.0%} {d['month1']:%b-%y}, TTF {d['ttf']:.3f} "
                f"+ NWE {d['nwe']:.3f} = DES {d['des']:.3f}" for d in interp_rows)
        except Exception as exc:
            excel_message = f"not run: Excel recalculation failed ({exc!r}); open the file in Excel to calculate"
            warnings.append(excel_message)

    # 5. CSVs and summary
    out = results.copy()
    out.insert(0, "refreshed_at", refreshed_at.isoformat())
    out.insert(1, "load_port", lp_default)
    out.insert(2, "nwe_port", default_port)
    out.insert(3, "m1_blend", blend_default)
    for port in other_ports:      # the other NWE ports, for comparison
        slug = re.sub(r"\W+", "_", port.casefold()).strip("_")
        for col in ("NWE_netback", "best_market", "fair_fob_vs_ttf", "third_party_pnl_at_offer_musd"):
            out[f"{col}_{slug}"] = by_port[port][col]
    for col in ("fair_fob_vs_ttf", "third_party_pnl_at_offer_musd"):   # the default port, blend toggled
        out[f"{col}_blend_{blend_other.lower()}"] = by_state[(lp_default, default_port, blend_other)][col]
    for lp in other_lps:          # the other load ports, default NWE port and blend
        slug = re.sub(r"\W+", "_", lp.casefold()).strip("_")
        for col in ("best_market", "fair_fob_vs_ttf", "third_party_pnl_at_offer_musd"):
            out[f"{col}_load_{slug}"] = by_state[(lp, default_port, blend_default)][col]
    x_open = tur_cfg.get("sale_premium_usd_mmbtu", 0.0)
    for tp in tur_names:          # DES Turkey at the x the workbook opens on, default state
        slug = re.sub(r"\W+", "_", tp.casefold()).strip("_")
        tur = tur_by_state[(lp_default, default_port, blend_default, tp)]
        for col in ("netback", "bu_sale_vs_ttf", "bu_ttf_spread", "bu_boiloff", "bu_freight", "bu_charter",
                    "bu_fuel", "bu_ports", "bu_eua", "bu_straits", "bu_route_cost", "vs_fair", "pnl_offer_musd",
                    "be_x_fair", "be_x_offer"):
            out[f"tur_{slug}_{col}"] = tur[col]
    out["previous_fair_fob"] = previous.reindex(out.index) if previous is not None else float("nan")
    write_csv(out, results_path, index_label="month")         # 3 decimals at most (desk rule)
    write_csv(market, market_path, index_label="month")

    _print_summary(results, market, previous, previous_label, sources_rows, warnings, excel_message,
                   xlsx_path, results_path, market_path, default_port=default_port,
                   others={port: by_port[port] for port in other_ports},
                   blend=(blend_default, blend_other, by_state[(lp_default, default_port, blend_other)]),
                   load_port=lp_default,
                   other_lps={lp: by_state[(lp, default_port, blend_default)] for lp in other_lps})
    if tur_names:
        _print_turkey({tp: tur_by_state[(lp_default, default_port, blend_default, tp)] for tp in tur_names},
                      x_open, lp_default, default_port, blend_default)
    if not excel_ok:
        raise RuntimeError(f"Excel and Python disagree: {excel_message}")
    return dict(workbook=xlsx_path, results=results, results_by_port=by_port, results_by_state=by_state,
                turkey_by_state=tur_by_state, cargo=cargo, turkey_routes=tur_by_lp,
                default_port=default_port, blend_default=blend_default, load_port=lp_default,
                market=market, warnings=warnings, excel_check=excel_message, sources=sources_rows)


def _print_summary(results, market, previous, previous_label, sources_rows, warnings, excel_message,
                   xlsx_path, results_path, market_path, default_port="", others=None, blend=None,
                   load_port="Sabine Pass", other_lps=None):
    table = pd.DataFrame({
        "TTF": results["ttf"],
        "NWE": [market.at[m, "nwe"] for m in results.index],
        "Frt k$/d": [market.at[m, "freight"] / 1000 for m in results.index],
        "NWE nb": results["NWE_netback"],
        "NEA nb": results["NEA_netback"],
        "Best": results["best_market"],
        "FAIR FOB": results["fair_fob_vs_ttf"],
        "Prev": previous.reindex(results.index) if previous is not None else float("nan"),
    })
    table["Chg"] = table["FAIR FOB"] - table["Prev"]
    for port, other in (others or {}).items():
        table[f"FAIR {port}"] = other["fair_fob_vs_ttf"]
    if blend is not None:
        table[f"FAIR blend {blend[1]}"] = blend[2]["fair_fob_vs_ttf"]
    for lp, other in (other_lps or {}).items():
        table[f"FAIR {lp}"] = other["fair_fob_vs_ttf"]
    table.index = [f"{m:%b-%y}" for m in table.index]
    with pd.option_context("display.width", 180, "display.max_rows", 100,
                           "display.float_format", lambda v: f"{v:,.3f}"):
        print(f"\nFair FOB ({load_port}), $/MMBtu vs TTF of the load month, NWE port {default_port}"
              + (f", M+1 blend {blend[0]}" if blend else "") + ". "
              + "".join(f"FAIR {port} = the same with {port} as the NWE port. " for port in (others or {}))
              + (f"FAIR blend {blend[1]} = {default_port} with the M+1 blend {blend[1]}. " if blend else "")
              + "".join(f"FAIR {lp} = loading at {lp} instead. " for lp in (other_lps or {}))
              + f"Prev = {previous_label or 'none'}\n")
        print(table.to_string())
    print("\nSources:")
    for row in sources_rows:
        as_of = row["as_of"].strftime("%d-%b-%y") if row.get("as_of") else "-"
        print(f"  {row['item']:<13} {row['system']:<22} {row['identifier']:<45} {row['field']:<14} as of {as_of}"
              f"  [{row['used_for']}]")
    print("\nWarnings:" if warnings else "\nWarnings: none")
    for w in warnings:
        print(f"  - {w}")
    print(f"\nExcel check: {excel_message}")
    print(f"\nWorkbook: {xlsx_path}\nResults:  {results_path}\nMarket:   {market_path}")


def _print_turkey(by_port: dict[str, pd.DataFrame], x: float, load_port: str, nwe_port: str, blend: str) -> None:
    first = next(iter(by_port.values())).index[0]
    print(f"\nDES TTF+x from {load_port} at x = {x:+.2f} over TTF of the delivery month (M+1 blend {blend}); "
          f"fair FOB with NWE port {nwe_port}. $/MMBtu bought unless M$. Load month {first:%b-%y}:")
    rows = {tp: {"Netback": t.at[first, "netback"], "vs Fair": t.at[first, "vs_fair"],
                 "vs Fair M$": t.at[first, "vs_fair_musd"], "P&L@offer M$": t.at[first, "pnl_offer_musd"],
                 "BE x vs Fair": t.at[first, "be_x_fair"], "BE x vs offer": t.at[first, "be_x_offer"],
                 "Days RT": t.at[first, "round_trip_days"], "Deliv TBtu": t.at[first, "delivered_tbtu"]}
            for tp, t in by_port.items()}
    with pd.option_context("display.width", 180, "display.float_format", lambda v: f"{v:,.3f}"):
        print(pd.DataFrame(rows).T.to_string())
    bu = {tp: {"TTF M/M+1": t.at[first, "bu_ttf_spread"], "x": t.at[first, "bu_x"],
               "Boil-off": t.at[first, "bu_boiloff"], "Freight": t.at[first, "bu_freight"],
               " charter": t.at[first, "bu_charter"], " fuel": t.at[first, "bu_fuel"],
               "Port chg": t.at[first, "bu_ports"], "EUA": t.at[first, "bu_eua"], "Straits": t.at[first, "bu_straits"],
               "Route cost": t.at[first, "bu_route_cost"], "Netback": t.at[first, "netback"]}
          for tp, t in by_port.items()}
    print(f"\nRoute cost build-up, {first:%b-%y} load, $/MMBtu bought (netback = TTF M/M+1 + x + route cost):")
    with pd.option_context("display.width", 180, "display.float_format", lambda v: f"{v:,.3f}"):
        print(pd.DataFrame(bu).T.to_string())


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Refresh the FOB US fair value workbook")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ttf", choices=("settle", "live"), default="settle",
                        help="TTF from Bloomberg PX_SETTLE (default) or PX_LAST")
    parser.add_argument("--no-excel", action="store_true", help="skip the Excel recalculation and check")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--load-port", default=None,
                        help="load port the workbook opens on (default: config load_port); all load_ports are valued")
    parser.add_argument("--platts-pdf", default=None, metavar="PATH|latest",
                        help="read the Platts NWE curve from an LNG Daily PDF on disk, no Platts login "
                             "('latest' = newest in LNGDesk/output/platts); NWEBP00 is then not API-checked")
    args = parser.parse_args(argv)
    refresh(args.config, ttf_mode=args.ttf, run_excel=not args.no_excel, out_dir=args.out_dir,
            load_port=args.load_port, platts_pdf=args.platts_pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
