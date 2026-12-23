"""Live market snapshot for the FOB -> DES Gate / Rovigo / Ain Sukhna comparison (04-Dec-26).

Every value is stored with its system, identifier, field, as-of time and whether it is live
or a close/settlement. Nothing is filled in when a pull fails: the failure is recorded in
``failures`` and the workbook shows the gap.

    python LNGDesk/deals/2026-12-04_fob-des-alternatives/pull_market.py

Writes market_<YYYY-MM-DD_HHMM>.json next to this script.
"""
from __future__ import annotations

import json
import sys
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from LNGDesk import market_data as md  # noqa: E402

MMBTU_PER_MWH = 3.412141633
NOW = datetime.now().replace(microsecond=0)
TODAY = NOW.date()

ITEMS: list[dict] = []
FAILURES: list[str] = []


def add(key, value, unit, system, identifier, field, as_of, kind, notes=""):
    ITEMS.append(dict(key=key, value=None if value is None or pd.isna(value) else float(value), unit=unit,
                      system=system, identifier=identifier, field=field,
                      as_of=str(as_of) if as_of is not None else None, kind=kind, notes=notes,
                      retrieved_at=NOW.isoformat(sep=" ")))


def _d(x):
    if x is None or (isinstance(x, float) and pd.isna(x)) or x is pd.NaT:
        return None
    try:
        return pd.Timestamp(x).date()
    except Exception:  # noqa: BLE001
        return None


def mlabel(m: pd.Timestamp) -> str:
    return f"{m:%b-%y}"


# ---------------------------------------------------------------- Bloomberg
def pull_bloomberg(cfg, months):
    from xbbg import blp

    from Data.lng_report.daily_market_data_reporting import eurusd_forward_curve

    b = cfg["sources"]["bloomberg"]
    tick = {}
    for m in months:
        y2, y1, c = m.year % 100, m.year % 10, md.BBG_MONTH_CODES[m.month - 1]
        tick[("ttf_eur", m)] = f"{b['ttf_eur_root']}{c}{y2:02d} Comdty"
        tick[("ttf_usd_tmr", m)] = f"{b['ttf_usd_root']}{c}{y2:02d} Comdty"
        tick[("nbp", m)] = f"{b['nbp_root']}{c}{y2:02d} Comdty"
        tick[("the", m)] = f"{b['the_root']}{c}{y1}M Comdty"
        tick[("psv_eex", m)] = f"{b['psv_root']}{c}{y1}M Comdty"
        tick[("blng2", m)] = f"{b['blng2_root']}{c}{y2:02d} Comdty"
    tick[("eurusd_spot", None)] = b["fx"]["EURUSD"]
    tick[("gbpusd_spot", None)] = b["fx"]["GBPUSD"]
    tick[("fuel_oil", None)] = b["fuel_oil"]
    flds = ["name", "px_bid", "px_ask", "px_last", "px_settle", "px_settle_last_dt", "last_update_dt", "time"]
    q = blp.bdp(tickers=sorted(set(tick.values())), flds=flds)
    q.index = q.index.astype(str)

    units = {"ttf_eur": "EUR/MWh", "ttf_usd_tmr": "USD/MMBtu", "nbp": "GBp/th", "the": "EUR/MWh",
             "psv_eex": "EUR/MWh", "blng2": "USD/day", "eurusd_spot": "USD per EUR",
             "gbpusd_spot": "USD per GBP", "fuel_oil": "USD/t"}
    for (kind, m), t in tick.items():
        if t not in q.index:
            FAILURES.append(f"Bloomberg: no data for {t}")
            continue
        r = q.loc[t]
        bid, ask, last = r.get("px_bid"), r.get("px_ask"), r.get("px_last")
        upd = _d(r.get("last_update_dt"))
        tm = r.get("time")
        stamp = f"{upd} {tm}" if upd and isinstance(tm, str) else str(upd)
        two = pd.notna(bid) and pd.notna(ask) and float(ask) >= float(bid) > 0
        mid = (float(bid) + float(ask)) / 2 if two else None
        if two and 100 * (float(ask) - float(bid)) / mid <= 5.0:
            val, fld, how = mid, "PX_BID/PX_ASK mid", "live"
            note = f"bid {float(bid):g} / ask {float(ask):g}"
        elif pd.notna(last) and upd == TODAY:
            val, fld, how, note = float(last), "PX_LAST", "live", "last trade/tick today"
        elif pd.notna(r.get("px_settle")):
            val, fld, how = float(r["px_settle"]), "PX_SETTLE", "settlement"
            stamp = str(_d(r.get("px_settle_last_dt")))
            note = "no usable live quote today: last settlement"
        elif pd.notna(last):
            val, fld, how, note = float(last), "PX_LAST", "last (not today)", f"last update {upd}"
        else:
            FAILURES.append(f"Bloomberg: no bid/ask, last or settle for {t}")
            continue
        key = kind if m is None else f"{kind}_{m:%Y-%m}"
        add(key, val, units[kind], "Bloomberg", t, fld, stamp, how, f"{r.get('name', '')}; {note}")
        if kind == "ttf_usd_tmr" and pd.notna(r.get("px_settle")):
            # ICE TTF USD settlement: rolls the Platts EMM vs TTF differential from Jan to Feb
            add(f"ttf_usd_settle_{m:%Y-%m}", float(r["px_settle"]), "USD/MMBtu", "Bloomberg", t, "PX_SETTLE",
                str(_d(r.get("px_settle_last_dt"))), "settlement", f"{r.get('name', '')}")

    # EUR/USD outright forwards per delivery month: the daily settlement mail's curve, live quotes
    try:
        fx, fx_asof = eurusd_forward_curve([m.date() for m in months], pricing_date=TODAY)
        for m in months:
            v = fx.get(m.date())
            add(f"eurusd_fwd_{m:%Y-%m}", v, "USD per EUR", "Bloomberg",
                "EUR BGN Curncy + EUR<tenor> BGN Curncy pips", "PX_LAST, interpolated to month mid-point",
                fx_asof, "live", "Data/lng_report/daily_market_data_reporting.eurusd_forward_curve")
    except Exception as exc:  # noqa: BLE001
        FAILURES.append(f"Bloomberg EUR/USD forwards failed: {exc!r}")


# ---------------------------------------------------------------- Platts
def pull_platts(cfg, months):
    import spgci as ci

    from LNGDesk import platts_access

    origin = platts_access.login()
    p = cfg["sources"]["platts"]
    syms = {p["psv_ttf_ma"]: ("psv_ttf_ma", "EUR/MWh"), p["psv_ttf_qa"]: ("psv_ttf_qa", "EUR/MWh"),
            p["psv_ma"]: ("psv_ma", "EUR/MWh"), p["psv_qa"]: ("psv_q1", "EUR/MWh"),
            p["ttf_ma"]: ("ttf_ma_platts", "EUR/MWh")}
    for k, s in p["emm"].items():
        syms[s] = (f"emm_{k}", "USD/MMBtu")
    for k, s in p["med"].items():
        syms[s] = (f"med_{k}", "USD/MMBtu")
    df = ci.MarketData().get_assessments_by_symbol_historical(
        symbol=list(syms), bate="c", assess_date_gte=TODAY - timedelta(days=10), paginate=True)
    if df is None or df.empty:
        FAILURES.append(f"Platts returned nothing for {list(syms)}")
    else:
        df["d"] = pd.to_datetime(df["assessDate"]).dt.date
        df = df[df["d"] <= TODAY].sort_values("d")
        last = df.groupby("symbol").tail(1).set_index("symbol")
        for s, (key, unit) in syms.items():
            if s not in last.index:
                FAILURES.append(f"Platts: no close for {s} ({key}) in the last 10 days")
                continue
            add(key, last.at[s, "value"], unit, "Platts", s, "close (bate c), 16:30 London",
                last.at[s, "d"], "close", f"login from {origin}")

    # NWE DES vs Dutch TTF from the LNG Daily PDF (desk source, trader 01-Dec-26)
    try:
        month_src, strip_src, _ = platts_access.nwe_vs_ttf(months, use_strips=True)
        for m in months:
            if m in month_src.values.index:
                add(f"nwe_{m:%Y-%m}", month_src.values[m], "USD/MMBtu", "Platts",
                    f"{month_src.per_month_id.get(m)} ({month_src.identifier.split(' (')[0]})",
                    month_src.field, month_src.as_of, "close", month_src.notes)
            elif m in strip_src.values.index:
                add(f"nwe_{m:%Y-%m}", strip_src.values[m], "USD/MMBtu", "Platts",
                    f"{strip_src.per_month_id.get(m)} ({strip_src.identifier.split(' (')[0]})",
                    strip_src.field, strip_src.as_of, "close", "strip, flat over its months")
            else:
                FAILURES.append(f"Platts NWE: no month or strip for {mlabel(m)}")
        for w in month_src.warnings:
            FAILURES.append(w)
    except Exception as exc:  # noqa: BLE001
        FAILURES.append(f"Platts NWE (LNG Daily) failed: {exc!r}")


# ---------------------------------------------------------------- Spark
def pull_spark(cfg, months):
    tok = md.spark_token()
    s = cfg["sources"]["spark"]
    for key, contract in [("spark30ffa", s["freight_atlantic"]), ("spark25ffa", s["freight_pacific"])]:
        try:
            src = md.spark_curve(tok, contract, "usdPerDay", contract, vessel_type=s["vessel_type"])
            for m in months:
                if m in src.values.index:
                    add(f"{key}_{m:%Y-%m}", src.values[m], "USD/day", "Spark", f"{contract} ({s['vessel_type']})",
                        "derivedPrices.usdPerDay.spark", src.as_of, "release", src.notes)
                else:
                    FAILURES.append(f"Spark {contract}: no {mlabel(m)} in release {src.as_of}")
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"Spark {contract} failed: {exc!r}")
    for key, contract in [("spark30s", s["spot_atlantic"]), ("spark25s", s["spot_pacific"])]:
        try:
            rel = md.spark_latest_release(tok, contract, s["vessel_type"])
            pts = [(pt["deliveryPeriod"], pt["derivedPrices"].get("usdPerDay", {}).get("spark"))
                   for blk in rel["data"] for pt in blk["dataPoints"]]
            per, val = next(((p, v) for p, v in pts if v is not None), (None, None))
            add(key, val, "USD/day", "Spark", f"{contract} ({s['vessel_type']})", "derivedPrices.usdPerDay.spark",
                rel.get("releaseDate"), "release",
                f"spot assessment (smoothed), period {per.get('name') if per else '?'} "
                f"{per.get('startAt') if per else ''}..{per.get('endAt') if per else ''}")
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"Spark {contract} failed: {exc!r}")

    # Spark Routes: distance, port / canal / carbon costs per (load, discharge, via)
    data = md._spark_get("/v1.0/routes/", tok)["data"]
    release = data["sparkReleaseDates"][0]
    want_loads = [cfg["load_port"], *cfg["other_load_ports"]]
    routes = []
    for r in data["routes"]:
        lp, dp, via = r["loadPort"]["name"], r["dischargePort"]["name"], r["via"]
        if lp not in want_loads:
            continue
        for dest, dcfg in cfg["destinations"].items():
            if dp != dcfg["spark_port"]:
                continue
            vias = {dcfg["via"], "cogh"} if dest == "Ain Sukhna" else {dcfg["via"]}
            if (via or "direct") in vias:
                routes.append((lp, dest, via or "direct", r["uuid"]))
    out = []
    for lp, dest, via, uuid in routes:
        try:
            det = md._spark_get(f"/v1.0/routes/{uuid}/?release-date={release}", tok)["data"]
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"Spark route {lp}->{dest} via {via} failed: {exc!r}")
            continue
        a = {x["type"]: x["value"] for x in det.get("assumptions", [])}
        num = lambda v: float(str(v).replace(",", "").replace("%", "")) if v not in (None, "") else None  # noqa: E731
        row = dict(load_port=lp, destination=dest, via=via, uuid=uuid, name=det.get("name"), release=release,
                   distance_nm=num(a.get("distance")), round_trip_days=num(a.get("round-trip-duration")),
                   port_days=num(a.get("port-days")), canal_days=num(a.get("canal-days")),
                   canal_discount_pct=num(a.get("canal-cost-discount-percentage-174")),
                   port_cost_source=a.get("port-and-canal-cost-source"), speed=num(a.get("vessel-speed")),
                   costs={})
        for pt in det.get("dataPoints", []):
            per = pt["deliveryPeriod"]
            if per.get("type") != "month":
                continue
            m = pd.Timestamp(per["startAt"]).replace(day=1)
            if m in months:
                c = pt["costsInUsd"]
                row["costs"][f"{m:%Y-%m}"] = {k: (float(c[k]) if c.get(k) is not None else None) for k in ("port", "canal", "carbon", "hire", "fuel", "total")}
        out.append(row)
    return out


def main():
    cfg = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    months = [pd.Timestamp(str(m) + "-01") for m in cfg["delivery_months"]]
    routes = []
    for name, fn in [("Bloomberg", pull_bloomberg), ("Platts", pull_platts), ("Spark", pull_spark)]:
        try:
            res = fn(cfg, months)
            if name == "Spark":
                routes = res
        except Exception as exc:  # noqa: BLE001
            FAILURES.append(f"{name} pull failed: {exc!r}")
            traceback.print_exc()
    snap = dict(pulled_at=NOW.isoformat(sep=" "), valuation_date=str(TODAY), items=ITEMS, routes=routes,
                failures=FAILURES)
    path = HERE / f"market_{NOW:%Y-%m-%d_%H%M}.json"
    path.write_text(json.dumps(snap, indent=1, default=str), encoding="utf-8")
    print(f"wrote {path}  ({len(ITEMS)} prices, {len(routes)} routes, {len(FAILURES)} failures)")
    for f in FAILURES:
        print("  FAILURE:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
