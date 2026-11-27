"""Command line.

    python -m varengine.cli refresh [--asof YYYY-MM-DD]   pull Bloomberg + Spark into data_cache/<asof>/
    python -m varengine.cli run     [--asof YYYY-MM-DD]   compute VaR from the cache, write output/<asof>/
    python -m varengine.cli daily   [--asof YYYY-MM-DD]   refresh then run

Run from ``VaR_Engine_BGN/`` with ``PYTHONPATH=src`` using env_local's python.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

import pandas as pd

from varengine import engine, report
from varengine.book import load_book, parse_factor
from varengine.config import CACHE_DIR, OUTPUT_DIR, config_hash, get, load
from varengine.engine import CONTRACT_SIZES
from varengine.data import store

log = logging.getLogger("varengine")


def _months_needed(book_cfg: dict, market_cfg: dict, asof: pd.Timestamp) -> dict[str, list[pd.Period]]:
    """Contracts each Bloomberg curve needs: every month that was 0..K(+fallback)
    months ahead of any scenario day, K the furthest tenor the book holds."""
    start = pd.Period(pd.Timestamp(get(market_cfg, "history", "start")), freq="M")
    asof_m = pd.Period(asof, freq="M")
    fallback = int(get(market_cfg, "tenor_mapping", "max_forward_fallback"))
    furthest: dict[str, int] = {}
    for f in load_book(book_cfg, market_cfg).factors():
        curve, month = parse_factor(f)
        if month is not None:
            furthest[curve] = max(furthest.get(curve, 0), (month - asof_m).n)
    # start + 1: the as-of-start month's own contract has already expired on the first day
    return {c: list(pd.period_range(start + 1, asof_m + k + fallback, freq="M")) for c, k in furthest.items()}


def refresh(asof: pd.Timestamp, market_cfg: dict, book_cfg: dict) -> None:
    from varengine.data import bloomberg, spark

    start = get(market_cfg, "history", "start")
    end = asof.strftime("%Y-%m-%d")
    frames: dict[str, pd.DataFrame] = {}
    months = _months_needed(book_cfg, market_cfg, asof)
    token = None
    for name, ccfg in get(market_cfg, "curves").items():
        source = get(ccfg, "source")
        log.info("pulling %s from %s", name, source)
        if source == "bloomberg":
            if name not in months:
                continue
            frames[name] = bloomberg.fetch_curve_history(ccfg, months[name], start, end,
                                                         int(get(market_cfg, "bloomberg", "batch_size")))
        elif source == "spark":
            token = token or spark.access_token(get(market_cfg, "spark"))
            frame = spark.fetch_curve_history(ccfg, get(market_cfg, "spark"), token)
            frames[name] = frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= asof)]
    for name, scfg in get(market_cfg, "scalars").items():
        log.info("pulling %s", name)
        frames[name] = bloomberg.fetch_scalar_history(scfg, start, end)
    lot_contracts = sorted({(p.hub, p.month) for p in load_book(book_cfg, market_cfg).paper
                            if p.booked_unit == "lots"})
    if lot_contracts:
        log.info("pulling contract sizes for %d lot-booked contracts", len(lot_contracts))
        frames[CONTRACT_SIZES] = bloomberg.fetch_contract_sizes(
            lot_contracts, get(market_cfg, "curves"), get(market_cfg, "bloomberg", "contract_size_field"), asof)
    folder = store.save(CACHE_DIR, asof, frames, {"history_start": start})
    log.info("saved vintage %s", folder)


def run(asof: pd.Timestamp | None, market_cfg: dict, book_cfg: dict) -> None:
    vintage = asof if asof is not None else store.latest_vintage(CACHE_DIR)
    frames, manifest = store.load(CACHE_DIR, vintage)
    res = engine.run(vintage, market_cfg, book_cfg, frames)
    meta = {"run_at": datetime.now().isoformat(timespec="seconds"),
            "config_hash": config_hash(market_cfg, book_cfg),
            "vintage": f"{manifest['asof']} pulled {manifest['pulled_at_utc']}"}
    folder = report.write(res, OUTPUT_DIR, meta)
    s = res.summary
    print(f"as of {res.asof:%Y-%m-%d}  MtM {s['mtm_usd']:,.0f} USD")
    for k, v in s.items():
        if k.startswith(("VaR", "ES")):
            print(f"  {k:>16}: {v:>16,.0f}")
    for w in res.warnings:
        print(f"  WARNING: {w}")
    print(f"report: {folder / 'summary.md'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="varengine")
    parser.add_argument("command", choices=["refresh", "run", "daily"])
    parser.add_argument("--asof", help="YYYY-MM-DD; default today for refresh, latest vintage for run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    market_cfg, book_cfg = load("market"), load("book")
    asof = pd.Timestamp(args.asof) if args.asof else None
    if args.command in ("refresh", "daily"):
        asof = asof or pd.Timestamp.today().normalize()
        refresh(asof, market_cfg, book_cfg)
    if args.command in ("run", "daily"):
        run(asof, market_cfg, book_cfg)


if __name__ == "__main__":
    main()
