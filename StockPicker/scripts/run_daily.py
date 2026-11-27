"""Daily job: revalue the portfolio, update P&L, refresh the report.

    python -m StockPicker.scripts.run_daily
    python -m StockPicker.scripts.run_daily --no-refresh   # use cached prices

This job NEVER trades. It prices the names already held, appends one row to the
NAV history and one snapshot per holding, and re-renders the current week's
report with the new numbers. Holdings only change on Friday, in run_friday.

Scope of the Bloomberg pull
---------------------------
Only the held names plus the benchmark -- typically six securities, a couple of
seconds -- rather than the full 960-name universe. There is no reason to refresh
the universe on a day the book cannot change.

A note on the 17:00 CET run time
--------------------------------
The US session runs 15:30-22:00 CET, so a 5pm mark is roughly 90 minutes in:
these are *intraday* prices, not official closes. That is a perfectly consistent
way to track a book as long as it is understood -- every mark is taken at the
same point in the session, so the series is comparable with itself. It will not
tie out to official end-of-day statements, and Friday's rebalance (which runs at
23:05, after the close) is marked on closing prices. Moving this job to 23:00
would make every mark an official close.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys

import pandas as pd

from ..bbg.session import BloombergSession
from ..config import BENCHMARK_TICKER, PRICES_DIR, PRICE_FIELDS, REPORTS_DIR, SECTOR_COL
from ..data.store import fetch_series, read_prices
from ..report.weekly import build_report, save_report
from ..tracking import ledger as L

log = logging.getLogger("daily")


def refresh_holdings_prices(securities: list[str]) -> None:
    """Pull today's prices for just the names we hold, plus the benchmark."""
    end = pd.Timestamp.today().normalize()
    with BloombergSession(timeout_ms=60_000) as bbg:
        fetch_series(
            bbg, securities, PRICE_FIELDS, "2006-01-01", end,
            PRICES_DIR, kind="price", batch_size=25,
            # slack_days=0: without it the cache would consider yesterday's
            # data current and the book would be marked at a stale price.
            slack_days=0,
        )
        log.info("Bloomberg usage: %s", bbg.stats.summary())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true", help="skip the Bloomberg pull")
    ap.add_argument("--asof", default=None, help="override the valuation date (YYYY-MM-DD)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    positions, cash = L.current_state()
    if positions.empty and not L.is_initialised():
        log.error("No portfolio yet. Run the Friday job first: "
                  "python -m StockPicker.scripts.run_friday")
        return 1

    held = sorted(set(positions["security"])) if not positions.empty else []
    need = sorted(set(held) | {BENCHMARK_TICKER})
    log.info("Revaluing %s holdings (+ benchmark).", len(held))

    # ---- 1. prices -------------------------------------------------------
    if not args.no_refresh:
        try:
            refresh_holdings_prices(need)
        except Exception as exc:  # noqa: BLE001
            log.error("Bloomberg refresh FAILED: %s", exc)
            log.error("Is the Terminal running and logged in? Not marking the book "
                      "rather than recording a stale valuation.")
            return 2

    px = read_prices(need)
    if px.empty:
        log.error("No prices available for the held names.")
        return 3
    px = px.sort_values("date")
    last = px.groupby("security").tail(1)
    prices = {r.security: float(r.PX_LAST) for r in last.itertuples() if pd.notna(r.PX_LAST)}
    price_date = px["date"].max()
    asof = pd.Timestamp(args.asof) if args.asof else price_date

    unpriced = [s for s in held if s not in prices]
    if unpriced:
        log.warning("No price for %s -- valued at its last known mark.", unpriced)

    # ---- 2. mark ---------------------------------------------------------
    prev = L.read_nav_history()
    prev_nav = float(prev.sort_values("date")["nav"].iloc[-1]) if not prev.empty else None

    hist = L.mark_nav(asof, prices, benchmark_price=prices.get(BENCHMARK_TICKER),
                      benchmark_ticker=BENCHMARK_TICKER, kind="daily")
    perf = L.performance_summary()

    positions["price"] = positions["security"].map(prices)
    positions["market_value"] = positions["shares"] * positions["price"]
    positions["weight"] = positions["market_value"] / perf["nav"]
    positions["unrealised"] = positions["market_value"] - positions["cost_basis"]
    positions["unrealised_pct"] = positions["unrealised"] / positions["cost_basis"]

    # ---- 3. console ------------------------------------------------------
    chg_usd = perf.get("last_change_usd")
    print("\n" + "=" * 86)
    print(f"DAILY VALUATION -- {asof:%d-%b-%Y}   (prices as of {price_date:%d-%b-%Y})")
    print("=" * 86)
    for p in positions.sort_values("market_value", ascending=False).itertuples():
        print(f"  {p.security.replace(' US Equity',''):8s} {str(p.name)[:28]:28s} "
              f"{p.shares:>7,.0f} sh  {p.market_value:>11,.2f}  "
              f"{p.weight*100:>5.1f}%  {p.unrealised_pct*100:>+7.2f}%")
    print(f"\n  Cash {cash:>11,.2f}   NAV {perf['nav']:>12,.2f}")
    if chg_usd is not None and prev_nav is not None:
        print(f"  Change on the day  {chg_usd:>+11,.2f}  ({perf.get('last_change_pct', 0)*100:+.2f}%)")
    print(f"  P&L since inception {perf['pnl']:>+10,.2f}  ({perf['total_return']*100:+.2f}%)")
    if "bench_return" in perf:
        print(f"  Benchmark {perf['bench_return']*100:+.2f}%   excess {perf['excess_return']*100:+.2f}%")
    print(f"  Marks recorded: {perf['weeks']}")

    # ---- 4. re-render the current report ---------------------------------
    # The report belongs to the week's rebalance, so the daily job refreshes
    # that same file rather than creating a new one per day.
    picks = L.read_pending_orders()
    nav_hist = L.read_nav_history()

    # The dated report file belongs to the *week*, not the day -- otherwise a
    # daily job would leave 250 near-identical files a year. Anchor it to the
    # most recent rebalance, falling back to the last trade date.
    report_date = L.current_rebalance_date() or asof

    book = positions.rename(columns={"name": "NAME"}).copy()
    book["target_weight"] = 1.0 / max(len(book), 1)

    notes = [
        f"Daily revaluation at {asof:%d-%b-%Y}. Holdings are unchanged between Friday "
        "rebalances; this job only re-prices them.",
        "Marked at 17:00 CET, roughly 90 minutes into the US session, so these are "
        "intraday prices rather than official closes. Every mark is taken at the same "
        "point in the session, so the series is consistent with itself.",
        f"Paper portfolio opened with {L.LEDGER.starting_capital:,.0f} equally distributed. "
        "It records what the strategy would do; it places no orders.",
    ]

    html = build_report(
        book, asof=report_date, universe_size=None, notes=notes,
        portfolio=positions, nav_history=nav_hist, live_perf=perf,
        orders=picks if not picks.empty else None,
        rebalance_history=L.read_trades(), weekly_holdings=L.weekly_holdings_table(),
        valued_at=asof,
    )
    path = save_report(html, report_date)
    latest = REPORTS_DIR / "weekly_picks_latest.html"
    shutil.copyfile(path, latest)
    print(f"\nReport: {path}")
    print(f"Latest: {latest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
