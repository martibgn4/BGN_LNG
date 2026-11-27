"""Friday evening job: pick next week's five names and update the paper book.

    python -m StockPicker.scripts.run_friday                 # full run
    python -m StockPicker.scripts.run_friday --no-refresh    # use cached data
    python -m StockPicker.scripts.run_friday --dry-run       # plan, do not commit

Timing. The job runs after Friday's close, so it scores on data through that
close -- exactly the information set the backtest assumed before a Monday
rebalance. It marks the book at Friday's close and prints a Monday order list
to actually work. See tracking/ledger.py for why that gap is recorded rather
than hidden.

On the first run the book is opened with the configured starting capital,
equally distributed across the five picks.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys

import pandas as pd

from ..backtest.engine import benchmark_returns, run_backtest
from ..backtest.metrics import summary
from ..bbg.session import BloombergSession
from ..bbg.universe import all_securities, build_membership, fetch_metadata
from ..config import (
    BENCHMARK_TICKER,
    CACHE,
    ESTIMATES_DIR,
    ESTIMATE_FIELDS,
    ESTIMATE_OVERRIDES,
    FUNDA_DIR,
    HISTORY_START,
    INDEX_TICKER,
    MODEL,
    OPTIONS_DIR,
    OPTIONS_FIELDS,
    PRICES_DIR,
    PRICE_FIELDS,
    REPORTS_DIR,
    SECTOR_COL,
    SLOW_FIELDS,
    STRATEGY,
)
from ..data.panel import apply_filters, build_panel
from ..data.store import fetch_series, read_prices
from ..features.crosssec import standardize_panel
from ..features.registry import all_features
from ..model.combine import build_family_scores, ic_weighted_score, rolling_ic_weights
from ..model.portfolio import select_names
from ..report.weekly import build_report, save_report
from ..tracking import ledger as L

PANEL_PATH = CACHE / "panel.parquet"
log = logging.getLogger("friday")


def refresh_data() -> None:
    """Top every cache up to today. Incremental -- only the gap is fetched."""
    end = pd.Timestamp.today().normalize()
    with BloombergSession(timeout_ms=60_000) as bbg:
        membership = build_membership(bbg, start=HISTORY_START)
        secs = all_securities(membership)
        fetch_metadata(bbg, secs)
        fetch_series(bbg, [BENCHMARK_TICKER, INDEX_TICKER], PRICE_FIELDS,
                     HISTORY_START, end, PRICES_DIR, kind="price")
        fetch_series(bbg, secs, PRICE_FIELDS, HISTORY_START, end,
                     PRICES_DIR, kind="price", batch_size=25)
        fetch_series(bbg, secs, SLOW_FIELDS, HISTORY_START, end, FUNDA_DIR,
                     kind="funda", periodicity="WEEKLY", batch_size=15,
                     scale_market_cap=False)
        fetch_series(bbg, secs, ESTIMATE_FIELDS, HISTORY_START, end, ESTIMATES_DIR,
                     kind="estimates", periodicity="WEEKLY", batch_size=20,
                     scale_market_cap=False, overrides=ESTIMATE_OVERRIDES)
        fetch_series(bbg, secs, OPTIONS_FIELDS, "2014-01-01", end, OPTIONS_DIR,
                     kind="options", periodicity="WEEKLY", batch_size=15,
                     scale_market_cap=False)
        log.info("Bloomberg usage: %s", bbg.stats.summary())


def latest_prices(securities: list[str]) -> tuple[dict[str, float], pd.Timestamp]:
    """Most recent close for each security, plus the date it came from.

    Reads the price cache directly rather than the panel, because a holding
    that has just left the index still needs a price to be sold at.
    """
    px = read_prices(securities)
    if px.empty:
        return {}, pd.NaT
    px = px.sort_values("date")
    last = px.groupby("security").tail(1)
    prices = {
        r.security: float(r.PX_LAST)
        for r in last.itertuples()
        if pd.notna(r.PX_LAST)
    }
    return prices, px["date"].max()


def score_panel(rebuild: bool = False) -> pd.DataFrame:
    """Build or load the panel and attach this week's composite score."""
    if PANEL_PATH.exists() and not rebuild:
        panel = pd.read_parquet(PANEL_PATH)
        panel["date"] = pd.to_datetime(panel["date"])
    else:
        panel = build_panel()
        panel.to_parquet(PANEL_PATH, index=False)

    panel = apply_filters(panel)
    feats = [f for f in all_features() if f in panel.columns]
    panel = standardize_panel(
        panel, feats,
        sector_col=SECTOR_COL if MODEL.neutralize_sector else None,
        method="rank", winsor_pct=MODEL.winsorize_pct,
    )
    panel, fam_cols = build_family_scores(panel)
    weights = rolling_ic_weights(panel, fam_cols, halflife=MODEL.ic_halflife_weeks)
    panel["score"] = ic_weighted_score(panel, fam_cols, weights)
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true", help="skip the Bloomberg pull")
    ap.add_argument("--rebuild", action="store_true", help="reassemble the panel from cache")
    ap.add_argument("--dry-run", action="store_true", help="plan trades but do not commit")
    ap.add_argument("--n", type=int, default=None, help="positions (default from config)")
    ap.add_argument("--capital", type=float, default=None, help="starting capital on first run")
    ap.add_argument("--asof", default=None, help="override the as-of date (YYYY-MM-DD)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    if args.capital:
        L.LEDGER.starting_capital = args.capital
    n_pos = args.n or STRATEGY.n_positions

    # ---- 1. data ---------------------------------------------------------
    if not args.no_refresh:
        log.info("Refreshing Bloomberg cache ...")
        try:
            refresh_data()
        except Exception as exc:  # noqa: BLE001
            log.error("Bloomberg refresh FAILED: %s", exc)
            log.error("Is the Terminal running and logged in? Aborting rather than "
                      "trading on stale prices.")
            return 2
        args.rebuild = True  # new data -> the panel must be rebuilt

    # ---- 2. score --------------------------------------------------------
    panel = score_panel(rebuild=args.rebuild)
    asof = pd.Timestamp(args.asof) if args.asof else panel["date"].max()
    cs = panel[panel["date"] == asof].copy()
    scored = int(cs["score"].notna().sum())
    log.info("Cross-section %s: %s names, %s scored", asof.date(), len(cs), scored)
    if scored < 50:
        log.error("Only %s scored names -- the cache is probably stale. Aborting.", scored)
        return 3

    # ---- 3. pick ---------------------------------------------------------
    positions_before, _ = L.current_state()
    incumbents = list(positions_before["security"]) if not positions_before.empty else None

    book = select_names(cs, score_col="score", n=n_pos, incumbents=incumbents)
    if book.empty:
        log.error("Selection returned no names.")
        return 4

    # Equal weight, as instructed: each pick gets 1/n of the book.
    book = book.copy()
    if L.LEDGER.weighting == "equal":
        book["target_weight"] = 1.0 / len(book)
    else:
        vol = pd.to_numeric(book.get("vol_60"), errors="coerce")
        vol = vol.replace(0, pd.NA).fillna(vol.median())
        inv = 1.0 / vol
        book["target_weight"] = inv / inv.sum()

    # ---- 4. price everything we hold or want to hold ---------------------
    need = sorted(set(book["security"]) | set(positions_before.get("security", [])) | {BENCHMARK_TICKER})
    prices, price_date = latest_prices(need)
    log.info("Pricing as of %s (%s of %s securities priced)",
             price_date.date() if pd.notna(price_date) else "?", len(prices), len(need))

    first_run = not L.is_initialised()
    if first_run:
        L.initialise(L.LEDGER.starting_capital)
        log.info("Opening book with %.0f, equally distributed across %s names.",
                 L.LEDGER.starting_capital, len(book))

    # ---- 5. plan and commit ---------------------------------------------
    trade_date = price_date if pd.notna(price_date) else asof
    orders, plan = L.plan_rebalance(book[["security", "NAME", "target_weight"]], prices,
                                    asof=trade_date)

    print("\n" + "=" * 86)
    print(f"REBALANCE PLAN -- {asof:%d-%b-%Y}" + ("   [DRY RUN]" if args.dry_run else ""))
    print("=" * 86)
    print(f"  NAV before      {plan['nav_before']:>12,.2f}")
    print(f"  Cash before     {plan['cash_before']:>12,.2f}")
    print(f"  Orders          {plan['n_orders']:>12}")
    print(f"  Traded value    {plan['traded_value']:>12,.2f}   ({plan['turnover']*100:.1f}% of NAV)")
    print(f"  Est. cost       {plan['total_cost']:>12,.2f}")

    if not orders.empty:
        print("\n  MONDAY ORDER LIST")
        print(f"  {'Action':6s} {'Ticker':8s} {'Shares':>9s} {'Ref px':>10s} {'Value':>12s}  Why")
        for o in orders.sort_values(["side", "security"]).itertuples():
            print(f"  {o.side:6s} {o.security.replace(' US Equity',''):8s} "
                  f"{o.shares:>9,.0f} {o.price:>10,.2f} {o.gross_value:>12,.2f}  {o.reason}")
    else:
        print("\n  No trades -- the book already matches this week's picks.")

    if args.dry_run:
        print("\n  Dry run: nothing committed.")
        return 0

    L.commit(orders)
    L.save_pending_orders(orders, asof)

    # ---- 6. mark NAV -----------------------------------------------------
    # Mark at the real valuation date, not the future rebalance date, so the
    # NAV series stays a clean monotonic daily history that the 5pm job extends.
    value_date = price_date if pd.notna(price_date) else asof
    hist = L.mark_nav(value_date, prices, benchmark_price=prices.get(BENCHMARK_TICKER),
                      benchmark_ticker=BENCHMARK_TICKER, kind="rebalance",
                      rebal_date=asof)
    perf = L.performance_summary()
    positions_after, cash_after = L.current_state()
    if not positions_after.empty:
        positions_after["price"] = positions_after["security"].map(prices)
        positions_after["market_value"] = positions_after["shares"] * positions_after["price"]
        positions_after["weight"] = positions_after["market_value"] / perf["nav"]
        positions_after["unrealised"] = positions_after["market_value"] - positions_after["cost_basis"]
        positions_after["unrealised_pct"] = positions_after["unrealised"] / positions_after["cost_basis"]
        positions_after = positions_after.merge(
            book[["security", "score", SECTOR_COL]], on="security", how="left"
        )

    print("\n" + "=" * 86)
    print(f"PORTFOLIO -- {asof:%d-%b-%Y}")
    print("=" * 86)
    for p in positions_after.itertuples():
        print(f"  {p.security.replace(' US Equity',''):8s} {str(p.name)[:28]:28s} "
              f"{p.shares:>7,.0f} sh  {p.market_value:>11,.2f}  "
              f"{p.weight*100:>5.1f}%  {p.unrealised_pct*100:>+7.2f}%")
    print(f"\n  Cash {cash_after:>11,.2f}   NAV {perf['nav']:>12,.2f}   "
          f"P&L {perf['pnl']:>+11,.2f}  ({perf['total_return']*100:+.2f}%)")
    if "bench_return" in perf:
        print(f"  Benchmark ({BENCHMARK_TICKER.replace(' US Equity','')}) "
              f"{perf['bench_return']*100:+.2f}%   excess {perf['excess_return']*100:+.2f}%")
    print(f"  Weeks tracked: {perf['weeks']}   trades to date: {perf.get('n_trades', 0)}   "
          f"costs paid: {perf.get('total_costs', 0):,.2f}")

    # ---- 7. report -------------------------------------------------------
    hist_panel = panel[panel["date"] < asof].dropna(subset=["score", "fwd_ret_1w"])
    backtest_perf = None
    if hist_panel["date"].nunique() > 60:
        bt = run_backtest(hist_panel, score_col="score", n_positions=n_pos)
        backtest_perf = summary(bt["returns"]["net_ret"], benchmark=benchmark_returns(hist_panel))
        backtest_perf["cost_bps"] = STRATEGY.cost_bps

    prev_book = None
    trades_all = L.read_trades()
    if not trades_all.empty:
        prior = trades_all[trades_all["date"] < asof]
        if not prior.empty:
            prev_secs = L.replay(prior, L.LEDGER.starting_capital)[0]
            if not prev_secs.empty:
                prev_book = prev_secs.rename(columns={"name": "NAME"})
                prev_book["weight"] = float("nan")

    notes = [
        f"Paper portfolio opened with {L.LEDGER.starting_capital:,.0f} equally distributed. "
        "It records what the strategy would do; it places no orders.",
        "Scored on data through Friday's close and marked at that close. Real fills happen "
        "Monday, so there is an unmodelled Friday-close-to-Monday-open gap; the backtest "
        "filled at Monday VWAP, which is more conservative.",
        f"Held names are not re-equalised every week -- only once they drift "
        f"{L.LEDGER.drift_band*100:.0f}% from target. Turnover cost was larger than the "
        "selection edge in research, so churn is suppressed deliberately.",
        "Backtest alpha was +3.1%/yr with t = 1.01 -- directionally positive but not "
        "statistically significant. Treat the live track record, not the backtest, as evidence.",
        "A five-name book does not diversify single-stock event risk (earnings, M&A, fraud).",
    ]

    html = build_report(
        book, asof=asof, previous_book=prev_book, performance=backtest_perf,
        universe_size=len(cs), notes=notes,
        portfolio=positions_after, nav_history=hist, live_perf=perf, orders=orders,
        rebalance_history=L.read_trades(), weekly_holdings=L.weekly_holdings_table(),
        valued_at=value_date,
    )
    path = save_report(html, asof)
    shutil.copyfile(path, REPORTS_DIR / "weekly_picks_latest.html")
    print(f"\nReport: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
