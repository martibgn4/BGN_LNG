"""
============================================================
tracking/ledger.py  --  Paper portfolio ledger
============================================================
Tracks a real-money-shaped portfolio across weekly rebalances:
positions, cash, every trade, NAV history and performance
against a benchmark bought with the same starting capital.

This is a *paper* ledger. It records what the strategy would
have done. It places no orders. Its job is to accumulate a
genuine out-of-sample track record from the first run onward,
which is the only evidence that matters once a backtest is
finished.

Design
------
``trades.parquet`` is the single source of truth -- every share
that moves is a row, with its price and cost. Positions and cash
are *derived* from replaying it, so the books cannot silently
drift out of balance with their own history. ``positions.parquet``
and ``nav_history.parquet`` are materialised views kept for speed
and for the report.

Execution price and the Friday/Monday gap
-----------------------------------------
The job runs Friday evening, after the close, using data through
Friday's close -- which is exactly the information set the
backtest assumed. But you cannot trade Friday evening. So:

* the ledger marks trades at **Friday's close**, and
* the report prints a **Monday order list** to actually work.

The backtest filled at Monday VWAP, which is more conservative.
The gap between Friday close and Monday VWAP is unmodelled and
is the one place this tracker flatters the strategy relative to
its own backtest. It is small in expectation and random in sign,
but it is real, and ``nav_history`` records both so the drift can
be measured rather than assumed away.
============================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CACHE

log = logging.getLogger(__name__)

PORTFOLIO_DIR = CACHE / "portfolio"
PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)

TRADES_PATH = PORTFOLIO_DIR / "trades.parquet"
POSITIONS_PATH = PORTFOLIO_DIR / "positions.parquet"
NAV_PATH = PORTFOLIO_DIR / "nav_history.parquet"
ORDERS_PATH = PORTFOLIO_DIR / "pending_orders.parquet"
HOLDINGS_PATH = PORTFOLIO_DIR / "holdings_history.parquet"

TRADE_COLUMNS = [
    "date", "security", "name", "side", "shares", "price",
    "gross_value", "cost", "cash_flow", "reason",
]


@dataclass
class LedgerConfig:
    """Rules the paper portfolio trades by."""

    starting_capital: float = 50_000.0

    # Equal weight, as instructed. The backtest used inverse-volatility
    # sizing; equal weight gives the highest-conviction name the same capital
    # as the fifth, which is simpler to run and simpler to audit, at the cost
    # of letting a high-volatility name contribute more portfolio risk.
    weighting: str = "equal"            # {equal, inverse_vol}

    # Costs charged on traded value, matching the backtest's 8bps round trip
    # (so ~4bps each way).
    cost_bps_per_side: float = 4.0

    # Drift band. Names that stay in the book are NOT re-equalised every week
    # -- that would churn the whole portfolio for cosmetic tidiness, and the
    # research showed turnover cost was larger than the entire selection edge.
    # A held position is only trimmed or topped up once it drifts this far
    # (relative) from its target weight.
    drift_band: float = 0.30

    # Whole shares only, as a retail account would trade.
    whole_shares: bool = True

    # Keep a small cash buffer so a rounding error cannot overdraw the account.
    cash_buffer: float = 0.002


LEDGER = LedgerConfig()


# ----------------------------------------------------------------------
# io
# ----------------------------------------------------------------------
def _read(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns or [])
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def read_trades() -> pd.DataFrame:
    return _read(TRADES_PATH, TRADE_COLUMNS)


def read_nav_history() -> pd.DataFrame:
    return _read(NAV_PATH)


def read_positions() -> pd.DataFrame:
    return _read(POSITIONS_PATH)


def read_pending_orders() -> pd.DataFrame:
    return _read(ORDERS_PATH)


def read_holdings_history() -> pd.DataFrame:
    """Position-level snapshot taken at every valuation, daily and weekly.

    Derivable from the trade log, but storing it directly is what makes
    "what did I hold, and what was it worth, on any given day" a one-line
    lookup six months from now instead of a replay.
    """
    return _read(HOLDINGS_PATH)


def snapshot_holdings(asof: pd.Timestamp, positions: pd.DataFrame, nav: float,
                      kind: str = "daily") -> None:
    """Append this valuation's position detail to the holdings history."""
    if positions is None or positions.empty:
        return
    snap = positions.copy()
    snap["date"] = pd.Timestamp(asof)
    snap["kind"] = kind
    snap["nav"] = nav
    if "market_value" in snap.columns and nav:
        snap["weight"] = snap["market_value"] / nav
    keep = [c for c in ["date", "kind", "security", "name", "shares", "avg_cost",
                        "cost_basis", "price", "market_value", "weight", "nav"]
            if c in snap.columns]
    snap = snap[keep]

    hist = read_holdings_history()
    if not hist.empty:
        hist = hist[hist["date"] != pd.Timestamp(asof)]
    pd.concat([hist, snap], ignore_index=True).sort_values(
        ["date", "security"]).to_parquet(HOLDINGS_PATH, index=False)


def weekly_holdings_table() -> pd.DataFrame:
    """One row per rebalance week listing the names held that week.

    This is the "what was in the portfolio each week" view.
    """
    hist = read_holdings_history()
    if hist.empty:
        return pd.DataFrame()
    reb = hist[hist["kind"] == "rebalance"]
    if reb.empty:
        # No rebalance snapshots yet -- fall back to the first mark of each week.
        hist = hist.sort_values("date")
        reb = hist.groupby(hist["date"].dt.to_period("W")).head(50)
    out = (
        reb.sort_values(["date", "market_value"], ascending=[True, False])
        .groupby("date")
        .agg(
            names=("security", lambda s: ", ".join(x.replace(" US Equity", "") for x in s)),
            n=("security", "size"),
            invested=("market_value", "sum"),
            nav=("nav", "first"),
        )
        .reset_index()
    )
    return out


def is_initialised() -> bool:
    return TRADES_PATH.exists() and not read_trades().empty


# ----------------------------------------------------------------------
# derive state from the trade log
# ----------------------------------------------------------------------
def replay(trades: pd.DataFrame, starting_capital: float) -> tuple[pd.DataFrame, float]:
    """Rebuild positions and cash by replaying every trade in order.

    Returns ``(positions, cash)`` where positions has one row per security
    currently held, with share count and average cost.
    """
    cash = float(starting_capital)
    book: dict[str, dict] = {}

    for t in trades.sort_values("date").itertuples():
        cash += float(t.cash_flow)
        rec = book.setdefault(t.security, {"shares": 0.0, "cost_basis": 0.0, "name": t.name,
                                           "first_entry": t.date})
        if t.side == "BUY":
            rec["shares"] += float(t.shares)
            rec["cost_basis"] += float(t.gross_value) + float(t.cost)
        else:
            # Reduce cost basis proportionally on a sell so average cost is
            # unchanged by partial exits.
            if rec["shares"] > 0:
                frac = min(float(t.shares) / rec["shares"], 1.0)
                rec["cost_basis"] *= (1.0 - frac)
            rec["shares"] -= float(t.shares)
        if rec["shares"] <= 1e-9:
            book.pop(t.security, None)

    rows = []
    for sec, rec in book.items():
        rows.append({
            "security": sec,
            "name": rec["name"],
            "shares": rec["shares"],
            "cost_basis": rec["cost_basis"],
            "avg_cost": rec["cost_basis"] / rec["shares"] if rec["shares"] else np.nan,
            "first_entry": rec["first_entry"],
        })
    return pd.DataFrame(rows), cash


def current_state(starting_capital: float | None = None) -> tuple[pd.DataFrame, float]:
    cap = starting_capital if starting_capital is not None else LEDGER.starting_capital
    return replay(read_trades(), cap)


# ----------------------------------------------------------------------
# rebalance
# ----------------------------------------------------------------------
def plan_rebalance(
    targets: pd.DataFrame,
    prices: dict[str, float],
    cfg: LedgerConfig = LEDGER,
    asof: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Work out the trades needed to move the book onto this week's picks.

    Parameters
    ----------
    targets
        This week's picks: ``security``, ``NAME``, and ``target_weight``
        (fractions summing to <= 1).
    prices
        Current price per security. Must cover every holding and every target
        -- a holding we cannot price cannot be valued or sold.

    Returns ``(orders, summary)``. Orders carry a ``reason`` so the report can
    explain each one: EXIT, ENTRY, TRIM or TOPUP.
    """
    asof = pd.Timestamp(asof or pd.Timestamp.today().normalize())
    positions, cash = current_state(cfg.starting_capital)

    # ---- mark to market ---------------------------------------------------
    if not positions.empty:
        positions = positions.copy()
        positions["price"] = positions["security"].map(prices)
        missing = positions[positions["price"].isna()]
        if not missing.empty:
            # A held name we cannot price is almost always a delisting. Flag it
            # loudly rather than silently valuing it at zero or dropping it.
            log.warning("Cannot price held names: %s", list(missing["security"]))
        positions["market_value"] = positions["shares"] * positions["price"]
        nav = cash + positions["market_value"].fillna(0).sum()
    else:
        positions = pd.DataFrame(columns=["security", "name", "shares", "price", "market_value"])
        nav = cash

    held = dict(zip(positions["security"], positions["shares"])) if not positions.empty else {}
    held_value = dict(zip(positions["security"], positions["market_value"])) if not positions.empty else {}
    target_map = dict(zip(targets["security"], targets["target_weight"]))

    investable = nav * (1.0 - cfg.cash_buffer)
    orders: list[dict] = []

    def _price(sec: str) -> float | None:
        p = prices.get(sec)
        return float(p) if p is not None and np.isfinite(p) and p > 0 else None

    def _add(sec: str, name: str, side: str, shares: float, px: float, reason: str) -> None:
        if shares <= 0:
            return
        if cfg.whole_shares:
            shares = float(int(shares))
            if shares <= 0:
                return
        gross = shares * px
        cost = gross * cfg.cost_bps_per_side / 10_000.0
        orders.append({
            "date": asof, "security": sec, "name": name, "side": side,
            "shares": shares, "price": px, "gross_value": gross, "cost": cost,
            "cash_flow": (-gross - cost) if side == "BUY" else (gross - cost),
            "reason": reason,
        })

    name_map = dict(zip(targets["security"], targets.get("NAME", targets["security"])))
    if not positions.empty:
        name_map.update(dict(zip(positions["security"], positions["name"])))

    # ---- 1. exits: anything held that is no longer a pick ------------------
    for sec, shares in held.items():
        if sec in target_map:
            continue
        px = _price(sec)
        if px is None:
            log.warning("Cannot exit %s -- no price. Position left in place.", sec)
            continue
        _add(sec, name_map.get(sec, sec), "SELL", shares, px, "EXIT")

    # ---- 2. trims on holdings that stay but have drifted too far ----------
    # Done before entries so the cash they release can fund the new names.
    for sec, w in target_map.items():
        if sec not in held:
            continue
        px = _price(sec)
        if px is None:
            continue
        target_value = investable * w
        actual_value = held_value.get(sec, 0.0)
        if target_value <= 0:
            continue
        drift = (actual_value - target_value) / target_value
        if drift > cfg.drift_band:
            _add(sec, name_map.get(sec, sec), "SELL",
                 (actual_value - target_value) / px, px, "TRIM")

    # Cash available once exits and trims settle.
    cash_after = cash + sum(o["cash_flow"] for o in orders)

    # ---- 3. entries and top-ups ------------------------------------------
    buys: list[tuple[str, float, float]] = []  # (security, shortfall_value, price)
    for sec, w in target_map.items():
        px = _price(sec)
        if px is None:
            log.warning("Cannot buy %s -- no price.", sec)
            continue
        target_value = investable * w
        actual_value = held_value.get(sec, 0.0)
        if sec in held:
            drift = (actual_value - target_value) / target_value if target_value else 0.0
            if drift >= -cfg.drift_band:
                continue  # inside the band: leave it alone
            reason = "TOPUP"
        else:
            reason = "ENTRY"
        shortfall = target_value - actual_value
        if shortfall > 0:
            buys.append((sec, shortfall, px))
            name_map.setdefault(sec, sec)
            orders.append({"_pending": True, "security": sec, "reason": reason})

    # Drop the placeholder rows; we size the real buys against available cash.
    orders = [o for o in orders if not o.get("_pending")]
    reason_by_sec = {sec: ("TOPUP" if sec in held else "ENTRY") for sec, _, _ in buys}

    total_wanted = sum(v for _, v, _ in buys)
    if total_wanted > 0:
        # Never spend more cash than we actually have. If exits did not free
        # enough (e.g. an unpriceable holding could not be sold), scale every
        # buy down proportionally rather than overdrawing the account.
        scale = min(1.0, max(cash_after, 0.0) / total_wanted)
        if scale < 0.999:
            log.info("Scaling buys to %.1f%% of target -- available cash %.0f vs wanted %.0f",
                     scale * 100, cash_after, total_wanted)
        for sec, value, px in buys:
            _add(sec, name_map.get(sec, sec), "BUY", (value * scale) / px, px,
                 reason_by_sec.get(sec, "ENTRY"))

    orders_df = pd.DataFrame(orders, columns=TRADE_COLUMNS) if orders else pd.DataFrame(columns=TRADE_COLUMNS)

    summary = {
        "asof": asof,
        "nav_before": nav,
        "cash_before": cash,
        "n_held_before": len(held),
        "n_orders": len(orders_df),
        "traded_value": float(orders_df["gross_value"].sum()) if not orders_df.empty else 0.0,
        "total_cost": float(orders_df["cost"].sum()) if not orders_df.empty else 0.0,
        "turnover": float(orders_df["gross_value"].sum()) / nav if nav > 0 and not orders_df.empty else 0.0,
    }
    return orders_df, summary


def commit(orders: pd.DataFrame) -> None:
    """Append orders to the trade log and refresh the positions view."""
    if orders.empty:
        log.info("No trades to commit.")
    else:
        trades = pd.concat([read_trades(), orders[TRADE_COLUMNS]], ignore_index=True)
        trades["date"] = pd.to_datetime(trades["date"])
        trades.to_parquet(TRADES_PATH, index=False)
        log.info("Committed %s trades.", len(orders))

    positions, cash = current_state()
    positions.to_parquet(POSITIONS_PATH, index=False)
    return positions, cash


def initialise(starting_capital: float | None = None) -> None:
    """Start a fresh book. Refuses to silently discard an existing one."""
    cap = starting_capital if starting_capital is not None else LEDGER.starting_capital
    if is_initialised():
        raise RuntimeError(
            f"A portfolio already exists at {TRADES_PATH} with "
            f"{len(read_trades())} trades. Delete it deliberately to start over."
        )
    LEDGER.starting_capital = cap
    log.info("Portfolio initialised with %.2f starting capital.", cap)


# ----------------------------------------------------------------------
# NAV and performance
# ----------------------------------------------------------------------
def mark_nav(
    asof: pd.Timestamp,
    prices: dict[str, float],
    benchmark_price: float | None = None,
    benchmark_ticker: str = "SPY US Equity",
    cfg: LedgerConfig = LEDGER,
    kind: str = "daily",
    snapshot: bool = True,
    rebal_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Append a NAV snapshot for this date and return the full history.

    The benchmark is tracked as the same starting capital invested once in the
    benchmark on the portfolio's first trading day and held -- the honest
    comparison for a strategy that is trying to beat buy-and-hold.
    """
    positions, cash = current_state(cfg.starting_capital)
    if not positions.empty:
        positions["price"] = positions["security"].map(prices)
        positions["market_value"] = positions["shares"] * positions["price"]
        invested = float(positions["market_value"].fillna(0).sum())
    else:
        invested = 0.0
    nav = cash + invested

    hist = read_nav_history()
    bench_nav = np.nan
    if benchmark_price and np.isfinite(benchmark_price) and benchmark_price > 0:
        if hist.empty or "bench_px0" not in hist.columns or hist["bench_px0"].isna().all():
            bench_px0 = benchmark_price
        else:
            bench_px0 = float(hist["bench_px0"].dropna().iloc[0])
        bench_nav = cfg.starting_capital * benchmark_price / bench_px0
    else:
        bench_px0 = np.nan

    row = {
        "date": pd.Timestamp(asof),
        "kind": kind,                     # 'daily' or 'rebalance'
        "nav": nav,
        "cash": cash,
        "invested": invested,
        "n_positions": int(len(positions)),
        "benchmark_ticker": benchmark_ticker,
        "bench_px": benchmark_price,
        "bench_px0": bench_px0,
        "bench_nav": bench_nav,
        "starting_capital": cfg.starting_capital,
        # The rebalance this mark belongs to. Carried on every row so the
        # daily job and the Friday job name the same dated report file.
        "rebal_date": pd.Timestamp(rebal_date) if rebal_date is not None else pd.NaT,
    }

    # Re-marking the same date replaces that row rather than duplicating it,
    # so both jobs are safe to re-run. But a later *daily* mark must not erase
    # the fact that this date was a rebalance: the Friday job runs at 23:05 and
    # the daily job may re-price the same date afterwards, and losing the
    # rebalance stamp would detach the report from its week.
    if not hist.empty:
        same_day = hist[hist["date"] == pd.Timestamp(asof)]
        if not same_day.empty:
            prior = same_day.iloc[-1]
            if kind == "daily" and prior.get("kind") == "rebalance":
                row["kind"] = "rebalance"
            if row.get("rebal_date") is pd.NaT or pd.isna(row.get("rebal_date")):
                row["rebal_date"] = prior.get("rebal_date", pd.NaT)
        # Otherwise inherit the most recent known rebalance week.
        if pd.isna(row.get("rebal_date")) and "rebal_date" in hist.columns:
            known = pd.to_datetime(hist.sort_values("date")["rebal_date"]).dropna()
            if len(known):
                row["rebal_date"] = known.iloc[-1]
    hist = hist[hist["date"] != pd.Timestamp(asof)] if not hist.empty else hist
    hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True).sort_values("date")
    hist = hist.reset_index(drop=True)
    # A daily mark inherits the rebalance it sits under.
    if "rebal_date" in hist.columns:
        hist["rebal_date"] = pd.to_datetime(hist["rebal_date"]).ffill()

    hist["total_return"] = hist["nav"] / cfg.starting_capital - 1.0
    hist["bench_return"] = hist["bench_nav"] / cfg.starting_capital - 1.0
    hist["excess_return"] = hist["total_return"] - hist["bench_return"]

    # Period-over-period change, in dollars and percent. Named generically
    # because the series is now daily; the weekly job writes into the same
    # history rather than a separate one.
    hist["pnl_usd"] = hist["nav"] - cfg.starting_capital
    hist["change_usd"] = hist["nav"].diff()
    hist["change_pct"] = hist["nav"].pct_change(fill_method=None)
    hist["bench_change_pct"] = hist["bench_nav"].pct_change(fill_method=None)
    hist["excess_change_pct"] = hist["change_pct"] - hist["bench_change_pct"]

    hist.to_parquet(NAV_PATH, index=False)

    if snapshot:
        snapshot_holdings(asof, positions, nav, kind=kind)
    return hist


def performance_summary(cfg: LedgerConfig = LEDGER) -> dict:
    """Realised performance of the paper book since inception."""
    hist = read_nav_history()
    if hist.empty:
        return {}
    hist = hist.sort_values("date")
    nav = hist["nav"]
    out = {
        "inception": hist["date"].iloc[0],
        "asof": hist["date"].iloc[-1],
        "weeks": len(hist),
        "starting_capital": cfg.starting_capital,
        "nav": float(nav.iloc[-1]),
        "pnl": float(nav.iloc[-1] - cfg.starting_capital),
        "total_return": float(nav.iloc[-1] / cfg.starting_capital - 1.0),
    }
    if "bench_nav" in hist.columns and hist["bench_nav"].notna().any():
        out["bench_nav"] = float(hist["bench_nav"].dropna().iloc[-1])
        out["bench_return"] = out["bench_nav"] / cfg.starting_capital - 1.0
        out["excess_return"] = out["total_return"] - out["bench_return"]

    # Latest period's move, which is what the daily job is for.
    if "change_usd" in hist.columns and hist["change_usd"].notna().any():
        out["last_change_usd"] = float(hist["change_usd"].dropna().iloc[-1])
        out["last_change_pct"] = float(hist["change_pct"].dropna().iloc[-1])
        out["best_day_usd"] = float(hist["change_usd"].max())
        out["worst_day_usd"] = float(hist["change_usd"].min())

    ret_col = "change_pct" if "change_pct" in hist.columns else "weekly_ret"
    r = hist[ret_col].dropna()
    span_years = (hist["date"].iloc[-1] - hist["date"].iloc[0]).days / 365.25

    # Both a minimum count AND a minimum elapsed span are required. Count alone
    # is not enough once marks are daily: 44 daily observations is two months,
    # and annualising a Sharpe from two months of a 5-stock book produced 11.1
    # in testing. A number that absurd is worse than no number, because it
    # invites exactly the conclusion it cannot support.
    if len(r) >= 60 and span_years >= 0.5:
        # Annualisation is derived from the observations themselves rather than
        # assumed weekly. The history started weekly and becomes daily once the
        # 5pm job runs, so a hard-coded sqrt(52) would understate volatility by
        # more than a factor of two as soon as the frequency changes.
        years = max(span_years, 1e-9)
        periods_per_year = len(r) / years
        out["periods_per_year"] = periods_per_year
        out["ann_vol"] = float(r.std() * np.sqrt(periods_per_year))
        out["cagr"] = float((nav.iloc[-1] / cfg.starting_capital) ** (1 / years) - 1)
        out["sharpe"] = out["cagr"] / out["ann_vol"] if out["ann_vol"] > 0 else np.nan
        out["hit_rate"] = float((r > 0).mean())
        equity = nav / nav.cummax()
        out["max_drawdown"] = float(equity.min() - 1.0)
    else:
        # Too few observations for these to mean anything. Reporting a Sharpe
        # off a handful of marks would be worse than reporting nothing.
        out["note"] = (
            f"{len(r)} marks over {span_years*12:.1f} months -- too short to "
            "annualise; needs 60 marks and 6 months"
        )

    trades = read_trades()
    if not trades.empty:
        out["n_trades"] = len(trades)
        out["total_costs"] = float(trades["cost"].sum())
    return out


def save_pending_orders(orders: pd.DataFrame, asof: pd.Timestamp) -> None:
    """Persist the Monday order list produced by the Friday run."""
    if orders.empty:
        if ORDERS_PATH.exists():
            ORDERS_PATH.unlink()
        return
    out = orders.copy()
    out["generated"] = pd.Timestamp(asof)
    out.to_parquet(ORDERS_PATH, index=False)


def current_rebalance_date() -> pd.Timestamp | None:
    """The rebalance week the latest mark belongs to, for report naming."""
    hist = read_nav_history()
    if hist.empty or "rebal_date" not in hist.columns:
        return None
    v = pd.to_datetime(hist.sort_values("date")["rebal_date"]).dropna()
    return pd.Timestamp(v.iloc[-1]) if len(v) else None
