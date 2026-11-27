"""Bloomberg: per-contract settlement histories for TTF, JKM, HH, plus EURUSD.

Contract by contract, never generic 1st/2nd tickers: a return on a generic
ticker across a roll is the calendar spread, not a market move.

Verified on this Terminal 2026-10-28: expired contracts need a TWO-digit year
(``TZTZ24 Comdty`` has history, ``TZTZ4`` returns nothing), and a mixed
multi-ticker ``bdh`` silently dropped the JKM column - so every ticker is
checked individually and retried alone before anything is declared missing.
"""

from __future__ import annotations

import logging

import pandas as pd

from varengine.config import get

log = logging.getLogger(__name__)

MONTH_CODES = "FGHJKMNQUVXZ"


class BloombergError(RuntimeError):
    pass


def _blp():
    try:
        from xbbg import blp
    except ImportError as exc:  # pragma: no cover - environment specific
        raise BloombergError("xbbg is not installed; run from env_local") from exc
    return blp


def contract_ticker(root: str, month: pd.Period, yellow_key: str) -> str:
    return f"{root}{MONTH_CODES[month.month - 1]}{month.year % 100:02d} {yellow_key}"


def _bdh(tickers: list[str], field: str, start: str, end: str) -> pd.DataFrame:
    frame = _blp().bdh(tickers, field, start, end)
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.index = pd.to_datetime(frame.index)
    return frame


def fetch_curve_history(curve_cfg: dict, months: list[pd.Period], start: str, end: str,
                        batch_size: int) -> pd.DataFrame:
    """Long frame [date, delivery_month, price] for every requested contract.

    Raises if any contract returns no data at all, naming them.
    """
    root, yellow, field = get(curve_cfg, "root"), get(curve_cfg, "yellow_key"), get(curve_cfg, "field")
    by_ticker = {contract_ticker(root, m, yellow): m for m in months}
    tickers = list(by_ticker)
    got: dict[str, pd.Series] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        frame = _bdh(batch, field, start, end)
        for t in batch:
            if t in frame.columns and frame[t].notna().any():
                got[t] = frame[t].dropna()
    for t in [t for t in tickers if t not in got]:
        frame = _bdh([t], field, start, end)
        if t in frame.columns and frame[t].notna().any():
            got[t] = frame[t].dropna()
    missing = [t for t in tickers if t not in got]
    if missing:
        raise BloombergError(f"{len(missing)} contracts returned no {field} between {start} and {end}: "
                             f"{missing}")
    rows = [pd.DataFrame({"date": s.index, "delivery_month": by_ticker[t].strftime("%Y-%m"),
                          "price": s.values.astype(float)}) for t, s in got.items()]
    return pd.concat(rows, ignore_index=True).sort_values(["date", "delivery_month"]).reset_index(drop=True)


def fetch_scalar_history(scalar_cfg: dict, start: str, end: str) -> pd.DataFrame:
    ticker, field = get(scalar_cfg, "ticker"), get(scalar_cfg, "field")
    frame = _bdh([ticker], field, start, end)
    if ticker not in frame.columns or frame[ticker].notna().sum() == 0:
        raise BloombergError(f"{ticker} returned no {field} between {start} and {end}")
    s = frame[ticker].dropna()
    return pd.DataFrame({"date": s.index, "price": s.values.astype(float)})


def fetch_contract_sizes(contracts: list[tuple[str, pd.Period]], curves_cfg: dict, field: str,
                         asof: pd.Timestamp) -> pd.DataFrame:
    """Exchange contract size of each (hub, delivery month): [date, hub, delivery_month, ticker, size].

    ``size`` is in the exchange's trading unit (MWh for ICE TTF, MMBtu for
    NYMEX JKM / HH). Raises if any contract returns nothing.
    """
    by_ticker = {contract_ticker(get(curves_cfg, hub, "root"), m, get(curves_cfg, hub, "yellow_key")): (hub, m)
                 for hub, m in contracts}
    frame = _blp().bdp(list(by_ticker), field)
    col = field.lower()
    sizes = {t: float(frame.loc[t, col]) for t in by_ticker
             if frame is not None and t in frame.index and pd.notna(frame.loc[t, col])}
    missing = [t for t in by_ticker if t not in sizes]
    if missing:
        raise BloombergError(f"{field} missing for {missing}")
    return pd.DataFrame([{"date": asof, "hub": hub, "delivery_month": m.strftime("%Y-%m"), "ticker": t,
                          "size": sizes[t]} for t, (hub, m) in by_ticker.items()])
