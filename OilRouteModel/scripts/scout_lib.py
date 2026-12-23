"""Shared helpers for the oil scout. One Bloomberg request at a time."""
from __future__ import annotations
import time
from pathlib import Path
import pandas as pd
from xbbg import blp

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "OilRouteModel" / "data_cache"
START = "2010-01-01"


def _flat(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Return the single value column of a bdh result for one ticker, whatever xbbg's shape."""
    if df is None or len(df) == 0:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        sub = df.xs(ticker, axis=1, level=0, drop_level=True) if ticker in df.columns.get_level_values(0) else df
        s = sub.iloc[:, 0]
    elif "ticker" in df.columns:
        sub = df[df["ticker"] == ticker]
        s = sub.set_index("date")["value"] if "date" in sub.columns else sub.iloc[:, -1]
    else:
        s = df.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def name_of(ticker: str) -> tuple[str, str]:
    """NAME and last PX_LAST, or ('', '') when not entitled or wrong."""
    try:
        d = blp.bdp([ticker], ["NAME", "PX_LAST"])
        if len(d) == 0:
            return "", ""
        row = d.iloc[0]
        return str(row.get("name", "")), str(row.get("px_last", ""))
    except Exception as e:
        return f"ERROR {e}", ""


def history(ticker: str, field: str = "PX_LAST", start: str = START, end: str | None = None) -> pd.Series:
    """Daily history of one field for one ticker. Empty series if nothing returned."""
    kw = dict(start_date=start)
    if end:
        kw["end_date"] = end
    d = blp.bdh([ticker], [field], **kw)
    return _flat(d, ticker)


def summary_row(key: str, ticker: str, field: str, role: str, family: str, unit: str,
                frequency: str, notes: str = "", start: str = START) -> dict:
    name, last = name_of(ticker)
    try:
        s = history(ticker, field, start=start)
    except Exception as e:
        s = pd.Series(dtype=float)
        notes = (notes + f" bdh error: {e}").strip()
    n = int(s.size)
    return dict(key=key, ticker=ticker, field=field, description=name, unit=unit, frequency=frequency,
                first_date=s.index.min().date().isoformat() if n else "",
                last_date=s.index.max().date().isoformat() if n else "",
                n_obs=n, entitled=("yes" if n else ("no" if not name else "empty")),
                role=role, family=family, notes=notes, last_px_bdp=last), s


def search(query: str, max_results: int = 80) -> pd.DataFrame:
    """Instrument search (//blp/instruments) via the power_stack helper."""
    import sys
    sys.path.insert(0, str(REPO / "PowerFundamentalsModels" / "power_stack" / "src"))
    from bbg_search import instrument_search
    return instrument_search(query, max_results=max_results)
