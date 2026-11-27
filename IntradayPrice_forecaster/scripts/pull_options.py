"""Pull daily settlement prices of the near-ATM call and put, for the front two
option months of HH (NG), Brent (CO) and TTF (FJS). Live Bloomberg pull.

Run with the shared research env, which has xbbg/blpapi:
    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_options.py [start] [end]

Conventions (verified on this terminal 2026-10-22):
  * Futures:  <root><M><YY> Comdty   (two-digit year; TTF futures on the FJS root
              settle to the same number as TZT)
  * Options:  <root><M><Y><C|P> <strike> Comdty   (one-digit year, also for
              expired options; strike written without trailing zeros)
  * ATM strike: the futures settle rounded to the strike step. The step is 1 for
    TTF and Brent (the user's choice), and 0.05 for HH, where 1.0 would be
    15-30% away from the money at $3 gas.
  * Front option = the first option month whose expiry is after the date;
    second = the next one.

Output (git-ignored): data_cache/options/options_daily.parquet, one row per
date x root x rank, and output/options_daily.xlsx, one sheet per market.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xbbg import blp

ROOT = Path(__file__).resolve().parents[1]
MC = "FGHJKMNQUVXZ"
MARKETS = {
    # name: (option/futures root, strike step, first and last option month)
    "HH": ("NG", 0.05, "2025-11", "2027-03"),
    "Brent": ("CO", 1.0, "2026-01", "2027-05"),
    "TTF": ("FJS", 1.0, "2025-11", "2027-03"),
}


def fut_ticker(root: str, m: pd.Period) -> str:
    return f"{root}{MC[m.month - 1]}{m.year % 100:02d} Comdty"


def strike_str(k: float) -> str:
    return f"{k:.2f}".rstrip("0").rstrip(".")


def opt_ticker(root: str, m: pd.Period, cp: str, k: float) -> str:
    return f"{root}{MC[m.month - 1]}{m.year % 10}{cp} {strike_str(k)} Comdty"


def bdh(tickers: list[str], fields: list[str], start, end, chunk: int = 100) -> pd.DataFrame:
    """Long frame: date, ticker, field columns."""
    out = []
    for i in range(0, len(tickers), chunk):
        d = blp.bdh(tickers[i:i + chunk], fields, start_date=str(start), end_date=str(end))
        if d is None or d.empty:
            continue
        d = d.stack(level=0, future_stack=True).reset_index()
        d.columns = ["date", "ticker", *[c.lower() for c in d.columns[2:]]]
        out.append(d)
    if not out:
        return pd.DataFrame(columns=["date", "ticker", *[f.lower() for f in fields]])
    df = pd.concat(out, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def pull_market(name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    root, step, m0, m1 = MARKETS[name]
    months = list(pd.period_range(m0, m1, freq="M"))
    # 1. futures settles for every option month's underlying
    ft = {m: fut_ticker(root, m) for m in months}
    fut = bdh(list(ft.values()), ["PX_SETTLE"], start - pd.Timedelta(days=10), end)
    fut = fut.pivot(index="date", columns="ticker", values="px_settle")
    # 2. option expiry per month, from a near-the-money option
    expiry = {}
    for m in months:
        f = fut.get(ft[m])
        if f is None or f.dropna().empty:
            continue
        k = round(f.dropna().iloc[-1] / step) * step
        for dk in (0, step, -step, 2 * step, -2 * step):
            t = opt_ticker(root, m, "C", k + dk)
            e = blp.bdp(t, "OPT_EXPIRE_DT")
            if not e.empty and pd.notna(e.iloc[0, 0]):
                expiry[m] = pd.Timestamp(e.iloc[0, 0])
                break
    print(f"{name}: expiries", {str(m): str(e.date()) for m, e in expiry.items()}, flush=True)
    # 3. per date: front and second month, ATM strike from that month's futures settle
    days = fut.index[(fut.index >= start) & (fut.index <= end)]
    rows = []
    live = sorted(expiry)
    for d in days:
        ahead = [m for m in live if expiry[m] > d]
        for rank, m in enumerate(ahead[:2], start=1):
            F = fut.at[d, ft[m]] if ft[m] in fut.columns else np.nan
            if not np.isfinite(F):
                continue
            K = round(round(F / step) * step, 2)
            rows.append({"date": d, "market": name, "root": root, "rank": rank, "opt_month": str(m),
                         "expiry": expiry[m], "future": ft[m], "fut_settle": F, "strike": K})
    grid = pd.DataFrame(rows)
    # 4. option settles for every (month, strike) ever needed, whole life to expiry
    need = grid[["opt_month", "strike"]].drop_duplicates()
    tick = {}
    for om, k in need.itertuples(index=False):
        m = pd.Period(om, "M")
        for cp in "CP":
            tick[(om, k, cp)] = opt_ticker(root, m, cp, k)
    opt = bdh(list(tick.values()), ["PX_SETTLE", "PX_VOLUME", "OPEN_INT"], start - pd.Timedelta(days=10), end)
    print(f"{name}: {len(tick)} option tickers, {opt.ticker.nunique()} returned data", flush=True)
    o = opt.set_index(["date", "ticker"])
    for cp, tag in (("C", "call"), ("P", "put")):
        keys = [tick[(om, k, cp)] for om, k in zip(grid.opt_month, grid.strike)]
        grid[f"{tag}_ticker"] = keys
        idx = pd.MultiIndex.from_arrays([grid.date, keys])
        for fld in ("px_settle", "px_volume", "open_int"):
            col = {"px_settle": tag, "px_volume": f"{tag}_volume", "open_int": f"{tag}_oi"}[fld]
            grid[col] = o[fld].reindex(idx).to_numpy() if fld in o else np.nan
    grid["straddle"] = grid.call + grid.put
    # keep the full option histories too (needed for holding-period P&L)
    opt.to_parquet(ROOT / "data_cache" / "options" / f"option_histories_{name}.parquet")
    fut.reset_index().to_parquet(ROOT / "data_cache" / "options" / f"futures_settles_{name}.parquet")
    return grid


def main():
    start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2025-10-01")
    end = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.today().normalize())
    (ROOT / "data_cache" / "options").mkdir(parents=True, exist_ok=True)
    frames = [pull_market(n, start, end) for n in MARKETS]
    df = pd.concat(frames, ignore_index=True).sort_values(["market", "date", "rank"])
    df.to_parquet(ROOT / "data_cache" / "options" / "options_daily.parquet", index=False)
    (ROOT / "output").mkdir(exist_ok=True)
    with pd.ExcelWriter(ROOT / "output" / "options_daily.xlsx") as xw:
        for n, g in df.groupby("market"):
            g.to_excel(xw, sheet_name=n, index=False)
    cov = df.groupby(["market", "rank"]).agg(days=("date", "nunique"), call_ok=("call", lambda s: s.notna().mean()),
                                            put_ok=("put", lambda s: s.notna().mean()))
    print(cov.round(3).to_string())


if __name__ == "__main__":
    main()
