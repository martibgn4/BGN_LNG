"""Pull daily settles of near-ATM HH weekly options (European, Friday expiry). Live Bloomberg.

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_weekly_options.py [start] [end] [root]

Bloomberg conventions (found 2026-10-22):
  * The LNS root ("Nat Gas, Weekly Options European", e.g. LNSX26 Comdty) is the
    chain object. Its options trade as
        GKW<M><YY><C|P><week> <strike> Comdty      e.g. GKWV26C4 3 Comdty
    i.e. the n-th Friday of month M/YY, two-digit year, also for expired series.
  * Related families: NGW... (American weekly), HSI... (Monday weekly financial).
    Pass the root (GKW / NGW / HSI) as the third argument.
  * OPT_UNDL_TICKER returns the LNS chain object (e.g. LNSX26 Comdty), whose
    PX_SETTLE equals the NG future's (NGX26) exactly (checked 2026-10-22, 14 months);
    the NG ticker is stored in `ng_future`. OPT_EXPIRE_DT gives the expiry.
  * ATM strike: the underlying settle rounded to 0.05.

Output: data_cache/options/weekly_<root>_daily.parquet (one row per date x rank,
rank 1 = nearest expiry after the date), the option histories, and
output/options_weekly_<root>.xlsx.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xbbg import blp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_options import bdh, strike_str  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MC = "FGHJKMNQUVXZ"
STEP = 0.05


def series_ticker(root: str, m: pd.Period, week: int, cp: str, k: float) -> str:
    return f"{root}{MC[m.month - 1]}{m.year % 100:02d}{cp}{week} {strike_str(k)} Comdty"


def discover_series(root: str, months: list[pd.Period]) -> pd.DataFrame:
    """Expiry and underlying of every (month, week) series that exists."""
    rows = []
    for m in months:
        for w in range(1, 6):
            found = None
            for k in (3.0, 3.5, 4.0, 2.5, 4.5, 5.0, 2.0, 6.0):
                t = series_ticker(root, m, w, "C", k)
                d = blp.bdp(t, ["OPT_EXPIRE_DT", "OPT_UNDL_TICKER"])
                if not d.empty and "opt_expire_dt" in d and pd.notna(d.iloc[0].get("opt_expire_dt")):
                    found = (pd.Timestamp(d.iloc[0]["opt_expire_dt"]), d.iloc[0]["opt_undl_ticker"])
                    break
            if found:
                undl = found[1] if found[1].endswith("Comdty") else f"{found[1]} Comdty"
                rows.append({"month": str(m), "week": w, "expiry": found[0], "underlying": undl})
    return pd.DataFrame(rows).sort_values("expiry").reset_index(drop=True)


def main():
    start = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2025-10-01")
    end = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.today().normalize())
    root = sys.argv[3] if len(sys.argv) > 3 else "GKW"
    out_dir = ROOT / "data_cache" / "options"
    out_dir.mkdir(parents=True, exist_ok=True)
    months = list(pd.period_range(start.to_period("M"), (end + pd.Timedelta(days=45)).to_period("M"), freq="M"))
    ser = discover_series(root, months)
    print(f"{root}: {len(ser)} weekly series, expiries {ser.expiry.min().date()} -> {ser.expiry.max().date()}", flush=True)
    und = sorted(ser.underlying.unique())
    fut = bdh(und, ["PX_SETTLE"], start - pd.Timedelta(days=10), end).pivot(index="date", columns="ticker",
                                                                             values="px_settle")
    days = fut.index[(fut.index >= start) & (fut.index <= end)]
    rows = []
    for d in days:
        ahead = ser[ser.expiry > d]
        for rank, s in enumerate(ahead.head(2).itertuples(), start=1):
            F = fut.at[d, s.underlying] if s.underlying in fut.columns else np.nan
            if not np.isfinite(F):
                continue
            K = round(round(F / STEP) * STEP, 2)
            m = pd.Period(s.month, "M")
            rows.append({"date": d, "root": root, "rank": rank, "series": f"{root}{s.month}w{s.week}",
                         "month": s.month, "week": s.week, "expiry": s.expiry, "future": s.underlying,
                         "fut_settle": F, "strike": K,
                         "call_ticker": series_ticker(root, m, s.week, "C", K),
                         "put_ticker": series_ticker(root, m, s.week, "P", K)})
    grid = pd.DataFrame(rows)
    tick = sorted(set(grid.call_ticker) | set(grid.put_ticker))
    opt = bdh(tick, ["PX_SETTLE", "PX_VOLUME", "OPEN_INT"], start - pd.Timedelta(days=40), end)
    print(f"{root}: {len(tick)} option tickers, {opt.ticker.nunique()} returned data", flush=True)
    o = opt.set_index(["date", "ticker"])
    for tag in ("call", "put"):
        idx = pd.MultiIndex.from_arrays([grid.date, grid[f"{tag}_ticker"]])
        grid[tag] = o["px_settle"].reindex(idx).to_numpy()
        grid[f"{tag}_volume"] = o["px_volume"].reindex(idx).to_numpy() if "px_volume" in o else np.nan
        grid[f"{tag}_oi"] = o["open_int"].reindex(idx).to_numpy() if "open_int" in o else np.nan
    grid["straddle"] = grid.call + grid.put
    grid["market"] = "HH_weekly"
    grid["ng_future"] = grid.future.str.replace("LNS", "NG", n=1)
    grid.to_parquet(out_dir / f"weekly_{root}_daily.parquet", index=False)
    opt.to_parquet(out_dir / f"weekly_{root}_option_histories.parquet")
    fut.reset_index().to_parquet(out_dir / f"weekly_{root}_futures.parquet")
    ser.to_csv(out_dir / f"weekly_{root}_series.csv", index=False)
    (ROOT / "output").mkdir(exist_ok=True)
    with pd.ExcelWriter(ROOT / "output" / f"options_weekly_{root}.xlsx") as xw:
        grid.to_excel(xw, sheet_name="daily_atm", index=False)
        ser.to_excel(xw, sheet_name="series", index=False)
    cov = grid.groupby("rank").agg(days=("date", "nunique"), call_ok=("call", lambda s: s.notna().mean()),
                                   put_ok=("put", lambda s: s.notna().mean()),
                                   med_bdays=("expiry", lambda s: np.median(
                                       [np.busday_count(a.date(), b.date()) for a, b in zip(grid.loc[s.index, "date"], s)])),
                                   med_vol=("call_volume", "median"), med_oi=("call_oi", "median"))
    print(cov.round(3).to_string())


if __name__ == "__main__":
    main()
