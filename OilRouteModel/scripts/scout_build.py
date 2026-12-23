"""Build the oil scout cache: catalogue.csv, raw_prices.parquet (daily), raw_lowfreq.parquet (weekly/monthly).

Run from anywhere:  python OilRouteModel/scripts/scout_build.py
One Bloomberg request at a time (bdp then bdh per ticker). No filling, no transformations.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scout_lib import name_of, history, CACHE, START
from scout_spec import SPEC

CACHE.mkdir(parents=True, exist_ok=True)


def classify(idx: pd.DatetimeIndex) -> str:
    if len(idx) < 3:
        return "too few obs"
    d = np.median(np.diff(idx.values).astype("timedelta64[D]").astype(float))
    if d <= 4:
        return "daily"
    if 5 <= d <= 9:
        return "weekly"
    if 25 <= d <= 35:
        return "monthly"
    return f"irregular ({d:.0f}d median gap)"


def main() -> None:
    rows, daily, lowfreq = [], {}, {}
    for key, tkr, role, family, unit, notes in SPEC:
        name, last = name_of(tkr)
        try:
            s = history(tkr, "PX_LAST", start=START)
            err = ""
        except Exception as e:
            s, err = pd.Series(dtype=float), f"bdh error: {str(e)[:120]}"
        n = int(s.size)
        freq = classify(s.index) if n else ""
        flag = ""
        if n and freq == "daily":
            bdays = np.busday_count(s.index.min().date(), s.index.max().date()) + 1
            if n < 0.85 * bdays:
                flag = f"gaps/truncation? {n} obs vs {bdays} business days"
        ent = "yes" if n else ("no" if not name else "empty")
        rows.append(dict(
            key=key, ticker=tkr, field="PX_LAST", description=name, unit=unit,
            frequency=freq, first_date=s.index.min().date().isoformat() if n else "",
            last_date=s.index.max().date().isoformat() if n else "", n_obs=n, entitled=ent,
            role=role, family=family,
            notes="; ".join(x for x in [notes, err, flag] if x),
        ))
        print(f"{key:28s} {tkr:22s} {ent:6s} {n:6d} {rows[-1]['first_date']} {freq}", flush=True)
        if n:
            s = s[~s.index.duplicated(keep="last")]
            (daily if freq == "daily" else lowfreq)[key] = s
    cat = pd.DataFrame(rows)
    cat.to_csv(CACHE / "catalogue.csv", index=False)
    if daily:
        lo = min(s.index.min() for s in daily.values())
        hi = max(s.index.max() for s in daily.values())
        idx = pd.bdate_range(lo, hi)
        pd.DataFrame({k: v.reindex(idx) for k, v in daily.items()}, index=idx).rename_axis("date").to_parquet(
            CACHE / "raw_prices.parquet")
    if lowfreq:
        pd.DataFrame(lowfreq).sort_index().rename_axis("date").to_parquet(CACHE / "raw_lowfreq.parquet")
    print("DONE", len(cat), "rows; daily cols", len(daily), "lowfreq cols", len(lowfreq), flush=True)


if __name__ == "__main__":
    main()
