"""Historical extrinsic of a 12.5% Brent 301 -> JKM position (buy oil-indexed, sell JKM).

The position is treated as a strip of monthly options: each delivery month M we may lift
(pay 0.125 x Brent 301 + K, receive JKM) or cancel. Payoff max(S - K, 0), S = JKM - 0.125 x B301.

For each M we rebuild the forward spread F_L on the first business day of month M-L
(L = 1..12) from Bloomberg settles:
  JKM leg   JKL<M> PX_SETTLE on that date (last settle in the previous 20 days).
  Oil leg   0.125 x Brent 301 with each of M-3..M-1 valued as:
              month already over   -> realised average of CO1 daily PX_LAST
              month in the future  -> settle of CO<k+2> (the contract that is front during k)
              month in progress    -> realised days + remaining business days at CO<k+2>.
F_0 = S, the final spread from jkm_vs_brent301.

Two ways to monetise, both computed in the page from these forwards:
  Static    at lead L lock the intrinsic (sell the spread forward if F_L > K), hold to expiry.
  Rolling   re-lock the intrinsic every month from L down to 1 (rolling intrinsic).
Extrinsic = total P&L of option + hedges - intrinsic at L. Both are >= 0 by construction.

Run:  C:\\Marti\\python_tests_2\\env_local\\Scripts\\python.exe -m adhoc_scripts.jkm_brent301_extrinsic
Writes output/jkm_brent301/{forwards.csv, data.json}
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from xbbg import blp

from LNGDesk.csv_out import write_csv
from adhoc_scripts.jkm_vs_brent301 import (FIRST_MONTH, LAST_MONTH, MONTH_CODES, OUT, SLOPE,
                                           build, jkl_ticker, patient_xbbg)

LEADS = range(1, 13)
STALE_DAYS = 20


def co_ticker(m: pd.Period) -> str:
    return f"CO{MONTH_CODES[m.month - 1]}{m.year % 100:02d} Comdty"


def pull_settles(tickers: list[str], start: str, end: str, batch: int = 12) -> pd.DataFrame:
    frames = []
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        h = blp.bdh(part, "px_settle", start, end)
        if h.empty:
            continue
        h.columns = h.columns.get_level_values(0)
        frames.append(h)
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index)
    lost = sorted(set(tickers) - set(out.columns))
    if lost:
        print(f"WARNING: no data for {len(lost)} tickers, e.g. {lost[:5]}")
    return out.sort_index()


def asof(series: pd.Series, t: pd.Timestamp) -> float:
    s = series.loc[:t].dropna()
    if s.empty or (t - s.index[-1]).days > STALE_DAYS:
        return float("nan")
    return float(s.iloc[-1])


def first_bday(m: pd.Period) -> pd.Timestamp:
    return pd.bdate_range(m.start_time, m.end_time)[0]


def main() -> None:
    final = build()
    months = list(final.index)
    today = pd.Timestamp(date.today())
    with patient_xbbg():
        jkl = pull_settles([jkl_ticker(m) for m in months],
                           (FIRST_MONTH - 13).start_time.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))
        co_months = pd.period_range(FIRST_MONTH - 12 + 2, LAST_MONTH - 1 + 2, freq="M")
        co = pull_settles([co_ticker(k) for k in co_months],
                          (FIRST_MONTH - 13).start_time.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))
        co1 = blp.bdh("CO1 Comdty", "px_last", (FIRST_MONTH - 13).start_time.strftime("%Y-%m-%d"),
                      today.strftime("%Y-%m-%d"))[("CO1 Comdty", "px_last")].dropna()
    co1.index = pd.to_datetime(co1.index)
    # JKLF18 carries a 0.000 settle on 2016-12-30: a placeholder, not a price.
    jkl = jkl.where(jkl > 0)
    co = co.where(co > 0)

    def brent_month_fwd(k: pd.Period, t: pd.Timestamp) -> float:
        if k.end_time < t:
            return float(co1[co1.index.to_period("M") == k].mean())
        tk = co_ticker(k + 2)
        fwd = asof(co[tk], t) if tk in co else float("nan")
        if k.start_time > t:
            return fwd
        done = co1[(co1.index.to_period("M") == k) & (co1.index <= t)]
        rest = len(pd.bdate_range(t + pd.Timedelta(days=1), k.end_time))
        return float((done.sum() + rest * fwd) / (len(done) + rest))

    rows = []
    for m in months:
        rec = {"month": m}
        tk = jkl_ticker(m)
        for L in LEADS:
            t = first_bday(m - L)
            j = asof(jkl[tk], t) if tk in jkl else float("nan")
            b = np.mean([brent_month_fwd(k, t) for k in (m - 3, m - 2, m - 1)])
            rec[f"jkm_L{L}"], rec[f"oil_L{L}"] = j, SLOPE * b
            rec[f"spread_L{L}"] = j - SLOPE * b
        rows.append(rec)
    fwd = pd.DataFrame(rows).set_index("month")

    table = fwd.copy()
    table.index = table.index.strftime("%Y-%m")
    table.index.name = "delivery_month"
    write_csv(table, OUT / "forwards.csv")

    def num(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3)

    data = {
        "meta": {"slope": SLOPE, "brent_to": final.attrs["brent_last"].strftime("%Y-%m-%d"),
                 "built": today.strftime("%Y-%m-%d"),
                 "source": "Bloomberg: JKL<month> PX_SETTLE, CO<month> PX_SETTLE, CO1 Comdty PX_LAST"},
        "rows": [{"m": m.strftime("%Y-%m"), "jkm": num(final.jkm[m]), "oil": num(final.oil_index[m]),
                  "b301": num(final.brent301[m]), "spread": num(final.spread[m]),
                  "partial": bool(final.brent_partial[m]),
                  "fs": [num(fwd.loc[m, f"spread_L{L}"]) for L in LEADS],
                  "fj": [num(fwd.loc[m, f"jkm_L{L}"]) for L in LEADS],
                  "fo": [num(fwd.loc[m, f"oil_L{L}"]) for L in LEADS]} for m in months],
    }
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))

    # Python mirror of the page's maths, K = 0, for a printed check.
    for L in (1, 3, 6, 12):
        st, ro, n = [], [], 0
        for r in data["rows"]:
            path = [r["fs"][i - 1] for i in range(L, 0, -1)] + [r["spread"]]
            if path[0] is None or path[-1] is None:
                continue
            n += 1
            S, F0 = path[-1], path[0]
            st.append(max(S, 0) - max(F0, 0) - (S - F0) * (F0 > 0))
            pts = [p for p in path if p is not None]
            hedge = sum((pts[i + 1] - pts[i]) * (pts[i] > 0) for i in range(len(pts) - 1))
            ro.append(max(S, 0) - hedge - max(F0, 0))
        print(f"L={L:2d} months={n:3d} static mean={np.mean(st):.3f} rolling mean={np.mean(ro):.3f}")
    print("missing forwards per lead:", [int(fwd[f"spread_L{L}"].isna().sum()) for L in LEADS])
    print("page:", write_page())



def write_page() -> Path:
    """Inline data.json into the page template -> output/jkm_brent301/index.html."""
    template = (Path(__file__).with_name("jkm_brent301_page.html")).read_text(encoding="utf-8")
    data = (OUT / "data.json").read_text()
    out = OUT / "index.html"
    out.write_text(template.replace("/*DATA*/null", data), encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
