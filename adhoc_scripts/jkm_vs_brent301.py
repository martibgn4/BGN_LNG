"""JKM minus 12.5% x Brent 301, monthly, by delivery month, over the last 10 years.

Definitions
-----------
JKM (month M)      Final settlement of the JKL<M> future on Bloomberg (Platts JKM swap; it
                   expires around the 15th of M-1 and settles on the average of the JKM
                   assessments while it was front). Taken as the last PX_SETTLE before expiry.
Brent 301 (month M) Average of the monthly averages of daily ICE Brent front-month settles
                   (CO1 Comdty PX_LAST) over M-3, M-2, M-1: 3-month average, 0 lag, 1-month
                   validity.
Spread             JKM - 0.125 x Brent 301, USD/MMBtu. No constant.

Run:  C:\\Marti\\python_tests_2\\env_local\\Scripts\\python.exe -m adhoc_scripts.jkm_vs_brent301
Outputs: output/jkm_brent301/{jkm_brent301.csv, jkm_brent301.png}
"""
from __future__ import annotations

import contextlib
import dataclasses
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from xbbg import blp

from LNGDesk.csv_out import write_csv

SLOPE = 0.125
FIRST_MONTH = pd.Period("2016-12", "M")   # 10 years of delivery months to Dec-26 (121)
LAST_MONTH = pd.Period("2026-12", "M")    # last expired JKL contract (Dec-26 expired 13-Nov-26)
MONTH_CODES = "FGHJKMNQUVXZ"
OUT = Path(__file__).resolve().parents[1] / "output" / "jkm_brent301"

# palette: dataviz reference instance (light)
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


@contextlib.contextmanager
def patient_xbbg():
    """Longer xbbg timeouts: big bdh calls truncate silently after ~10 s otherwise."""
    from xbbg.core import pipeline as pl

    names = ("historical_pipeline_config", "reference_pipeline_config")
    orig = {n: getattr(pl, n) for n in names}
    try:
        for n, f in orig.items():
            setattr(pl, n, lambda f=f: dataclasses.replace(f(), timeout=5000, max_timeouts=120))
        yield
    finally:
        for n, f in orig.items():
            setattr(pl, n, f)


def jkl_ticker(m: pd.Period) -> str:
    return f"JKL{MONTH_CODES[m.month - 1]}{m.year % 100:02d} Comdty"


def pull_jkm(months: list[pd.Period]) -> pd.DataFrame:
    tickers = {jkl_ticker(m): m for m in months}
    expiry = blp.bdp(list(tickers), "last_tradeable_dt")["last_tradeable_dt"]
    rows = []
    for year in sorted({m.year for m in months}):
        batch = [t for t, m in tickers.items() if m.year == year]
        start = (pd.Timestamp(f"{year}-01-01") - pd.DateOffset(months=3)).strftime("%Y-%m-%d")
        end = pd.Timestamp(f"{year}-01-01").strftime("%Y-12-31") if year < date.today().year else date.today().isoformat()
        end = min(pd.Timestamp(end), pd.Timestamp(date.today())).strftime("%Y-%m-%d")
        hist = blp.bdh(batch, "px_settle", start, end)
        for t in batch:
            s = hist[(t, "px_settle")].dropna() if (t, "px_settle") in hist.columns else pd.Series(dtype=float)
            exp = pd.Timestamp(expiry.get(t))
            s = s[s.index <= exp.date()] if not s.empty else s
            rows.append({"month": tickers[t], "ticker": t, "expiry": exp.date(),
                         "jkm": s.iloc[-1] if len(s) else float("nan"),
                         "jkm_date": s.index[-1] if len(s) else None})
    df = pd.DataFrame(rows).set_index("month").sort_index()
    missing = df[df.jkm_date.isna()]
    if len(missing):
        raise RuntimeError(f"No JKL settle for: {list(missing.ticker)}")
    # Bloomberg's JKL history has a hole from 15-Dec-16 to Jun-17 (JKLG17..JKLM17, and JKL1/2):
    # their last settle is a Dec-16 price, not the final. Blank any contract whose last
    # settle is more than 4 days before its expiry rather than plot a stale number.
    lag = (pd.to_datetime(df.expiry) - pd.to_datetime(df.jkm_date)).dt.days
    stale = lag > 4
    if stale.any():
        print("No final settle on Bloomberg (blanked):", list(df.ticker[stale]))
    df["jkm_stale"] = stale
    df.loc[stale, "jkm"] = float("nan")
    return df


def pull_brent_monthly(first: pd.Period, last: pd.Period) -> tuple[pd.Series, pd.Timestamp]:
    start = (first - 3).start_time.strftime("%Y-%m-%d")
    end = min(last.end_time, pd.Timestamp(date.today())).strftime("%Y-%m-%d")
    daily = blp.bdh("CO1 Comdty", "px_last", start, end)[("CO1 Comdty", "px_last")].dropna()
    daily.index = pd.to_datetime(daily.index)
    monthly = daily.groupby(daily.index.to_period("M")).mean()
    return monthly, daily.index.max()


def build() -> pd.DataFrame:
    months = list(pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"))
    with patient_xbbg():
        jkm = pull_jkm(months)
        brent_m, brent_last = pull_brent_monthly(FIRST_MONTH, LAST_MONTH)
    b301 = {m: brent_m.reindex([m - 3, m - 2, m - 1]) for m in months}
    df = jkm.copy()
    df["brent_m3"] = [b301[m].iloc[0] for m in months]
    df["brent_m2"] = [b301[m].iloc[1] for m in months]
    df["brent_m1"] = [b301[m].iloc[2] for m in months]
    df["brent301"] = df[["brent_m3", "brent_m2", "brent_m1"]].mean(axis=1, skipna=False)
    df["oil_index"] = SLOPE * df.brent301
    df["spread"] = df.jkm - df.oil_index
    df["implied_slope_pct"] = 100 * df.jkm / df.brent301
    # The M-1 Brent month is only partly fixed when it is the current month.
    cur = pd.Period(date.today(), "M")
    df["brent_partial"] = [(m - 1) >= cur for m in months]
    df.attrs["brent_last"] = brent_last
    return df


def plot(df: pd.DataFrame, path: Path) -> None:
    x = df.index.to_timestamp()
    last3y = df[df.index > df.index[-1] - 36]
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 9.6), sharex=True, facecolor=SURFACE,
                                     gridspec_kw={"height_ratios": [3, 3, 1.8], "hspace": 0.28})
    for ax in (a1, a2, a3):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)

    gap = df.index[df.jkm_stale]
    if len(gap):
        g0, g1 = gap.min().start_time - pd.Timedelta(days=15), gap.max().end_time - pd.Timedelta(days=15)
        for ax in (a1, a2, a3):
            ax.axvspan(g0, g1, color=GRID, alpha=0.6, lw=0)
        a2.annotate("no Bloomberg JKM\nFeb-Jun 17", (g0, 0), xytext=(2, -12), textcoords="offset points", va="top",
                    color=MUTED, fontsize=7.5)

    # 1. the two legs
    a1.plot(x, df.jkm, color=BLUE, lw=2, label="JKM (final settle)")
    a1.plot(x, df.oil_index, color=ORANGE, lw=2, label="12.5% x Brent 301")
    a1.set_ylabel("USD/MMBtu")
    a1.set_title("The two legs", loc="left", color=INK, fontsize=10, fontweight="bold")
    a1.legend(loc="upper left", frameon=False, labelcolor=INK2)
    for col, color, dy in (("jkm", BLUE, 6), ("oil_index", ORANGE, -12)):
        a1.annotate(f"{df[col].iloc[-1]:.2f}", (x[-1], df[col].iloc[-1]), xytext=(6, dy),
                    textcoords="offset points", color=INK2, fontsize=8.5, va="center")

    # 2. the spread
    colors = [BLUE if v >= 0 else RED for v in df.spread]
    a2.bar(x, df.spread, width=24, color=colors, linewidth=0)
    a2.axhline(0, color=AXIS, lw=1)
    mean_all = df.spread.mean()
    a2.axhline(mean_all, color=INK2, lw=1, ls=(0, (4, 3)))
    a2.annotate(f"10y mean {mean_all:+.2f}", (x[14], mean_all), xytext=(0, 5),
                textcoords="offset points", color=INK2, fontsize=8.5)
    a2.set_ylabel("USD/MMBtu")
    a2.set_ylim(df.spread.min() - 5, df.spread.max() + 4)
    a2.set_title("JKM - 12.5% x Brent 301   (blue: JKM above oil parity, red: below)",
                 loc="left", color=INK, fontsize=10, fontweight="bold")
    for idx in (df.spread.idxmax(), df.spread.idxmin(), df.index[-1]):
        v = df.spread.loc[idx]
        a2.annotate(f"{idx.strftime('%b-%y')} {v:+.2f}", (idx.to_timestamp(), v),
                    xytext=(4, 6 if v >= 0 else -12), textcoords="offset points",
                    color=INK2, fontsize=8.5)

    # 3. implied slope
    a3.plot(x, df.implied_slope_pct, color=BLUE, lw=2)
    a3.axhline(100 * SLOPE, color=ORANGE, lw=1.2, ls=(0, (4, 3)))
    a3.annotate("12.5%", (x[-1], 100 * SLOPE), xytext=(8, -9), textcoords="offset points", va="center",
                color=INK2, fontsize=8.5)
    a3.set_ylabel("% of Brent 301")
    a3.set_title("JKM as a slope to Brent 301", loc="left", color=INK, fontsize=10, fontweight="bold")
    a3.xaxis.set_major_locator(mdates.YearLocator())
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    pos = (df.spread.dropna() > 0).mean() * 100
    fig.suptitle("JKM vs 12.5% Brent 301, by delivery month, "
                 f"{df.index[0].strftime('%b-%y')} to {df.index[-1].strftime('%b-%y')}",
                 x=0.075, y=0.975, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.075, 0.943,
             f"Spread mean {mean_all:+.2f}, median {df.spread.median():+.2f}, last 3y mean "
             f"{last3y.spread.mean():+.2f} USD/MMBtu. JKM above 12.5% oil parity in {pos:.0f}% of months.",
             ha="left", color=INK2, fontsize=9.5)
    fig.text(0.075, 0.025,
             "Source: Bloomberg. JKM = last PX_SETTLE of JKL<month> before expiry (Platts JKM swap). "
             "Brent 301 = mean of the M-3..M-1 monthly averages of CO1 Comdty daily PX_LAST.\n"
             f"Brent data to {df.attrs['brent_last']:%d-%b-%y}"
             + ("; the last month's Brent leg uses a partial month." if df.brent_partial.any() else "."),
             ha="left", color=MUTED, fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.95, top=0.9, bottom=0.08)
    fig.savefig(path, dpi=160, facecolor=SURFACE)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    table = df.copy()
    table.index = table.index.strftime("%Y-%m")
    table.index.name = "delivery_month"
    write_csv(table, OUT / "jkm_brent301.csv")
    plot(df, OUT / "jkm_brent301.png")
    print(table[["ticker", "jkm_date", "jkm", "brent301", "oil_index", "spread", "implied_slope_pct"]]
          .round(3).to_string())
    print("Brent data to", df.attrs["brent_last"].date())


if __name__ == "__main__":
    main()
