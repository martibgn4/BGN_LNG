"""Backtest of the Venezuela FOB pricing optionality.

Contract: we buy a cargo FOB and pay the MINIMUM, over the pricing window
BL+1 .. BL+18 (calendar days), of the average of two consecutive Brent
front-line quotes.

Hedge: sell the cargo equally across every quoted day of the same window,
so we receive the plain window average. PnL per bbl for a given BL date is

    pnl = mean(window) - min_i (p_i + p_{i+1}) / 2

"Consecutive" means consecutive quotation days (Friday and Monday are
consecutive; weekends and exchange holidays are not quotation days).

    python backtest.py                    # all BL dates, writes output/
    python backtest.py --cargo-bbl 500000 --start-offset 1 --end-offset 18
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "brent_front_line.txt"
OUTPUT_DIR = HERE / "output"

BLUE = "#2a78d6"
RED = "#e34948"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def load_prices(path=DATA_FILE):
    """Brent front line as a Series indexed by date; #N/A rows (non-quotation days) dropped."""
    df = pd.read_csv(path, sep="\t", header=None, names=["date", "price"],
                     na_values=["#N/A"], dtype={"date": str})
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    s = df.dropna().set_index("date")["price"].astype(float).sort_index()
    s.name = "brent_fl"
    return s


def price_one_bl(prices, bl, start_offset=1, end_offset=18):
    """Window stats for one BL date. Returns None if the window has < 2 quotes."""
    lo, hi = bl + pd.Timedelta(days=start_offset), bl + pd.Timedelta(days=end_offset)
    w = prices.loc[lo:hi].to_numpy()
    if len(w) < 2:
        return None
    pair_avg = (w[:-1] + w[1:]) / 2.0
    i = int(np.argmin(pair_avg))
    window_dates = prices.loc[lo:hi].index
    return {
        "bl_date": bl,
        "window_start": lo,
        "window_end": hi,
        "n_quotes": len(w),
        "hedge_avg": w.mean(),
        "min_2day_avg": pair_avg[i],
        "min_pair_first_day": window_dates[i],
        "min_pair_second_day": window_dates[i + 1],
        "pnl_per_bbl": w.mean() - pair_avg[i],
    }


def run_backtest(prices, start_offset=1, end_offset=18):
    """One row per calendar BL date whose whole pricing window is inside the data."""
    first_bl = prices.index[0] - pd.Timedelta(days=start_offset)
    last_bl = prices.index[-1] - pd.Timedelta(days=end_offset)
    rows = [price_one_bl(prices, bl, start_offset, end_offset)
            for bl in pd.date_range(first_bl, last_bl, freq="D")]
    return pd.DataFrame([r for r in rows if r is not None]).set_index("bl_date")


def summarise(res, cargo_bbl):
    pnl = res["pnl_per_bbl"]
    return pd.Series({
        "bl_dates": len(pnl),
        "first_bl": res.index[0].date(),
        "last_bl": res.index[-1].date(),
        "mean_pnl_per_bbl": pnl.mean(),
        "median_pnl_per_bbl": pnl.median(),
        "min_pnl_per_bbl": pnl.min(),
        "max_pnl_per_bbl": pnl.max(),
        "pct_positive": (pnl > 0).mean() * 100,
        "n_negative": int((pnl < 0).sum()),
        "mean_pnl_per_cargo_usd": pnl.mean() * cargo_bbl,
        "min_pnl_per_cargo_usd": pnl.min() * cargo_bbl,
        "max_pnl_per_cargo_usd": pnl.max() * cargo_bbl,
    })


def plot(prices, res, path, cargo_bbl):
    fig, (ax_p, ax_q) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1.4]})
    for ax in (ax_p, ax_q):
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=9)

    ax_p.plot(prices.index, prices.values, color=BLUE, linewidth=1.6)
    ax_p.set_ylabel("Brent front line ($/bbl)", color=INK_2)
    ax_p.set_title("Brent front line (quotation days)", loc="left", color=INK, fontsize=11)

    pnl = res["pnl_per_bbl"]
    ax_q.fill_between(pnl.index, pnl.values, 0, where=pnl.values >= 0, step="mid",
                      color=BLUE, alpha=0.75, linewidth=0, label="PnL per BL date")
    ax_q.fill_between(pnl.index, pnl.values, 0, where=pnl.values < 0, step="mid",
                      color=RED, alpha=0.75, linewidth=0)
    ax_q.axhline(0, color=INK_2, linewidth=0.8)
    ax_q.plot(pnl.index, pnl.rolling(30, min_periods=10).mean(), color=INK, linewidth=1.4,
              label="30-day rolling mean")
    ax_q.axhline(pnl.mean(), color=INK_2, linewidth=1, linestyle="--",
                 label=f"Full-period mean {pnl.mean():.2f} $/bbl")
    ax_q.set_ylabel("PnL ($/bbl)", color=INK_2)
    ax_q.set_title(
        "Hedge PnL by BL date: window average − min 2-consecutive-day average  "
        f"(BL+1..BL+18; ${pnl.mean() * cargo_bbl / 1e6:.2f}m average per {cargo_bbl / 1e6:g} mbbl cargo)",
        loc="left", color=INK, fontsize=11)
    ax_q.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    ax_q.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_q.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
    ax_q.set_xlabel("BL date", color=INK_2)

    fig.patch.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-offset", type=int, default=1, help="window start, days after BL")
    ap.add_argument("--end-offset", type=int, default=18, help="window end, days after BL")
    ap.add_argument("--cargo-bbl", type=float, default=1_000_000, help="cargo size for $ figures")
    args = ap.parse_args()

    prices = load_prices()
    res = run_backtest(prices, args.start_offset, args.end_offset)
    summary = summarise(res, args.cargo_bbl)

    OUTPUT_DIR.mkdir(exist_ok=True)
    tag = f"BL{args.start_offset}_{args.end_offset}"
    res.assign(pnl_per_cargo_usd=res["pnl_per_bbl"] * args.cargo_bbl).to_csv(OUTPUT_DIR / f"pnl_by_bl_{tag}.csv")
    plot(prices, res, OUTPUT_DIR / f"pnl_by_bl_{tag}.png", args.cargo_bbl)

    pd.set_option("display.float_format", "{:,.3f}".format)
    print(summary.to_string())
    print("\nMean PnL ($/bbl) by BL month:")
    print(res["pnl_per_bbl"].resample("MS").agg(["mean", "min", "max", "count"]).to_string())
    print("\nWorst 5 BL dates:")
    print(res.nsmallest(5, "pnl_per_bbl")[["n_quotes", "hedge_avg", "min_2day_avg", "pnl_per_bbl"]].to_string())


if __name__ == "__main__":
    main()
