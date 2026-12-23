"""Research: ex-ante value of the pricing option, and alternative hedging strategies.

    python research.py            # full run, 2010-2026 BL dates (~2-3 min)
    python research.py --quick    # only the Sep-24 .. Sep-26 BL dates

Outputs in output/research/:
    per_bl.csv                   one row per BL: ex-ante values, realised TWAP PnL split into
                                 vol and roll parts, PnL of every strategy and overlay
    strategy_summary.csv         risk / return of each strategy per sample
    model_world.csv              the same strategies on simulated driftless paths
    valuation_by_year.csv        ex-ante value vs realised, by BL year
    fig_value_vs_realised.png    ex-ante value vs realised PnL, and its roll / vol split
    fig_strategies.png           mean and 5-95% range of each strategy, per sample
    fig_strategy_paths.png       PnL by BL date for the main strategies, last two years

Samples: "2010-Aug24" is where any parameter would be chosen; "Sep24-Sep26" is the
two years the desk looked at, used as out-of-sample.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from apo import apo_overlay
from engine import evaluate_state, option_value, option_vega
from market import load_market
from strategies import Window, cost, default_book, pnl_from_schedule

OUT = Path(__file__).resolve().parent / "output" / "research"
START_OFFSET, END_OFFSET = 1, 18
FUT_COST = 0.02        # $/bbl per bbl traded in futures (TAS, fees)
VOL_HALF_SPREAD = 0.5  # vol points given up when selling the straddle
APO_VOL_HALF_SPREAD = 1.0  # OTC APO on a custom window: wider
OOS_START = pd.Timestamp("2024-09-01")

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# ------------------------------------------------------------------ helpers
def newey_west_t(x, lags=25):
    """t-stat of mean(x) with HAC standard error (consecutive BL windows overlap)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n, e = len(x), x - x.mean()
    s = e @ e / n
    for L in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(s / n)


def bs_straddle(f, k, sigma, t):
    if t <= 0:
        return abs(f - k), (1.0 if f > k else -1.0), 0.0
    v = sigma * np.sqrt(t)
    d1 = (np.log(f / k) + 0.5 * v * v) / v
    d2 = d1 - v
    call = f * norm.cdf(d1) - k * norm.cdf(d2)
    put = k * norm.cdf(-d2) - f * norm.cdf(-d1)
    return call + put, 2 * norm.cdf(d1) - 1, 2 * f * norm.pdf(d1) * np.sqrt(t)


def straddle_overlay(u, sigma, t_steps):
    """Short 1 ATM straddle struck at u[0], expiring at u[-1]; PnL naked and daily delta-hedged.

    u is the contract-consistent underlying path; sigma is the annual implied vol it is sold at.
    """
    k = u[0]
    prem, _, vega = bs_straddle(u[0], k, sigma, t_steps / 252)
    payoff = abs(u[-1] - k)
    hedge, turnover, prev = 0.0, 0.0, 0.0
    for i in range(len(u) - 1):
        _, d, _ = bs_straddle(u[i], k, sigma, (t_steps - i) / 252)
        hedge += d * (u[i + 1] - u[i])
        turnover += abs(d - prev)
        prev = d
    turnover += abs(prev)
    return {"premium": prem, "naked": prem - payoff, "hedged": prem - payoff + hedge,
            "vega": vega, "hedge_turnover": turnover}


# ------------------------------------------------------------------ per BL
def bl_dates(mkt, first=None, last=None):
    first = first or mkt.index[0]
    last_bl = mkt.index[-1] - pd.Timedelta(days=END_OFFSET)
    last = min(pd.Timestamp(last), last_bl) if last else last_bl
    return pd.date_range(first, last, freq="D")


def analyse_bl(mkt, bl, book):
    win_df = mkt.loc[bl + pd.Timedelta(days=START_OFFSET): bl + pd.Timedelta(days=END_OFFSET)]
    if len(win_df) < 2:
        return None
    hist = mkt.loc[:bl]
    if len(hist) < 2:
        return None
    q0 = hist.iloc[-1]                                 # last quote on or before BL
    p = win_df["co1"].to_numpy()
    n = len(p)
    rolls = np.flatnonzero(win_df["roll"].to_numpy())
    roll_idx = int(rolls[0]) if len(rolls) else None
    gap_bl = q0["co2"] / q0["co1"] - 1

    # Ex-ante, from the BL close. Steps are quote days; the roll step is its window index.
    sd_bl = q0["iv"] / np.sqrt(252)
    kw = dict(gap_steps=1, roll_step=roll_idx, roll_gap=gap_bl)
    ex = evaluate_state([], q0["co1"], n, sd_bl, **kw)
    v_impl = ex["exp_avg"] - ex["exp_cost"]
    v_noroll = option_value([], q0["co1"], n, sd_bl, gap_steps=1)
    vega = option_vega([], q0["co1"], n, sd_bl, **kw)
    rets = win_df["ret_adj"].to_numpy()
    rv = float(np.sqrt(np.mean(rets ** 2) * 252))     # window realised vol, contract-consistent
    v_rv = option_value([], q0["co1"], n, rv / np.sqrt(252), **kw)

    # Realised TWAP PnL, split: vol part is the payoff on the path with roll gaps removed.
    adj = win_df["co1_adj"].to_numpy()
    p_cont = adj * (p[-1] / adj[-1])
    twap_pnl = p.mean() - cost(p)
    vol_part = p_cont.mean() - cost(p_cont)

    row = {"bl_date": bl, "n_quotes": n, "p_bl": q0["co1"], "iv_bl": q0["iv"], "rv_window": rv,
           "roll_in_window": roll_idx is not None and roll_idx > 0, "roll_gap_bl": gap_bl,
           "exante_value": v_impl, "exante_value_noroll": v_noroll, "exante_value_rv": v_rv,
           "exante_exp_cost": ex["exp_cost"], "vega": vega,
           "twap_pnl": twap_pnl, "twap_vol_part": vol_part, "twap_roll_part": twap_pnl - vol_part}

    win = Window(p=p, sigma_d=win_df["iv"].to_numpy() / np.sqrt(252), roll_idx=roll_idx,
                 roll_gap=(win_df["co2"] / win_df["co1"] - 1).to_numpy())
    for name, strat in book.items():
        pnl, turnover = pnl_from_schedule(p, strat(win))
        row[f"pnl::{name}"] = pnl - FUT_COST * turnover
        row[f"turnover::{name}"] = turnover

    # Option overlays on TWAP: sell a vega-matched ATM straddle on the front contract at the BL close,
    # expiring on the last window day. Underlying is the contract-consistent path from the BL close.
    path = mkt.loc[q0.name: win_df.index[-1]]
    u = q0["co1"] * path["co1_adj"].to_numpy() / path["co1_adj"].iloc[0]
    ov = straddle_overlay(u, q0["iv"] - VOL_HALF_SPREAD / 100, len(u) - 1)
    q = vega / ov["vega"] if ov["vega"] > 0 else 0.0
    base = row["pnl::TWAP (baseline)"]
    row["straddle_qty"] = q
    row["pnl::TWAP + short straddle, δ-hedged"] = base + q * ov["hedged"] - FUT_COST * q * ov["hedge_turnover"]
    row["pnl::TWAP + short straddle, naked"] = base + q * ov["naked"]

    # APO overlay: short a vega-matched ATM APO straddle on the window's own front-line average.
    gaps = (path["co2"] / path["co1"] - 1).to_numpy()
    ap = apo_overlay(p, u, (q0["iv"] - APO_VOL_HALF_SPREAD / 100) / np.sqrt(252), roll_idx, gaps)
    qa = vega / ap["vega"] if ap["vega"] > 0 else 0.0
    row["apo_qty"] = qa
    row["ovl::APO δ-hedged"] = qa * ap["hedged"] - FUT_COST * qa * ap["hedge_turnover"]
    row["ovl::APO naked"] = qa * ap["naked"]
    row["ovl::Straddle δ-hedged"] = row["pnl::TWAP + short straddle, δ-hedged"] - base
    for ovl in ("APO δ-hedged", "APO naked"):
        row[f"pnl::TWAP + short {ovl}"] = base + row[f"ovl::{ovl}"]
    return row


def add_combinations(res):
    """Overlays are additive to any sale schedule: best timing rule + best overlay."""
    for sched in ("Delta sell-only + roll top-up 50%", "Delta sell-only + roll top-up 100%"):
        for ovl in ("APO δ-hedged", "Straddle δ-hedged"):
            res[f"pnl::{sched} + {ovl}"] = res[f"pnl::{sched}"] + res[f"ovl::{ovl}"]
    return res


def run_history(mkt, first=None, last=None):
    book = default_book()
    rows = []
    dates = bl_dates(mkt, first, last)
    for i, bl in enumerate(dates):
        r = analyse_bl(mkt, bl, book)
        if r is not None:
            rows.append(r)
        if i % 500 == 0:
            print(f"  {bl.date()}  ({i}/{len(dates)})", flush=True)
    return pd.DataFrame(rows).set_index("bl_date")


# ------------------------------------------------------------------ model world
def run_model_world(n_windows=3000, n=13, vol=0.35, roll_idx=None, roll_gap=0.0, seed=11):
    """Strategies on simulated driftless paths: checks the equal-mean identity and shows the risk trade."""
    rng = np.random.default_rng(seed)
    sd = vol / np.sqrt(252)
    book = default_book()
    out = {k: [] for k in book}
    for _ in range(n_windows):
        z = rng.standard_normal(n)
        p = 80 * np.exp(np.cumsum(sd * z - 0.5 * sd * sd))
        if roll_idx is not None:
            p[roll_idx:] *= 1 + roll_gap
        win = Window(p=p, sigma_d=np.full(n, sd), roll_idx=roll_idx, roll_gap=np.full(n, roll_gap))
        for k, s in book.items():
            out[k].append(pnl_from_schedule(p, s(win))[0])
    return pd.DataFrame(out)


# ------------------------------------------------------------------ summaries
def summarise(df, label, base_name="TWAP (baseline)"):
    cols = [c for c in df.columns if c.startswith("pnl::")]
    base = df[f"pnl::{base_name}"]
    rows = []
    for c in cols:
        x = df[c]
        name = c.split("::", 1)[1]
        tcol = f"turnover::{name}"
        rows.append({"sample": label, "strategy": name, "mean": x.mean(), "median": x.median(),
                     "std": x.std(), "p5": x.quantile(0.05), "p95": x.quantile(0.95), "min": x.min(),
                     "pct_negative": (x < 0).mean() * 100,
                     "mean_vs_twap": (x - base).mean(),
                     "t_vs_twap": newey_west_t(x - base) if name != base_name else np.nan,
                     "turnover": df[tcol].mean() if tcol in df else np.nan})
    return pd.DataFrame(rows)


def samples(res):
    return {"2010-Aug24": res[res.index < OOS_START],
            "Sep24-Sep26": res[res.index >= OOS_START],
            "Full 2010-2026": res}


# ------------------------------------------------------------------ charts
def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def fig_value_vs_realised(res, path):
    r = res[res.index >= OOS_START]
    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax in (a, b):
        _style(ax)
    a.plot(r.index, r["twap_pnl"], color=BLUE, lw=1.6, label="Realised TWAP PnL")
    a.plot(r.index, r["exante_value"], color=ORANGE, lw=1.6, label="Ex-ante value at BL (implied vol, roll)")
    a.plot(r.index, r["exante_value_rv"], color=INK_2, lw=1, ls="--",
           label="Model with the window's realised vol (hindsight)")
    a.set_ylabel("$/bbl", color=INK_2)
    a.set_title("Ex-ante value of the pricing option vs what the TWAP hedge realised", loc="left",
                color=INK, fontsize=11)
    a.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")

    b.fill_between(r.index, 0, r["twap_vol_part"], step="mid", color=BLUE, alpha=0.75, lw=0,
                   label="Vol part (path without roll gaps)")
    b.fill_between(r.index, r["twap_vol_part"], r["twap_pnl"], step="mid", color=ORANGE, alpha=0.75, lw=0,
                   label="Roll part (front-line jump at expiry)")
    b.axhline(0, color=INK_2, lw=0.8)
    b.set_ylabel("$/bbl", color=INK_2)
    b.set_title("Realised TWAP PnL split into volatility and front-line roll", loc="left", color=INK, fontsize=11)
    b.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    b.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
    b.set_xlabel("BL date", color=INK_2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_strategies(summary, path, base_name="TWAP (baseline)"):
    labs = list(dict.fromkeys(summary["strategy"]))
    samp = [s for s in ("2010-Aug24", "Sep24-Sep26") if s in set(summary["sample"])]
    fig, axes = plt.subplots(1, len(samp), figsize=(6.5 * len(samp), 0.42 * len(labs) + 1.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, s in zip(axes, samp):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        d = summary[summary["sample"] == s].set_index("strategy").loc[labs]
        y = np.arange(len(labs))[::-1]
        ax.hlines(y, d["p5"], d["p95"], color=BLUE, lw=2)
        ax.plot(d["mean"], y, "o", color=BLUE, ms=7, mec=SURFACE, mew=2)
        base = d.loc[base_name, "mean"]
        ax.axvline(base, color=INK_2, lw=0.8, ls="--")
        for yi, (m, sd) in zip(y, zip(d["mean"], d["std"])):
            ax.text(d["p95"].max() * 1.02, yi, f"{m:.2f} ± {sd:.2f}", va="center", fontsize=8, color=INK_2)
        ax.set_title(f"{s}: mean (dot), 5–95% (bar); text = mean ± std", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("PnL per BL ($/bbl, after futures costs)", color=INK_2)
        ax.set_xlim(right=d["p95"].max() * 1.35)
    axes[0].set_yticks(np.arange(len(labs))[::-1])
    axes[0].set_yticklabels(labs, fontsize=9, color=INK)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_strategy_paths(res, names, path):
    r = res[res.index >= OOS_START]
    fig, axes = plt.subplots(len(names), 1, figsize=(13, 2.1 * len(names) + 0.6), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        _style(ax)
        x = r[f"pnl::{name}"]
        ax.fill_between(x.index, 0, x.clip(lower=0), step="mid", color=BLUE, alpha=0.75, lw=0)
        ax.fill_between(x.index, 0, x.clip(upper=0), step="mid", color="#e34948", alpha=0.85, lw=0)
        ax.plot(r.index, r["exante_value"], color=ORANGE, lw=1.2)
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_title(f"{name}: mean {x.mean():.2f}, std {x.std():.2f}, worst {x.min():.2f} $/bbl",
                     loc="left", color=INK, fontsize=10)
    axes[0].text(0.995, 0.92, "orange line: ex-ante value at BL", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=8, color=INK_2)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
    axes[-1].set_xlabel("BL date", color=INK_2)
    fig.text(0.005, 0.5, "PnL ($/bbl)", rotation=90, va="center", color=INK_2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only BL dates from Sep-24")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:,.3f}".format)

    mkt = load_market()
    print("Historical run ...")
    res = add_combinations(run_history(mkt, first=OOS_START if args.quick else "2010-02-01"))
    res.to_csv(OUT / "per_bl.csv")

    summ = pd.concat([summarise(d, k) for k, d in samples(res).items() if len(d)])
    summ.to_csv(OUT / "strategy_summary.csv", index=False)

    val = res.groupby(res.index.year).agg(
        bl_dates=("twap_pnl", "size"), iv=("iv_bl", "mean"), rv=("rv_window", "mean"),
        exante=("exante_value", "mean"), exante_noroll=("exante_value_noroll", "mean"),
        exante_rv=("exante_value_rv", "mean"), realised=("twap_pnl", "mean"),
        realised_vol_part=("twap_vol_part", "mean"), realised_roll_part=("twap_roll_part", "mean"))
    val.to_csv(OUT / "valuation_by_year.csv")

    print("Model world ...")
    mw = []
    for label, kw in {"No roll, 35% vol": {}, "Backwardated roll mid-window (-2%)": {"roll_idx": 6, "roll_gap": -0.02}}.items():
        sim = run_model_world(**kw)
        mw.append(pd.DataFrame({"world": label, "strategy": sim.columns, "mean": sim.mean().values,
                                "std": sim.std().values, "p5": sim.quantile(0.05).values,
                                "min": sim.min().values}))
    mw = pd.concat(mw)
    mw.to_csv(OUT / "model_world.csv", index=False)

    fig_value_vs_realised(res, OUT / "fig_value_vs_realised.png")
    fig_strategies(summ, OUT / "fig_strategies.png")
    fig_strategy_paths(res, ["TWAP (baseline)", "Delta sell-only + roll top-up 50%",
                             "TWAP + short straddle, δ-hedged",
                             "Delta sell-only + roll top-up 50% + Straddle δ-hedged"],
                       OUT / "fig_strategy_paths.png")

    print("\nValuation by BL year:\n", val.to_string())
    print("\nStrategies:\n", summ.to_string(index=False))
    print("\nModel world:\n", mw.to_string(index=False))


if __name__ == "__main__":
    main()
