"""Back-to-back FOB: sell at the average of the first 3 quotes after BL, buy at the min 2-day average.

    python research_b2b.py                  # 2010-2026 BL dates, ~7 min
    python research_b2b.py --quick          # Sep-24 .. Sep-26 only

Sale  = mean of the first `sale_quotes` window quotes (BL+1, BL+2, BL+3 quote days).
Cost  = min over consecutive-quote pairs of (p_i + p_{i+1}) / 2, BL+1 .. BL+18.

The physical sale is a fixed, front-loaded schedule S_phys = 1/3, 2/3, 1, 1, ... A futures
position h_i = S_phys_i - S_eff_i turns it into (almost) any effective schedule S_eff, so the
strategies in strategies.py are still available as targets. PnL = sale - cost +
sum_i h_i * (contract-consistent move of the front contract); futures costs are charged on the
turnover of h. Futures do not earn the CO1 roll gap (held through a roll they are rolled at
the spread), so in roll windows this differs from fixing on CO1.

After day 3 the unhedged book is S3 - min(m3, future pairs) >= S3 - m3: a floor plus a
free lookback put (the cost can only fall). Hedging decides what to do with that put.

Outputs in output/b2b/: per_bl.csv, strategy_summary.csv, fig_b2b_strategies.png,
fig_b2b_paths.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from engine import evaluate_state
from market import load_market
from research import (FUT_COST, OOS_START, VOL_HALF_SPREAD, bl_dates, fig_strategies,
                      fig_strategy_paths, option_vega, samples, straddle_overlay, summarise)
from strategies import Window, cost, delta_hedge, delta_roll_topup, twap

OUT = Path(__file__).resolve().parent / "output" / "b2b"
SALE_QUOTES = 3


def physical_schedule(n, k=SALE_QUOTES):
    return np.minimum(np.arange(1, n + 1), k) / min(k, n)


def partial_delta(frac):
    """Keep part of the free put: S_eff = S_phys - frac * (S_phys - S_delta)."""
    def run(win):
        sp = physical_schedule(win.n)
        return sp - frac * (sp - delta_hedge(win))
    return run


def book():
    return {
        "Unhedged (sale BL+1..3)": lambda w: physical_schedule(w.n),
        "Futures to TWAP schedule": twap,
        "Delta hedge 50%": partial_delta(0.5),
        "Delta hedge 100%": delta_hedge,
        "Delta sell-only + roll top-up 50%": delta_roll_topup(0.5),
    }


def put_overlay(u, sigma, t_steps):
    """Short 1 ATM European put struck at u[0], expiring at u[-1], not hedged."""
    k, t = u[0], t_steps / 252
    v = sigma * np.sqrt(t)
    d1 = 0.5 * v
    prem = k * (norm.cdf(-d1 + v) - norm.cdf(-d1))
    vega = k * norm.pdf(d1) * np.sqrt(t)
    return prem - max(k - u[-1], 0.0), vega


def analyse_bl(mkt, bl, strats):
    win_df = mkt.loc[bl + pd.Timedelta(days=1): bl + pd.Timedelta(days=18)]
    hist = mkt.loc[:bl]
    if len(win_df) < SALE_QUOTES + 1 or len(hist) < 2:
        return None
    q0 = hist.iloc[-1]
    p = win_df["co1"].to_numpy()
    n = len(p)
    rolls = np.flatnonzero(win_df["roll"].to_numpy())
    roll_idx = int(rolls[0]) if len(rolls) else None
    sp = physical_schedule(n)

    sale = p[:SALE_QUOTES].mean()
    c = cost(p)
    m3 = cost(p[:SALE_QUOTES])
    # Calendar reading: quotes dated BL+1..BL+3 (1-3 quotes; a Friday BL has only Monday).
    cal = mkt.loc[bl + pd.Timedelta(days=1): bl + pd.Timedelta(days=3), "co1"]
    row = {"bl_date": bl, "n_quotes": n, "p_bl": q0["co1"], "iv_bl": q0["iv"],
           "sale_3q": sale, "cost": c, "floor_after_day3": sale - m3, "put_payoff": m3 - c,
           "sale_calendar": cal.mean() if len(cal) else np.nan,
           "pnl_calendar_unhedged": cal.mean() - c if len(cal) else np.nan,
           "roll_in_window": roll_idx is not None and roll_idx > 0,
           "roll_gap_bl": q0["co2"] / q0["co1"] - 1}

    win = Window(p=p, sigma_d=win_df["iv"].to_numpy() / np.sqrt(252), roll_idx=roll_idx,
                 roll_gap=(win_df["co2"] / win_df["co1"] - 1).to_numpy())
    # Futures are real contracts: they earn the contract-consistent move, not the CO1 roll gap.
    adj = win_df["co1_adj"].to_numpy()
    fut_move = p[:-1] * (adj[1:] / adj[:-1] - 1)
    for name, strat in strats.items():
        s_eff = np.clip(strat(win), 0.0, 1.0)
        s_eff[-1] = 1.0
        h = sp - s_eff                                   # long futures when positive
        fut_turnover = np.abs(np.diff(np.concatenate([[0.0], h, [0.0]]))).sum()
        row[f"pnl::{name}"] = float(sale - c + h[:-1] @ fut_move) - FUT_COST * fut_turnover
        row[f"turnover::{name}"] = fut_turnover

    # Ex-ante value E[sale] - E[cost]; vega of the position = -dE[cost]/dsigma (the sale has none).
    sd = q0["iv"] / np.sqrt(252)
    gap = q0["co2"] / q0["co1"] - 1
    kw = dict(gap_steps=1, roll_step=roll_idx, roll_gap=gap)
    mult = np.where(np.arange(SALE_QUOTES) >= (roll_idx if roll_idx is not None else n), 1 + gap, 1.0)
    row["exante_value"] = q0["co1"] * mult.mean() - evaluate_state([], q0["co1"], n, sd, **kw)["exp_cost"]
    vega = option_vega([], q0["co1"], n, sd, **kw)
    path = mkt.loc[q0.name: win_df.index[-1]]
    u = q0["co1"] * path["co1_adj"].to_numpy() / path["co1_adj"].iloc[0]
    sig = q0["iv"] - VOL_HALF_SPREAD / 100
    st = straddle_overlay(u, sig, len(u) - 1)
    qs = vega / st["vega"] if st["vega"] > 0 else 0.0
    put_pnl, put_vega = put_overlay(u, sig, len(u) - 1)
    qp = vega / put_vega if put_vega > 0 else 0.0
    row["put_qty"] = qp
    straddle = qs * st["hedged"] - FUT_COST * qs * st["hedge_turnover"]
    for base in ("Unhedged (sale BL+1..3)", "Delta sell-only + roll top-up 50%"):
        row[f"pnl::{base} + short straddle δ-hedged"] = row[f"pnl::{base}"] + straddle
    row["pnl::Unhedged (sale BL+1..3) + short put"] = row["pnl::Unhedged (sale BL+1..3)"] + qp * put_pnl
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:,.3f}".format)
    OUT.mkdir(parents=True, exist_ok=True)

    mkt = load_market()
    strats = book()
    dates = bl_dates(mkt, OOS_START if args.quick else "2010-02-01")
    rows = []
    for i, bl in enumerate(dates):
        r = analyse_bl(mkt, bl, strats)
        if r is not None:
            rows.append(r)
        if i % 500 == 0:
            print(f"  {bl.date()}  ({i}/{len(dates)})", flush=True)
    res = pd.DataFrame(rows).set_index("bl_date")
    res.to_csv(OUT / "per_bl.csv")

    base = "Unhedged (sale BL+1..3)"
    summ = pd.concat([summarise(d, k, base) for k, d in samples(res).items() if len(d)])
    summ.to_csv(OUT / "strategy_summary.csv", index=False)     # *_vs_twap columns are vs unhedged here
    fig_strategies(summ, OUT / "fig_b2b_strategies.png", base)
    fig_strategy_paths(res, ["Unhedged (sale BL+1..3)", "Delta hedge 100%",
                             "Delta sell-only + roll top-up 50%",
                             "Unhedged (sale BL+1..3) + short straddle δ-hedged"], OUT / "fig_b2b_paths.png")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
