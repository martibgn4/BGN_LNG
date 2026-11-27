"""Realised PnL of one back-to-back cargo: unhedged, static hedges, and the dynamic delta hedge.

    python cargo_pnl.py --bl 2026-11-06
    python cargo_pnl.py --bl 2026-11-06 --last-price 88.50     # override a live / missing last quote

Terms: sale = average of the first 3 quote days after BL; purchase = min over consecutive-quote
pairs of (p_i + p_{i+1}) / 2, BL+1 .. BL+18. Prices are CO1 settlements; implied vol is CO1
30-day ATM (carried forward when missing). Both come from Bloomberg at run time.

Futures hedges trade at each close (TAS) in the front contract; position h_t is long when
positive, in bbl per bbl of cargo. The delta hedge follows the playbook: at the BL close
sell (1 - delta_BL); at each window close hold S_phys - (1 - delta); flat at the last close.
The straddle overlay is model-priced (Black at Bloomberg ATM vol minus 0.5 vol pt), not a quote.

Writes output/cargoes/<BL>_summary.csv and <BL>_delta_blotter.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from engine import evaluate_state, known_pair_min, option_vega
from research import FUT_COST, VOL_HALF_SPREAD, straddle_overlay

OUT = Path(__file__).resolve().parent / "output" / "cargoes"
SALE_QUOTES = 3
CARGO_BBL = 1_000_000
LOT = 1_000


def pull(bl):
    from xbbg import blp
    d = blp.bdh(["CO1 Comdty", "CO2 Comdty"], ["PX_LAST", "30DAY_IMPVOL_100.0%MNY_DF"],
                (bl - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                (bl + pd.Timedelta(days=18)).strftime("%Y-%m-%d"))
    out = pd.DataFrame({"co1": d[("CO1 Comdty", "PX_LAST")], "co2": d[("CO2 Comdty", "PX_LAST")],
                        "iv": d[("CO1 Comdty", "30DAY_IMPVOL_100.0%MNY_DF")] / 100})
    out.index = pd.to_datetime(out.index)
    out["iv"] = out["iv"].ffill()
    return out.dropna(subset=["co1"])


def delta_at(known, p_now, n_left, sd):
    return evaluate_state(known, p_now, n_left, sd, n_paths=20000)["delta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bl", required=True)
    ap.add_argument("--last-price", type=float, help="override the last window quote")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    bl = pd.Timestamp(args.bl)
    mkt = pull(bl)
    q0 = mkt.loc[:bl].iloc[-1]
    win = mkt.loc[bl + pd.Timedelta(days=1): bl + pd.Timedelta(days=18)].copy()
    if args.last_price is not None:
        win.iloc[-1, win.columns.get_loc("co1")] = args.last_price
    p, n = win["co1"].to_numpy(), len(win)
    if (win["co1"] / win["co2"]).round(4).nunique() > 0 and abs(np.log(win["co2"] / win["co1"]).diff().fillna(0)).max() > 0.03:
        print("WARNING: possible roll inside the window; this script assumes one contract.")

    sale, cost = p[:SALE_QUOTES].mean(), known_pair_min(p)
    pairs = (p[:-1] + p[1:]) / 2
    k = int(np.argmin(pairs))
    levels = np.concatenate([[q0["co1"]], p])              # BL close, then each window close
    moves = np.diff(levels)                                # futures P&L per bbl long, close to close
    sp = np.minimum(np.arange(1, n + 1), SALE_QUOTES) / SALE_QUOTES

    # Delta at the BL close and at each window close.
    sds = np.concatenate([[q0["iv"]], win["iv"].to_numpy()]) / np.sqrt(252)
    deltas = [delta_at([], q0["co1"], n, sds[0])]
    deltas += [delta_at(p[:i + 1], p[i], n - i - 1, sds[i + 1]) if i < n - 1 else 0.0 for i in range(n)]
    deltas = np.array(deltas)
    s_phys = np.concatenate([[0.0], sp])

    def futures_pnl(h):
        h = np.asarray(h, float)
        h[-1] = 0.0
        turnover = np.abs(np.diff(np.concatenate([[0.0], h]))).sum()
        return float(h[:-1] @ moves), turnover

    schedules = {
        "Unhedged": np.zeros(n + 1),
        "Futures to TWAP (old economics)": s_phys - np.concatenate([[0.0], np.arange(1, n + 1) / n]),
        "Delta hedge 50%": 0.5 * (s_phys - (1 - deltas)),
        "Delta hedge 100% (playbook)": s_phys - (1 - deltas),
    }
    rows = []
    for name, h in schedules.items():
        fut, turn = futures_pnl(h)
        pnl = sale - cost + fut - FUT_COST * turn
        rows.append({"strategy": name, "physical": sale - cost, "futures": fut,
                     "costs": -FUT_COST * turn, "pnl_per_bbl": pnl,
                     "pnl_usd_1mbbl": pnl * CARGO_BBL, "futures_turnover_lots": turn * CARGO_BBL / LOT})

    # Indicative overlay: vega-matched short ATM straddle sold at the BL close, delta-hedged daily.
    vega = option_vega([], q0["co1"], n, sds[0])
    st = straddle_overlay(levels, q0["iv"] - VOL_HALF_SPREAD / 100, n)
    qty = vega / st["vega"]
    ovl = qty * st["hedged"] - FUT_COST * qty * st["hedge_turnover"]
    base = rows[3]["pnl_per_bbl"]
    rows.append({"strategy": "Delta 100% + short straddle (model-priced)", "physical": sale - cost,
                 "futures": rows[3]["futures"], "costs": rows[3]["costs"], "overlay": ovl,
                 "pnl_per_bbl": base + ovl, "pnl_usd_1mbbl": (base + ovl) * CARGO_BBL,
                 "futures_turnover_lots": rows[3]["futures_turnover_lots"]})
    summ = pd.DataFrame(rows)

    exante = (q0["co1"] - evaluate_state([], q0["co1"], n, sds[0], n_paths=20000)["exp_cost"])
    h100 = schedules["Delta hedge 100% (playbook)"].copy()
    h100[-1] = 0.0
    blotter = pd.DataFrame({
        "close": [q0.name.date()] + list(win.index.date),
        "co1": levels, "iv": np.concatenate([[q0["iv"]], win["iv"].to_numpy()]),
        "sale_priced": s_phys, "delta": deltas,
        "target_long_lots": h100 * CARGO_BBL / LOT,
        "trade_lots": np.diff(np.concatenate([[0.0], h100])) * CARGO_BBL / LOT,
        "running_min": [np.nan] + [known_pair_min(p[:i + 1]) if i else np.nan for i in range(n)],
    })

    OUT.mkdir(parents=True, exist_ok=True)
    summ.to_csv(OUT / f"{bl.date()}_summary.csv", index=False)
    blotter.to_csv(OUT / f"{bl.date()}_delta_blotter.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:,.3f}".format)
    print(f"BL {bl.date()}  BL close {q0['co1']:.2f}  quotes {n}  last quote {win.index[-1].date()} {p[-1]:.2f}")
    print(f"Sale avg(first 3) = {sale:.3f}   Purchase min pair = {cost:.3f} "
          f"({win.index[k].date()} / {win.index[k + 1].date()})   Ex-ante value at BL = {exante:.2f}")
    print(f"Straddle overlay: {qty:.2f} straddles per bbl, overlay PnL {ovl:+.3f} $/bbl")
    print(summ.to_string(index=False))
    print("\nDelta-hedge blotter (lots per 1 mbbl cargo; + = long):")
    print(blotter.to_string(index=False))


if __name__ == "__main__":
    main()
