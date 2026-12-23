"""Market data for the research: CO1 (the contract index), CO2, roll dates, implied vol.

All inputs are Bloomberg pulls saved under data/ so the research runs offline:
    co1_bbg_2010_2026.csv      CO1 PX_LAST, 30DAY_IMPVOL_100.0%MNY_DF, VOLATILITY_20D
    CO2_Comdty.csv             CO2 PX_LAST
    CO1_R00_0_R_Comdty.csv     CO1 ratio-adjusted (contract-consistent returns)

A roll day is the first quote on which CO1 is a new contract. It shows up as a
change in CO1 / CO1_ratio_adjusted. Roll dates are exchange-calendar facts, so
they are known ex ante; CO2 on the day before the roll is the forward of the
contract that becomes the front.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
TRADING_DAYS = 252


def _one(name):
    d = pd.read_csv(DATA / name, index_col=0, parse_dates=True)
    return d


def load_market(last_date="2026-09-28"):
    """Quote-day frame: co1, co2, co1_adj, iv (decimal, 30d ATM), roll (bool, first day of new front).

    last_date drops the live (intraday) print of the pull date.
    """
    base = _one("co1_bbg_2010_2026.csv")
    co2 = _one("CO2_Comdty.csv")["px"]
    adj = _one("CO1_R00_0_R_Comdty.csv")["px"]
    df = pd.DataFrame({"co1": base["px_last"], "co2": co2, "co1_adj": adj,
                       "iv": base["impvol_30d_atm"] / 100.0})
    df = df.dropna(subset=["co1", "co2", "co1_adj"]).sort_index().loc[:last_date]
    # Implied vol is missing on ~80 quote days; carry the last print.
    df["iv"] = df["iv"].ffill().bfill()
    # Roll day: today's CO1 continues yesterday's CO2 (the contract-consistent
    # return matches CO1/CO2[-1]) rather than yesterday's CO1. The adjusted
    # series is rounded to cents, so a plain threshold on the gap picks up noise.
    r_adj = np.log(df["co1_adj"]).diff()
    e_same = (np.log(df["co1"] / df["co1"].shift(1)) - r_adj).abs()
    e_new = (np.log(df["co1"] / df["co2"].shift(1)) - r_adj).abs()
    df["roll"] = ((e_new < e_same) & (e_same > 3e-4)).fillna(False)
    # Relative jump of the CO1 index on the roll day, beyond the contract move.
    df["roll_gap"] = np.where(df["roll"], df["co2"].shift(1) / df["co1"].shift(1) - 1, 0.0)
    # Contract-consistent log return (no roll gap).
    df["ret_adj"] = np.log(df["co1_adj"]).diff()
    return df


def window_quotes(mkt, bl, start_offset=1, end_offset=18):
    """Quote days of the pricing window BL+start..BL+end, as a slice of mkt."""
    lo, hi = bl + pd.Timedelta(days=start_offset), bl + pd.Timedelta(days=end_offset)
    return mkt.loc[lo:hi]


def last_quote_on_or_before(mkt, date):
    return mkt.loc[:date].iloc[-1]
