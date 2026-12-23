"""Features and targets for the crude-differential family (DIFFS).

Conventions
  * Price inputs are the daily business-day grid from raw_prices, cut at 2026-12-11, forward-filled
    at most 3 bd. Composite spreads are built from the filled inputs and are NaN where an input
    is still missing after the fill.
  * Every feature is lagged 1 bd (``shift(1)`` on the business-day grid). The target's own lags are
    added by the bench, not here.
  * Weekly and monthly series are aligned to their publication date, then held as-of (latest
    published value). A 3 bd forward-fill cap would blank them, so the cap applies to daily prices
    only. The publication rules are in ``PUB`` below.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data_cache"
CUTOFF = pd.Timestamp("2026-12-11")

# bbl per tonne for the FFA $/t -> $/bbl conversion (brief: 7.6 generally, 7.3 for TD3C)
BBL_PER_T = 7.6
BBL_PER_T_TD3C = 7.3


def roll(ts: pd.Timestamp) -> pd.Timestamp:
    """Roll a weekend date forward to the next business day."""
    return ts if ts.dayofweek < 5 else ts + BDay(1)


# publication rules: label date -> date the value is first knowable
PUB = {
    "eia_weekly": lambda d: roll(d + pd.Timedelta(days=5)),     # week-end Friday -> following Wednesday
    "fz_weekly": lambda d: roll(d + BDay(3)),                   # FZ* known 3 bd after its date
    "monthly_15bd": lambda d: roll(d + BDay(15)),               # OPEC, Saudi, China customs
    "osp": lambda d: roll((d - pd.DateOffset(months=1)).replace(day=10)),  # value for month m known ~10th of m-1
}


def load_daily() -> pd.DataFrame:
    p = pd.read_parquet(CACHE / "raw_prices.parquet").sort_index()
    p = p.loc[p.index <= CUTOFF]
    return p.ffill(limit=3)


def load_lowfreq() -> pd.DataFrame:
    l = pd.read_parquet(CACHE / "raw_lowfreq.parquet").sort_index()
    return l.loc[l.index <= CUTOFF]


def pit(s: pd.Series, pub: str, grid: pd.DatetimeIndex) -> pd.Series:
    """Align a sparse (label-dated) series to publication dates, then hold as-of on the grid."""
    s = s.dropna()
    pdates = pd.DatetimeIndex([PUB[pub](d) for d in s.index])
    v = pd.Series(s.to_numpy(float), index=pdates).sort_index()
    v = v[~v.index.duplicated(keep="last")]
    return v.reindex(grid, method="ffill")


def composites(P: pd.DataFrame) -> dict[str, pd.Series]:
    """Targets as quoted: level series whose h-day change is the target."""
    return {
        "dubai_efs_m2": P["px_efs_swap_m2"],
        "dubai_minus_dated": P["px_dubai"] - P["px_dated"],
        "wtim_minus_dated": P["px_wti_midland"] - P["px_dated"],
        "murban_minus_dubai": P["px_murban"] - P["px_dubai"],
        "mars_minus_wti": P["px_mars_wti"],
        # built from the M2 contracts: generic CL/CO rolls on different days and make fake jumps
        "wti_minus_brent_m2": P["px_wti_m2"] - P["px_brent_m2"],
        "dfl": P["px_dfl"],
    }


def build_families() -> dict[str, pd.DataFrame]:
    """Feature families on the daily grid, each already lagged 1 bd."""
    P = load_daily()
    L = load_lowfreq()
    g = P.index
    lg = lambda s: np.log(s.where(s > 0))  # noqa: E731
    F: dict[str, pd.DataFrame] = {}

    # (a) freight: index changes (long history) and FFA M1 changes (short history)
    F["a_index"] = pd.DataFrame({
        "bdti_d5": lg(P["fr_bdti"]).diff(5), "bdti_d21": lg(P["fr_bdti"]).diff(21),
        "bcti_d5": lg(P["fr_bcti"]).diff(5), "bcti_d21": lg(P["fr_bcti"]).diff(21),
    })
    F["a_ffa"] = pd.DataFrame({
        "td7_d5": lg(P["fr_td7_m1"]).diff(5), "td7_d21": lg(P["fr_td7_m1"]).diff(21),
        "td20_d5": lg(P["fr_td20_m1"]).diff(5), "td20_d21": lg(P["fr_td20_m1"]).diff(21),
        "td3c_d5": lg(P["fr_td3c_m1"]).diff(5), "td3c_d21": lg(P["fr_td3c_m1"]).diff(21),
    })

    # (b) curve structure
    F["b_curve"] = pd.DataFrame({
        "brent_m1m2": P["px_brent_m1"] - P["px_brent_m2"],
        "brent_m1m6": P["px_brent_m1"] - P["px_brent_m6"],
        "wti_m1m2": P["px_wti_m1"] - P["px_wti_m2"],
        "dubai_swap_struct": P["px_dubai_swap_m1"] - P["px_dubai"],
        "efs_m2m3": P["px_efs_swap_m2"] - P["px_efs_swap_m3"],
    })

    # (c) indicative arbs. TD22 and TD25 have no usable FFA history (from 2024-10), so the BDTI
    # index stands in for their freight leg. The arb is a linear combination of these levels, so
    # ridge can form it at any scale. TD3C (from 2023-02) is used at $/bbl in c_ffa.
    dated_wtim = P["px_dated"] - P["px_wti_midland"]
    dubai_wtim = P["px_dubai"] - P["px_wti_midland"]
    F["c_arb"] = pd.DataFrame({
        "dated_minus_wtim": dated_wtim, "dubai_minus_wtim": dubai_wtim,
        "log_bdti_lvl": lg(P["fr_bdti"]),
    })
    F["c_arb_ffa"] = pd.DataFrame({
        "dubai_minus_wtim": dubai_wtim, "td3c_bbl": P["fr_td3c_m1"] / BBL_PER_T_TD3C,
        "log_bdti_lvl": lg(P["fr_bdti"]),
    })

    # (d) OSPs: Arab Light to Asia, latest published value and its m/m change
    al = L["osp_al_asia"].dropna()
    osp_lvl = pit(al, "osp", g)
    osp_mm = pit(al.diff(), "osp", g)
    F["d_osp"] = pd.DataFrame({"osp_al_asia": osp_lvl, "osp_al_asia_mm": osp_mm})

    # (e) cracks
    F["e_crack"] = pd.DataFrame({
        "sing_gasoil_dubai": P["cr_sing_gasoil_dubai_m1"],
        "sing_gasoil_dubai_d5": P["cr_sing_gasoil_dubai_m1"].diff(5),
        "ice_gasoil_brent": P["cr_ice_gasoil_brent_m1"],
        "ice_gasoil_brent_d5": P["cr_ice_gasoil_brent_m1"].diff(5),
        "nwe_naphtha_brent": P["cr_nwe_naphtha_brent_m1"],
        "nwe_naphtha_brent_d5": P["cr_nwe_naphtha_brent_m1"].diff(5),
    })

    # (f1) US flows and stocks (EIA weekly), OPEC and Saudi output, China imports (monthly)
    ex = L["eia_crude_exports"].dropna()
    cu = L["eia_cushing_stocks"].dropna()
    st = L["eia_crude_stocks_exspr"].dropna()
    ru = L["eia_refinery_util"].dropna()
    opec = L["opec_total_prod"].dropna()
    saud = L["opec_saudi_prod"].dropna()
    cn = L["cn_crude_imports_customs"].dropna()
    F["f1_flows"] = pd.DataFrame({
        "us_exports_lvl": pit(ex, "eia_weekly", g),
        "cushing_4w": pit(np.log(cu).diff(4), "eia_weekly", g),
        "us_stocks_4w": pit(np.log(st).diff(4), "eia_weekly", g),
        "refinery_util": pit(ru, "eia_weekly", g),
        "opec_mm": pit(opec.pct_change(), "monthly_15bd", g),
        "saudi_mm": pit(saud.pct_change(), "monthly_15bd", g),
        "china_imports_mm": pit(cn.pct_change(), "monthly_15bd", g),
    })

    # (f2) floating storage and oil on water (weekly, Friday-dated; Monday rows in 2016-19 dropped)
    def fz(col):
        s = L[col].dropna()
        s = s[s.index.dayofweek == 4]
        return pit(np.log(s).diff(4), "fz_weekly", g)
    F["f2_fz"] = pd.DataFrame({
        "fz_global_float_4w": fz("ow_global_floating"),
        "fz_global_water_4w": fz("ow_global_on_water"),
        "fz_mideast_float_4w": fz("ow_mideast_floating"),
    })

    # (g) macro
    F["g_macro"] = pd.DataFrame({
        "dxy_d5": lg(P["mac_dxy"]).diff(5), "dxy_d21": lg(P["mac_dxy"]).diff(21),
        "ovx_lvl": P["mac_ovx"], "ovx_d5": P["mac_ovx"].diff(5),
    })

    # every feature lagged one business day, after alignment
    out = {}
    for k, df in F.items():
        df = df.reindex(g)
        out[k] = df.shift(1)
    return out


# families whose history starts in 2010 and that go into the combined non-linear model
LONG_FAMILIES = ["a_index", "b_curve", "c_arb", "d_osp", "e_crack", "f1_flows", "f2_fz", "g_macro"]
