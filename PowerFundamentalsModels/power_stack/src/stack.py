"""German power stack on real data: hourly clearing of DE-LU day-ahead.

Starts from the toy design (thermal units by SRMC, renewables with a bid split, must-run, imports,
storage, scarcity mark-up) with these changes:
- Units come from the real plant list (src/fleet.py). Efficiency depends on vintage, and availability
  is a monthly factor per fuel.
- Imports/exports: one continuous net-import curve NI(p) = clip(NI0 + k (p - c_ref), -E_max, I_max),
  fitted on daily data. It replaces the toy's discrete import and export steps, which created a step
  at 0.95 x c_ref (the "72 EUR/MWh" artefact).
- Thermal must-run (heat-led CHP, lignite and coal minimum output) by month, estimated from generation
  in low-price hours.
- Storage: energy-limited daily arbitrage for pumped hydro and large batteries, followed by a re-clear.
All prices are EUR/MWh; quantities are MW (hourly averages).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .units import BERLIN, GAS_LHV_PER_HHV

GRID = np.unique(np.r_[-500.0, np.arange(-200, -150, 5.0), np.arange(-150, 600, 0.5), np.arange(600, 4001, 20.0)])
PRICE_FLOOR, PRICE_CAP = -500.0, 4000.0
THERMAL_MR_BID = -50.0          # assumption: thermal must-run offers at a moderately negative price
DR_STEPS = ((300.0, 1500.0), (1000.0, 1500.0))   # demand response (price, MW), assumption kept from the toy


@dataclass
class Params:
    # renewable bid split: share of wind/solar that cannot be curtailed (fixed tariffs, small rooftop PV),
    # bid of supported plants under the market premium, share of merchant plants that bid 0
    phi_inflex_solar: float = 0.5
    phi_inflex_wind: float = 0.1
    b_sub: float = -10.0
    phi_merch: float = 0.2
    # scarcity mark-up: A * max(0, m0 - margin)^2, margin = spare supply / demand
    scar_A: float = 2000.0
    scar_m0: float = 0.15
    # CHP must-run scale on the data-derived monthly function
    kappa_chp: float = 1.0
    # net-import curve (fitted on daily data, see fit_imports)
    ni0: float = 2000.0
    ni_k: float = 100.0
    ni_max: float = 16000.0
    ex_max: float = 14000.0

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Storage:
    phs_mw: float
    phs_mwh: float
    phs_eta: float = 0.75        # assumption: round trip, typical 0.70-0.80
    bat_mw: float = 0.0
    bat_mwh: float = 0.0
    bat_eta: float = 0.88        # assumption: round trip, Li-ion incl. inverter


def srmc(units: pd.DataFrame, fuel: pd.Series) -> np.ndarray:
    """SRMC per unit for one day. fuel: gas (HHV), coal, lignite, oil (EUR/MWh_th), eua (EUR/t)."""
    price = units.fuel.map({"gas": fuel.gas / GAS_LHV_PER_HHV, "coal": fuel.coal,
                            "lignite": fuel.lignite, "oil": fuel.oil}).to_numpy()
    eta = units.eff.to_numpy()
    return price / eta + units.ef.to_numpy() / eta * fuel.eua + units.vom.to_numpy()


def c_ref(fuel: pd.Series) -> float:
    """SRMC of a reference 50% (LHV) CCGT: the anchor of the import curve."""
    return fuel.gas / GAS_LHV_PER_HHV / 0.5 + 0.202 / 0.5 * fuel.eua + 2.5


def thermal_curve(units: pd.DataFrame, avail: dict, mr: dict, fuel: pd.Series) -> np.ndarray:
    """Cumulative thermal supply (MW) on GRID for one day.

    avail[fuel]: availability factor; mr[fuel]: must-run MW. The must-run part is offered at
    THERMAL_MR_BID, and the remaining available capacity at SRMC, scaled pro rata over the units.
    """
    cap = units.net_mw.to_numpy() * units.fuel.map(avail).fillna(0.9).to_numpy()
    out = np.zeros_like(GRID)
    mr_total = 0.0
    for f, m in mr.items():
        sel = (units.fuel == f).to_numpy()
        tot = cap[sel].sum()
        m = min(m, tot)
        if tot > 0:
            cap[sel] *= 1 - m / tot
        mr_total += m
    c = srmc(units, fuel)
    o = np.argsort(c)
    cum = np.cumsum(cap[o])
    k = np.searchsorted(c[o], GRID, side="right")
    out = np.where(k > 0, cum[np.maximum(k - 1, 0)], 0.0)
    out = out + mr_total * (GRID >= THERMAL_MR_BID)
    for p, q in DR_STEPS:
        out = out + q * (GRID >= p)
    return out


def import_curve(cref: float, P: Params) -> np.ndarray:
    return np.clip(P.ni0 + P.ni_k * (GRID - cref), -P.ex_max, P.ni_max)


def clear(D, mr, wind, solar, day_idx, T, NI, P: Params, block: int = 3000, sol_scale=None, anchor=None):
    """Clear all hours. D, mr, wind, solar: (H,) MW. day_idx: (H,) row in T/NI. T, NI: (ndays, G).
    Returns (price before mark-up, price, spare margin)."""
    H = len(D)
    p0 = np.empty(H)
    margin = np.empty(H)
    sol_phi = P.phi_inflex_solar if sol_scale is None else P.phi_inflex_solar * sol_scale
    inflex = sol_phi * solar + P.phi_inflex_wind * wind
    merch = P.phi_merch * (solar + wind)
    sub = solar + wind - inflex - merch
    g_floor = (GRID >= PRICE_FLOOR)[None, :]
    g_sub = (GRID >= P.b_sub)[None, :]
    g_zero = (GRID >= 0.0)[None, :]
    i_top = np.searchsorted(GRID, DR_STEPS[0][0]) - 1      # all supply below demand response
    for s in range(0, H, block):
        e = min(H, s + block)
        di = day_idx[s:e]
        if anchor is None:
            ni_blk = NI[di]
        else:   # neighbour block: net-import curve around an hourly neighbour anchor price
            ni_blk = np.clip(P.ni0 + P.ni_k * (GRID[None, :] - anchor[s:e, None]), -P.ex_max, P.ni_max)
        S = T[di] + ni_blk + (mr[s:e] + inflex[s:e])[:, None] * g_floor + sub[s:e, None] * g_sub \
            + merch[s:e, None] * g_zero
        ok = S >= D[s:e, None]
        idx = np.where(ok.any(1), ok.argmax(1), len(GRID) - 1)
        p0[s:e] = np.where(ok.any(1), GRID[idx], PRICE_CAP)
        margin[s:e] = (S[:, i_top] - D[s:e]) / D[s:e]
    mark = P.scar_A * np.clip(P.scar_m0 - margin, 0, None) ** 2
    p = np.where(p0 > 0, np.minimum(p0 + mark, PRICE_CAP), p0)
    return p0, p, margin


def storage_dispatch(price: np.ndarray, day_key: np.ndarray, st: Storage, min_spread: float = 2.0) -> np.ndarray:
    """Greedy daily arbitrage against the pre-storage price. Returns net storage demand (MW, + = charging).

    Pairs the cheapest remaining hour with the dearest one while p_hi*eta - p_lo > min_spread,
    within the power and energy limits. Pumped hydro goes first, then batteries.
    """
    net = np.zeros_like(price)
    for P_mw, E_mwh, eta in ((st.phs_mw, st.phs_mwh, st.phs_eta), (st.bat_mw, st.bat_mwh, st.bat_eta)):
        if P_mw <= 0 or E_mwh <= 0:
            continue
        _, starts = np.unique(day_key, return_index=True)
        bounds = list(starts) + [len(price)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            p = price[a:b]
            order = np.argsort(p)
            lo, hi = 0, len(order) - 1
            ch = np.zeros(b - a); dis = np.zeros(b - a)
            e_left = E_mwh
            while lo < hi and e_left > 1e-6:
                i, j = order[lo], order[hi]
                if p[j] * eta - p[i] <= min_spread:
                    break
                x = min(P_mw - ch[i], (P_mw - dis[j]) / eta, e_left)
                if x <= 1e-6:
                    if ch[i] >= P_mw - 1e-6:
                        lo += 1
                    else:
                        hi -= 1
                    continue
                ch[i] += x; dis[j] += x * eta; e_left -= x
                if ch[i] >= P_mw - 1e-6:
                    lo += 1
                if dis[j] >= P_mw - 1e-6:
                    hi -= 1
            net[a:b] += ch - dis
    return net


@dataclass
class Case:
    """Everything the clearing needs for a set of hours."""
    index: pd.DatetimeIndex          # UTC hours
    load: np.ndarray
    wind: np.ndarray
    solar: np.ndarray
    mr: np.ndarray                   # non-thermal must-run (biomass, hydro, other RES, other conventional)
    day_idx: np.ndarray              # row in T / cref for each hour
    T: np.ndarray                    # (ndays, G) thermal curve incl. thermal must-run and DR
    cref: np.ndarray                 # (ndays,)
    storage: Storage
    days: pd.DatetimeIndex = field(default=None)
    # forward runs: non-curtailable solar stock frozen at its calibration-period capacity, so the
    # non-curtailable share of solar = phi * min(1, C_freeze / C_t) (new PV is curtailable at negative
    # prices: EEG 2023 s.51, Solarspitzengesetz Feb 2025). None = phi applies to all solar (backtest).
    sol_scale: np.ndarray | None = None
    # neighbour block: hourly anchor price (EUR/MWh) of the net-import curve. None = the German gas
    # anchor c_ref (original design). Built in src/neighbours.py.
    anchor: np.ndarray | None = None


def run(case: Case, P: Params, with_storage: bool = True) -> pd.DataFrame:
    NI = None if case.anchor is not None else np.stack([import_curve(c, P) for c in case.cref])
    kw = dict(sol_scale=case.sol_scale, anchor=case.anchor)
    p0, p, m = clear(case.load, case.mr, case.wind, case.solar, case.day_idx, case.T, NI, P, **kw)
    st = np.zeros_like(p)
    if with_storage:
        day_key = case.index.tz_convert(BERLIN).normalize().asi8
        st = storage_dispatch(p, day_key, case.storage)
        p0, p, m = clear(case.load + st, case.mr, case.wind, case.solar, case.day_idx, case.T, NI, P, **kw)
    # net imports at the clearing price (for reporting)
    anc = case.anchor if case.anchor is not None else case.cref[case.day_idx]
    ni = np.clip(P.ni0 + P.ni_k * (np.clip(p0, -500, 4000) - anc), -P.ex_max, P.ni_max)
    return pd.DataFrame({"price": p, "price_pre_markup": p0, "margin": m, "storage_net": st,
                         "net_import": ni}, index=case.index)
