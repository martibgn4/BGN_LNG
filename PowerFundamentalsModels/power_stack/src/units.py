"""Unit conversions and time handling. Every number here is a stated assumption, cited in SOURCES.md.

Conventions
- Time: UTC internally (tz-aware pandas index). Europe/Berlin only for hour-of-day plots.
- Power and gas prices EUR/MWh; EUA EUR/t; coal converted to EUR/MWh thermal.
- Gas prices (TTF) are HHV (gross calorific value). Plant efficiencies are LHV (net).
"""
from __future__ import annotations

import pandas as pd

BERLIN = "Europe/Berlin"

# API2 coal: 6,000 kcal/kg NAR (the API2 spec). 6,000 kcal/kg x 4.1868 kJ/kcal = 25.12 GJ/t = 6.978 MWh/t.
KCAL_TO_KJ = 4.1868
API2_KCAL_PER_KG = 6000.0
API2_MWH_PER_T = API2_KCAL_PER_KG * KCAL_TO_KJ / 3600.0   # = 6.978 MWh_th/t

# Natural gas LHV/HHV ratio. ~0.9 (0.901 for typical H-gas); the brief says "about 0.9".
GAS_LHV_PER_HHV = 0.9


def coal_usd_t_to_eur_mwh(usd_per_t: pd.Series | float, eurusd: pd.Series | float) -> pd.Series | float:
    """API2 USD/t -> EUR/MWh_th. eurusd is USD per EUR (EUR Curncy quote, e.g. 1.10)."""
    return usd_per_t / eurusd / API2_MWH_PER_T


def gas_hhv_to_lhv_price(eur_mwh_hhv: pd.Series | float) -> pd.Series | float:
    """A price per MWh(HHV) expressed per MWh(LHV): each MWh_LHV needs 1/0.9 MWh_HHV."""
    return eur_mwh_hhv / GAS_LHV_PER_HHV


def srmc_gas(ttf_hhv: float, eta_lhv: float, eua: float, ef_t_per_mwh_lhv: float = 0.202, vom: float = 0.0) -> float:
    """Short-run marginal cost of a gas unit with LHV efficiency, TTF quoted HHV.

    ef: tCO2 per MWh of fuel on an LHV basis (0.202 t/MWh_LHV is the IPCC default 56.1 t/TJ_NCV).
    """
    fuel_lhv = gas_hhv_to_lhv_price(ttf_hhv)
    return fuel_lhv / eta_lhv + ef_t_per_mwh_lhv / eta_lhv * eua + vom


def to_utc(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if idx.tz is None:
        raise ValueError("naive timestamps are not allowed; localize first")
    return idx.tz_convert("UTC")


def local_day_periods(day: str, freq: str = "h") -> int:
    """Number of hours (freq='h') or quarter-hours (freq='15min') in a Europe/Berlin calendar day."""
    start = pd.Timestamp(day, tz=BERLIN)
    end = pd.Timestamp((start + pd.DateOffset(days=1)).date(), tz=BERLIN)
    return len(pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq=freq, inclusive="left"))


def local_hour_to_utc(day: pd.Timestamp, hour_ending_label: int, repeated: bool = False) -> pd.Timestamp | None:
    """Delivery start (UTC) of the EPEX hour 'hour_ending_label' (1..24) on a Europe/Berlin day.

    EPEX numbers hours by local wall-clock start (01 = 00:00-01:00). On the spring DST day, 02:00-03:00
    does not exist -> None. On the autumn day, 02:00-03:00 happens twice: repeated=False is the first
    (CEST, UTC+2), repeated=True the second (CET, UTC+1).
    """
    h = hour_ending_label - 1
    naive = pd.Timestamp(day.date()) + pd.Timedelta(hours=h)
    try:
        ts = naive.tz_localize(BERLIN, ambiguous=not repeated, nonexistent="raise")
    except Exception:   # NonExistentTimeError
        return None
    return ts.tz_convert("UTC")
