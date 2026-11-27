import pandas as pd
import pytest

from src import units
from src.data_bloomberg import _hourly_from_daily_tickers


def test_api2_energy_content():
    # 6,000 kcal/kg x 4.1868 kJ/kcal / 3600 = 6.978 MWh/t
    assert units.API2_MWH_PER_T == pytest.approx(6.978, abs=1e-3)


def test_coal_conversion():
    # 100 USD/t at EURUSD 1.10 -> 90.91 EUR/t -> 13.03 EUR/MWh_th
    assert units.coal_usd_t_to_eur_mwh(100.0, 1.10) == pytest.approx(100 / 1.10 / 6.978, rel=1e-4)


def test_gas_hhv_lhv():
    assert units.gas_hhv_to_lhv_price(36.0) == pytest.approx(40.0)
    # 55% LHV CCGT at TTF 30 (HHV), EUA 80: 33.33/0.55 + 0.202/0.55*80 = 60.61 + 29.38
    assert units.srmc_gas(30.0, 0.55, 80.0) == pytest.approx(30 / 0.9 / 0.55 + 0.202 / 0.55 * 80)


@pytest.mark.parametrize("day,hours", [("2025-03-30", 23), ("2025-10-26", 25), ("2025-06-01", 24),
                                       ("2026-03-29", 23), ("2026-10-25", 25)])
def test_dst_day_length_hours(day, hours):
    assert units.local_day_periods(day, "h") == hours


@pytest.mark.parametrize("day,qh", [("2025-10-26", 100), ("2026-03-29", 92), ("2026-01-15", 96)])
def test_dst_day_length_quarter_hours(day, qh):
    assert units.local_day_periods(day, "15min") == qh


def test_local_hour_mapping():
    d = pd.Timestamp("2025-10-26")
    first = units.local_hour_to_utc(d, 3, repeated=False)
    second = units.local_hour_to_utc(d, 3, repeated=True)
    assert first == pd.Timestamp("2025-10-26 00:00", tz="UTC")     # 02:00 CEST
    assert second == pd.Timestamp("2025-10-26 01:00", tz="UTC")    # 02:00 CET
    assert units.local_hour_to_utc(pd.Timestamp("2025-03-30"), 3) is None   # 02:00 does not exist
    assert units.local_hour_to_utc(pd.Timestamp("2025-01-15"), 1) == pd.Timestamp("2025-01-14 23:00", tz="UTC")


def test_hourly_assembly_dst():
    reg = [f"H{h:02d}" for h in range(1, 25)]
    # Bloomberg dates by auction day (D-1): these rows deliver on 2025-03-30 and 2025-10-26
    days = pd.to_datetime(["2025-03-29", "2025-10-25"])
    wide = pd.DataFrame({t: [float(i), float(i)] for i, t in enumerate(reg)}, index=days)
    wide.loc["2025-03-29", "H03"] = float("nan")     # the hour that does not exist
    wide["X"] = [float("nan"), 99.0]                  # the repeated hour on the autumn day
    s = _hourly_from_daily_tickers(wide, 24, 1, {"X": 0}, reg)
    spring = s[(s.index >= "2025-03-29 23:00") & (s.index < "2025-03-30 22:00")]
    autumn = s[(s.index >= "2025-10-25 22:00") & (s.index < "2025-10-26 23:00")]
    assert len(spring) == 23 and len(autumn) == 25
    assert s[pd.Timestamp("2025-10-26 01:00", tz="UTC")] == 99.0
    assert s.index.is_unique and str(s.index.tz) == "UTC"
