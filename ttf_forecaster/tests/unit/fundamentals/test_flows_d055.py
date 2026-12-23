"""D-055 flows wiring: Amendment 1 columns, NaN rules, prior-years normals, forecast-based
unavailable column, grades and the leakage canary. Hand-built SYNTHETIC bundles, exact values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.data.base import MARKET_TZ, SYNTHETIC_SOURCE, DataBundle, QualityFlag
from ttf_forecaster.data.fundamentals import observation_rows
from ttf_forecaster.features.flows import build_flows_features
from ttf_forecaster.fundamentals.scenarios import gas_year

from .conftest import local_origins

ORIGIN = local_origins("2021-03-15")  # gas day 2021-03-15 visible; last published gas day 2021-03-14
DAYS = pd.date_range("2016-10-01", "2021-06-30", freq="D")
CURRENT_GAS_YEAR = 2020  # gas year of 2021-03-14


def _obs(registry: dict, sid: str, days: pd.DatetimeIndex, values, *, lag: int = 1,
         revision: int = 0, grade: str | None = None) -> pd.DataFrame:
    """Rows for one registry series, published ``lag`` days after the gas day at 12:00 local."""
    days = pd.DatetimeIndex(days)
    pub = (days + pd.Timedelta(days=lag, hours=12)).tz_localize(MARKET_TZ).tz_convert("UTC")
    rows = observation_rows(registry[sid], days, np.asarray(values, dtype=float),
                            source=SYNTHETIC_SOURCE, quality_flag=QualityFlag.SYNTHETIC.value,
                            entitlement="synthetic", revision=revision, publication_time=pub)
    if grade is not None:
        rows["pit_grade"] = grade
    return rows


def _prior_vs_current(days: pd.DatetimeIndex, prior: float, current: float) -> np.ndarray:
    return np.where(gas_year(days) < CURRENT_GAS_YEAR, prior, current).astype(float)


def _fc(series_id: str, valid_days, values, *, issued_local: str, grade: str = "A",
        revision: int = 0) -> pd.DataFrame:
    """FORECAST_SCHEMA rows: one issue time, valid at local midnight of each gas day."""
    valid = pd.DatetimeIndex(pd.to_datetime(list(valid_days))).tz_localize(MARKET_TZ).tz_convert("UTC")
    issue = pd.Timestamp(issued_local, tz=MARKET_TZ).tz_convert("UTC")
    n = len(valid)
    return pd.DataFrame({
        "series_id": [series_id] * n,
        "issue_time": [issue] * n,
        "valid_time": valid,
        "lead_hours": [(v - issue).total_seconds() / 3600.0 for v in valid],
        "model": ["gassco_sheet"] * n,
        "member": ["test"] * n,
        "value": np.asarray(values, dtype=float),
        "geography": ["NO"] * n,
        "publication_time": [issue] * n,
        "ingestion_time": [issue] * n,
        "revision": np.full(n, revision, dtype="int64"),
        "unit": ["GWh/d"] * n,
        "source": ["gassco_outage_sheet"] * n,
        "quality_flag": ["synthetic"] * n,
        "entitlement": ["synthetic"] * n,
        "pit_grade": [grade] * n,
        "publication_time_estimated": [False] * n,
        "source_timezone": ["UTC"] * n,
    })


def _bundle(observations: list[pd.DataFrame], forecasts: pd.DataFrame | None = None) -> DataBundle:
    b = DataBundle.empty()
    if observations:
        b.observations = pd.concat(observations, ignore_index=True)
    if forecasts is not None:
        b.forecasts = pd.concat([b.forecasts, forecasts], ignore_index=True)
    return b


@pytest.fixture(scope="module")
def full_obs(registry) -> list[pd.DataFrame]:
    """Every observed series the D-055 columns read, daily 2016-10-01..2021-06-30."""
    i = np.arange(len(DAYS), dtype=float)
    be_prior, be_current = -100.0, -1000.0  # stored as negative offtake, as in the real store
    return [
        _obs(registry, "flow.ru.to_ce_europe_mcmd", DAYS, 100.0 + i),
        _obs(registry, "flow.ru.to_se_europe_mcmd", DAYS, 2.0 * i),
        _obs(registry, "prod.nl.gas_production_mcmd", DAYS, 50.0 + 0.1 * i),
        _obs(registry, "demand.fr.total_gwhd", DAYS, _prior_vs_current(DAYS, 100.0, 1000.0)),
        _obs(registry, "demand.be.industry_mcmd", DAYS, _prior_vs_current(DAYS, -10.0, -100.0)),
        _obs(registry, "demand.be.ldz_mcmd", DAYS, _prior_vs_current(DAYS, -80.0, -800.0)),
        _obs(registry, "demand.be.power_mcmd", DAYS, _prior_vs_current(DAYS, -10.0, -100.0)),
    ]


def _col(f: pd.DataFrame, name: str) -> float:
    return float(f[f"flows__{name}"].iloc[0])


def test_amendment_columns_present(full_obs) -> None:
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    expected = {"flows__no_flow_chg_1d_gwhd", "flows__no_flow_chg_5d_gwhd",
                "flows__supply_surprise_gwhd", "flows__supply_cum_dev_30d_twh",
                "flows__ru_to_eu_mcmd_chg5d", "flows__nl_production_chg5d_mcmd",
                "flows__demand_fr_total_vs_normal_gwhd", "flows__demand_be_total_vs_normal_mcmd",
                "flows__no_unavailable_next7d_gwhd"}
    assert expected <= set(f.columns)


def test_ru_change_is_five_day_difference_of_sum(full_obs) -> None:
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    last = pd.Timestamp("2021-03-14")
    ref = last - pd.Timedelta(days=5)
    i_last, i_ref = (last - DAYS[0]).days, (ref - DAYS[0]).days
    expected = (100.0 + i_last + 2.0 * i_last) - (100.0 + i_ref + 2.0 * i_ref)
    assert _col(f, "ru_to_eu_mcmd_chg5d") == pytest.approx(expected)


def test_nl_production_change(full_obs) -> None:
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    assert _col(f, "nl_production_chg5d_mcmd") == pytest.approx(0.5)  # 0.1 per day x 5 days


def test_ru_nan_when_one_component_missing(full_obs) -> None:
    obs = [o for o in full_obs if o["series_id"].iloc[0] != "flow.ru.to_se_europe_mcmd"]
    f = build_flows_features(_bundle(obs), ORIGIN, {})
    assert np.isnan(_col(f, "ru_to_eu_mcmd_chg5d"))  # NaN, never the CE leg alone


def test_demand_vs_normal_uses_prior_gas_years_only(full_obs) -> None:
    # Current gas year 2020 holds 1000 GWh/d, prior years 100. A normal that wrongly included the
    # current year would be (4*100 + 1000)/5 = 280 and give 720, not 900.
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    assert _col(f, "demand_fr_total_vs_normal_gwhd") == pytest.approx(900.0)


def test_demand_be_sums_components_and_corrects_stored_sign(full_obs) -> None:
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    # stored total -1000 MCM/d, read with sign -1 -> +1000; prior normal +100
    assert _col(f, "demand_be_total_vs_normal_mcmd") == pytest.approx(900.0)


def test_demand_be_missing_component_is_not_partial_sum(full_obs) -> None:
    # power missing on the last published gas day 2021-03-14 only: the day's total is NaN, so the
    # value falls back to 2021-03-13 (full total), never to the industry+LDZ partial sum.
    power = full_obs[6]
    gap = power["event_time"] != _gas_day_utc("2021-03-14")
    obs = list(full_obs[:6]) + [power.loc[gap].reset_index(drop=True)]
    f = build_flows_features(_bundle(obs), ORIGIN, {})
    assert _col(f, "demand_be_total_vs_normal_mcmd") == pytest.approx(900.0)


def test_demand_be_all_components_missing_is_nan(full_obs) -> None:
    obs = [o for o in full_obs if not o["series_id"].iloc[0].startswith("demand.be.")]
    f = build_flows_features(_bundle(obs), ORIGIN, {})
    assert np.isnan(_col(f, "demand_be_total_vs_normal_mcmd"))


def test_normal_nan_with_too_little_history(full_obs) -> None:
    # origin in gas year 2017: only 2016 is prior, below normal_min_years=3 -> NaN, not 0
    f = build_flows_features(_bundle(full_obs), local_origins("2017-03-15"), {})
    assert np.isnan(_col(f, "demand_fr_total_vs_normal_gwhd"))


def _outage_forecasts() -> pd.DataFrame:
    days = pd.date_range("2023-03-09", "2023-03-15", freq="D")
    planned = _fc("outage.no.gassco_planned_gwhd", days, np.full(7, 500.0),
                  issued_local="2023-03-05 06:00")
    unplanned = _fc("outage.no.gassco_unplanned_gwhd", days, np.full(7, 200.0),
                    issued_local="2023-03-05 06:00")
    return pd.concat([planned, unplanned], ignore_index=True)


def test_unavailable_forecast_no_row_before_first_snapshot_and_no_back_fill() -> None:
    b = _bundle([], _outage_forecasts())
    origins = local_origins("2023-03-04", "2023-03-08")
    col = "flows__no_unavailable_next7d_gwhd"
    f = build_flows_features(b, origins, {})
    assert np.isnan(f[col].iloc[0])  # 2023-03-04: snapshot not yet published, no back-fill
    assert f[col].iloc[1] == pytest.approx(700.0)  # 500 planned + 200 unplanned, all 7 days


def test_unavailable_forecast_needs_every_day_of_window() -> None:
    fc = _outage_forecasts()
    fc = fc.loc[~((fc["series_id"] == "outage.no.gassco_unplanned_gwhd")
                  & (fc["valid_time"] == pd.Timestamp("2023-03-12", tz=MARKET_TZ).tz_convert("UTC")))]
    f = build_flows_features(_bundle([], fc), local_origins("2023-03-08"), {})
    assert np.isnan(f["flows__no_unavailable_next7d_gwhd"].iloc[0])  # one day missing -> NaN


def test_unavailable_forecast_latest_issue_wins_and_grade_c_excluded() -> None:
    later = _fc("outage.no.gassco_planned_gwhd", pd.date_range("2023-03-09", "2023-03-15"),
                np.zeros(7), issued_local="2023-03-07 06:00", revision=1)
    grade_c = _fc("outage.no.gassco_planned_gwhd", pd.date_range("2023-03-09", "2023-03-15"),
                  np.full(7, 9999.0), issued_local="2023-03-07 12:00", grade="C")
    fc = pd.concat([_outage_forecasts(), later, grade_c], ignore_index=True)
    f = build_flows_features(_bundle([], fc), local_origins("2023-03-08"), {})
    # the 07 March run (planned 0) supersedes the 05 March run; the grade C run is never read
    assert f["flows__no_unavailable_next7d_gwhd"].iloc[0] == pytest.approx(200.0)


def test_unavailable_forecast_grade_is_a() -> None:
    f = build_flows_features(_bundle([], _outage_forecasts()), local_origins("2023-03-08"), {})
    assert f.attrs["pit_grade"]["flows__no_unavailable_next7d_gwhd"] == "A"


def test_grades_propagate_per_column(full_obs) -> None:
    f = build_flows_features(_bundle(full_obs), ORIGIN, {})
    g = f.attrs["pit_grade"]
    assert g["flows__ru_to_eu_mcmd_chg5d"] == "B"
    assert g["flows__nl_production_chg5d_mcmd"] == "B"
    assert g["flows__demand_fr_total_vs_normal_gwhd"] == "B"
    assert g["flows__demand_be_total_vs_normal_mcmd"] == "B"


def test_grade_c_observation_never_enters(registry, full_obs) -> None:
    # a grade C revision of the last visible gas days, published before the origin: must be ignored
    days = pd.date_range("2021-03-01", "2021-03-14", freq="D")
    ru_c = _obs(registry, "flow.ru.to_ce_europe_mcmd", days, np.full(len(days), 1e6), grade="C",
                revision=1)
    f = build_flows_features(_bundle(full_obs + [ru_c]), ORIGIN, {})
    clean = build_flows_features(_bundle(full_obs), ORIGIN, {})
    pd.testing.assert_frame_equal(f, clean)


def test_leakage_canary_new_columns(registry, full_obs) -> None:
    # (a) rows published after the 2021 origin must not move its values
    future_days = pd.date_range("2021-03-15", "2021-06-30", freq="D")
    poisoned = [_obs(registry, "demand.fr.total_gwhd", future_days, np.full(len(future_days), 9e5)),
                _obs(registry, "flow.ru.to_se_europe_mcmd", future_days, np.full(len(future_days), 9e5)),
                _obs(registry, "demand.be.power_mcmd", future_days, np.full(len(future_days), -9e5))]
    pd.testing.assert_frame_equal(build_flows_features(_bundle(full_obs), ORIGIN, {}),
                                  build_flows_features(_bundle(full_obs + poisoned), ORIGIN, {}))
    # (b) a sheet issued after the 2023 origin must not change its unavailable value
    o = local_origins("2023-03-08")
    late = _fc("outage.no.gassco_unplanned_gwhd", pd.date_range("2023-03-09", "2023-03-15"),
               np.full(7, 9e5), issued_local="2023-03-08 23:00")
    base = build_flows_features(_bundle([], _outage_forecasts()), o, {})
    alt = build_flows_features(_bundle([], pd.concat([_outage_forecasts(), late], ignore_index=True)),
                               o, {})
    pd.testing.assert_frame_equal(base, alt)
    assert base["flows__no_unavailable_next7d_gwhd"].iloc[0] == pytest.approx(700.0)


def test_synthetic_world_without_new_series_is_nan_not_zero(bundle) -> None:
    f = build_flows_features(bundle, local_origins("2022-01-12", "2022-06-15"), {})
    for name in ["ru_to_eu_mcmd_chg5d", "nl_production_chg5d_mcmd", "demand_fr_total_vs_normal_gwhd",
                 "demand_be_total_vs_normal_mcmd", "no_unavailable_next7d_gwhd"]:
        assert f[f"flows__{name}"].isna().all()


def _gas_day_utc(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz=MARKET_TZ).tz_convert("UTC")
