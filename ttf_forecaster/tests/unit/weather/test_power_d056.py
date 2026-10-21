"""D-056 power columns on SYNTHETIC frames (Amendment 1 of docs/feature_signs.md).

Covers: gas burn (one rule per country, all countries on a day), observed residual load, the DE
renewable normal built from the same forecast, the day-ahead visibility rule, BSRCH outage-plan
vintages, the Nordpool quality rule, grade C exclusion and a leakage canary. Nothing here is real data.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from ttf_forecaster.data.base import FORECAST_SCHEMA, DataBundle, empty_frame
from ttf_forecaster.features import power as P
from ttf_forecaster.settings import CONFIG_DIR, load_config

from .conftest import bundle, make_fc, make_obs, origins

EFF = {"gas_plant_efficiency": 0.5}  # SYNTHETIC efficiency: 1000 MW x 24 / 1000 / 0.5 = 48 GWh/d per country
AMS = "Europe/Amsterdam"
HIST = pd.date_range("2018-01-01", "2024-01-25", freq="D")
PRIOR_FC = pd.date_range("2018-01-01", "2023-12-31", freq="D")
ORIG = origins("2024-01-15", "2024-01-15")  # 19:00 Amsterdam = 18:00 UTC
LAG_ACT = pd.Timedelta(days=1, hours=8)  # actual for local day D published D+1 08:00 UTC (store: 10:00 CET)
LAG_FC = pd.Timedelta(hours=8)  # store stamp: delivery day 08:00 Amsterdam = 06:00 UTC of D


def ev(days) -> pd.DatetimeIndex:  # the store's convention: local midnight, in UTC (22:00 CET-summer, 23:00 winter)
    return pd.DatetimeIndex(days).tz_localize(AMS).tz_convert("UTC")


def base_obs(*, de_gas_extra_2024: float = 0.0, load_extra_2024: float = 0.0) -> pd.DataFrame:
    """Flat, prior-years-identical history; 2024 can be shifted for one series to create an anomaly."""
    parts = []
    for geo in ("de", "fr", "nl", "gb"):
        extra = de_gas_extra_2024 if geo == "de" else 0.0
        vals = 1000.0 + extra * (HIST >= pd.Timestamp("2024-01-01"))
        parts.append(make_obs(f"power.{geo}.gen_gas_mw", ev(HIST), vals, LAG_ACT, "MW"))
    parts.append(make_obs("gas.es.power_burn_gwhd", ev(HIST), 200.0, LAG_ACT, "GWh/d"))
    parts.append(make_obs("gas.it.power_burn_gwhd", ev(HIST), 600.0, LAG_ACT, "GWh/d"))
    parts.append(make_obs("power.de.load_act_mw", ev(HIST),
                          50000.0 + load_extra_2024 * (HIST >= pd.Timestamp("2024-01-01")),
                          LAG_ACT, "MW"))
    parts.append(make_obs("power.de.wind_total_gen_mw", ev(HIST), 10000.0, LAG_ACT, "MW"))
    parts.append(make_obs("power.de.solar_gen_mw", ev(HIST), 5000.0, LAG_ACT, "MW"))
    # Day-ahead forecasts are OBSERVATION rows in the store (they are not in the forecast partition).
    fc_days = pd.date_range("2018-01-01", "2024-01-25", freq="D")
    parts += [
        make_obs("power.de.wind_onshore_fc_mw", ev(fc_days), 7000.0, LAG_FC, "MW"),
        make_obs("power.de.wind_offshore_fc_mw", ev(fc_days), 3000.0, LAG_FC, "MW"),
        make_obs("power.de.solar_fc_tennet_mw", ev(fc_days), 3000.0, LAG_FC, "MW"),
        make_obs("power.de.solar_fc_50hertz_mw", ev(fc_days), 1000.0, LAG_FC, "MW"),
        make_obs("power.de.solar_fc_amprion_mw", ev(fc_days), 1000.0, LAG_FC, "MW"),
    ]
    return pd.concat(parts, ignore_index=True)


def base_bundle(obs: pd.DataFrame | None = None, fc: pd.DataFrame | None = None) -> DataBundle:
    return bundle(base_obs() if obs is None else obs,
                  empty_frame(FORECAST_SCHEMA) if fc is None else fc)


def run(b: DataBundle, o: pd.DatetimeIndex = ORIG, params: dict | None = None) -> pd.DataFrame:
    return P.build_power_features(b, o, {"economics": EFF, **(params or {})})


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def test_local_day_maps_the_store_convention_to_the_delivery_day() -> None:
    # local midnight is 23:00 UTC of the day before in winter and 22:00 UTC in summer
    got = P.local_day(pd.DatetimeIndex(["2024-01-14T23:00Z", "2024-07-14T22:00Z"]), AMS)
    assert list(got) == [pd.Timestamp("2024-01-15", tz="UTC"), pd.Timestamp("2024-07-15", tz="UTC")]


def test_gas_burn_conversion_is_mw_times_24_over_efficiency() -> None:
    assert P.gas_burn_gwh_per_day(1000.0, 0.5) == pytest.approx(48.0)


# --------------------------------------------------------------------------------------------------
# Gas burn
# --------------------------------------------------------------------------------------------------


class TestGasBurn:
    def test_flat_history_gives_zero_and_a_positive_shock_is_positive(self) -> None:
        flat = run(base_bundle())
        assert flat["power__gas_burn_vs_normal_gwhd"].iloc[0] == pytest.approx(0.0, abs=1e-9)
        shocked = run(base_bundle(obs=base_obs(de_gas_extra_2024=500.0)))
        # DE +500 MW on all 2024 days -> +24 GWh/d per day, the same in the 7-day window
        assert shocked["power__gas_burn_vs_normal_gwhd"].iloc[0] == pytest.approx(24.0)
        assert shocked.attrs["units"]["power__gas_burn_vs_normal_gwhd"] == "GWh/d"

    def test_one_country_missing_on_a_window_day_gives_nan_not_zero(self) -> None:
        obs = base_obs()
        drop = (obs["series_id"] == "power.nl.gen_gas_mw") & (obs["event_time"] == ev(["2024-01-12"])[0])
        f = run(base_bundle(obs=obs[~drop].reset_index(drop=True)))
        assert np.isnan(f["power__gas_burn_vs_normal_gwhd"].iloc[0])
        assert f.attrs["flags"]["power__gas_burn_vs_normal_gwhd"]

    def test_grade_c_component_never_enters_the_total(self) -> None:
        obs = base_obs()
        obs.loc[obs["series_id"] == "power.de.gen_gas_mw", "pit_grade"] = "C"
        f = run(base_bundle(obs=obs))
        assert np.isnan(f["power__gas_burn_vs_normal_gwhd"].iloc[0])

    def test_null_efficiency_gives_nan_with_reason(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        cfg_dir = tmp_path / "configs"
        shutil.copytree(CONFIG_DIR, cfg_dir, ignore=shutil.ignore_patterns("local*"))
        pfile = cfg_dir / "sources" / "power.yaml"
        data = yaml.safe_load(pfile.read_text(encoding="utf-8"))
        data["economics"]["gas_plant_efficiency"]["value"] = None
        pfile.write_text(yaml.safe_dump(data), encoding="utf-8")
        load_config.cache_clear()
        f = P.build_power_features(base_bundle(), ORIG, {"config_dir": str(cfg_dir)})
        assert np.isnan(f["power__gas_burn_vs_normal_gwhd"].iloc[0])
        reason = next(iter(f.attrs["flags"]["power__gas_burn_vs_normal_gwhd"].values()))
        assert reason == "requires_user_input:gas_plant_efficiency"
        load_config.cache_clear()

    def test_normal_is_built_from_prior_years_only(self) -> None:
        """Shifting only PRIOR years (before the gas year) moves the normal, not the window value:
        the anomaly is -24 GWh/d (value 992 vs normal 1016), the mirror of the 2024 shock."""
        f_prior = base_obs()
        prior = f_prior["series_id"].eq("power.de.gen_gas_mw") & (f_prior["event_time"] < ev(["2023-06-01"])[0])
        f_prior.loc[prior, "value"] += 500.0
        f = run(base_bundle(obs=f_prior))
        assert f["power__gas_burn_vs_normal_gwhd"].iloc[0] == pytest.approx(-24.0)


# --------------------------------------------------------------------------------------------------
# Renewables: the normal is the same forecast, and the day-ahead visibility rule
# --------------------------------------------------------------------------------------------------


class TestRenewables:
    def test_solar_normal_is_the_three_tso_forecast_not_the_national_actual(self) -> None:
        f = run(base_bundle())
        assert f["power__de_solar_fc_anom_gw"].iloc[0] == pytest.approx(0.0, abs=1e-9)
        # national actual solar is wildly different; the anomaly must not move
        obs = base_obs()
        obs.loc[obs["series_id"] == "power.de.solar_gen_mw", "value"] = 0.0
        g = run(base_bundle(obs=obs))
        assert g["power__de_solar_fc_anom_gw"].iloc[0] == pytest.approx(0.0, abs=1e-9)

    def test_wind_forecast_not_visible_before_the_day_ahead_rule_time(self) -> None:
        # Delivery 16 Jan becomes visible at 15 Jan 18:00 Brussels (= 17:00 UTC).
        o = pd.DatetimeIndex([pd.Timestamp("2024-01-15 16:00", tz=AMS),
                              pd.Timestamp("2024-01-15 19:00", tz=AMS)])
        f = run(base_bundle(), o)
        assert np.isnan(f["power__de_wind_fc_gw"].iloc[0])
        assert f["power__de_wind_fc_gw"].iloc[1] == pytest.approx(10.0)

    def test_rule_moves_the_first_vintage_and_never_a_later_revision_earlier(self) -> None:
        fc = pd.DataFrame({
            "series_id": ["power.de.wind_fc_gw", "power.de.wind_fc_gw"],
            "valid_time": pd.DatetimeIndex(["2024-01-16", "2024-01-16"], tz="UTC"),
            "issue_time": pd.DatetimeIndex(["2024-01-16 06:00", "2024-01-16 10:00"], tz="UTC"),
            "publication_time": pd.DatetimeIndex(["2024-01-16 06:00", "2024-01-16 10:00"], tz="UTC"),
            "revision": [0, 1], "value": [10.0, 11.0],
        })
        out = P.apply_day_ahead_visibility(fc, {"ids": ["power.de.wind_fc_gw"], "days": -1,
                                                "time": "18:00", "tz": "Europe/Brussels"})
        assert out["publication_time"].tolist() == [pd.Timestamp("2024-01-15 17:00", tz="UTC"),
                                                    pd.Timestamp("2024-01-16 10:00", tz="UTC")]
        assert out["issue_time"].tolist() == out["publication_time"].tolist()


# --------------------------------------------------------------------------------------------------
# Observed residual load
# --------------------------------------------------------------------------------------------------


class TestResidualLoadObs:
    def test_anomaly_of_the_trailing_seven_day_mean_vs_prior_years(self) -> None:
        f = run(base_bundle(obs=base_obs(load_extra_2024=2000.0)))
        assert f["power__de_residual_load_obs_anom_gw"].iloc[0] == pytest.approx(2.0)
        assert f.attrs["units"]["power__de_residual_load_obs_anom_gw"] == "GW"

    def test_missing_actual_in_the_window_gives_nan(self) -> None:
        obs = base_obs()
        drop = (obs["series_id"] == "power.de.wind_total_gen_mw") & (obs["event_time"] == ev(["2024-01-12"])[0])
        f = run(base_bundle(obs=obs[~drop].reset_index(drop=True)))
        assert np.isnan(f["power__de_residual_load_obs_anom_gw"].iloc[0])

    def test_forecast_residual_stays_nan_without_a_national_load_forecast(self) -> None:
        f = run(base_bundle())
        assert f["power__de_residual_load_rev_gw"].isna().all()


# --------------------------------------------------------------------------------------------------
# BSRCH outage plans: visible from their publication only
# --------------------------------------------------------------------------------------------------


def _plan(issue: str, pub_hours: float, natural: float, other: float, coal: float,
          lignite: float) -> pd.DataFrame:
    issues = pd.DatetimeIndex([issue])
    pub_lag = pd.Timedelta(hours=pub_hours)
    parts = [make_fc(sid, issues, range(1, 9), lambda i, ld, v=v: v, "MW", pub_lag)  # covers +1..+8 days
             for sid, v in (("power.de.outage_natural_gas_unavail_mw", natural),
                            ("power.de.outage_other_gas_unavail_mw", other),
                            ("power.de.outage_coal_unavail_mw", coal),
                            ("power.de.outage_lignite_unavail_mw", lignite))]
    return pd.concat(parts, ignore_index=True)


class TestOutagePlans:
    def test_plan_visible_only_from_its_publication(self) -> None:
        # Plan A issued 14 Jan, published 14 Jan 06:00 UTC (visible). Plan B issued 15 Jan, published
        # 15 Jan 20:00 UTC, after the 18:00 UTC origin: must not be used.
        fc = pd.concat([_plan("2024-01-14", 6, 800.0, 200.0, 300.0, 700.0),
                        _plan("2024-01-15", 20, 5000.0, 0.0, 0.0, 0.0)], ignore_index=True)
        f = run(base_bundle(fc=fc))
        assert f["power__de_gas_unavail_next7d_gw"].iloc[0] == pytest.approx(1.0)  # 800 + 200 MW
        assert f["power__de_coal_lignite_unavail_next7d_gw"].iloc[0] == pytest.approx(1.0)
        assert f.attrs["units"]["power__de_gas_unavail_next7d_gw"] == "GW"

    def test_nan_before_any_plan_exists(self) -> None:
        fc = _plan("2024-01-14", 6, 800.0, 200.0, 300.0, 700.0)
        early = origins("2024-01-10", "2024-01-10")
        f = run(base_bundle(fc=fc), early)
        assert f["power__de_gas_unavail_next7d_gw"].isna().all()
        assert f["power__de_coal_lignite_unavail_next7d_gw"].isna().all()


# --------------------------------------------------------------------------------------------------
# Nordpool gas-generation quality rule
# --------------------------------------------------------------------------------------------------

RULE = {"applies_to": ["power.nordpool.gen_gas_mw"], "k": 5.0, "window_days": 30, "min_points": 30}


def _nordpool(extra: list[tuple[str, float]] = ()) -> pd.DataFrame:  # type: ignore[assignment]
    days = pd.date_range("2015-01-01", "2024-06-30", freq="D")
    doy = days.dayofyear.to_numpy()
    vals = 1000.0 + 300.0 * np.sin(2 * np.pi * doy / 365.0)
    frame = make_obs("power.nordpool.gen_gas_mw", ev(days), vals, LAG_ACT, "MW")
    for day, v in extra:
        frame.loc[frame["event_time"] == ev([day])[0], "value"] = v
    de = make_obs("power.de.gen_gas_mw", ev(days), vals, LAG_ACT, "MW")
    de.loc[de["event_time"] == ev(["2024-02-26"])[0], "value"] = 44000.0  # same print, a rule not scoped to it
    return pd.concat([frame, de], ignore_index=True)


class TestQualityRule:
    def test_flags_only_the_impossible_print_and_counts_it(self) -> None:
        obs, removed = P.apply_gen_quality_rule(_nordpool([("2024-02-26", 44000.0)]), RULE, AMS)
        flagged = obs.loc[obs["quality_flag"] == "outlier_suspect"]
        assert removed == {"power.nordpool.gen_gas_mw": 1}
        assert flagged["series_id"].tolist() == ["power.nordpool.gen_gas_mw"]
        assert flagged["event_time"].iloc[0] == ev(["2024-02-26"])[0]
        assert flagged["value"].isna().all()
        # The seasonal peak of the same series (about 1.3 GW) is not touched, and the other series is out of scope
        assert obs.loc[obs["series_id"] == "power.de.gen_gas_mw", "value"].max() == pytest.approx(44000.0)

    def test_a_later_spike_does_not_change_earlier_flags(self) -> None:
        a, _ = P.apply_gen_quality_rule(_nordpool([("2024-02-26", 44000.0)]), RULE, AMS)
        b, _ = P.apply_gen_quality_rule(_nordpool([("2024-02-26", 44000.0), ("2024-05-01", 40000.0)]),
                                        RULE, AMS)
        before = a["event_time"] < ev(["2024-05-01"])[0]
        ns = a["series_id"] == "power.nordpool.gen_gas_mw"
        pd.testing.assert_series_equal(a.loc[before & ns, "quality_flag"].reset_index(drop=True),
                                       b.loc[before & ns, "quality_flag"].reset_index(drop=True))

    def test_no_prior_years_means_no_judgement(self) -> None:
        obs, removed = P.apply_gen_quality_rule(_nordpool([("2015-01-05", 44000.0)]), RULE, AMS)
        assert removed == {"power.nordpool.gen_gas_mw": 0}
        assert obs.loc[obs["event_time"] == ev(["2015-01-05"])[0], "value"].iloc[0] == pytest.approx(44000.0)


# --------------------------------------------------------------------------------------------------
# Leakage canary on the D-056 columns (PIT policy section 6)
# --------------------------------------------------------------------------------------------------


def test_leakage_canary_values_published_after_the_origin_do_not_move_features() -> None:
    """Values that are NOT visible at the origin must not move the features. For the day-ahead TSO
    forecasts 'visible' means the rule time (D-1 18:00 Brussels), not the stored delivery-day stamp."""
    cut = ORIG[0].tz_convert("UTC")
    b = base_bundle(obs=base_obs(de_gas_extra_2024=500.0, load_extra_2024=2000.0),
                    fc=_plan("2024-01-14", 6, 800.0, 200.0, 300.0, 700.0))
    b2 = bundle(b.observations.copy(), b.forecasts.copy())
    tso = ["power.de.wind_onshore_fc_mw", "power.de.wind_offshore_fc_mw", "power.de.solar_fc_tennet_mw",
           "power.de.solar_fc_50hertz_mw", "power.de.solar_fc_amprion_mw"]
    is_tso = b2.observations["series_id"].isin(tso).to_numpy()
    rows_tso = b2.observations.index[is_tso]
    rule_time = (P.local_day(b2.observations.loc[rows_tso, "event_time"], AMS).tz_localize(None)
                 + pd.Timedelta(days=-1, hours=18)).tz_localize("Europe/Brussels").tz_convert("UTC")
    late_tso = rows_tso[np.asarray(rule_time > cut)]
    late_other = b2.observations.index[~is_tso & (b2.observations["publication_time"] > cut).to_numpy()]
    b2.observations.loc[late_tso.union(late_other), "value"] *= 3.0
    late_fc = b2.forecasts["publication_time"] > cut
    b2.forecasts.loc[late_fc, "value"] *= 3.0
    pd.testing.assert_frame_equal(run(b), run(b2))
