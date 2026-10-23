"""LNG morning brief analytics: contract rules, fixed-contract changes, netbacks, storage projection, run selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.brief import analytics as A
from ttf_forecaster.brief.data import BriefData, brief_config


@pytest.fixture(scope="module")
def cfg() -> dict:
    return brief_config()


def _bundle(obs: pd.DataFrame, curves: dict[str, pd.DataFrame] | None = None, fc: pd.DataFrame | None = None) -> BriefData:
    return BriefData(as_of=pd.Timestamp("2026-10-23 06:00", tz="UTC"), curves=curves or {},
                     units={"TTF": "EUR/MWh", "JKM": "USD/MMBtu", "HH": "USD/MMBtu"}, obs=obs,
                     forecasts=fc if fc is not None else pd.DataFrame(), contracts=pd.DataFrame())


def test_seasons_after_october_2026() -> None:
    s = A.seasons(pd.Timestamp("2026-10-16"))
    assert list(s) == ["Q1-27", "Sum-27", "Win-27", "Cal-27"]
    assert s["Sum-27"][0] == pd.Timestamp("2027-04-01") and s["Win-27"][-1] == pd.Timestamp("2028-03-01")
    assert len(s["Cal-27"]) == 12


def test_expiry_rules_for_hubs_without_vendor_dates(cfg: dict) -> None:
    m = pd.DatetimeIndex(["2026-12-01", "2027-01-01"])
    jkm = A.last_trade_dates("JKM", m, pd.DataFrame(), cfg)
    assert jkm.iloc[0] == pd.Timestamp("2026-11-13")  # 15 Nov 2026 is a Sunday -> Friday 13th
    assert jkm.iloc[1] == pd.Timestamp("2026-12-15")
    brent = A.last_trade_dates("Brent", m, pd.DataFrame(), cfg)
    assert brent.iloc[0] == pd.Timestamp("2026-10-30")  # last business day two months before delivery


def test_fixed_change_never_crosses_a_roll() -> None:
    idx = pd.bdate_range("2026-10-01", periods=6)
    w = pd.DataFrame({pd.Timestamp("2026-11-01"): [10, 11, 12, 13, 14, 15.0],
                      pd.Timestamp("2026-12-01"): [50, 50, 50, 50, 50, 60.0]}, index=idx)
    assert A.fixed_change(w, pd.Timestamp("2026-11-01"), 5) == 5.0
    assert A.fixed_change(w, pd.Timestamp("2026-12-01"), 1) == 10.0
    assert np.isnan(A.fixed_change(w, pd.Timestamp("2027-01-01"), 1))


def test_despike_drops_isolated_bad_print_only() -> None:
    s = pd.Series(3500.0 + np.arange(30), index=pd.date_range("2026-09-20", periods=30))
    s.iloc[15] = 103_637.0
    out = A.despike(s)
    assert len(out) == 29 and out.max() < 4000


def test_daily_drops_partial_days() -> None:
    vt = pd.date_range("2026-10-23 00:00", periods=24 * 3 - 10, freq="h", tz="Europe/Amsterdam").tz_convert("UTC")
    run = pd.DataFrame({"valid_time": vt, "value": 1.0})
    d = A.daily(run)
    assert len(d) == 2  # the third day has only 14 of 24 hours


def test_latest_two_runs_takes_previous_day(cfg: dict) -> None:
    rows = []
    for it in ["2026-10-21 00:00", "2026-10-21 12:00", "2026-10-22 00:00"]:
        for k in range(5):
            rows.append({"series_id": "x", "model": "M", "member": "m", "issue_time": pd.Timestamp(it, tz="UTC"),
                         "valid_time": pd.Timestamp(it, tz="UTC") + pd.Timedelta(days=k), "value": float(k)})
    last, prev = A.latest_two_runs(pd.DataFrame(rows), "x", "M", "m")
    assert last["issue_time"].iloc[0] == pd.Timestamp("2026-10-22", tz="UTC")
    assert prev["issue_time"].iloc[0] == pd.Timestamp("2026-10-21 00:00", tz="UTC")


def test_arb_strip_netbacks_follow_the_configured_freight_model(cfg: dict) -> None:
    d = pd.DatetimeIndex([pd.Timestamp("2026-10-16")])
    months = pd.date_range("2026-11-01", periods=16, freq="MS")
    ttf = pd.DataFrame([np.full(len(months), 34.12142)], index=d, columns=months)  # = 10 $/MMBtu at EURUSD 1.0
    jkm = pd.DataFrame([np.full(len(months), 12.0)], index=d, columns=months)
    hh = pd.DataFrame([np.full(len(months), 3.0)], index=d, columns=months)
    obs = pd.DataFrame({"fx.eurusd.spot_usd_per_eur": [1.0], "freight.blng2_usg_cont.front_future_usd_per_d": [35_000.0],
                        "freight.blng3_usg_jpn.front_future_usd_per_d": [70_000.0]}, index=d)
    out = A.arb_strip(_bundle(obs, {"TTF": ttf, "JKM": jkm, "HH": hh}), cfg)
    r = cfg["freight"]["routes"]
    c_eu = 35_000 * r["usg_nwe"]["round_trip_days"] / cfg["freight"]["delivered_mmbtu"] + r["usg_nwe"]["other_costs_usd_mmbtu"] \
        + cfg["freight"]["regas_usd_mmbtu"]
    c_as = 70_000 * r["usg_nasia"]["round_trip_days"] / cfg["freight"]["delivered_mmbtu"] + r["usg_nasia"]["other_costs_usd_mmbtu"]
    first = out.iloc[0]
    assert first["month"] == pd.Timestamp("2026-12-01")  # JKM prompt after the 15 Oct expiry
    assert first["netback_eu"] == pytest.approx(10.0 - c_eu, abs=1e-6)
    assert first["asia_minus_eu"] == pytest.approx((12.0 - c_as) - (10.0 - c_eu), abs=1e-6)
    assert first["us_margin"] == pytest.approx(max(10.0 - c_eu, 12.0 - c_as) - 1.15 * 3.0, abs=1e-6)


def test_storage_projection_replays_prior_winters(cfg: dict) -> None:
    idx = pd.date_range("2020-04-01", "2026-10-17", freq="D")
    doy = idx.dayofyear.to_numpy()
    inv = 600 + 400 * np.sin(2 * np.pi * (doy - 100) / 365.25)
    obs = pd.DataFrame({"storage.eu.inventory_twh": inv, "storage.eu.working_gas_volume_twh": 1100.0,
                        "storage.eu.injection_gwhd": 1.0, "storage.eu.withdrawal_gwhd": 0.0}, index=idx)
    st = A.storage_view(_bundle(obs), {**cfg, "storage": {**cfg["storage"], "countries": []}})
    assert st["end"] == pd.Timestamp("2027-03-31")
    for y, path in st["proj"].items():
        hist = obs["storage.eu.inventory_twh"]
        a, z = pd.Timestamp("2026-10-17") - pd.DateOffset(years=2026 - y), pd.Timestamp("2027-03-31") - pd.DateOffset(years=2026 - y)
        expect = 100 * (inv[-1] + hist.loc[z] - hist.loc[a]) / 1100.0
        assert path.dropna().iloc[-1] == pytest.approx(expect, rel=1e-9)
    assert st["cur"] == pytest.approx(100 * inv[-1] / 1100.0)
