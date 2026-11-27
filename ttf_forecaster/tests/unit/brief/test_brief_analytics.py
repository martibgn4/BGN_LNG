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


def test_yield_changes_are_in_basis_points_against_calendar_lags() -> None:
    idx = pd.bdate_range("2025-01-01", "2026-10-23")
    s = pd.Series(np.linspace(3.0, 4.0, len(idx)), index=idx)
    obs = pd.DataFrame({"rates.us.govt_2y_pct": s, "rates.us.govt_10y_pct": s + 0.5, "rates.us.govt_30y_pct": s + 1.0},
                       index=idx)
    t = A.yields_table(_bundle(obs))
    r = t.loc[t["tenor"] == "10Y"].iloc[0]
    assert r["last"] == pytest.approx(4.5)
    assert r["chg_1d_bp"] == pytest.approx(100 * (s.iloc[-1] - s.iloc[-2]))
    assert r["chg_1y_bp"] == pytest.approx(100 * (s.iloc[-1] - s.loc[: idx[-1] - pd.Timedelta(days=365)].iloc[-1]))
    sl = A.slopes_table(_bundle(obs))
    assert sl.loc[sl["slope"] == "2s10s", "last_bp"].iloc[0] == pytest.approx(50.0)


def test_cot_ttf_open_interest_is_the_sum_of_category_longs() -> None:
    idx = pd.date_range("2026-01-02", periods=60, freq="W-FRI")
    obs = pd.DataFrame({"cot.ttf.mm_net_mwh": 20.0, "cot.ttf.mm_long_mwh": 30.0, "cot.ttf.mm_short_mwh": 10.0,
                        "cot.ttf.pm_net_mwh": -5.0, "cot.ttf.pm_long_mwh": 40.0, "cot.ttf.sd_net_mwh": -15.0,
                        "cot.ttf.sd_long_mwh": 20.0, "cot.ttf.or_net_mwh": 0.0, "cot.ttf.or_long_mwh": 10.0,
                        "cot.ttf.eu_net_mwh": 0.0, "cot.ttf.eu_long_mwh": 0.0}, index=idx)
    f = A.cot_frame(_bundle(obs), "TTF")
    assert (f["oi"] == 100.0).all()
    p = A.cot_pct(f)
    assert p["mm_net"].iloc[-1] == pytest.approx(20.0) and p["mm_long"].iloc[-1] == pytest.approx(30.0)
    s = A.cot_summary(_bundle(obs))
    assert s.loc[0, "market"] == "TTF" and s.loc[0, "chg_1w_pp"] == pytest.approx(0.0)


def test_liquefaction_timeline_counts_trains_between_start_and_offline() -> None:
    from ttf_forecaster.brief import liquefaction as Q

    raw = pd.DataFrame({
        "liquefactionTrainId": [1, 2, 3, 4], "liquefactionProject": ["A LNG", "B LNG", "C LNG", "D LNG"],
        "liquefactionTrain": ["A T1", "B T1", "C T1", "D T1"], "capacity_mtpa": [5.0, 3.0, 4.0, 2.0],
        "supplyMarket": ["US Gulf of Mexico", "Qatar", "US Atlantic Coast", "Canada Pacific Coast"],
        "trainStatus": ["Existing", "Offline", "Under Construction", "Canceled"],
        "estimatedStartDate": pd.to_datetime(["2020-01-01", "2018-01-01", "2027-06-01", "2027-01-01"]),
        "announcedStartDate": pd.to_datetime(["2020-01-01", "2018-01-01", "2027-01-01", "2027-01-01"]),
        "offlineDate": pd.to_datetime([None, "2025-01-01", None, None]),
        "statusModifiedDate": pd.to_datetime([None, None, None, None]),
        "latestAnnouncedFinalInvestmentDecisionDate": pd.to_datetime(["2016-01-01"] * 4), "riskFactorOverall": [1, 1, 1, 1]})
    d = Q.prepare(raw)
    assert set(d["country"]) == {"United States", "Qatar", "Canada"}
    tl = Q.timeline(d, "est", "2024-06-01", "2027-07-01").sum(axis=1)
    assert tl.loc["2024-06-01"] == 8.0      # A + B (B offline from 2025)
    assert tl.loc["2026-10-01"] == 5.0      # A only; C not started; D cancelled never counts
    assert tl.loc["2027-07-01"] == 9.0      # A + C after its S&P estimated start
    assert Q.timeline(d, "ann", "2027-02-01", "2027-02-01").sum(axis=1).iloc[0] == 9.0  # announced date is earlier
    s = Q.summary(d, pd.Timestamp("2026-10-26"))
    assert s["operating"] == 5.0 and s["add_12m"] == 4.0 and s["firm_total"] == 4.0


def test_disruption_overlay_caps_capacity_at_observed_exports() -> None:
    from ttf_forecaster.brief import liquefaction as Q

    months = pd.date_range("2026-01-01", "2027-06-01", freq="MS")
    nameplate = pd.DataFrame({"Qatar": 77.4, "Australia": 85.0}, index=months)
    days = pd.date_range("2025-10-01", "2026-10-25", freq="D")
    ex = pd.Series(np.where(days < pd.Timestamp("2026-03-04"), 80e6 / 365, 12e6 / 365), index=days)  # t/d
    spec = {"start": "2026-03-04", "end": None, "window_days": 30}
    out, det = Q.disruption_overlay(nameplate, {"Qatar": ex}, spec, pd.Timestamp("2026-10-26"))
    assert out.loc["2026-02-01", "Qatar"] == 77.4                      # before: nameplate
    assert out.loc["2026-06-01", "Qatar"] == pytest.approx(12.0)       # during: observed, annualised
    assert out.loc["2027-06-01", "Qatar"] == pytest.approx(12.0)       # ahead: last 30 days held flat (no end)
    assert 12.0 < out.loc["2026-03-01", "Qatar"] < 77.4                # start month blends pre-disruption days
    assert (out["Australia"] == 85.0).all()                            # unaffected countries untouched
    assert det["Qatar"]["available"] == pytest.approx(12.0) and det["Qatar"]["pre_disruption"] == pytest.approx(80.0)
    out2, _ = Q.disruption_overlay(nameplate, {"Qatar": ex}, {**spec, "end": "2027-01-01"}, pd.Timestamp("2026-10-26"))
    assert out2.loc["2027-02-01", "Qatar"] == 77.4                     # nameplate again from the end date


def test_options_table_volumes_and_put_call_ratios() -> None:
    idx = pd.bdate_range("2026-08-03", periods=40)
    obs = pd.DataFrame({"opt.ttf.call_volume_lots": 100.0, "opt.ttf.put_volume_lots": 50.0,
                        "opt.ttf.call_oi_lots": 1000.0, "opt.ttf.put_oi_lots": 1200.0}, index=idx)
    obs.iloc[-1, obs.columns.get_loc("opt.ttf.call_volume_lots")] = 250.0   # a busy last session
    t = A.options_table(_bundle(obs))
    r = t.loc[t["market"] == "TTF"].iloc[0]
    assert r["total"] == 300.0 and r["avg20"] == pytest.approx(150.0)
    assert r["vs_avg20_pct"] == pytest.approx(100.0)
    assert r["pc_day"] == pytest.approx(0.2) and r["pc_oi"] == pytest.approx(1.2)
    assert r["oi_total"] == 2200.0


def test_moc_flow_nets_outrights_and_balances_to_zero(cfg: dict) -> None:
    prod = {"Platts APAC LNG Derivatives": "JKM_BASE", "Platts APAC LNG Derivatives - NextDay": "JKM_NEXT"}
    src = {"products": prod, "lot_mmbtu": 10000, "cargo_mmbtu": 3400000}
    t = pd.DataFrame([  # (time, product, lots, buyer, seller)
        ("2026-10-20 08:29", "Platts APAC LNG Derivatives", 50, "AAA", "BBB"),
        ("2026-10-21 08:29", "Platts APAC LNG Derivatives - NextDay", 30, "BBB", "CCC"),
        ("2026-10-21 08:29", "Platts APAC LNG Derivatives Spr", 99, "AAA", "CCC"),   # spread: left out
        ("2026-10-22 08:29", "Platts APAC LNG Derivatives", 20, "CCC", "AAA"),
    ], columns=["update_time", "product", "order_quantity", "buyer_mnemonic", "seller_mnemonic"])
    t["update_time"] = pd.to_datetime(t["update_time"])
    b = _bundle(pd.DataFrame())
    b.moc = t
    m = A.moc_flow(b, cfg, src)
    h = m["history"]
    assert m["sessions"] == 3 and m["lots_per_cargo"] == pytest.approx(340.0)
    assert h.loc["AAA"].tolist() == [50, 50, 30]
    assert h.loc["BBB"].tolist() == [-50, -20, -20]
    assert (h.sum(axis=0) == 0).all()                       # every trade has a buyer and a seller
    assert m["heatmap"].index[0] == "AAA" and m["heatmap"].sum(axis=1).is_monotonic_decreasing


def test_fx_is_carried_to_the_latest_settle_day_so_conversions_do_not_go_stale() -> None:
    idx = pd.bdate_range("2026-11-16", "2026-11-19")
    obs = pd.DataFrame({"fx.eurusd.spot_usd_per_eur": [1.10, 1.10, 1.12, np.nan],   # 19 Nov FX not published yet
                        "fx.eurgbp.spot_gbp_per_eur": [0.88, 0.88, 0.88, np.nan]}, index=idx)
    eurusd, eurgbp = A.fx_series(_bundle(obs), idx)
    assert eurusd.loc["2026-11-19"] == 1.12 and eurgbp.loc["2026-11-19"] == 0.88
    w = pd.DataFrame({pd.Timestamp("2026-12-01"): [80.0, 80.0, 80.0, 83.0]}, index=idx)
    u = A.to_usd_mmbtu(w, "EUR/MWh", eurusd, eurgbp, {"conversions": {"mmbtu_per_mwh": 3.412142}})
    assert A.fixed_change(u, pd.Timestamp("2026-12-01"), 1) == pytest.approx(3.0 * 1.12 / 3.412142)  # same day pair
    late = A.fx_series(_bundle(obs.reindex(pd.bdate_range("2026-11-16", "2026-11-26"))), pd.bdate_range("2026-11-16", "2026-11-26"))[0]
    assert late.loc["2026-11-23"] == 1.12 and np.isnan(late.loc["2026-11-24"])  # 19, 20, 23 Nov carried; no more
