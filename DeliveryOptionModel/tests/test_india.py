"""India setup: forward extension, vol proxy, decision at one hub's fixing. No Bloomberg."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from DeliveryOptionModel.src.deliveryoption import deal
from DeliveryOptionModel.src.deliveryoption.market_data import apply_vol_proxies, extend_forwards
from DeliveryOptionModel.src.deliveryoption.vols import horizon_vol
from DeliveryOptionModel.tests.test_jobs import AS_OF, HUB_SPECS_3, PRICING, synthetic_calibration_3


def _jkm_rows():
    return pd.DataFrame([
        {"hub": "JKM", "month": "2031-01", "contract_month": "2031-01", "future": "JKLF31 Comdty",
         "fwd": 11.79, "fixing": pd.Timestamp("2030-12-13").date(), "lot_size": 10000.0,
         "atm_vol": np.nan, "note": "no listed options"},
        {"hub": "JKM", "month": "2032-01", "future": "JKLF32 Comdty", "note": "no price"},
        {"hub": "JKM", "month": "2033-01", "future": "JKLF33 Comdty", "note": "no price"},
        {"hub": "TTF", "month": "2033-01", "future": "TZTF33 Comdty", "note": "no price"},
    ])


def test_unpriced_months_repeat_the_last_listed_year_and_are_flagged():
    out = extend_forwards(_jkm_rows(), "JKM", "same_month_previous_year").set_index(["hub", "month"])
    assert out.loc[("JKM", "2032-01"), "fwd"] == 11.79
    assert out.loc[("JKM", "2033-01"), "fwd"] == 11.79                      # chained, flat
    assert out.loc[("JKM", "2033-01"), "fixing"] == pd.Timestamp("2032-12-13").date()
    assert out.loc[("JKM", "2033-01"), "note"].startswith("FWD EXTENDED flat YoY from 2031-01")
    assert pd.isna(out.loc[("TTF", "2033-01"), "fwd"])                      # other hubs untouched
    with pytest.raises(ValueError, match="unknown extend_forwards"):
        extend_forwards(_jkm_rows(), "JKM", "linear")


def test_vol_proxy_copies_the_proxy_hub_vol_and_keeps_market_vols():
    c = pd.DataFrame([
        {"hub": "JKM", "month": "2028-01", "atm_vol": np.nan, "vol": np.nan, "note": "no listed options"},
        {"hub": "JKM", "month": "2028-02", "atm_vol": 0.70, "vol": 0.70, "note": ""},
        {"hub": "TTF", "month": "2028-01", "atm_vol": 0.58, "vol": 0.58, "note": ""},
        {"hub": "TTF", "month": "2028-02", "atm_vol": 0.57, "vol": 0.57, "note": ""},
    ])
    out = apply_vol_proxies(c, {"JKM": {"vol_proxy": "TTF"}, "TTF": {}}).set_index(["hub", "month"])
    assert out.loc[("JKM", "2028-01"), "vol"] == 0.58
    assert out.loc[("JKM", "2028-01"), "note"].startswith("vol PROXY TTF 2028-01")
    assert pd.isna(out.loc[("JKM", "2028-01"), "atm_vol"])
    assert out.loc[("JKM", "2028-02"), "vol"] == 0.70                       # has its own market vol


def test_decision_hub_sets_the_decision_at_that_hubs_m_fixing(tmp_path):
    snap = synthetic_calibration_3(tmp_path / "c")
    raw = {"defaults": {"volume_mmbtu": 3.5e6, "buy": {"underlying": "TTF", "weight": 1.0},
                        "pay_lag_days": 20},
           "trades": [{"id": "X", "months": ["2026-11", "2026-12"], "decision_hub": "Brent",
                       "sell": {"underlying": "Brent", "weight": 0.15}}]}
    t, = deal.parse_trades(raw, PRICING)
    d = deal.build(t, snap, HUB_SPECS_3, 0.04, AS_OF)
    assert d.decision_date == d.legs.loc["Brent_M", "fixing"] > d.legs.loc["TTF_M", "fixing"]
    # TTF_M fixes before the decision: its horizon stops at its own fixing.
    assert d.legs.loc["TTF_M", "horizon_y"] < d.legs.loc["Brent_M", "horizon_y"]

    for bad, msg in (({"decision_hub": "HH"}, "not one of"),
                     ({"decision_date": "2026-10-20"}, "not both")):
        t_bad, = deal.parse_trades({**raw, "trades": [{**raw["trades"][0], **bad}]}, PRICING)
        with pytest.raises(ValueError, match=msg):
            deal.build(t_bad, snap, HUB_SPECS_3, 0.04, AS_OF)


def test_a_proxied_hub_takes_the_proxy_hubs_vol_profile(tmp_path):
    snap = synthetic_calibration_3(tmp_path / "c")
    raw = {"defaults": {"volume_mmbtu": 3.5e6, "buy": {"underlying": "TTF", "weight": 1.0},
                        "pay_lag_days": 20},
           "trades": [{"id": "X", "months": ["2026-11", "2026-12"],
                       "sell": {"underlying": "Brent", "weight": 0.15}}]}
    t, = deal.parse_trades(raw, PRICING)
    specs = {**HUB_SPECS_3, "Brent": {**HUB_SPECS_3["Brent"], "vol_proxy": "TTF"}}
    d = deal.build(t, snap, specs, 0.04, AS_OF)
    row = d.legs.loc["Brent_M1"]
    h_days = round(row["horizon_y"] * 365)
    ttf = snap.vol_profile[snap.vol_profile["hub"] == "TTF"]
    expected = horizon_vol(row["vol_file"], (row["option_expiry"] - AS_OF).days,
                           (row["fixing"] - AS_OF).days, h_days, ttf)
    assert row["vol_horizon"] == pytest.approx(expected)
    plain = deal.build(t, snap, HUB_SPECS_3, 0.04, AS_OF).legs.loc["Brent_M1", "vol_horizon"]
    assert plain != pytest.approx(expected)                                 # the shape matters


def test_lt_curves_gas_takes_the_shape_year_ratio_and_brent_phases_in_through_the_average():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "apply_lt_curves", pathlib.Path(__file__).resolve().parents[1] / "apply_lt_curves.py")
    lt = importlib.util.module_from_spec(spec); spec.loader.exec_module(lt)
    months = pd.period_range("2028-01", "2031-12", freq="M")
    jkm = [{"hub": "JKM", "month": str(m), "fwd": 12.0 + (3.0 if m.month in (1, 2, 12) else 0.0),
            "fx": np.nan, "note": ""} for m in months]
    brent = [{"hub": "Brent", "month": str(m), "fwd": 70.0 - 0.1 * i, "fx": np.nan, "note": ""}
             for i, m in enumerate(months)]
    c = pd.DataFrame(jkm + brent)
    specs = {"JKM": {"mult": 1.0}, "Brent": {"mult": 1.0, "contract_month_offset": 0}}
    curves = pd.DataFrame({"Brent": [85.0], "JKM": [10.0]}, index=pd.Index([2031], name="year"))
    out = lt.apply(c, specs, curves, 2031, 2028, "LT").set_index(["hub", "month"])["fwd"]
    avg28 = (9 * 12 + 3 * 15) / 12
    assert out[("JKM", "2031-01")] == pytest.approx(10.0 * 15 / avg28)       # winter ratio kept
    assert out[("JKM", "2031-06")] == pytest.approx(10.0 * 12 / avg28)
    assert out[("JKM", "2030-12")] == 15.0                                    # before from-year: market
    cal = dict(zip(c[c.hub == "Brent"].month, c[c.hub == "Brent"].fwd))
    # Jan-31 delivery: BRICE Oct/Nov/Dec-30 = market contracts Dec-30, Jan-31, Feb-31.
    assert out[("Brent", "2031-01")] == pytest.approx(np.mean([cal["2030-12"], cal["2031-01"], cal["2031-02"]]))
    # Feb-31: Nov, Dec-30 market + Jan-31 LT; Apr-31 onwards: all LT.
    assert out[("Brent", "2031-02")] == pytest.approx(np.mean([cal["2031-01"], cal["2031-02"], 85.0]))
    assert out[("Brent", "2031-04")] == pytest.approx(85.0)
    assert out[("Brent", "2030-12")] == cal["2030-12"]
