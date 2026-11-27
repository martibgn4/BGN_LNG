"""Cargo operations (DES-DES / FOB-DES / FOB-FOB) and paper volume units."""

import copy
import math

import pandas as pd
import pytest

from tests.conftest import ASOF
from tests.test_pricing import FX, MMBTU_PER_MWH, _delta
from varengine import engine
from varengine.book import Formula, hours_in_month, load_book, lot_size
from varengine.config import ConfigError

MMBTU_PER_BBL = 5.8
HH_SLOPE = 1.15


def _book(book_cfg, market_cfg, cargo=None, paper=None, rate=0.0):
    cfg = copy.deepcopy(book_cfg)
    cfg["financing"]["rate"] = rate
    if cargo is not None:
        cfg["cargoes"]["list"] = [cargo]
    if paper is not None:
        cfg["paper"] = [paper]
    return load_book(cfg, market_cfg)


HH_FOB = {"terms": [{"index": "HH", "slope": HH_SLOPE}], "constant": 2.5}
M = "2027-03"


def _cargo(book_cfg, market_cfg, **legs):
    return _book(book_cfg, market_cfg, {"id": "X", "month": M, **legs}).cargoes[0]


# --- cargo legs ---------------------------------------------------------------

def test_default_book_is_des_des_with_assumed_replacements(book_cfg, market_cfg):
    b = load_book(book_cfg, market_cfg)
    assert {c.operation for c in b.cargoes} == {"DES-DES"}
    opens = [c for c in b.cargoes if c.status == "open"]
    assert len(opens) == 12 and all(c.leg1.assumed and not c.leg2.assumed for c in opens)


@pytest.mark.parametrize("legs,expected", [
    ({"leg1": None}, ("DES", "DES")),                                    # replacement DES purchase
    ({"leg1": {"type": "FOB", "price": HH_FOB}, "leg2": None}, ("FOB", "DES")),   # we ship it and sell DES
])
def test_none_legs_are_inferred(book_cfg, market_cfg, legs, expected):
    c = _cargo(book_cfg, market_cfg, **legs)
    assert (c.leg1.type, c.leg2.type) == expected
    assert c.status == "open"
    assert c.leg1.assumed == (legs.get("leg1", "x") is None)
    assert c.leg2.assumed == (legs.get("leg2", "x") is None)


def test_none_written_as_text_or_null_is_the_same(book_cfg, market_cfg):
    assert _cargo(book_cfg, market_cfg, leg1="None").leg1.assumed
    assert _cargo(book_cfg, market_cfg, leg1=None).leg1.assumed


@pytest.mark.parametrize("legs,pair", [
    ({"leg1": {"type": "FOB"}, "leg2": None}, "FOB-None"),
    ({"leg1": {"type": "FOB"}, "leg2": {"type": "FOB"}}, "FOB-FOB"),
    ({"leg1": {"type": "FOB"}}, "FOB-DES"),
    ({"leg1": None}, "None-DES"),
    ({}, "DES-DES"),
])
def test_the_five_allowed_pairs_load(book_cfg, market_cfg, legs, pair):
    c = _cargo(book_cfg, market_cfg, **legs)
    assert c.operation == pair.replace("None", "DES")


@pytest.mark.parametrize("legs,pair", [
    ({"leg1": None, "leg2": {"type": "FOB"}}, "None-FOB"),
    ({"leg2": None}, "DES-None"),
    ({"leg2": {"type": "FOB"}}, "DES-FOB"),
    ({"leg1": None, "leg2": None}, "None-None"),
    ({"leg1": {"type": "LNG"}}, "LNG-DES"),
])
def test_any_other_pair_is_rejected(book_cfg, market_cfg, legs, pair):
    with pytest.raises(ConfigError, match=f"leg1-leg2 {pair} is not a valid cargo"):
        _cargo(book_cfg, market_cfg, **legs)


def test_fob_bought_des_sold_carries_freight_and_boil_off(book_cfg, market_cfg):
    b = _book(book_cfg, market_cfg, {"id": "X", "month": M,
                                     "leg1": {"type": "FOB", "volume_mmbtu": 3560000, "price": HH_FOB}})
    c = b.cargoes[0]
    assert c.voyage is not None and c.status == "covered"
    # we pay charter hire for every round-trip day
    assert _delta(b, "X", f"FREIGHT_ATL|{M}") == pytest.approx(-c.voyage.round_trip_days, rel=1e-6)
    # and pay for what we load, boil-off included: short HH on the LOADED volume
    assert _delta(b, "X", f"HH|{M}") == pytest.approx(-HH_SLOPE * 3560000, rel=1e-6)
    # sold DES on TTF: long TTF on the delivered volume
    assert _delta(b, "X", f"TTF|{M}") == pytest.approx(c.leg2.volume_mmbtu * FX / MMBTU_PER_MWH, rel=1e-6)
    # the purchase delivers, and is paid, from loading
    assert c.leg1.date == c.leg2.date - pd.Timedelta(days=c.voyage.laden_days)
    assert c.purchase_payment_date == c.leg1.date + pd.Timedelta(days=c.leg1.payment_days)


def test_assumed_des_sale_after_fob_purchase_loses_the_boil_off(book_cfg, market_cfg):
    c = _cargo(book_cfg, market_cfg, leg1={"type": "FOB", "price": HH_FOB}, leg2=None)
    v = c.voyage
    assert c.leg2.volume_mmbtu == pytest.approx(c.leg1.volume_mmbtu * (1 - v.boil_off_per_day * v.laden_days))
    assert c.leg2.payment_days == book_cfg["cargoes"]["assumed"]["sell"]["DES"]["payment_days"]


def test_open_leg_uses_market_price_but_its_own_volume_and_terms(book_cfg, market_cfg):
    c = _cargo(book_cfg, market_cfg, leg1={"type": "FOB", "is_open": True, "volume_mmbtu": 3600000,
                                           "payment_days": 5})
    assert c.leg1.is_open and not c.leg1.assumed and c.status == "open"
    assert c.leg1.price == Formula.from_cfg(book_cfg["cargoes"]["assumed"]["buy"]["FOB"]["price"])
    assert (c.leg1.volume_mmbtu, c.leg1.payment_days) == (3600000, 5)


def test_fob_fob_has_no_shipping(book_cfg, market_cfg):
    b = _book(book_cfg, market_cfg, {"id": "X", "month": M, "leg1": {"type": "FOB", "price": HH_FOB},
                                     "leg2": {"type": "FOB", "price": HH_FOB}})
    c = b.cargoes[0]
    assert c.operation == "FOB-FOB" and c.voyage is None
    assert not any(f.startswith(("FREIGHT", "NWE_BASIS")) for f in c.factors())
    assert c.leg1.volume_mmbtu == c.leg2.volume_mmbtu


def test_same_payment_date_on_both_legs_means_no_financing(book_cfg, market_cfg):
    cfg = copy.deepcopy(book_cfg)
    cfg["cargoes"]["defaults"]["leg2"]["payment_days"] = 10
    b = load_book(cfg, market_cfg)
    c = b.cargoes[0]
    assert c.sale_payment_date == c.purchase_payment_date


# --- paper units ------------------------------------------------------------

def test_ttf_lot_is_one_mw_for_every_hour_of_the_month(market_cfg):
    # Bloomberg FUT_CONT_SIZE: TZTF27 744, TZTJ27 720
    assert lot_size("TTF", pd.Period("2027-01", "M"), market_cfg) == 744
    assert lot_size("TTF", pd.Period("2027-04", "M"), market_cfg) == 720
    assert lot_size("TTF", pd.Period("2027-02", "M"), market_cfg) == 672
    # daylight-saving months
    assert hours_in_month(pd.Period("2027-03", "M"), "Europe/Amsterdam") == 743
    assert hours_in_month(pd.Period("2027-10", "M"), "Europe/Amsterdam") == 745


def test_jkm_and_hh_lots_are_10000_mmbtu(market_cfg):
    assert lot_size("JKM", pd.Period("2027-01", "M"), market_cfg) == 10000
    assert lot_size("HH", pd.Period("2027-06", "M"), market_cfg) == 10000


def test_placeholder_ttf_lots_match_the_mwh_they_replace(book_cfg, market_cfg):
    paper = {p.id: p for p in load_book(book_cfg, market_cfg).paper}
    assert paper["P01"].booked_unit == "lots" and paper["P01"].volume == 3720
    assert paper["P02"].volume == 3360


@pytest.mark.parametrize("hub,unit,volume,expected", [
    ("TTF", "MWh", 1000, 1000),
    ("TTF", "MMBtu", 1000, 1000 / MMBTU_PER_MWH),
    ("TTF", "bbl", 1000, 1000 * MMBTU_PER_BBL / MMBTU_PER_MWH),
    ("TTF", "lots", 2, 2 * 744),
    ("JKM", "MMBtu", 1000, 1000),
    ("JKM", "MWh", 1000, 1000 * MMBTU_PER_MWH),
    ("JKM", "bbl", 1000, 1000 * MMBTU_PER_BBL),
    ("HH", "lots", 3, 30000),
])
def test_paper_volume_is_converted_to_the_hub_quote_unit(book_cfg, market_cfg, hub, unit, volume, expected):
    b = _book(book_cfg, market_cfg, paper={"id": "Q", "hub": hub, "month": "2027-01", "side": "buy",
                                           "volume": volume, "unit": unit, "price": 10.0})
    assert b.paper[0].volume == pytest.approx(expected, rel=1e-12)


def test_paper_needs_a_known_unit(book_cfg, market_cfg):
    with pytest.raises(ConfigError, match="unit"):
        _book(book_cfg, market_cfg, paper={"id": "Q", "hub": "TTF", "month": "2027-01", "side": "buy",
                                           "volume": 1, "unit": "therms", "price": 10.0})


def test_ttf_lots_value_like_their_mwh(book_cfg, market_cfg):
    lots = _book(book_cfg, market_cfg, paper={"id": "Q", "hub": "TTF", "month": "2027-01", "side": "buy",
                                              "volume": 5, "unit": "lots", "price": 90.0})
    mwh = _book(book_cfg, market_cfg, paper={"id": "Q", "hub": "TTF", "month": "2027-01", "side": "buy",
                                             "volume": 3720, "unit": "MWh", "price": 90.0})
    assert _delta(lots, "Q", "TTF|2027-01") == pytest.approx(_delta(mwh, "Q", "TTF|2027-01"), rel=1e-12)
    assert _delta(lots, "Q", "TTF|2027-01") == pytest.approx(3720 * FX, rel=1e-9)


# --- Bloomberg lot-size check -------------------------------------------------

def _sizes(size_jan, size_feb=672):
    return pd.DataFrame({"date": [ASOF, ASOF], "hub": ["TTF", "TTF"], "delivery_month": ["2027-01", "2027-02"],
                         "ticker": ["TZTF27 Comdty", "TZTG27 Comdty"], "size": [size_jan, size_feb]})


def test_lot_size_matching_bloomberg_runs_clean(market_cfg, book_cfg, frames):
    res = engine.run(ASOF, market_cfg, book_cfg, {**frames, engine.CONTRACT_SIZES: _sizes(744)})
    assert not any("lot sizes" in w for w in res.warnings)


def test_lot_size_disagreeing_with_bloomberg_stops_the_run(market_cfg, book_cfg, frames):
    with pytest.raises(ConfigError, match="Bloomberg"):
        engine.run(ASOF, market_cfg, book_cfg, {**frames, engine.CONTRACT_SIZES: _sizes(1000)})


def test_unchecked_lot_sizes_are_warned(market_cfg, book_cfg, frames):
    res = engine.run(ASOF, market_cfg, book_cfg, frames)
    assert any("not checked against Bloomberg" in w for w in res.warnings)


def test_mixed_operations_run_end_to_end(market_cfg, book_cfg, frames):
    cfg = copy.deepcopy(book_cfg)
    cfg["cargoes"]["list"][0].update({"leg1": {"type": "FOB", "price": HH_FOB}})
    cfg["cargoes"]["list"][1].update({"leg1": {"type": "FOB", "price": HH_FOB},
                                      "leg2": {"type": "FOB", "price": HH_FOB}})
    cfg["cargoes"]["list"][2].update({"leg1": {"type": "FOB", "price": HH_FOB}, "leg2": None})
    res = engine.run(ASOF, market_cfg, cfg, frames)
    assert res.positions.loc["EG01", "operation"] == "FOB-DES"
    assert res.positions.loc["EG02", "operation"] == "FOB-FOB"
    assert res.positions.loc["EG03", "side"] == "buy FOB (fixed), sell DES (assumed)"
    assert math.isfinite(res.summary["VaR99%_1d"])


# --- FOB-DES leg2 volume ------------------------------------------------------

FOB_LEG = {"type": "FOB", "volume_mmbtu": 3560000, "price": HH_FOB}


@pytest.mark.parametrize("leg2", [{}, {"volume_mmbtu": None}, {"price": {"terms": [{"index": "TTF", "slope": 1.0}],
                                                                          "constant": 0.9}}])
def test_fob_des_leg2_volume_is_inferred_from_the_voyage(book_cfg, market_cfg, leg2):
    raw = {"leg1": FOB_LEG}
    if leg2:
        raw["leg2"] = leg2
    c = _cargo(book_cfg, market_cfg, **raw)
    v = c.voyage
    assert c.leg2.volume_mmbtu == pytest.approx(3560000 * (1 - v.boil_off_per_day * v.laden_days), rel=1e-12)
    assert not c.leg2.assumed and c.status == "covered"


def test_fob_des_leg2_volume_set_on_the_cargo_wins(book_cfg, market_cfg):
    c = _cargo(book_cfg, market_cfg, leg1=FOB_LEG, leg2={"volume_mmbtu": 3500000})
    assert c.leg2.volume_mmbtu == 3500000


def test_des_des_leg2_keeps_the_default_volume(book_cfg, market_cfg):
    c = _cargo(book_cfg, market_cfg, leg1={"volume_mmbtu": 3600000})
    assert c.leg2.volume_mmbtu == book_cfg["cargoes"]["defaults"]["leg2"]["volume_mmbtu"]
