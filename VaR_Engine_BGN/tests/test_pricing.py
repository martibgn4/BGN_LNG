"""Signs and sizes of the exposures - the first thing the risk officer checks."""

import copy
import math

import numpy as np
import pandas as pd
import pytest

from varengine.book import load_book
from varengine.pricing import cargo_prices, discount_factor, value_book

MMBTU_PER_MWH = 3.412142
FX = 1.1
ASOF = pd.Timestamp("2026-10-28")


@pytest.fixture()
def book(book_cfg, market_cfg):
    """Financing switched off (zero rate): the commodity exposures alone."""
    cfg = copy.deepcopy(book_cfg)
    cfg["financing"]["rate"] = 0.0
    return load_book(cfg, market_cfg)


@pytest.fixture()
def fin_book(book_cfg, market_cfg):
    """Book as configured: 10-day purchase terms, 180-day sale terms, rate > 0."""
    return load_book(book_cfg, market_cfg)


def _levels(book, bump=None, by=0.0):
    lv = {}
    for f in book.factors():
        base = {"TTF": 80.0, "JKM": 25.0, "HH": 3.0, "NWE_BASIS": -0.5,
                "FREIGHT_ATL": 60000.0, "EURUSD": FX}[f.split("|")[0]]
        lv[f] = np.array([base + (by if f == bump else 0.0)])
    return lv


def _delta(book, trade_id, factor, h=1e-3):
    up = value_book(book, _levels(book, factor, h), MMBTU_PER_MWH, ASOF)[trade_id].iloc[0]
    dn = value_book(book, _levels(book, factor, -h), MMBTU_PER_MWH, ASOF)[trade_id].iloc[0]
    return (up - dn) / (2 * h)


def test_book_has_24_cargoes_12_covered_12_open(book):
    statuses = [c.status for c in book.cargoes]
    assert len(statuses) == 24
    assert statuses.count("covered") == 12 and statuses.count("open") == 12


def test_covered_cargo_has_no_flat_price_risk(book):
    c = next(c for c in book.cargoes if c.status == "covered")
    assert math.isclose(_delta(book, c.id, f"TTF|{c.month.strftime('%Y-%m')}"), 0.0, abs_tol=1e-3)


def test_open_cargo_is_short_basis_and_freight(book):
    # leg1 None + leg2 DES: an assumed DES purchase at TTF + NWE_BASIS + adders.
    c = next(c for c in book.cargoes if c.status == "open")
    assert c.leg1.assumed and c.leg1.type == "DES"
    f = c.leg1.price
    v = c.leg1.volume_mmbtu
    m = f"{c.month.strftime('%Y-%m')}"
    boil = f.boil_off_per_day * f.boil_off_days
    assert math.isclose(_delta(book, c.id, f"NWE_BASIS|{m}"), -v * (1 + boil), rel_tol=1e-9)
    assert math.isclose(_delta(book, c.id, f"FREIGHT_ATL|{m}"), -f.freight_days, rel_tol=1e-6)
    # Only the boil-off adder leaves TTF exposure: small and negative.
    assert math.isclose(_delta(book, c.id, f"TTF|{m}"), -v * boil * FX / MMBTU_PER_MWH, rel_tol=1e-6)


def test_ttf_paper_delta_is_signed_volume_in_usd(book):
    p = next(p for p in book.paper if p.hub == "TTF")
    assert math.isclose(_delta(book, p.id, f"TTF|{p.month.strftime('%Y-%m')}"), p.sign * p.volume * FX, rel_tol=1e-9)


def test_trade_value_vectorises_over_scenarios(book):
    lv = {f: np.repeat(v, 5) for f, v in _levels(book).items()}
    values = value_book(book, lv, MMBTU_PER_MWH, ASOF)
    assert values.shape == (5, len(book.trades))
    assert isinstance(values, pd.DataFrame)


def test_payment_terms_are_read_from_config(fin_book):
    c = fin_book.cargoes[0]
    assert (c.leg1.payment_days, c.leg2.payment_days) == (10, 180)
    assert c.sale_payment_date - c.purchase_payment_date == pd.Timedelta(days=170)
    assert fin_book.financing.rate > 0 and not fin_book.financing.hedged


def test_cargo_value_discounts_each_leg_from_its_payment_date(fin_book):
    c = fin_book.cargoes[0]
    lv = _levels(fin_book)
    sale, cost = (float(x[0]) for x in cargo_prices(c, lv, MMBTU_PER_MWH))
    df_s = discount_factor(ASOF, c.sale_payment_date, fin_book.financing)
    df_b = discount_factor(ASOF, c.purchase_payment_date, fin_book.financing)
    assert df_s < df_b < 1.0
    expected = c.leg2.volume_mmbtu * (sale * df_s - cost * df_b)
    assert math.isclose(value_book(fin_book, lv, MMBTU_PER_MWH, ASOF)[c.id].iloc[0], expected, rel_tol=1e-12)


def test_unhedged_financing_makes_covered_cargo_short_ttf(fin_book):
    # Paid late, paying early: a higher TTF ties up more cash, so the covered
    # cargo loses on a TTF rally. Size = volume * (DF_sale - DF_buy) in USD per EUR/MWh.
    c = next(c for c in fin_book.cargoes if c.status == "covered")
    df_s = discount_factor(ASOF, c.sale_payment_date, fin_book.financing)
    df_b = discount_factor(ASOF, c.purchase_payment_date, fin_book.financing)
    expected = c.leg2.volume_mmbtu * (df_s - df_b) * FX / MMBTU_PER_MWH
    got = _delta(fin_book, c.id, f"TTF|{c.month.strftime('%Y-%m')}")
    assert got < 0
    assert math.isclose(got, expected, rel_tol=1e-6)


def test_longer_sale_terms_mean_more_short_flat_price(book_cfg, market_cfg):
    def ttf_delta(days):
        cfg = copy.deepcopy(book_cfg)
        cfg["cargoes"]["defaults"]["leg2"]["payment_days"] = days
        b = load_book(cfg, market_cfg)
        c = b.cargoes[0]
        return _delta(b, c.id, f"TTF|{c.month.strftime('%Y-%m')}")
    assert ttf_delta(180) < ttf_delta(90) < ttf_delta(10) + 1e-6
    assert math.isclose(ttf_delta(10), 0.0, abs_tol=1e-3)   # same terms both legs: no financing exposure


def test_paper_is_not_discounted(fin_book):
    p = next(p for p in fin_book.paper if p.hub == "TTF")
    assert math.isclose(_delta(fin_book, p.id, f"TTF|{p.month.strftime('%Y-%m')}"), p.sign * p.volume * FX,
                        rel_tol=1e-9)
