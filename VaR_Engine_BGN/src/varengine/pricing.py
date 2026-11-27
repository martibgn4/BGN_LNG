"""Full revaluation of every trade, vectorised over scenarios.

``levels`` maps a factor name to a numpy array of that factor's level in each
scenario (length 1 for the base case). Every function returns USD.

Conventions:
- TTF is converted to USD/MMBtu at spot EURUSD. Forward FX points are ignored
  (README, known gaps).
- A cargo is leg1 (bought) and leg2 (sold), each volume * price on its own
  basis, plus the voyage when we buy FOB and sell DES:
    proceeds = leg2.volume * leg2.price
    cost     = leg1.volume * leg1.price + voyage
  Boil-off is the gap between the two volumes: we pay for what we load.
- Value = commodity + financing:
    commodity = (proceeds - cost) * DF_leg1    margin, both legs paid on leg1's date
    financing = proceeds * (DF_leg2 - DF_leg1) the payment terms alone
  so commodity + financing = proceeds * DF_leg2 - cost * DF_leg1. We pay early
  and are paid late, so the financing term is short whatever index sets the
  sale invoice. With the same payment date on both legs it is exactly zero.
- Paper is margined daily: no discounting. Its volume is already in the hub's
  quote unit (``book.to_quote_volume`` converts MWh / MMBtu / bbl / lots).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from varengine.book import FX_FACTOR, Book, Cargo, CargoLeg, Financing, Formula, Paper, factor_name


def index_usd_mmbtu(index: str, month: pd.Period, levels: dict, mmbtu_per_mwh: float) -> np.ndarray:
    price = levels[factor_name(index, month)]
    if index == "TTF":
        return price * levels[FX_FACTOR] / mmbtu_per_mwh
    return price


def formula_price(formula: Formula, month: pd.Period, levels: dict, mmbtu_per_mwh: float,
                  volume_mmbtu: float) -> np.ndarray:
    """USD/MMBtu: index terms + constant, then the adders (per ``volume_mmbtu``)."""
    base = formula.constant
    for t in formula.terms:
        base = base + t.slope * index_usd_mmbtu(t.index, month + t.month_offset, levels, mmbtu_per_mwh)
    total = base + base * formula.boil_off_per_day * formula.boil_off_days
    if formula.freight_days:
        total = total + levels[factor_name(formula.freight_curve, month)] * formula.freight_days / volume_mmbtu
    total = total + formula.fixed_cost_usd / volume_mmbtu
    return np.asarray(total, dtype=float)


def leg_price(leg: CargoLeg, month: pd.Period, levels: dict, mmbtu_per_mwh: float) -> np.ndarray:
    return formula_price(leg.price, month, levels, mmbtu_per_mwh, leg.volume_mmbtu)


def voyage_cost_usd(cargo: Cargo, levels: dict) -> np.ndarray:
    """Charter hire for the whole round trip plus fixed voyage costs; zero without a voyage."""
    v = cargo.voyage
    if v is None:
        return np.asarray(0.0)
    return levels[factor_name(v.freight_curve, cargo.month)] * v.round_trip_days + v.fixed_voyage_cost_usd


def cargo_flows(cargo: Cargo, levels: dict, mmbtu_per_mwh: float) -> tuple[np.ndarray, np.ndarray]:
    """(proceeds, cost) in USD, undiscounted."""
    proceeds = cargo.leg2.volume_mmbtu * leg_price(cargo.leg2, cargo.month, levels, mmbtu_per_mwh)
    cost = (cargo.leg1.volume_mmbtu * leg_price(cargo.leg1, cargo.month, levels, mmbtu_per_mwh)
            + voyage_cost_usd(cargo, levels))
    return proceeds, cost


def cargo_prices(cargo: Cargo, levels: dict, mmbtu_per_mwh: float) -> tuple[np.ndarray, np.ndarray]:
    """(sale price, all-in cost per MMBtu SOLD) in USD/MMBtu - for reporting."""
    proceeds, cost = cargo_flows(cargo, levels, mmbtu_per_mwh)
    return proceeds / cargo.leg2.volume_mmbtu, cost / cargo.leg2.volume_mmbtu


def discount_factor(asof: pd.Timestamp, pay_date: pd.Timestamp, financing: Financing) -> float:
    days = max((pay_date - asof).days, 0)
    return 1.0 / (1.0 + financing.rate * days / financing.day_count_basis)


def cargo_value(cargo: Cargo, levels: dict, mmbtu_per_mwh: float, asof: pd.Timestamp,
                financing: Financing) -> np.ndarray:
    """Commodity margin as if both legs were paid on leg1's payment date."""
    proceeds, cost = cargo_flows(cargo, levels, mmbtu_per_mwh)
    return (proceeds - cost) * discount_factor(asof, cargo.purchase_payment_date, financing)


def financing_value(cargo: Cargo, levels: dict, mmbtu_per_mwh: float, asof: pd.Timestamp,
                    financing: Financing) -> np.ndarray:
    """Cost of the payment terms alone: the sale proceeds arrive later than the
    purchase is paid. Zero when both legs are paid on the same date."""
    proceeds, _ = cargo_flows(cargo, levels, mmbtu_per_mwh)
    df_sale = discount_factor(asof, cargo.sale_payment_date, financing)
    df_buy = discount_factor(asof, cargo.purchase_payment_date, financing)
    return proceeds * (df_sale - df_buy)


def financing_book(book: Book, levels: dict, mmbtu_per_mwh: float, asof: pd.Timestamp,
                   financing: Financing | None = None) -> pd.DataFrame:
    """Financing value of each cargo (columns) in each scenario (rows)."""
    fin = financing or book.financing
    out = {c.id: financing_value(c, levels, mmbtu_per_mwh, asof, fin) for c in book.cargoes}
    n = max(np.size(v) for v in out.values())
    return pd.DataFrame({k: np.broadcast_to(np.asarray(v, dtype=float), (n,)) for k, v in out.items()})


def paper_value(trade: Paper, levels: dict) -> np.ndarray:
    pnl_quote_ccy = trade.sign * trade.volume * (levels[factor_name(trade.hub, trade.month)] - trade.price)
    if trade.hub == "TTF":
        return pnl_quote_ccy * levels[FX_FACTOR]
    return pnl_quote_ccy


def value_book(book: Book, levels: dict, mmbtu_per_mwh: float, asof: pd.Timestamp,
               financing_levels: dict | None = None) -> pd.DataFrame:
    """USD value of each trade (columns) in each scenario (rows).

    ``financing_levels``: when given, cargo financing is valued on these levels
    instead of ``levels`` - the engine passes today's levels when financing is
    hedged, which freezes it.
    """
    fin_lv = levels if financing_levels is None else financing_levels
    out = {}
    for cargo in book.cargoes:
        out[cargo.id] = (cargo_value(cargo, levels, mmbtu_per_mwh, asof, book.financing)
                         + financing_value(cargo, fin_lv, mmbtu_per_mwh, asof, book.financing))
    for trade in book.paper:
        out[trade.id] = paper_value(trade, levels)
    n = max(np.size(v) for v in out.values())
    return pd.DataFrame({k: np.broadcast_to(np.asarray(v, dtype=float), (n,)) for k, v in out.items()})
