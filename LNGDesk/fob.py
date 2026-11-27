"""FOB US fair value: the arithmetic behind the FOB workbook, in one place.

A US FOB cargo is worth what it nets back from the best destination. For each load
month and each destination route:

    netback vs TTF = [ (DES sale price - hedging) x delivered qty
                       - fixed costs (port charges + EUA + canal)
                       - voyage cost (charter $/d x round-trip days + fuel) ] / purchased qty
                     - TTF(load month)

    fair FOB vs TTF = max over routes of the netback

This is algebraically the template's "fair fob price" cell (K20 = MAX(G5,C5)/K11 + K15):
the third party's margin at its own purchase premium, per MMBtu, plus that premium.
The premium cancels, so it is not an input here.

The workbook written by ``fob_workbook`` carries the same arithmetic as live Excel
formulas. This module is the Python twin: the refresh recalculates the workbook in Excel
and checks it against these numbers, and the tests check these numbers against the
template's own cached results.

Conventions
-----------
* Prices in USD/MMBtu and quantities in TBtu, so price x quantity is MUSD.
* Costs are positive numbers and get subtracted.
* "vs TTF" always means against TTF of the LOAD month (the purchase index).
* Laden and ballast legs each take half of the round-trip days, port days included
  (template convention). Boil-off on both legs is charged to the cargo.
* Delivery month (desk decision 23-Nov-26, questions.md Q3): a route with
  ``load_days_before_sail`` set blends delivery months M and M+1 (after the route's
  offset). The M+1 share is w = min(1, (sea days one way + load days) / days in the load
  month): the part of an evenly spread month of loadings that arrives after month-end.
  The sale price is (1-w) x price(M) + w x price(M+1), for both TTF and the NWE discount.
* Fixed costs = load-port charges + discharge-port charges + EUA + canal (Q6).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

HOURS_PER_DAY = 24
MMBTU_PER_TBTU = 1e6
USD_PER_MUSD = 1e6
SALE_INDEX_TTF_NWE = "TTF+NWE"
SALE_INDEX_JKM = "JKM"


@dataclass(frozen=True)
class Cargo:
    purchase_qty_tbtu: float
    conversion_mmbtu_per_m3: float
    vessel_capacity_m3: float
    fill_ratio: float
    laden_boiloff_per_day: float
    ballast_boiloff_per_day: float
    speed_knots: float
    fo_price_usd_t: float
    fo_consumption_t_per_day: float
    offer_vs_ttf: float

    @property
    def cargo_m3(self) -> float:
        return self.vessel_capacity_m3 * self.fill_ratio


@dataclass(frozen=True)
class Route:
    key: str
    label: str
    discharge_port: str
    sale_index: str
    delivery_month_offset: int
    distance_nm: float
    sea_days_override: float | None
    port_days: float
    freight_months_averaged: int
    load_port_charges_musd: float
    discharge_port_charges_musd: float
    eua_cost_musd: float
    canal_cost_musd: float
    hedging_cost_usd_mmbtu: float
    load_days_before_sail: float | None = None
    # Voyage-specific vessel figures; None = the cargo's own (e.g. the Isle of Grain voyage
    # runs at 17 kn with 0.06%/day boil-off, desk v3 workbook 23-Nov-26).
    speed_knots: float | None = None
    laden_boiloff_per_day: float | None = None
    ballast_boiloff_per_day: float | None = None

    def speed(self, cargo: Cargo) -> float:
        return cargo.speed_knots if self.speed_knots is None else float(self.speed_knots)

    def laden_boiloff(self, cargo: Cargo) -> float:
        return cargo.laden_boiloff_per_day if self.laden_boiloff_per_day is None else float(self.laden_boiloff_per_day)

    def ballast_boiloff(self, cargo: Cargo) -> float:
        return (cargo.ballast_boiloff_per_day if self.ballast_boiloff_per_day is None
                else float(self.ballast_boiloff_per_day))

    def sea_days_one_way(self, cargo: Cargo) -> float:
        if self.sea_days_override is not None:
            return float(self.sea_days_override)
        return self.distance_nm / self.speed(cargo) / HOURS_PER_DAY

    def round_trip_days(self, cargo: Cargo) -> float:
        return 2 * self.sea_days_one_way(cargo) + self.port_days

    def next_month_share(self, cargo: Cargo, load_month: pd.Timestamp) -> float:
        """Share of the month's loadings delivered in the following month (0 if no blend)."""
        if self.load_days_before_sail is None:
            return 0.0
        transit = self.sea_days_one_way(cargo) + self.load_days_before_sail
        return min(1.0, transit / pd.Timestamp(load_month).days_in_month)

    def boiloff_tbtu(self, cargo: Cargo) -> float:
        half = self.round_trip_days(cargo) / 2
        m3 = (self.laden_boiloff(cargo) * cargo.cargo_m3 * half
              + self.ballast_boiloff(cargo) * cargo.cargo_m3 * half)
        return m3 * cargo.conversion_mmbtu_per_m3 / MMBTU_PER_TBTU

    def delivered_tbtu(self, cargo: Cargo) -> float:
        return cargo.purchase_qty_tbtu - self.boiloff_tbtu(cargo)

    def fuel_cost_musd(self, cargo: Cargo) -> float:
        return cargo.fo_price_usd_t * cargo.fo_consumption_t_per_day * self.round_trip_days(cargo) / USD_PER_MUSD

    @property
    def fixed_costs_musd(self) -> float:
        return (self.load_port_charges_musd + self.discharge_port_charges_musd
                + self.eua_cost_musd + self.canal_cost_musd)


def _month(ts: pd.Timestamp, offset: int) -> pd.Timestamp:
    return (pd.Timestamp(ts) + pd.DateOffset(months=offset)).normalize().replace(day=1)


def _get(market: pd.DataFrame, month: pd.Timestamp, column: str) -> float:
    try:
        value = market.at[month, column]
    except KeyError:
        raise ValueError(f"Market data has no {column} for {month:%b-%y}") from None
    if pd.isna(value):
        raise ValueError(f"Market data {column} for {month:%b-%y} is blank")
    return float(value)


def route_netback(route: Route, cargo: Cargo, market: pd.DataFrame, load_month: pd.Timestamp) -> dict:
    """Netback of one route for one load month, with its pieces."""
    ttf_load = _get(market, load_month, "ttf")

    def sale_in(delivery: pd.Timestamp) -> float:
        if route.sale_index == SALE_INDEX_TTF_NWE:
            return _get(market, delivery, "ttf") + _get(market, delivery, "nwe")
        if route.sale_index == SALE_INDEX_JKM:
            return _get(market, delivery, "jkm")
        raise ValueError(f"Unknown sale index {route.sale_index!r} on route {route.key}")

    share = route.next_month_share(cargo, load_month)
    sale = sale_in(_month(load_month, route.delivery_month_offset))
    if share > 0:
        sale = (1 - share) * sale + share * sale_in(_month(load_month, route.delivery_month_offset + 1))

    freight = sum(_get(market, _month(load_month, i), "freight")
                  for i in range(route.freight_months_averaged)) / route.freight_months_averaged
    days = route.round_trip_days(cargo)
    voyage_musd = freight * days / USD_PER_MUSD + route.fuel_cost_musd(cargo)
    q = cargo.purchase_qty_tbtu
    netback = ((sale - route.hedging_cost_usd_mmbtu) * route.delivered_tbtu(cargo)
               - route.fixed_costs_musd - voyage_musd) / q - ttf_load
    return {
        "next_month_share": share,
        "sale_price": sale,
        "freight_usd_day": freight,
        "netback": netback,
        # Build-up: these four add up to the netback exactly.
        "bu_sale_vs_ttf": sale - ttf_load,
        "bu_boiloff": -(sale - route.hedging_cost_usd_mmbtu) * route.boiloff_tbtu(cargo) / q,
        "bu_voyage": -voyage_musd / q,
        "bu_fixed_and_hedge": -route.fixed_costs_musd / q - route.hedging_cost_usd_mmbtu,
    }


def value_months(load_months: list[pd.Timestamp], market: pd.DataFrame, cargo: Cargo,
                 routes: dict[str, Route]) -> pd.DataFrame:
    """Fair FOB per load month.

    ``market`` is indexed by first-of-month Timestamps with columns ttf, jkm, nwe and
    freight (USD/MMBtu, freight in USD/day). Ties between routes go to the first route,
    which matches the workbook's IF(NWE>=NEA, ...).
    """
    keys = list(routes)
    rows = []
    for month in load_months:
        month = _month(month, 0)
        row = {"month": month, "ttf": _get(market, month, "ttf")}
        legs = {k: route_netback(routes[k], cargo, market, month) for k in keys}
        for k, leg in legs.items():
            row[f"{k}_next_month_share"] = leg["next_month_share"]
            row[f"{k}_sale_price"] = leg["sale_price"]
            row[f"{k}_freight_usd_day"] = leg["freight_usd_day"]
            row[f"{k}_netback"] = leg["netback"]
        best = max(keys, key=lambda k: (legs[k]["netback"], -keys.index(k)))
        row["best_market"] = best
        row["fair_fob_vs_ttf"] = legs[best]["netback"]
        row["fair_fob_outright"] = row["ttf"] + row["fair_fob_vs_ttf"]
        row["third_party_pnl_at_offer_musd"] = (cargo.offer_vs_ttf - row["fair_fob_vs_ttf"]) * cargo.purchase_qty_tbtu
        first = legs[keys[0]]
        for piece in ("bu_sale_vs_ttf", "bu_boiloff", "bu_voyage", "bu_fixed_and_hedge"):
            row[f"{keys[0]}_{piece}"] = first[piece]
        rows.append(row)
    return pd.DataFrame(rows).set_index("month")


def des_interpolate(market: pd.DataFrame, when) -> dict:
    """DES NWE (TTF + NWE discount) for a delivery date, linear between mid-months.

    Each month's TTF and NWE discount sit on its 15th. Month 1 is the month whose 15th is on or
    before the date; the weight of month 1 falls linearly to 0 at the next month's 15th. Dates
    before the first 15th or after the last one take the end month flat (trader, 25-Nov-26).
    Same arithmetic as the workbook's DES Interpolator block.
    """
    when = pd.Timestamp(when).normalize()
    months = sorted(pd.Timestamp(m) for m in market.index)
    m1 = _month(when, 0 if when.day >= 15 else -1)
    m1 = min(max(m1, months[0]), months[-2])
    m2 = _month(m1, 1)
    mid1, mid2 = m1 + pd.Timedelta(days=14), m2 + pd.Timedelta(days=14)
    w1 = 1 - min(1.0, max(0.0, (when - mid1).days / (mid2 - mid1).days))
    ttf = w1 * _get(market, m1, "ttf") + (1 - w1) * _get(market, m2, "ttf")
    nwe = w1 * _get(market, m1, "nwe") + (1 - w1) * _get(market, m2, "nwe")
    return {"date": when, "month1": m1, "weight_month1": w1, "ttf": ttf, "nwe": nwe, "des": ttf + nwe}


def cargo_from_config(cfg: dict, fo_price_usd_t: float) -> Cargo:
    c = cfg["cargo"]
    return Cargo(
        purchase_qty_tbtu=c["purchase_qty_tbtu"],
        conversion_mmbtu_per_m3=c["conversion_mmbtu_per_m3"],
        vessel_capacity_m3=c["vessel_capacity_m3"],
        fill_ratio=c["fill_ratio"],
        laden_boiloff_per_day=c["laden_boiloff_per_day"],
        ballast_boiloff_per_day=c["ballast_boiloff_per_day"],
        speed_knots=c["speed_knots"],
        fo_price_usd_t=fo_price_usd_t,
        fo_consumption_t_per_day=c["fo_consumption_t_per_day"],
        offer_vs_ttf=c["bgn_fob_offer_vs_ttf"],
    )


def route_from_config(key: str, rc: dict, distance_nm: float, load_port_charges_musd: float,
                      discharge_port_charges_musd: float) -> Route:
    """``rc`` is a ``routes`` entry of config/fob_us.yaml, with an ``nwe_ports`` entry merged in
    for the NWE route (see ``nwe_port_config``)."""
    return Route(
        key=key,
        label=rc.get("label") or f"{key} ({rc['discharge_port']})",
        discharge_port=rc["discharge_port"],
        sale_index=rc["sale_index"],
        delivery_month_offset=int(rc["delivery_month_offset"]),
        distance_nm=float(distance_nm),
        sea_days_override=rc.get("sea_days_override"),
        port_days=rc["port_days"],
        freight_months_averaged=int(rc["freight_months_averaged"]),
        load_port_charges_musd=float(load_port_charges_musd),
        discharge_port_charges_musd=float(discharge_port_charges_musd),
        eua_cost_musd=rc["eua_cost_musd"],
        canal_cost_musd=rc["canal_cost_musd"],
        hedging_cost_usd_mmbtu=rc["hedging_cost_usd_mmbtu"],
        load_days_before_sail=rc.get("delivery_blend_load_days"),
        speed_knots=rc.get("speed_knots"),
        laden_boiloff_per_day=rc.get("laden_boiloff_per_day"),
        ballast_boiloff_per_day=rc.get("ballast_boiloff_per_day"),
    )


def nwe_port_config(cfg: dict, port: str) -> dict:
    """The NWE route's config for one of the ``nwe_ports``: the route's common terms plus that
    port's own voyage figures (via, port days, speed, boil-off, EUA)."""
    ports = cfg.get("nwe_ports") or {}
    match = next((name for name in ports if name.casefold() == port.casefold()), None)
    if match is None:
        raise ValueError(f"NWE port {port!r} is not in nwe_ports ({sorted(ports)}) of the FOB config")
    return {**cfg["routes"]["NWE"], **{k: v for k, v in ports[match].items() if k != "source"},
            "discharge_port": match, "label": f"NWE ({match})"}
