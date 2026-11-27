"""The book: physical cargoes (two legs each) and TTF/JKM/HH paper.

Parsing only. Valuation lives in ``pricing``; this module turns book.yaml into
typed trades and says which risk factors each trade depends on.

A risk factor is named ``"<CURVE>|<YYYY-MM>"`` for a curve point (``TTF|2027-03``)
or ``"<SCALAR>"`` for a scalar (``EURUSD``).

A cargo is leg1 (what we buy) and leg2 (what we sell). Each leg is FOB, DES or
None, and only five pairs exist (``ALLOWED_LEGS``): FOB-None, FOB-FOB, FOB-DES,
None-DES, DES-DES. A None leg is a position still to close; it is always a DES,
ASSUMED at market:
- leg1 None, leg2 DES -> a DES purchase (a replacement cargo)
- leg1 FOB, leg2 None -> a DES sale: we ship it and sell it delivered
A leg with a type but ``is_open: true`` is also priced at the assumed market
price for its side and type, with its own volume and payment terms.
Buying FOB and selling DES puts the voyage (freight, boil-off) in our hands.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import pandas as pd

from varengine.config import ConfigError, get

FX_FACTOR = "EURUSD"
PRICE_INDICES = ("TTF", "JKM", "HH")
FORMULA_INDICES = (*PRICE_INDICES, "NWE_BASIS")   # every one quoted per MMBtu or converted to it
SIDES = {"buy": 1, "sell": -1}
# The only cargoes the desk books (leg1-leg2, as written in book.yaml); anything
# else is mis-defined and fails. A None leg is assumed to be a DES.
ALLOWED_LEGS = (
    ("FOB", "None"),   # bought FOB, sale still to find: we ship it and sell DES
    ("FOB", "FOB"),    # bought and sold at the load port
    ("FOB", "DES"),    # bought FOB, shipped by us, sold delivered
    ("None", "DES"),   # sold DES, cargo still to buy: a replacement DES purchase
    ("DES", "DES"),    # bought and sold delivered
)
PAPER_UNITS = ("MWh", "MMBtu", "bbl", "lots")


def factor_name(curve: str, month: pd.Period) -> str:
    return f"{curve}|{month.strftime('%Y-%m')}"


def parse_factor(name: str) -> tuple[str, pd.Period | None]:
    if "|" not in name:
        return name, None
    curve, month = name.split("|")
    return curve, pd.Period(month, freq="M")


@dataclass(frozen=True)
class Term:
    index: str
    slope: float
    month_offset: int


@dataclass(frozen=True)
class Formula:
    """USD/MMBtu price = sum(slope * index[month + offset]) + constant + adders.

    Adders (all optional, zero by default) turn a market price into a delivered
    cost somewhere else - e.g. a DES NWE cargo taken to Egypt:
      + FREIGHT[month] * freight_days / leg volume     extra charter days
      + base price * boil_off_per_day * boil_off_days  extra boil-off
      + fixed_cost_usd / leg volume                    canal, port
    """

    terms: tuple[Term, ...]
    constant: float
    freight_curve: str | None = None
    freight_days: float = 0.0
    boil_off_per_day: float = 0.0
    boil_off_days: float = 0.0
    fixed_cost_usd: float = 0.0

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Formula":
        terms = []
        for term in get(cfg, "terms"):
            index = get(term, "index")
            if index not in FORMULA_INDICES:
                raise ConfigError(f"price index {index!r} not in {FORMULA_INDICES}")
            terms.append(Term(index, float(get(term, "slope")), int(term.get("month_offset", 0))))
        adders = cfg.get("adders") or {}
        formula = cls(tuple(terms), float(get(cfg, "constant")),
                      freight_curve=adders.get("freight_curve"),
                      freight_days=float(adders.get("freight_days", 0)),
                      boil_off_per_day=float(adders.get("boil_off_per_day", 0)),
                      boil_off_days=float(adders.get("boil_off_days", 0)),
                      fixed_cost_usd=float(adders.get("fixed_cost_usd", 0)))
        if formula.freight_days and not formula.freight_curve:
            raise ConfigError("price adders: freight_days needs a freight_curve")
        return formula

    def factors(self, month: pd.Period) -> set[str]:
        out = {factor_name(t.index, month + t.month_offset) for t in self.terms}
        if any(t.index == "TTF" for t in self.terms):
            out.add(FX_FACTOR)
        if self.freight_days:
            out.add(factor_name(self.freight_curve, month))
        return out


@dataclass(frozen=True)
class Voyage:
    """Shipping we pay for when we buy FOB and sell DES."""

    freight_curve: str
    round_trip_days: float        # charter days paid: laden + ballast + port time
    laden_days: float             # days the cargo boils off
    boil_off_per_day: float       # share of the cargo lost per laden day
    fixed_voyage_cost_usd: float  # canal, port and fuel costs not in the charter rate

    @property
    def delivered_share(self) -> float:
        """Delivered / loaded volume."""
        return 1.0 - self.boil_off_per_day * self.laden_days


@dataclass(frozen=True)
class Financing:
    """Cost of funds used to discount physical cash flows to their payment dates.

    ``hedged`` False: the financing cost moves with the price that sets the
    invoice, so it is part of VaR. True: it is locked (financing hedged), so
    it stays in MtM at today's value and drops out of the P&L vectors.
    """

    rate: float               # annual, simple
    day_count_basis: int      # ACT/basis
    hedged: bool


@dataclass(frozen=True)
class CargoLeg:
    side: str             # buy | sell
    type: str             # FOB | DES
    volume_mmbtu: float
    price: Formula        # contract price, or the assumed market price when open
    payment_days: int     # paid this many days after the leg delivers
    is_open: bool         # not contracted yet: priced at the assumed market price
    assumed: bool         # the leg was None in book.yaml and is inferred
    date: pd.Timestamp    # when the leg delivers: loading (FOB) or discharge (DES)

    @property
    def payment_date(self) -> pd.Timestamp:
        return self.date + pd.Timedelta(days=self.payment_days)

    def describe(self) -> str:
        return f"{self.type} ({'assumed' if self.assumed else 'open' if self.is_open else 'fixed'})"


@dataclass(frozen=True)
class Cargo:
    id: str
    month: pd.Period
    leg1: CargoLeg              # buy
    leg2: CargoLeg              # sell
    voyage: Voyage | None       # FOB bought, DES sold: shipping is ours

    @property
    def status(self) -> str:
        return "open" if self.leg1.is_open or self.leg2.is_open else "covered"

    @property
    def group(self) -> str:
        return f"{self.status}_cargo"

    @property
    def operation(self) -> str:
        return f"{self.leg1.type}-{self.leg2.type}"

    @property
    def delivery_date(self) -> pd.Timestamp:
        return self.leg2.date

    @property
    def purchase_payment_date(self) -> pd.Timestamp:
        return self.leg1.payment_date

    @property
    def sale_payment_date(self) -> pd.Timestamp:
        return self.leg2.payment_date

    def factors(self) -> set[str]:
        out = self.leg1.price.factors(self.month) | self.leg2.price.factors(self.month)
        if self.voyage is not None:
            out.add(factor_name(self.voyage.freight_curve, self.month))
        return out


@dataclass(frozen=True)
class Paper:
    id: str
    hub: str
    month: pd.Period
    sign: int
    volume: float         # in the hub's quote unit: MWh for TTF, MMBtu otherwise
    price: float          # EUR/MWh for TTF, USD/MMBtu otherwise
    booked_volume: float  # as entered in book.yaml
    booked_unit: str      # MWh | MMBtu | bbl | lots

    @property
    def group(self) -> str:
        return f"paper_{self.hub}"

    def factors(self) -> set[str]:
        out = {factor_name(self.hub, self.month)}
        if self.hub == "TTF":
            out.add(FX_FACTOR)
        return out


@dataclass
class Book:
    cargoes: list[Cargo]
    paper: list[Paper]
    placeholder: bool
    financing: Financing
    trades: list = field(init=False)

    def __post_init__(self) -> None:
        self.trades = [*self.cargoes, *self.paper]
        ids = [t.id for t in self.trades]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ConfigError(f"duplicate trade ids in book: {sorted(dupes)}")

    def factors(self) -> list[str]:
        out: set[str] = set()
        for trade in self.trades:
            out |= trade.factors()
        return sorted(out)


def _mmbtu_per(unit: str, market_cfg: dict) -> float:
    """MMBtu in one MWh / MMBtu / bbl."""
    factors = {"MMBtu": 1.0,
               "MWh": float(get(market_cfg, "units", "mmbtu_per_mwh")),
               "bbl": float(get(market_cfg, "units", "mmbtu_per_bbl"))}
    if unit not in factors:
        raise ConfigError(f"unknown energy unit {unit!r}; expected one of {sorted(factors)}")
    return factors[unit]


def quote_unit(hub: str, market_cfg: dict) -> str:
    """Energy unit a hub is quoted per: 'EUR/MWh' -> 'MWh'."""
    return get(market_cfg, "curves", hub, "unit").split("/")[1]


def hours_in_month(month: pd.Period, tz: str) -> float:
    """Local hours in the month: 743 in March and 745 in October under CET/CEST."""
    start = month.to_timestamp(how="start").tz_localize(tz)
    end = (month + 1).to_timestamp(how="start").tz_localize(tz)
    return (end - start) / pd.Timedelta(hours=1)


def lot_size(hub: str, month: pd.Period, market_cfg: dict) -> float:
    """One futures lot of ``hub`` for ``month``, in the hub's quote unit.

    From ``curves.<hub>.lot`` in market.yaml. ``unit: MW`` means that many MW in
    every hour of the delivery month (ICE Endex TTF: 1 MW, so 744 MWh in January).
    """
    lot = get(market_cfg, "curves", hub, "lot")
    size, unit = float(get(lot, "size")), get(lot, "unit")
    if unit == "MW":
        size, unit = size * hours_in_month(month, get(lot, "timezone")), "MWh"
    return size * _mmbtu_per(unit, market_cfg) / _mmbtu_per(quote_unit(hub, market_cfg), market_cfg)


def to_quote_volume(volume: float, unit: str, hub: str, month: pd.Period, market_cfg: dict) -> float:
    if unit not in PAPER_UNITS:
        raise ConfigError(f"paper volume unit {unit!r} not in {PAPER_UNITS}")
    if unit == "lots":
        return volume * lot_size(hub, month, market_cfg)
    return volume * _mmbtu_per(unit, market_cfg) / _mmbtu_per(quote_unit(hub, market_cfg), market_cfg)


def _leg_spec(defaults: dict, raw: dict, key: str) -> dict | None:
    """The cargo's leg merged over the default leg; None when the leg is None."""
    if key in raw:
        override = raw[key]
        if override is None or override == "None" or (isinstance(override, dict)
                                                       and override.get("type") in (None, "None")
                                                       and "type" in override):
            return None
    else:
        override = {}
    spec = copy.deepcopy(get(defaults, key))
    spec.update(override)
    return spec


def _parse_voyage(v: dict) -> Voyage:
    voyage = Voyage(freight_curve=get(v, "freight_curve"),
                    round_trip_days=float(get(v, "round_trip_days")),
                    laden_days=float(get(v, "laden_days")),
                    boil_off_per_day=float(get(v, "boil_off_per_day")),
                    fixed_voyage_cost_usd=float(get(v, "fixed_voyage_cost_usd")))
    if voyage.delivered_share <= 0.0:
        raise ConfigError("voyage: boil_off_per_day * laden_days leaves nothing delivered")
    return voyage


def _load_cargo(raw: dict, cfg: dict) -> Cargo:
    defaults = get(cfg, "cargoes", "defaults")
    assumed_cfg = get(cfg, "cargoes", "assumed")
    cid = str(get(raw, "id"))
    month = pd.Period(str(get(raw, "month")), freq="M")
    delivery_day = int(raw.get("delivery_day", get(defaults, "delivery_day")))
    if not 1 <= delivery_day <= month.days_in_month:
        raise ConfigError(f"cargo {cid}: delivery_day {delivery_day} not in {month}")
    delivery = month.to_timestamp(how="start") + pd.Timedelta(days=delivery_day - 1)

    s1, s2 = _leg_spec(defaults, raw, "leg1"), _leg_spec(defaults, raw, "leg2")
    written = tuple("None" if s is None else s.get("type") for s in (s1, s2))
    if written not in ALLOWED_LEGS:
        raise ConfigError(f"cargo {cid}: leg1-leg2 {written[0]}-{written[1]} is not a valid cargo; "
                          f"allowed: {', '.join('-'.join(p) for p in ALLOWED_LEGS)}")
    # A None leg is always a DES (module docstring).
    type1, type2 = (t if t != "None" else "DES" for t in written)
    voyage = _parse_voyage(raw.get("voyage", get(defaults, "voyage"))) if (type1, type2) == ("FOB", "DES") else None
    # The purchase delivers at loading when we ship it ourselves.
    date1 = delivery - pd.Timedelta(days=voyage.laden_days) if voyage is not None else delivery

    def build(spec: dict | None, side: str, leg_type: str, date: pd.Timestamp, volume: float | None) -> CargoLeg:
        """``volume`` given: use it (inferred); otherwise the leg's own volume_mmbtu."""
        market = get(assumed_cfg, side, leg_type)
        if spec is None:
            return CargoLeg(side, leg_type, float(volume), Formula.from_cfg(get(market, "price")),
                            int(get(market, "payment_days")), True, True, date)
        is_open = bool(get(spec, "is_open"))
        price = Formula.from_cfg(get(market, "price") if is_open else get(spec, "price"))
        own = float(volume) if volume is not None else float(get(spec, "volume_mmbtu"))
        return CargoLeg(side, leg_type, own, price, int(get(spec, "payment_days")), is_open, False, date)

    # Inferred volumes: the other leg's, less (or plus) the boil-off on our voyage.
    # A FOB-DES cargo's leg2 volume is inferred too unless the cargo itself sets
    # leg2.volume_mmbtu (the default leg2 volume is for DES-DES).
    share = voyage.delivered_share if voyage is not None else 1.0
    raw2 = raw.get("leg2")
    infer2 = s2 is None or (voyage is not None
                            and (not isinstance(raw2, dict) or raw2.get("volume_mmbtu") is None))
    if s1 is None:
        leg2 = build(s2, "sell", type2, delivery, None)
        leg1 = build(None, "buy", type1, date1, leg2.volume_mmbtu / share)
    else:
        leg1 = build(s1, "buy", type1, date1, None)
        leg2 = build(s2, "sell", type2, delivery, leg1.volume_mmbtu * share if infer2 else None)
    return Cargo(cid, month, leg1, leg2, voyage)


def load_book(cfg: dict, market_cfg: dict) -> Book:
    cargoes = [_load_cargo(raw, cfg) for raw in get(cfg, "cargoes", "list")]

    paper = []
    for raw in cfg.get("paper") or []:
        hub = get(raw, "hub")
        side = get(raw, "side")
        if hub not in PRICE_INDICES:
            raise ConfigError(f"paper {raw.get('id')}: hub {hub!r} not in {PRICE_INDICES}")
        if side not in SIDES:
            raise ConfigError(f"paper {raw.get('id')}: side must be buy|sell, got {side!r}")
        month = pd.Period(str(get(raw, "month")), freq="M")
        booked, unit = float(get(raw, "volume")), get(raw, "unit")
        paper.append(Paper(
            id=str(get(raw, "id")),
            hub=hub,
            month=month,
            sign=SIDES[side],
            volume=to_quote_volume(booked, unit, hub, month, market_cfg),
            price=float(get(raw, "price")),
            booked_volume=booked,
            booked_unit=unit,
        ))
    fin = get(cfg, "financing")
    financing = Financing(rate=float(get(fin, "rate")), day_count_basis=int(get(fin, "day_count_basis")),
                          hedged=bool(get(fin, "hedged")))
    return Book(cargoes, paper, bool(cfg.get("placeholder", False)), financing)
