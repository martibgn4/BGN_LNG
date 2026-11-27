"""Market data for desk valuations, every number tagged with where it came from and when.

Each fetcher returns a ``Sourced`` object: the values plus the system, identifier,
field, as-of date and retrieval time. Fetchers raise rather than invent: a missing month
or an empty pull is an error with the identifier in the message, never a silent zero.

Sources reused from the rest of the repo, so the desk sees one number per thing:

* TTF (USD/MMBtu)  Bloomberg ``TMR<m><yy> Comdty`` -- ICE Endex TTF USD contract
* JKM              the JKM settlement master read by the daily settlement mail
                   (``Data/lng_report/daily_market_data_reporting.py``), not Bloomberg
* Spark curves     Spark API, credentials as in ``Data/lng_report/spark.py``
* Fuel oil         Bloomberg ``GMP02176 Index`` (the template's BDP)

Run from the BGN_LNG folder (``python -m LNGDesk...``) so ``Data`` and ``Utils`` import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import pandas as pd

BBG_MONTH_CODES = "FGHJKMNQUVXZ"


@dataclass
class Sourced:
    values: pd.Series | float
    system: str
    identifier: str
    field: str
    as_of: date | None
    retrieved_at: datetime = field(default_factory=lambda: datetime.now().replace(microsecond=0))
    notes: str = ""
    per_month_id: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def label(self) -> str:
        when = self.as_of.strftime("%d-%b-%y") if self.as_of else "date unknown"
        return f"{self.system} {self.identifier} {self.field}, as of {when}"


def month_range(first: str | pd.Timestamp, last: str | pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(first), pd.Timestamp(last), freq="MS"))


def _as_date(value) -> date | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NaT:
        return None
    return pd.Timestamp(value).date()


# --- Bloomberg -----------------------------------------------------------------------


def bbg_month_ticker(root: str, month: pd.Timestamp, yellow_key: str = "Comdty") -> str:
    # Two-digit year: expired months need it, and live months accept it.
    return f"{root}{BBG_MONTH_CODES[month.month - 1]}{month.year % 100:02d} {yellow_key}"


def bbg_monthly_curve(root: str, months: list[pd.Timestamp], value_field: str, date_field: str,
                      label: str, yellow_key: str = "Comdty", require_all: bool = True) -> Sourced:
    """One Bloomberg monthly futures strip (``<root><m><yy> <yellow_key>``), one value per month.

    ``require_all`` raises when any month comes back empty; otherwise those months are
    simply absent (for a fallback source that only covers part of the range).
    """
    from xbbg import blp

    tickers = {m: bbg_month_ticker(root, m, yellow_key) for m in months}
    quotes = blp.bdp(tickers=list(tickers.values()), flds=[value_field, date_field])
    values, dates, missing = {}, [], []
    for month, ticker in tickers.items():
        if ticker not in quotes.index or pd.isna(quotes.at[ticker, value_field]):
            missing.append(ticker)
            continue
        values[month] = float(quotes.at[ticker, value_field])
        if date_field in quotes.columns and pd.notna(quotes.at[ticker, date_field]):
            dates.append(_as_date(quotes.at[ticker, date_field]))
    if missing and require_all:
        raise RuntimeError(f"Bloomberg returned no {value_field} for {missing}")
    if not values:
        raise RuntimeError(f"Bloomberg returned no {value_field} for any {root} month")
    as_of = pd.Series(dates).mode().iloc[0] if dates else None
    notes = label
    off_date = sorted({d for d in dates if d != as_of})
    if off_date:
        notes += f"; some months carry other dates {[d.isoformat() for d in off_date]}"
    if missing:
        notes += f"; not quoted: {[t.split()[0] for t in missing]}"
    return Sourced(pd.Series(values).sort_index(), "Bloomberg", f"{root}<m><yy> {yellow_key}",
                   value_field.upper(), as_of, notes=notes,
                   per_month_id={m: t for m, t in tickers.items() if m in values})


def ttf_usd(months: list[pd.Timestamp], cfg: dict, mode: str = "settle") -> Sourced:
    """TTF in USD/MMBtu per delivery month (desk decision 23-Nov-26, questions.md Q4).

    settle: ICE TTF USD contract (TMR) PX_SETTLE.
    live:   ICE TTF EUR/MWh (TZT) x EUR/USD outright forward for the month, / MMBtu per MWh.
            Per month (desk, 23-Nov-26): bid/ask mid where both sides are quoted, else a trade
            from today, else the last settle (warned). PX_LAST alone is not live for months that
            did not trade today: it returns the last settle and fakes calendar spreads.
            The forwards are the daily settlement mail's (``EUR<tenor> BGN Curncy`` pips over
            spot, interpolated to each month's mid-point).
    """
    if mode == "settle":
        return bbg_monthly_curve(cfg["root"], months, cfg["settle_field"], cfg["settle_date_field"],
                                 "ICE Endex TTF, USD/MMBtu contract, settlement", cfg["yellow_key"])
    if mode != "live":
        raise ValueError(f"mode must be 'settle' or 'live', got {mode!r}")

    from xbbg import blp

    from Data.lng_report.daily_market_data_reporting import MMBTU_PER_MWH, eurusd_forward_curve

    root, yellow_key = cfg["live_root_eur"], cfg["yellow_key"]
    tickers = {m: bbg_month_ticker(root, m, yellow_key) for m in months}
    quotes = blp.bdp(tickers=list(tickers.values()),
                     flds=["px_bid", "px_ask", "px_last", "last_update_dt", "px_settle", "px_settle_last_dt"])
    today = date.today()
    max_spread_pct = float(cfg.get("live_max_spread_pct", 5.0))
    eur, basis, stale, too_wide, missing = {}, {}, [], [], []
    for month, ticker in tickers.items():
        row = quotes.loc[ticker] if ticker in quotes.index else pd.Series(dtype=object)
        bid, ask, last = row.get("px_bid"), row.get("px_ask"), row.get("px_last")
        two_sided = pd.notna(bid) and pd.notna(ask) and float(ask) >= float(bid) > 0
        mid = (float(bid) + float(ask)) / 2 if two_sided else None
        if two_sided and 100 * (float(ask) - float(bid)) / mid <= max_spread_pct:
            eur[month], basis[month] = mid, "mid"
            continue
        if two_sided:
            too_wide.append(month)
        if pd.notna(last) and _as_date(row.get("last_update_dt")) == today:
            eur[month], basis[month] = float(last), "trade today"
        elif pd.notna(row.get("px_settle")):
            settled = _as_date(row.get("px_settle_last_dt"))
            eur[month] = float(row["px_settle"])
            basis[month] = f"settle {settled:%d-%b-%y}" if settled else "settle"
            stale.append(month)
        else:
            missing.append(ticker)
    if missing:
        raise RuntimeError(f"Bloomberg returned no bid/ask, trade or settle for {missing}")

    fx, fx_as_of = eurusd_forward_curve([m.date() for m in months], pricing_date=today)
    fx = pd.Series({pd.Timestamp(k): v for k, v in fx.items()})
    eur = pd.Series(eur).sort_index()
    usd = eur * fx.reindex(eur.index) / MMBTU_PER_MWH
    if usd.isna().any():
        raise RuntimeError(f"No EUR/USD forward for {list(usd[usd.isna()].index)}")
    counts = pd.Series(basis).str.split().str[0].value_counts().to_dict()
    notes = (f"Live: ICE Endex TTF EUR/MWh (TZT) bid/ask mid, else today's trade, else last settle "
             f"({counts}) x EUR/USD forward (EUR<tenor> BGN Curncy, quotes of {fx_as_of}) / {MMBTU_PER_MWH}")
    warnings = []
    if too_wide:
        warnings.append(f"Live TTF: bid/ask wider than {max_spread_pct:g}% of mid ignored for "
                        f"{[f'{m:%b-%y}' for m in too_wide]}")
    if stale:
        warnings.append("Live TTF: no usable quote and no trade today for "
                        f"{[f'{m:%b-%y}' for m in stale]}; their last settle was used, so they miss "
                        "today's move (a step in the curve where they start)")
    return Sourced(usd, "Bloomberg", f"{root}<m><yy> {yellow_key} x EUR fwd", "PX_MID/PX_LAST/PX_SETTLE",
                   today, notes=notes, per_month_id={m: f"{t} ({basis[m]})" for m, t in tickers.items()},
                   warnings=warnings)


def fuel_oil_price(cfg: dict) -> Sourced:
    from xbbg import blp

    quote = blp.bdp(tickers=[cfg["ticker"]], flds=[cfg["field"], cfg["date_field"], "name"])
    if quote.empty or pd.isna(quote.iloc[0][cfg["field"]]):
        raise RuntimeError(f"Bloomberg returned no {cfg['field']} for {cfg['ticker']}")
    row = quote.iloc[0]
    return Sourced(float(row[cfg["field"]]), "Bloomberg", cfg["ticker"], cfg["field"].upper(),
                   _as_date(row.get(cfg["date_field"])), notes=str(row.get("name", "")))


# --- JKM settlement master -----------------------------------------------------------


def jkm_settlements(months: list[pd.Timestamp], cfg: dict) -> tuple[Sourced, list[str]]:
    """Latest JKM settlements from the master CSV the daily settlement mail uses.

    Returns the series and a list of warnings (e.g. the SharePoint workbook disagreeing).
    """
    from Data.lng_report.daily_market_data_reporting import jkm_settlements as _jkm, resolve_jkm_master_path

    path = resolve_jkm_master_path()
    if not path:
        raise RuntimeError("No JKM settlement master found (JKM_MASTER_PATH / Data/jkm_settlements/master.csv "
                           "/ desk path). Ask the desk for the latest settlement file.")
    wanted = [m.date() for m in months]
    series, as_of = _jkm(wanted, master_path=path)
    values = pd.Series({pd.Timestamp(k): v for k, v in series.items()}).sort_index()
    missing = [m for m in months if m not in values.index]
    if missing:
        raise RuntimeError(f"JKM master {path} (settlement {as_of}) has no month(s) "
                           f"{[f'{m:%b-%y}' for m in missing]}")

    warnings = []
    xlsx = cfg.get("xlsx_crosscheck")
    if xlsx and Path(xlsx).is_file():
        try:
            import openpyxl
            wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
            meta = {r[0]: r[1] for r in wb["Metadata"].iter_rows(values_only=True) if r and r[0]}
            latest = meta.get("Latest date")
            if latest and str(latest) != as_of.isoformat():
                warnings.append(f"JKM_settlements.xlsx says latest settlement {latest}, master.csv says {as_of}")
        except Exception as exc:  # the cross-check must not stop a refresh
            warnings.append(f"Could not read JKM_settlements.xlsx for the cross-check: {exc!r}")
    src = Sourced(values, "JKM settlement master", str(path), "settlement", as_of,
                  notes="Screenshot-built master; same file the daily settlement mail reads. "
                        "SharePoint JKM_settlements.xlsx is generated from it.")
    return src, warnings


# --- Spark ---------------------------------------------------------------------------


def spark_token() -> str:
    from Data.lng_report.spark import SPARK_CREDENTIALS_PATH
    from Utils.utils_spark import get_access_token, retrieve_credentials

    return get_access_token(*retrieve_credentials(file_path=SPARK_CREDENTIALS_PATH))


def _spark_get(uri: str, token: str) -> dict:
    from Utils.utils_spark import do_api_get_query

    try:
        return do_api_get_query(uri=uri, access_token=token)
    except SystemExit:  # the shared helper calls sys.exit on HTTP errors
        raise RuntimeError(f"Spark API request failed: {uri}") from None


def spark_latest_release(token: str, contract: str, vessel_type: str | None = None) -> dict:
    """Latest price release for a Spark contract (vessel type pinned for freight)."""
    if vessel_type:
        uri = f"/v1.0/contracts/{contract}/price-releases/?limit=1&vessel-type={vessel_type}"
        data = _spark_get(uri, token)["data"]
        if not data:
            raise RuntimeError(f"Spark returned no release for {contract} ({vessel_type})")
        return data[0]
    return _spark_get(f"/v1.0/contracts/{contract}/price-releases/latest/", token)["data"]


def spark_curve(token: str, contract: str, price_key: str, label: str, period_type: str = "month",
                vessel_type: str | None = None) -> Sourced:
    """One Spark contract's latest release as a series by period start (months or years)."""
    release = spark_latest_release(token, contract, vessel_type)
    values = {}
    for block in release["data"]:
        for point in block["dataPoints"]:
            period = point["deliveryPeriod"]
            if period.get("type") != period_type:
                continue
            price = (point["derivedPrices"].get(price_key) or {}).get("spark")
            if price is not None:
                values[pd.Timestamp(period["startAt"]).replace(day=1)] = float(price)
    if not values:
        raise RuntimeError(f"Spark {contract} release {release.get('releaseDate')} has no {period_type} "
                           f"{price_key} prices")
    ident = contract + (f" ({vessel_type})" if vessel_type else "")
    return Sourced(pd.Series(values).sort_index(), "Spark", ident, price_key,
                   _as_date(release["releaseDate"]),
                   notes=f"{label}; published {release.get('publishedAt', '?')}")


def spark_netback_nwe(token: str, fob_port_uuid: str, via_point: str) -> Sourced:
    """Spark's own US netback via NWE, as a differential to TTF, by load month."""
    reference = _spark_get("/v1.0/netbacks/reference-data/", token)
    release_date = reference["data"]["staticData"]["sparkReleases"][0]
    uri = f"/v1.0/netbacks/?fob-port={fob_port_uuid}&via-point={via_point}&release-date={release_date}"
    data = _spark_get(uri, token).get("data") or {}
    points = data.get("netbacks") or []
    if not points:
        raise RuntimeError(f"Spark netbacks returned nothing for {uri} (via-point is mandatory)")
    values = {pd.Timestamp(p["load"]["month"] + "-01"): float(p["nwe"]["ttfBasis"]["usdPerMMBtu"]) for p in points}
    return Sourced(pd.Series(values).sort_index(), "Spark", f"netbacks {data.get('name', 'Sabine Pass')}",
                   "nwe.ttfBasis", _as_date(release_date),
                   notes="Spark's own netback assumptions (its delivery date, freight and boil-off); "
                         "a cross-check, not an input")


def first_available(months: list[pd.Timestamp], chain: list[Sourced], fallback_value: float,
                    fallback_label: str) -> tuple[pd.Series, pd.Series]:
    """Per month, the first source in ``chain`` that quotes it, else the fallback.

    Returns (values, source label per month).
    """
    values, labels = {}, {}
    for month in months:
        for src in chain:
            if month in src.values.index and pd.notna(src.values[month]):
                values[month] = float(src.values[month])
                labels[month] = f"{src.notes.split(';')[0]} {src.as_of:%d-%b-%y}"
                break
        else:
            values[month] = float(fallback_value)
            labels[month] = fallback_label
    return pd.Series(values), pd.Series(labels)
