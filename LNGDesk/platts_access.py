"""Platts for the desk: credentials, and the NWE DES vs Dutch TTF forward curve from Platts LNG Daily.

    python -m LNGDesk.platts_access check        # log in, show where the credentials came from
    python -m LNGDesk.platts_access nwe          # latest LNG Daily: the NWE forward curve table

NWE discount (trader, 01-Dec-26: "I do not trust Spark for NWE discounts, use Platts"):
the monthly NWE DES vs Dutch TTF assessments (LNDTA01-11, NWEBP00 for Mo12) and the strips
(quarters LDNFC00/LDNFD00, seasons LDNFA00/LDNFB00, years LDNFE00/LDNFF00/LDNFG00), 16:30 London.
The account's data API (MarketData / ForwardCurves) returns only NWEBP00: every other symbol of
that curve comes back "unsubscribed_symbol" (checked 01-Dec-26; they sit in the DLF LNG Forward
Curves package). The same numbers are published in the "DES Northwest Europe LNG Forward Curve"
table of Platts LNG Daily, which the account can download (Insights packages). So each refresh
downloads the latest LNG Daily PDF, reads that table, and checks NWEBP00 against the data API
for the same date. Once DLF is on the account, read the curve from the API instead.

Credentials, in order (the value is never printed):
  1. SPGCI_USERNAME / SPGCI_PASSWORD (/ SPGCI_APPKEY) in this process's environment;
  2. the same names in the Windows user environment (so `setx` works without a restart);
  3. the constants in Data/lng_report/platts.py (trader, 01-Dec-26: use the login in the repo).
     That file holds the password in plain text in git; moving it to (1)/(2) is better.

The PDF is licensed Platts content: it is cached under LNGDesk/output/platts (gitignored) and
never published.
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

LNGDESK_DIR = Path(__file__).resolve().parent
CACHE_DIR = LNGDESK_DIR / "output" / "platts"
TABLE_TITLE = "DES Northwest Europe LNG Forward Curve"
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                      "Dec"], start=1)}
ROW = re.compile(r"^(?P<label>.+?)\s+(?P<sym1>[A-Z]{5}\d{2})\s+(?P<v1>-?[\d,.]+|NA)"
                 r"(?:\s+(?P<sym2>[A-Z]{5}\d{2})\s+(?P<v2>-?[\d,.]+|NA))?")
ISSUE_DATE = re.compile(r"Issue \d+ / (\w+ \d{1,2}, \d{4})")


class CredentialsMissing(RuntimeError):
    pass


def _user_env(name: str) -> str | None:
    """A variable from the Windows user environment (HKCU\\Environment), if any."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return winreg.QueryValueEx(key, name)[0] or None
    except (ImportError, OSError):
        return None


def credentials() -> tuple[str, str, str, str]:
    """(username, password, appkey, where they came from). Never print the password."""
    user, pw = os.environ.get("SPGCI_USERNAME"), os.environ.get("SPGCI_PASSWORD")
    if user and pw:
        return user, pw, os.environ.get("SPGCI_APPKEY", ""), "process environment"
    user, pw = _user_env("SPGCI_USERNAME"), _user_env("SPGCI_PASSWORD")
    if user and pw:
        return user, pw, _user_env("SPGCI_APPKEY") or "", "Windows user environment"
    try:
        mod = importlib.import_module("Data.lng_report.platts")
        user, pw = getattr(mod, "SPGCI_USERNAME", None), getattr(mod, "SPGCI_PASSWORD", None)
    except Exception:  # noqa: BLE001 - any import failure means "not available here"
        user = pw = None
    if user and pw:
        return user, pw, getattr(mod, "SPGCI_APPKEY", "") or "", "Data/lng_report/platts.py (repo; trader 01-Dec-26)"
    raise CredentialsMissing("No Platts login: set SPGCI_USERNAME and SPGCI_PASSWORD (user environment).")


def login() -> str:
    """Set spgci credentials; returns where they came from."""
    import spgci as ci
    user, pw, appkey, origin = credentials()
    ci.set_credentials(user, pw, appkey)
    return origin


# --- LNG Daily -----------------------------------------------------------------------


@dataclass
class LngDaily:
    path: Path
    issue_date: date
    package_id: str
    updated: datetime | None


def latest_lng_daily(cache_dir: Path = CACHE_DIR, on_or_before: date | None = None) -> LngDaily:
    """Download (or reuse from the cache) the latest Platts LNG Daily PDF."""
    import spgci as ci
    login()
    ins = ci.Insights()
    since = pd.Timestamp(on_or_before or date.today()) - pd.Timedelta(days=10)
    pk = ins.get_packages(publication="LNG Daily", updated_date_gte=since.to_pydatetime())
    pk = pk[pk["mimeType"].astype(str).eq("application/pdf")] if "mimeType" in pk else pk.iloc[0:0]
    if on_or_before is not None:
        pk = pk[pd.to_datetime(pk["updatedDate"]).dt.tz_localize(None) < pd.Timestamp(on_or_before) + pd.Timedelta(days=1, hours=12)]
    if pk.empty:
        raise RuntimeError("Platts Insights: no LNG Daily PDF in the last 10 days for this login")
    row = pk.sort_values("updatedDate").iloc[-1]
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"LNG_Daily_{row['id']}.pdf"
    if not path.is_file():
        ins.get_content(str(row["id"]), download=str(path))
    issue = _issue_date(path)
    named = cache_dir / f"LNG_Daily_{issue:%Y-%m-%d}.pdf"
    if not named.is_file():
        path.replace(named)
    elif path.exists() and path != named:
        path.unlink()
    return LngDaily(named, issue, str(row["id"]), pd.Timestamp(row["updatedDate"]).to_pydatetime())


def cached_lng_daily(path: Path | str | None = None, cache_dir: Path = CACHE_DIR) -> LngDaily:
    """An LNG Daily PDF already on disk (default: the newest LNG_Daily_<date>.pdf in the cache), with
    no Platts login. For refreshes on a machine without SPGCI_USERNAME / SPGCI_PASSWORD set
    (Marti, 08-Dec-26): the issue date is read from page 1, and the caller must say that NWEBP00 was
    not checked against the data API."""
    if path is None:
        found = sorted(cache_dir.glob("LNG_Daily_????-??-??.pdf"))
        if not found:
            raise FileNotFoundError(f"No cached LNG Daily PDF in {cache_dir}")
        path = found[-1]
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    updated = datetime.fromtimestamp(path.stat().st_mtime).replace(microsecond=0)
    return LngDaily(path, _issue_date(path), "cache", updated)


def _pages_text(path: Path) -> list[str]:
    import pypdf
    return [p.extract_text() or "" for p in pypdf.PdfReader(str(path)).pages]


def _issue_date(path: Path) -> date:
    first = _pages_text(path)[0]
    match = ISSUE_DATE.search(first)
    if not match:
        raise ValueError(f"{path.name}: no issue date on page 1")
    return datetime.strptime(match.group(1), "%B %d, %Y").date()


def _periods(label: str) -> tuple[str, list[pd.Timestamp]] | None:
    """('month'|'quarter'|'season'|'year', the months a table label covers)."""
    label = " ".join(label.split())
    if m := re.fullmatch(r"([A-Z][a-z]{2}) (\d{2})", label):
        return "month", [pd.Timestamp(2000 + int(m.group(2)), MONTHS[m.group(1)], 1)]
    if m := re.fullmatch(r"Q([1-4]) (\d{4})", label):
        start = pd.Timestamp(int(m.group(2)), 3 * int(m.group(1)) - 2, 1)
        return "quarter", list(pd.date_range(start, periods=3, freq="MS"))
    if m := re.fullmatch(r"(Summer|Winter) (\d{4})", label):    # Summer Apr-Sep, Winter Oct-Mar
        start = pd.Timestamp(int(m.group(2)), 4 if m.group(1) == "Summer" else 10, 1)
        return "season", list(pd.date_range(start, periods=6, freq="MS"))
    if m := re.fullmatch(r"(\d{4})", label):
        return "year", list(pd.date_range(pd.Timestamp(int(m.group(1)), 1, 1), periods=12, freq="MS"))
    return None


def nwe_forward_table(path: Path) -> pd.DataFrame:
    """The 'DES Northwest Europe LNG Forward Curve' table: one row per period with the outright
    (symbol, $/MMBtu) and the differential to Dutch TTF (symbol, $/MMBtu). NA stays NaN."""
    text = next((t for t in _pages_text(path) if TABLE_TITLE in t), None)
    if text is None:
        raise ValueError(f"{path.name}: no '{TABLE_TITLE}' table")
    rows = []
    for line in text[text.find(TABLE_TITLE) + len(TABLE_TITLE):].splitlines():
        line = line.strip()
        if not line:
            continue
        match = ROW.match(line)
        if not match:
            if rows:
                break               # first line that is not a row ends the table
            continue
        period = _periods(match.group("label"))
        if period is None:
            if rows and not match.group("label").startswith("Balmo"):
                break
            continue
        num = lambda v: float(v.replace(",", "")) if v and v != "NA" else float("nan")  # noqa: E731
        rows.append(dict(label=" ".join(match.group("label").split()), kind=period[0], months=period[1],
                         outright_symbol=match.group("sym1"), outright=num(match.group("v1")),
                         vs_ttf_symbol=match.group("sym2"), vs_ttf=num(match.group("v2"))))
    if not rows:
        raise ValueError(f"{path.name}: the '{TABLE_TITLE}' table has no rows")
    return pd.DataFrame(rows)


SPAN_ORDER = {"month": 0, "quarter": 1, "season": 2, "year": 3}


def nwe_vs_ttf(months: list[pd.Timestamp], use_strips: bool = True,
               daily: LngDaily | None = None, check_api: bool = True) -> tuple["Sourced", "Sourced", pd.DataFrame]:
    """Platts NWE DES vs Dutch TTF per month: (monthly assessments, strips spread over their months,
    the raw table). A month takes its own assessment; with ``use_strips`` a month without one takes
    the shortest strip that covers it (quarter, then season, then year), flat. NWEBP00 is checked
    against the data API for the issue date."""
    from LNGDesk.market_data import Sourced

    daily = daily or latest_lng_daily()
    table = nwe_forward_table(daily.path)
    warnings = []
    if check_api:
        warnings += _check_against_api(table, daily.issue_date)
    monthly, monthly_ids, strip, strip_ids = {}, {}, {}, {}
    for r in table.sort_values("kind", key=lambda k: k.map(SPAN_ORDER)).itertuples():
        if pd.isna(r.vs_ttf):
            continue
        for m in r.months:
            if r.kind == "month":
                monthly[m], monthly_ids[m] = r.vs_ttf, r.vs_ttf_symbol
            elif use_strips and m not in strip:
                strip[m], strip_ids[m] = r.vs_ttf, f"{r.vs_ttf_symbol} ({r.label})"
    wanted = set(pd.Timestamp(m) for m in months)
    keep = lambda d: {m: v for m, v in d.items() if m in wanted}  # noqa: E731
    ident = f"LNG Daily {daily.issue_date:%d-%b-%y}"
    field = "vs Dutch TTF, 16:30 UK"
    month_src = Sourced(pd.Series(keep(monthly), dtype=float).sort_index(), "Platts", ident + " (LNDTA, NWEBP00)",
                        field, daily.issue_date, notes=f"Platts NWE month; {daily.path.name}",
                        per_month_id=keep(monthly_ids), warnings=list(warnings))
    strip_src = Sourced(pd.Series(keep(strip), dtype=float).sort_index(), "Platts", ident + " (LDNF strips)",
                        field, daily.issue_date, notes=f"Platts NWE strip; {daily.path.name}",
                        per_month_id=keep(strip_ids))
    return month_src, strip_src, table


def _check_against_api(table: pd.DataFrame, issue: date) -> list[str]:
    """The PDF's NWEBP00 (the one curve symbol the API serves) against MarketData for that date."""
    import spgci as ci
    row = table[table["vs_ttf_symbol"].eq("NWEBP00")]
    if row.empty or pd.isna(row["vs_ttf"].iloc[0]):
        return ["Platts check: NWEBP00 not in the LNG Daily table"]
    hist = ci.MarketData().get_assessments_by_symbol_historical(symbol="NWEBP00", assess_date=issue)
    if hist is None or len(hist) == 0:
        return [f"Platts check: NWEBP00 has no API value for {issue:%d-%b-%y}"]
    api, pdf = float(hist["value"].iloc[0]), float(row["vs_ttf"].iloc[0])
    if abs(api - pdf) > 1e-9:
        raise RuntimeError(f"Platts LNG Daily {issue:%d-%b-%y} NWEBP00 {pdf} differs from the API {api}")
    return []


def _main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Platts access for the LNG desk")
    parser.add_argument("command", choices=("check", "nwe"))
    args = parser.parse_args(argv)
    origin = login()
    print(f"Platts login OK (credentials from {origin})")
    if args.command == "nwe":
        daily = latest_lng_daily()
        table = nwe_forward_table(daily.path)
        _check_against_api(table, daily.issue_date)
        print(f"LNG Daily {daily.issue_date:%d-%b-%y} ({daily.path}); NWEBP00 agrees with the API")
        with pd.option_context("display.width", 160):
            print(table.drop(columns="months").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
