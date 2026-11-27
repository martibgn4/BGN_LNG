"""Egypt FSRU daily line-up (the agents' Excel, received by email ~once a day).

The desk saves each one to ``LINEUP_DIR`` as
``{yyyy}-{mm}-{dd}_Egypt_FSRUs_Daily_Line_Up...xlsx`` (date = day received).
This is the *official* view of the queue: which ship is alongside which FSRU,
and which ships are allocated to which FSRU, with ATA / ATB / ETB / ETD.

Workbook layout (checked on the 2026-11-16 file, report date 2026-11-15):

* one sheet per FSRU (Hoegh Galleon, Energos Eskimo, Energos Power,
  Energos Winter ...). B1 "FSRU <NAME>", B2 "PORT: <PORT> (<TERMINAL>) | LINE-UP",
  G2 the daily report date.

  - section "1. VESSEL ALONGSIDE FSRU FOR DISCHARGE": Berth (FSRU code, e.g.
    HG / EE / EP), Vessel Name, ATA, ATB, ETC / ETD, Quantity (CBM), Remarks,
    Agent, Surveyor. Vessel blank = FSRU free.
  - section "2. VESSELS AWAITING BERTHING & EXPECTED ARRIVAL": S/N, Vessel
    Name, ETA / ATA, ETB, ETC / ETD, Quantity, Remarks, Agent, Surveyor --
    the ships already allocated to that FSRU, in order.
  - optionally a merged "OPERATIONAL NOTICE" row (e.g. Energos Winter out of
    service after the 29-Jul-2026 fire).

* sheet "Expected Vessels": ships expected but with no FSRU confirmed yet
  ("Remarks & Proposed FSRU").

Dates are calendar days (local time); "TBC" means not yet known. Vessel names
are typed by hand: trailing blanks, and sometimes shortened ("LAKE MORSKIE"
for LAKE MORSKIE OKO), so matching to Bloomberg is fuzzy.
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LINEUP_DIR = Path(os.getenv(
    "EGYPT_LINEUP_DIR",
    r"C:\Users\marti.fernandezreal\BAYEGAN DIS TIC. A.S\LNG Team - 01. Miscellaneous\20. Egypt Lineup"))
FILE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_Egypt_FSRUs_Daily_Line_Up.*\.xlsx$", re.I)

# Header text (lower-case, start of cell) -> column name.
HEADERS = {
    "berth": "berth_code", "s/n": "seq", "vessel name": "vessel",
    "eta / ata": "arrival", "ata": "arrival", "atb": "berthing", "etb": "berthing",
    "etc / etd": "departure", "quantity": "qty_cbm", "remarks": "remarks",
    "attending agent": "agent", "attending surveyor": "surveyor",
}
LINEUP_COLS = ["fsru", "port", "terminal", "section", "seq", "berth_code", "vessel",
               "arrival", "arrival_raw", "berthing", "berthing_raw", "departure", "departure_raw",
               "qty_cbm", "remarks", "agent", "report_date", "file"]
SECTION_LABEL = {"alongside": "Alongside", "awaiting": "Allocated, awaiting berth",
                 "expected": "Expected, FSRU not confirmed"}


@dataclass
class Lineup:
    path: Path | None
    file_date: pd.Timestamp | None
    report_date: pd.Timestamp | None
    rows: pd.DataFrame                      # LINEUP_COLS, one row per vessel
    fsrus: pd.DataFrame                     # fsru, port, terminal, in_service, notice, alongside
    notices: list[str] = field(default_factory=list)

    @property
    def empty(self):
        return self.rows.empty and self.fsrus.empty


def empty_lineup() -> Lineup:
    return Lineup(None, None, None, pd.DataFrame(columns=LINEUP_COLS),
                  pd.DataFrame(columns=["fsru", "port", "terminal", "in_service", "notice", "alongside"]))


def latest_file(folder: Path = LINEUP_DIR) -> tuple[Path | None, pd.Timestamp | None]:
    """Newest line-up by the date in the file name (ties: newest modified)."""
    best = None
    for p in Path(folder).glob("*.xlsx"):
        m = FILE_RE.match(p.name)
        if not m or p.name.startswith("~$"):
            continue
        key = (pd.Timestamp(int(m[1]), int(m[2]), int(m[3])), p.stat().st_mtime)
        if best is None or key > best[0]:
            best = (key, p)
    return (best[1], best[0][0]) if best else (None, None)


def _date(v):
    """(timestamp or NaT, raw text) from a cell holding a date or 'TBC'."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return pd.NaT, ""
    if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year"):
        return pd.Timestamp(v).normalize(), ""
    t = str(v).strip()
    d = pd.to_datetime(t, dayfirst=True, errors="coerce")
    return (d.normalize() if pd.notna(d) else pd.NaT), ("" if pd.notna(d) else t)


def _header_map(cells) -> dict:
    out = {}
    for col, v in cells.items():
        if not isinstance(v, str):
            continue
        t = v.strip().lower()
        for k in sorted(HEADERS, key=len, reverse=True):
            if t.startswith(k):
                out[col] = HEADERS[k]
                break
    return out


def parse(path: Path, file_date=None) -> Lineup:
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows, fsrus, notices = [], [], []
    report_dates = []
    for ws in wb.worksheets:
        grid = [[c for c in r] for r in ws.iter_rows(values_only=True)]
        cell = lambda r, c: grid[r][c] if r < len(grid) and c < len(grid[r]) else None  # noqa: E731
        title = str(cell(0, 1) or "").strip()
        port_line = str(cell(1, 1) or "")
        rdate, _ = _date(cell(1, 6))
        if pd.notna(rdate):
            report_dates.append(rdate)
        unallocated = "EXPECTED" in title.upper()
        fsru = "" if unallocated else re.sub(r"^FSRU\s+", "", title, flags=re.I).upper()
        m = re.search(r"PORT:\s*([^(|]+?)\s*(?:\(([^)]*)\))?\s*(?:\||$)", port_line, re.I)
        port, terminal = (m[1].strip().title(), (m[2] or "").strip()) if m else ("", "")

        section, hmap, sheet_notice, alongside = None, {}, "", ""
        for i, r in enumerate(grid):
            texts = [str(v).strip() for v in r if isinstance(v, str) and v.strip()]
            joined = " ".join(texts).upper()
            if any(t.startswith("⚠") or "NOTICE" in t.upper() for t in texts):
                sheet_notice = " ".join(texts).lstrip("⚠️ ").strip()
                continue
            if "ALONGSIDE" in joined and "VESSEL" in joined:
                section = "alongside"; continue
            if "AWAITING" in joined or "PENDING FSRU" in joined or ("EXPECTED ARRIVAL" in joined and i > 2):
                section = "expected" if unallocated else "awaiting"; continue
            if section and any(isinstance(v, str) and v.strip().lower() == "vessel name" for v in r):
                hmap = _header_map(dict(enumerate(r))); continue
            if not section or not hmap:
                continue
            rec = {name: r[c] if c < len(r) else None for c, name in hmap.items()}
            vessel = re.sub(r"\s+", " ", str(rec.get("vessel") or "")).strip().upper()
            if not vessel:
                continue
            out = {"fsru": fsru, "port": port, "terminal": terminal, "section": section,
                   "seq": rec.get("seq"), "berth_code": str(rec.get("berth_code") or "").strip(),
                   "vessel": vessel, "remarks": str(rec.get("remarks") or "").strip(),
                   "agent": str(rec.get("agent") or "").strip(), "report_date": rdate, "file": path.name}
            for k in ("arrival", "berthing", "departure"):
                out[k], out[k + "_raw"] = _date(rec.get(k))
            q = pd.to_numeric(rec.get("qty_cbm"), errors="coerce")
            out["qty_cbm"] = q
            if section == "alongside":
                alongside = vessel
            rows.append(out)
        if fsru:
            in_service = "OUT OF SERVICE" not in sheet_notice.upper()
            fsrus.append({"fsru": fsru, "port": port, "terminal": terminal, "in_service": in_service,
                          "notice": sheet_notice, "alongside": alongside})
        if sheet_notice:
            notices.append(f"{fsru or title}: {sheet_notice}")
    wb.close()
    df = pd.DataFrame(rows).reindex(columns=LINEUP_COLS)
    rd = max(report_dates) if report_dates else pd.NaT
    return Lineup(path, file_date, rd, df, pd.DataFrame(fsrus), notices)


def load_latest(folder: Path = LINEUP_DIR) -> Lineup:
    path, fdate = latest_file(folder)
    if path is None:
        return empty_lineup()
    return parse(path, fdate)


# --- Matching to Bloomberg ------------------------------------------------------


def _norm(name) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", re.sub(r"\s+", " ", str(name).upper())).strip()


def match_names(lineup_names, bbg_names) -> dict:
    """Line-up vessel -> Bloomberg vessel name. Exact, then prefix (hand-typed
    names get shortened), then close spelling. Unmatched names are left out."""
    bbg = {_norm(n): n for n in pd.Series(bbg_names).dropna().unique()}
    out = {}
    for name in lineup_names:
        n = _norm(name)
        if not n:
            continue
        if n in bbg:
            out[name] = bbg[n]; continue
        pref = [k for k in bbg if k.startswith(n + " ") or n.startswith(k + " ")]
        if len(pref) == 1:
            out[name] = bbg[pref[0]]; continue
        close = difflib.get_close_matches(n, list(bbg), n=1, cutoff=0.88)
        if close:
            out[name] = bbg[close[0]]
    return out


def attach_bloomberg(lu: Lineup, fleet: pd.DataFrame, area_cls: pd.DataFrame) -> pd.DataFrame:
    """Line-up rows with the matching Bloomberg ship: IMO, live state, ETA, position."""
    df = lu.rows.copy()
    if df.empty:
        return df.assign(imo=pd.Series(dtype="Int64"), bbg_name="", ais_state="", ais_where="",
                         ais_eta=pd.NaT, ais_dest="", ais_wait_days=np.nan)
    names = pd.concat([fleet["name"], area_cls["name"]]).dropna().unique()
    m = match_names(df["vessel"], names)
    df["bbg_name"] = df["vessel"].map(m).fillna("")
    f = fleet.drop_duplicates("name").set_index("name")
    a = area_cls.drop_duplicates("name").set_index("name")
    df["imo"] = pd.array([f["imo"].get(n, a["imo"].get(n, pd.NA)) if n else pd.NA for n in df["bbg_name"]],
                         dtype="Int64")
    df["ais_state"] = [a["state"].get(n, "not in area") if n else "no AIS match" for n in df["bbg_name"]]
    df["ais_where"] = [(a["waiting_at"].get(n) or a["zone"].get(n) or "") if n in a.index else "" for n in df["bbg_name"]]
    df["ais_wait_days"] = [a["days_in_port"].get(n, np.nan) if n in a.index else np.nan for n in df["bbg_name"]]
    df["ais_eta"] = [f["eta"].get(n, pd.NaT) if n else pd.NaT for n in df["bbg_name"]]
    df["ais_dest"] = [f["dest_raw"].get(n, "") if n else "" for n in df["bbg_name"]]
    return df


def ain_sokhna(df: pd.DataFrame) -> pd.Series:
    return df["port"].str.upper().str.contains("SUKHNA|SOKHNA", na=False)
