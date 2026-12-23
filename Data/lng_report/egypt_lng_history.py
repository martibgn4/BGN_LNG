"""Local day-by-day history for the Egypt LNG delay monitor.

Bloomberg only serves the *current* state of the fleet, and the TPD:DEX
discharge log only reaches back ~4 months (2,000-row cap). Everything the
desk wants to say over time -- how long ships really waited, whether the
queue is building, whether ETAs keep slipping -- has to come from what this
module stores, one row per day per thing.

Store: ``<snapshot_dir>/history/`` (default ``<repo>/output/egypt_lng/history``,
override with ``EGYPT_LNG_SNAPSHOT_DIR``). All plain CSV so it opens in Excel.

    daily_summary.csv  one row per day: every headline number in the report
    vessel_log.csv     one row per day per vessel in the Egypt polygon
    inbound_log.csv    one row per day per cargo that declares Egypt
    fsru_log.csv       one row per day per FSRU (draft = fill proxy)
    lineup_log.csv     one row per day per vessel in the agents' FSRU line-up
                       (the Excel the desk saves daily), with its report date
    discharges.csv     every Egypt/Jordan discharge TPD:DEX has ever shown us,
                       de-duplicated, with the date we first saw it. Grows past
                       the 4-month window from today on.
    raw/               the full per-run tables, for debugging

Re-running on the same (UTC) day replaces that day's rows, so a manual
re-run after the scheduled one never double-counts.

The derived views live here too:

    changes_since_previous  the "what changed since the last run" story
    waiting_episodes        each ship's queue episode and its realised wait
    plot_*                  trend charts for the report
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from Data.lng_report.styling import dark_layout

# waiting_at / wait_start / days_in_area added 2026-11-12 (ships held north of
# Suez); older rows have them blank and fall back to zone / arrival_time.
VESSEL_COLS = ["imo", "name", "state", "note", "zone", "waiting_at", "laden", "nav_status", "cargo_status",
               "draft_pct", "cargo_t", "dest", "dest_raw", "arrival_port", "arrival_time", "wait_start",
               "eta", "days_in_port", "days_in_area", "nearest_fsru", "fsru_km", "lat", "lon", "last_seen"]
INBOUND_COLS = ["imo", "name", "kind", "laden", "terminal", "dest_raw", "eta", "eta_days",
                "eta_stale", "cargo_t", "draft_pct", "dist_km", "lat", "lon", "last_seen"]
FSRU_COLS = ["imo", "name", "zone", "draft_pct", "draft_m", "nav_status", "hours_since_seen",
             "last_seen", "lat", "lon"]
DISCHARGE_KEY = ["imo", "berth", "arrival"]
LINEUP_LOG_COLS = ["imo", "vessel", "bbg_name", "fsru", "port", "section", "seq", "arrival", "arrival_raw",
                   "berthing", "berthing_raw", "departure", "departure_raw", "qty_cbm", "remarks",
                   "agent", "report_date", "file", "ais_state", "ais_where"]
QUEUED = ["Waiting to discharge", "Discharging"]

# Same unit, one chart: day counts. Colours follow the reference categorical
# order (dark steps) and the map's state colours where the meaning is shared.
SERIES_COLOR = {"waiting": "#d95926", "discharging": "#3987e5", "laden_inbound_14d": "#199e70",
                "max_wait_so_far_days": "#d95926", "expected_wait_arrive_today": "#3987e5",
                "expected_wait_arrive_7d": "#199e70"}
FSRU_COLOR = {"HOEGH GALLEON": "#3987e5", "ENERGOS ESKIMO": "#199e70",
              "ENERGOS POWER": "#c98500", "EXCELERATE ACADIA": "#d55181"}


@dataclass
class History:
    summary: pd.DataFrame
    vessels: pd.DataFrame
    inbound: pd.DataFrame
    fsrus: pd.DataFrame
    discharges: pd.DataFrame
    today: str
    lineup: pd.DataFrame = None

    @property
    def dates(self):
        return sorted(self.summary["date"].unique()) if not self.summary.empty else []

    @property
    def previous(self):
        prev = [d for d in self.dates if d < self.today]
        return prev[-1] if prev else None


# --- Store --------------------------------------------------------------------------


def history_dir(base: Path) -> Path:
    d = Path(base) / "history"
    (d / "raw").mkdir(parents=True, exist_ok=True)
    return d


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"date": str}) if path.exists() else pd.DataFrame()


def _upsert_day(path: Path, new: pd.DataFrame, day: str) -> pd.DataFrame:
    """Replace ``day``'s rows in a date-keyed log with ``new``."""
    old = _read(path)
    new = new.copy()
    new.insert(0, "date", day)
    if not old.empty:
        old = old[old["date"] != day]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("date", kind="stable")
    new.to_csv(path, index=False)
    return new


def _merge_discharges(path: Path, latest: pd.DataFrame, day: str) -> pd.DataFrame:
    old = _read(path)
    new = latest.copy()
    new["first_logged"] = day
    for c in ("arrival", "departure"):
        new[c] = pd.to_datetime(new[c]).dt.strftime("%Y-%m-%d")
    if not old.empty:
        old["imo"] = pd.to_numeric(old["imo"], errors="coerce").astype("Int64")
        # Keep the oldest first_logged for rows we already had; take the latest
        # values (TPD sometimes revises departure / quantity) for everything else.
        first = old.set_index(DISCHARGE_KEY)["first_logged"]
        new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(DISCHARGE_KEY, keep="last")
        idx = new.set_index(DISCHARGE_KEY).index
        new["first_logged"] = [first.get(k, fl) for k, fl in zip(idx, new["first_logged"])]
    new = new.sort_values(["arrival", "berth"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def carry_wait_start(base: Path, area_cls: pd.DataFrame, now: pd.Timestamp, max_gap_days=3) -> pd.DataFrame:
    """Keep a ship's original wait start across moves.

    A cargo held off Port Said that then anchors at Ain Sokhna gets a fresh
    ARRIVAL_TIME there; the wait it already did must not be forgotten. For each
    ship queued today, take the earliest wait start in its unbroken run of
    queued days in the vessel log (gaps of up to ``max_gap_days`` allowed).
    """
    v = _typed(_read(Path(base) / "history" / "vessel_log.csv"))
    df = area_cls.copy()
    if v.empty or "state" not in v:
        return df
    today = pd.Timestamp(now.strftime("%Y-%m-%d"))
    v = v[v["date"] < now.strftime("%Y-%m-%d")].copy()
    v["day"] = pd.to_datetime(v["date"])
    if "wait_start" not in v:
        v["wait_start"] = pd.NaT
    v["wait_start"] = v["wait_start"].fillna(v["arrival_time"])
    for i, r in df[df["state"].isin(QUEUED)].iterrows():
        g = v[v["imo"].eq(r["imo"])].sort_values("day")
        start, last = pd.NaT, today
        for _, x in g[::-1].iterrows():  # walk back from yesterday
            if (last - x["day"]).days > max_gap_days or x["state"] not in QUEUED:
                break
            if pd.notna(x["wait_start"]):
                start = x["wait_start"] if pd.isna(start) else min(start, x["wait_start"])
            last = x["day"]
        if pd.notna(start) and (pd.isna(r["wait_start"]) or start < r["wait_start"]):
            df.at[i, "wait_start"] = start
    df["days_in_port"] = (now - pd.to_datetime(df["wait_start"], utc=True)).dt.total_seconds() / 86400
    return df


def record_day(base: Path, now: pd.Timestamp, summary: dict, area_cls: pd.DataFrame,
               fsrus: pd.DataFrame, inbound: pd.DataFrame, discharges: pd.DataFrame,
               raw_tables: dict | None = None, lineup: pd.DataFrame | None = None) -> History:
    """Write today's rows into every log and return the full history."""
    d = history_dir(base)
    day = now.strftime("%Y-%m-%d")
    summ = _upsert_day(d / "daily_summary.csv", pd.DataFrame([summary]), day)
    ves = _upsert_day(d / "vessel_log.csv", area_cls.reindex(columns=VESSEL_COLS), day)
    inb = _upsert_day(d / "inbound_log.csv", inbound.reindex(columns=INBOUND_COLS), day)
    fs = _upsert_day(d / "fsru_log.csv", fsrus.reindex(columns=FSRU_COLS), day)
    dis = _merge_discharges(d / "discharges.csv", discharges, day)
    lu = _upsert_day(d / "lineup_log.csv", (lineup if lineup is not None else pd.DataFrame())
                     .reindex(columns=LINEUP_LOG_COLS), day)
    for name, df in (raw_tables or {}).items():
        df.to_csv(d / "raw" / f"{name}_{now:%Y%m%d_%H%M}.csv", index=False)
    return History(_typed(summ), _typed(ves), _typed(inb), _typed(fs), _typed_dis(dis), day, _typed_lu(lu))


def load_history(base: Path, today: str) -> History:
    d = Path(base) / "history"
    return History(_typed(_read(d / "daily_summary.csv")), _typed(_read(d / "vessel_log.csv")),
                   _typed(_read(d / "inbound_log.csv")), _typed(_read(d / "fsru_log.csv")),
                   _typed_dis(_read(d / "discharges.csv")), today, _typed_lu(_read(d / "lineup_log.csv")))


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    if "imo" in df:
        df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    for c in ("arrival_time", "wait_start", "eta", "last_seen"):
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
    if "laden" in df:
        df["laden"] = df["laden"].astype(str).str.lower().eq("true")
    return df


def _typed_lu(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date"] + LINEUP_LOG_COLS)
    df = df.copy()
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    for c in ("arrival", "berthing", "departure", "report_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in ("arrival_raw", "berthing_raw", "departure_raw", "remarks", "fsru", "section", "vessel"):
        df[c] = df[c].fillna("").astype(str)
    return df


def _typed_dis(df: pd.DataFrame) -> pd.DataFrame:
    """Discharges as the main module expects them (naive day timestamps)."""
    if df.empty:
        return df
    df = df.copy()
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    for c in ("arrival", "departure"):
        df[c] = pd.to_datetime(df[c])
    return df


# --- Derived views ---------------------------------------------------------------------


def waiting_episodes(h: History, max_gap_days=3) -> pd.DataFrame:
    """One row per ship per queue episode at an import terminal.

    An episode is the run of daily snapshots in which the ship was waiting or
    discharging (gaps of up to ``max_gap_days`` allowed for missed runs). Its
    realised wait is berth arrival (TPD:DEX, day resolution) minus the port
    arrival Bloomberg reported. Ongoing episodes carry the wait so far.
    """
    v = h.vessels
    if v.empty:
        return pd.DataFrame()
    v = v[v["state"].isin(["Waiting to discharge", "Discharging"])].copy()
    if v.empty:
        return pd.DataFrame()
    v["day"] = pd.to_datetime(v["date"])
    if "wait_start" not in v:
        v["wait_start"] = pd.NaT
    if "waiting_at" not in v:
        v["waiting_at"] = np.nan
    v["wait_start"] = v["wait_start"].fillna(v["arrival_time"])
    v["waiting_at"] = v["waiting_at"].where(v["waiting_at"].notna() & v["waiting_at"].astype(str).ne(""), v["zone"])
    today = pd.Timestamp(h.today)
    rows = []
    for imo, g in v.sort_values("day").groupby("imo"):
        ep = (g["day"].diff().dt.days.fillna(0) > max_gap_days).cumsum()
        for _, e in g.groupby(ep):
            # Earliest wait start seen in the episode: a ship that waited off
            # Port Said keeps that start after it moves to Ain Sokhna.
            arr = e["wait_start"].dropna().min()
            arr_n = arr.tz_localize(None) if pd.notna(arr) else e["day"].min()
            first_dis = e.loc[e["state"].eq("Discharging"), "day"].min()
            berth_row = pd.DataFrame()
            if not h.discharges.empty:
                dd = h.discharges[h.discharges["imo"].eq(imo)
                                  & (h.discharges["arrival"] >= arr_n.normalize() - pd.Timedelta(days=1))
                                  & (h.discharges["arrival"] <= e["day"].max() + pd.Timedelta(days=5))]
                berth_row = dd.sort_values("arrival").head(1)
            berthed_at = berth_row["arrival"].iloc[0] if len(berth_row) else first_dis
            lu_fsru = ""
            if h.lineup is not None and not h.lineup.empty:
                lu = h.lineup[h.lineup["imo"].eq(imo) & h.lineup["section"].eq("alongside")
                              & (h.lineup["berthing"] >= arr_n.normalize() - pd.Timedelta(days=1))]
                if len(lu):
                    atb = lu["berthing"].min()
                    lu_fsru = lu.loc[lu["berthing"].idxmin(), "fsru"]
                    if pd.isna(berthed_at) or atb < berthed_at:
                        berthed_at = atb
            ongoing = e["day"].max() >= today - pd.Timedelta(days=1) and pd.isna(berthed_at)
            end = berthed_at if pd.notna(berthed_at) else e["day"].max()
            wait = max(0.0, (end - arr_n).total_seconds() / 86400)
            if ongoing:  # as of the latest run
                last = e.iloc[-1]
                wait = max(0.0, (last["day"] + pd.Timedelta(hours=12) - arr_n).total_seconds() / 86400) \
                    if pd.isna(last["days_in_port"]) else float(last["days_in_port"])
            rows.append({
                "name": e["name"].iloc[-1], "imo": imo, "terminal": e["zone"].iloc[-1] or "Ain Sokhna",
                "waited_at": " > ".join(dict.fromkeys(e["waiting_at"].dropna().astype(str))),
                "wait_start": arr_n, "first_seen_waiting": e["day"].min(),
                "last_seen_in_queue": e["day"].max(),
                "berth": berth_row["berth"].iloc[0] if len(berth_row) else lu_fsru or (
                    e.loc[e["state"].eq("Discharging"), "nearest_fsru"].iloc[0] if pd.notna(first_dis) else ""),
                "berthed": berthed_at,
                "wait_days": wait,
                "status": "waiting" if ongoing else ("berthed" if pd.notna(berthed_at) else "left queue (no berth seen)"),
            })
    return pd.DataFrame(rows).sort_values("first_seen_waiting", ascending=False).reset_index(drop=True)


def _names(df):
    return ", ".join(sorted(df["name"].astype(str).unique()))


def changes_since_previous(h: History) -> list[str]:
    """Plain-language story of what moved since the previous run."""
    prev, today = h.previous, h.today
    if prev is None:
        return [f"History starts today ({today}). From the next run this section says what changed "
                f"day over day: ships joining or leaving the queue, berthings, new or dropped "
                f"Egypt declarations, ETA slips and FSRU fill."]
    out = []
    s = h.summary.set_index("date")
    a, b = s.loc[prev], s.loc[today]
    gap = (pd.Timestamp(today) - pd.Timestamp(prev)).days
    head = f"Since {prev}" + (f" ({gap} days ago)" if gap > 1 else "") + ":"
    out.append(head)

    def delta(col, label, unit="", fmt="{:.0f}"):
        x0, x1 = a.get(col), b.get(col)
        if pd.isna(x0) or pd.isna(x1) or abs(x1 - x0) < 1e-9:
            return
        sign = "up" if x1 > x0 else "down"
        out.append(f"{label} {sign} from {fmt.format(x0)}{unit} to {fmt.format(x1)}{unit}.")

    delta("waiting", "Ships waiting")
    delta("laden_inbound_14d", "Declared laden arrivals within 14 days")
    delta("expected_wait_arrive_today", "Model wait for a cargo arriving now", " d", "{:.1f}")
    delta("cargoes_last_30d", "Cargoes discharged in the last 30 days")

    v = h.vessels
    vp, vt = v[v["date"].eq(prev)], v[v["date"].eq(today)]
    wp = vp[vp["state"].eq("Waiting to discharge")]
    wt = vt[vt["state"].eq("Waiting to discharge")]
    joined = wt[~wt["imo"].isin(wp["imo"])]
    def where(r):
        w = r.get("waiting_at")
        return w if isinstance(w, str) and w else (r["zone"] or "Egypt")

    def since(r):
        t = r.get("wait_start")
        t = t if pd.notna(t) else r["arrival_time"]
        return "" if pd.isna(t) else f" (waiting since {t:%d-%b})"

    for _, r in joined.iterrows():
        out.append(f"Joined the queue at {where(r)}: {r['name']}{since(r)}.")
    left = wp[~wp["imo"].isin(wt["imo"])]
    for _, r in left.iterrows():
        now_row = vt[vt["imo"].eq(r["imo"])]
        state = now_row["state"].iloc[0] if len(now_row) else "out of the area"
        out.append(f"Left the queue: {r['name']} - now {state.lower()}.")
    for _, r in wt[wt["imo"].isin(wp["imo"])].iterrows():
        if pd.notna(r["days_in_port"]):
            moved = vp.loc[vp["imo"].eq(r["imo"])].iloc[0]
            hop = "" if where(moved) == where(r) else f" (moved from {where(moved)})"
            out.append(f"Still waiting: {r['name']} at {where(r)}{hop}, {r['days_in_port']:.1f} days so far.")

    dis = h.discharges
    if not dis.empty and "first_logged" in dis:
        new = dis[(dis["first_logged"].astype(str) > prev) & dis["country"].eq("Egypt")]
        for _, r in new.iterrows():
            out.append(f"New discharge logged: {r['vessel']} at {r['berth']} "
                       f"({r['arrival']:%d-%b} to {r['departure']:%d-%b}).")

    i = h.inbound
    ip, it = i[i["date"].eq(prev)], i[i["date"].eq(today)]
    for _, r in it[~it["imo"].isin(ip["imo"])].iterrows():
        eta = "no ETA" if pd.isna(r["eta"]) else f"ETA {r['eta']:%d-%b}"
        out.append(f"New Egypt declaration: {r['name']} ({r['kind'].lower()}, {eta}).")
    arrived = set(vt.loc[vt["state"].isin(["Waiting to discharge", "Discharging"]), "imo"])
    for _, r in ip[~ip["imo"].isin(it["imo"])].iterrows():
        why = "arrived" if r["imo"] in arrived else "no longer declares Egypt (diverted or re-declared)"
        out.append(f"Dropped from inbound: {r['name']} - {why}.")
    both = ip.merge(it, on="imo", suffixes=("_p", "_t"))
    for _, r in both.iterrows():
        if pd.notna(r["eta_p"]) and pd.notna(r["eta_t"]):
            shift = (r["eta_t"] - r["eta_p"]).total_seconds() / 3600
            if abs(shift) >= 12:
                out.append(f"ETA {'slipped' if shift > 0 else 'pulled in'} {abs(shift) / 24:.1f} d: "
                           f"{r['name_t']} now {r['eta_t']:%d-%b %H:%M}.")

    out += lineup_changes(h, prev, today)

    f = h.fsrus
    fp, ft = f[f["date"].eq(prev)], f[f["date"].eq(today)]
    for _, r in ft.merge(fp, on="imo", suffixes=("", "_p")).iterrows():
        if r["hours_since_seen"] < 48 and pd.notna(r["draft_pct"]) and pd.notna(r["draft_pct_p"]) \
                and abs(r["draft_pct"] - r["draft_pct_p"]) >= 2:
            word = "filled" if r["draft_pct"] > r["draft_pct_p"] else "drew down"
            out.append(f"FSRU {r['name']} {word}: draft {r['draft_pct_p']:.0f}% to {r['draft_pct']:.0f}%.")

    if len(out) == 1:
        out.append("No material change.")
    return out


def lineup_changes(h: History, prev: str, today: str) -> list[str]:
    """What moved in the agents' line-up between two runs (only if a newer report arrived)."""
    lu = h.lineup
    if lu is None or lu.empty:
        return []
    a, b = lu[lu["date"].eq(prev)], lu[lu["date"].eq(today)]
    if b.empty:
        return []
    if a.empty:
        return [f"Line-up tracked from today (report of {b['report_date'].max():%d-%b})."]
    ra, rb = a["report_date"].max(), b["report_date"].max()
    if pd.notna(ra) and pd.notna(rb) and rb <= ra:
        return [f"No new line-up since the report of {rb:%d-%b}."]
    out = [f"New line-up (report of {rb:%d-%b}):"]

    def d(v, raw=""):
        return v.strftime("%d-%b") if pd.notna(v) else (raw or "TBC")

    ka = a.set_index("vessel")
    for _, r in b.iterrows():
        v = r["vessel"]
        if v not in ka.index:
            what = "alongside" if r["section"] == "alongside" else "allocated to" if r["fsru"] else "expected, FSRU"
            out.append(f"  Added: {v} {what} {r['fsru'] or 'not confirmed'} (ETA/ATA {d(r['arrival'], r['arrival_raw'])}).")
            continue
        o = ka.loc[v] if not isinstance(ka.loc[v], pd.DataFrame) else ka.loc[v].iloc[0]
        if o["section"] != "alongside" and r["section"] == "alongside":
            out.append(f"  Berthed: {v} alongside {r['fsru']} (ATB {d(r['berthing'])}, "
                       f"ETD {d(r['departure'], r['departure_raw'])}).")
            continue
        elif o["fsru"] != r["fsru"]:
            out.append(f"  Re-allocated: {v} from {o['fsru'] or 'unconfirmed'} to {r['fsru'] or 'unconfirmed'}.")
        for col, label in (("arrival", "ETA/ATA"), ("berthing", "ETB"), ("departure", "ETD")):
            x0, x1 = o[col], r[col]
            if pd.notna(x0) and pd.notna(x1) and x0 != x1:
                out.append(f"  {label} {'slipped' if x1 > x0 else 'pulled in'} for {v}: {x0:%d-%b} to {x1:%d-%b}.")
            elif pd.isna(x0) and pd.notna(x1):
                out.append(f"  {label} now set for {v}: {x1:%d-%b}.")
    for v in set(ka.index) - set(b["vessel"]):
        o = ka.loc[v] if not isinstance(ka.loc[v], pd.DataFrame) else ka.loc[v].iloc[0]
        out.append(f"  Gone from line-up: {v} ({'sailed from ' + o['fsru'] if o['section'] == 'alongside' else 'was ' + (o['fsru'] or 'unconfirmed')}).")
    return out if len(out) > 1 else [f"New line-up (report of {rb:%d-%b}): no change."]


# --- Charts ------------------------------------------------------------------------------


def _line_layout(title, ytitle, n_days):
    return dark_layout(
        title=dict(text=title, x=0.01), height=330, margin=dict(l=55, r=20, t=50, b=40),
        legend=dict(orientation="h", y=-0.18, x=0), hovermode="x unified",
        xaxis=dict(type="date", gridcolor="#30363D", linecolor="#30363D",
                   dtick=86400000 if n_days <= 14 else None, tickformat="%d-%b"),
        yaxis=dict(title=ytitle, gridcolor="#30363D", rangemode="tozero"),
    )


def plot_queue_history(h: History) -> go.Figure:
    s = h.summary
    fig = go.Figure()
    for col, name in (("waiting", "Waiting to discharge"), ("discharging", "Discharging"),
                      ("laden_inbound_14d", "Declared laden arrivals ≤14 d")):
        if col in s:
            fig.add_trace(go.Scatter(x=pd.to_datetime(s["date"]), y=s[col], name=name,
                                     mode="lines+markers", line=dict(width=2, color=SERIES_COLOR[col]),
                                     marker=dict(size=8)))
    fig.update_layout(**_line_layout("Queue over time (one point per daily run)", "vessels", len(s)))
    return fig


def plot_wait_history(h: History, episodes: pd.DataFrame) -> go.Figure:
    s = h.summary
    fig = go.Figure()
    for col, name in (("max_wait_so_far_days", "Longest current wait (observed)"),
                      ("expected_wait_arrive_today", "Model: wait if arriving now"),
                      ("expected_wait_arrive_7d", "Model: wait if arriving in 7 d")):
        if col in s:
            fig.add_trace(go.Scatter(x=pd.to_datetime(s["date"]), y=s[col], name=name,
                                     mode="lines+markers", marker=dict(size=8),
                                     line=dict(width=2, color=SERIES_COLOR[col],
                                               dash="dot" if col.startswith("expected") else "solid")))
    if episodes is not None and not episodes.empty:
        done = episodes[episodes["status"].eq("berthed")]
        if not done.empty:
            fig.add_trace(go.Scatter(x=done["berthed"], y=done["wait_days"], mode="markers",
                                     name="Realised wait at berthing",
                                     marker=dict(size=11, color="#f0efec", symbol="diamond",
                                                 line=dict(color="#0D1117", width=2)),
                                     hovertext=done["name"], hoverinfo="text+y"))
    fig.update_layout(**_line_layout("Waiting time: observed vs model", "days", len(s)))
    return fig


def plot_fsru_fill(h: History) -> go.Figure:
    f = h.fsrus
    fig = go.Figure()
    if not f.empty:
        for name, g in f.groupby("name"):
            stale = g["hours_since_seen"] >= 48
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(g["date"]), y=g["draft_pct"], name=name, mode="lines+markers",
                line=dict(width=2, color=FSRU_COLOR.get(name, "#8b949e")),
                marker=dict(size=9, symbol=np.where(stale, "circle-open", "circle")),
                hovertext=[f"{name}: {d:.0f}%{' (AIS ' + str(int(hs // 24)) + ' d stale)' if hs >= 48 else ''}"
                           for d, hs in zip(g["draft_pct"], g["hours_since_seen"])],
                hoverinfo="text"))
    fig.update_layout(**_line_layout("FSRU draft % (fill proxy; open marker = stale AIS)", "draft %", f["date"].nunique() if not f.empty else 0))
    fig.update_yaxes(rangemode="normal")
    return fig
