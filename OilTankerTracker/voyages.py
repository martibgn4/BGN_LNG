"""Port calls and voyages rebuilt from the stored snapshots.

Bloomberg's ship domain gives, at each request, the last port a ship *left*
(``depart_port``/``depart_time``) and the last port it *reached*
(``arrival_port``/``arrival_time``), plus its draft and a laden/ballast flag.
It keeps no voyage history, so the history is built here from our own
snapshots:

1. **Port calls.** Every distinct departure seen in any snapshot is a call that
   ended; its arrival is the latest arrival at the same port before it. An
   arrival with no later departure is a call still in progress.
2. **What happened there.** The ship's state on the sea leg before the call is
   compared with its state on the leg after: ballast -> laden is a LOAD,
   laden -> ballast a DISCHARGE; with no flag change, a Draft % move of at least
   ``DRAFT_DELTA_PCT`` is a part load / part discharge; otherwise a CALL
   (bunkers, waiting, repairs) or, at a canal or strait, a TRANSIT.
   Changes at sea, away from any port call, are logged as STS candidates.
3. **Voyages.** A voyage opens at a load and closes at the discharge after
   which the ship is in ballast. Calls in between are its route; positions in
   between give the distance sailed and the chokepoints crossed.

Limits, stated plainly:
* A call shorter than the gap between snapshots can be missed when the ship
  calls at two ports in between (only the later one is reported by Bloomberg).
  Run more than once a day to shrink this.
* Calls that ended before the first snapshot have no "before" state. A laden
  ship's last departure is then taken as its load port (``LOAD_ASSUMED``)
  unless that port is a waypoint or bunkering hub, in which case the load port
  is unknown. Confidence is recorded on every call.
* Draft is typed in by the crew and is sometimes late or wrong.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from OilTankerTracker import config as C

OBS_COLS = ["imo", "snapshot_time", "last_seen", "lat", "lon", "draft_pct", "draft_m",
            "cargo_status", "cargo_product", "cargo_t", "in_port", "nav_status",
            "depart_port", "depart_time", "arrival_port", "arrival_time", "dest", "dest_country",
            "eta"]

# Bunkering / waiting hubs: a laden ship's departure from one of these says
# nothing about where it loaded.
BUNKER_HUBS = {
    "Singapore", "Fujairah", "Khor Fakkan", "Gibraltar", "Algeciras", "Port Louis", "Galle",
    "Port Said", "Las Palmas", "Malta", "Johor", "Skagen", "Colombo", "Hong Kong", "Durban",
    "Cape Town", "Walvis Bay", "Lome", "Ceuta", "Piraeus", "Kalamata", "Pulau Seraya",
}

AT_SEA_GUARD = pd.Timedelta(hours=48)  # ignore draft edits this close to a call

CALL_COLS = ["imo", "port", "port_name", "country", "region", "arrival_time", "depart_time",
             "in_port_now", "status_before", "status_after", "draft_before", "draft_after",
             "draft_delta", "cargo_product", "cargo_t", "kind", "confidence", "lat", "lon"]
VOYAGE_COLS = ["imo", "voyage_no", "status", "load_port", "load_country", "load_region",
               "load_arrival", "load_departure", "load_confidence", "extra_load_ports",
               "discharge_port", "discharge_country", "discharge_region", "discharge_arrival",
               "discharge_departure", "extra_discharge_ports", "cargo_product", "cargo_t",
               "via", "chokepoints", "distance_nm", "days_laden", "declared_dest",
               "declared_dest_country", "declared_eta", "lat", "lon", "last_seen"]


# --- geometry -------------------------------------------------------------------

def haversine_nm(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 3440.065 * math.asin(math.sqrt(min(1.0, a)))


def _ccw(a, b, c) -> float:
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(p1, p2, q1, q2) -> bool:
    """Do segments p1-p2 and q1-q2 (as (lat, lon)) cross? Treated as planar."""
    d1, d2 = _ccw(q1, q2, p1), _ccw(q1, q2, p2)
    d3, d4 = _ccw(p1, p2, q1), _ccw(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def chokepoints(lats, lons) -> list[str]:
    """Chokepoints touched by a daily track, in the order first met."""
    found: list[str] = []
    pts = [(la, lo) for la, lo in zip(lats, lons) if not (pd.isna(la) or pd.isna(lo))]
    for i, (la, lo) in enumerate(pts):
        for name, (a, b, c, d) in C.CHOKEPOINT_BOXES.items():
            if a <= la <= b and c <= lo <= d and name not in found:
                found.append(name)
        if i:
            prev = pts[i - 1]
            if abs(lo - prev[1]) > 180:  # crossed the antimeridian; no gate there
                continue
            for name, (g1a, g1o, g2a, g2o) in C.CHOKEPOINT_GATES.items():
                if name not in found and segments_cross(prev, (la, lo), (g1a, g1o), (g2a, g2o)):
                    found.append(name)
    return found


def track_distance(lats, lons) -> float:
    pts = [(la, lo) for la, lo in zip(lats, lons) if not (pd.isna(la) or pd.isna(lo))]
    return float(sum(haversine_nm(*pts[i - 1], *pts[i]) for i in range(1, len(pts))))


# --- observations ---------------------------------------------------------------

NAT = np.iinfo("int64").min  # NaT as int64 nanoseconds


def _ns(s: pd.Series) -> np.ndarray:
    """tz-aware datetimes -> int64 ns since epoch (UTC); NaT -> NAT."""
    s = pd.to_datetime(s, utc=True)
    return s.dt.tz_convert(None).to_numpy(dtype="datetime64[ns]").view("int64")


def _dt(values) -> pd.Series:
    """int64 ns (NAT for missing) -> tz-aware UTC datetimes."""
    arr = np.asarray([NAT if v is None else v for v in values], dtype="int64")
    return pd.Series(pd.to_datetime(arr.view("datetime64[ns]"), utc=True))


def observations(snaps: pd.DataFrame) -> pd.DataFrame:
    """One row per (ship, AIS report): snapshots of a ship AIS has not heard
    from since the last run repeat the same report and are dropped."""
    obs = snaps[[c for c in OBS_COLS if c in snaps.columns]].copy()
    obs["obs_time"] = obs["last_seen"].fillna(obs["snapshot_time"])
    obs = obs.sort_values(["imo", "obs_time", "snapshot_time"])
    return obs.drop_duplicates(["imo", "obs_time"], keep="last").reset_index(drop=True)


def _status_arr(s: pd.Series) -> np.ndarray:
    s = s.astype(object)
    return np.where(s.isin(["laden", "ballast"]), s, None)


class _Obs:
    """Observations as arrays sorted by (imo, obs_time), with per-ship slices."""

    def __init__(self, obs: pd.DataFrame):
        obs = obs.sort_values(["imo", "obs_time"], kind="stable").reset_index(drop=True)
        self.t = _ns(obs["obs_time"])
        self.sea = ~obs["in_port"].astype(bool).to_numpy()
        self.status = _status_arr(obs["cargo_status"])
        self.draft = obs["draft_pct"].astype(float).to_numpy()
        self.product = obs["cargo_product"].astype(object).where(obs["cargo_product"].notna(), None).to_numpy()
        self.qty = obs["cargo_t"].astype(float).to_numpy()
        self.lat = obs["lat"].astype(float).to_numpy()
        self.lon = obs["lon"].astype(float).to_numpy()
        self.dep = _ns(obs["depart_time"])
        self.dest = obs["dest"].astype(object).where(obs["dest"].notna(), None).to_numpy()
        self.dest_country = obs["dest_country"].astype(object).where(obs["dest_country"].notna(), None).to_numpy()
        self.eta = _ns(obs["eta"])
        imo = obs["imo"].to_numpy()
        cuts = np.flatnonzero(np.diff(imo)) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(imo)]
        self.slices = {int(imo[a]): (int(a), int(b)) for a, b in zip(starts, ends)} if len(imo) else {}

    def get(self, imo) -> tuple[int, int]:
        return self.slices.get(int(imo), (0, 0))


def _split(port: str | None):
    from OilTankerTracker.snapshot import split_port
    return split_port(port)


# --- port calls -----------------------------------------------------------------

def _visits(snaps: pd.DataFrame, port_col: str, time_col: str) -> dict:
    """{imo: (ports, ns times)} of the distinct (port, time) pairs, time-sorted."""
    v = snaps.loc[snaps[time_col].notna(), ["imo", port_col, time_col]].drop_duplicates()
    v = v.sort_values(["imo", time_col])
    ports = v[port_col].astype(object).to_numpy()
    times = _ns(v[time_col])
    out = {}
    for imo, idx in v.groupby("imo", sort=False).indices.items():
        out[int(imo)] = (ports[idx].tolist(), times[idx].tolist())
    return out


def _match_calls(deps, arrs) -> list[dict]:
    """Pair departures with arrivals into calls (times as int64 ns)."""
    dports, dtimes = deps
    aports, atimes = arrs
    calls, used, prev_dep = [], set(), NAT
    for port, dep in zip(dports, dtimes):
        best = NAT
        for ap, at in zip(aports, atimes):
            if ap == port and at <= dep and (prev_dep == NAT or at > prev_dep) and at > best:
                best = at
        if best != NAT:
            used.add((port, best))
        calls.append({"port": port, "arrival_time": best, "depart_time": dep, "in_port_now": False})
        prev_dep = dep
    last_dep = dtimes[-1] if dtimes else NAT
    for ap, at in zip(aports, atimes):
        if (ap, at) not in used and (last_dep == NAT or at > last_dep):
            calls.append({"port": ap, "arrival_time": at, "depart_time": NAT, "in_port_now": True})
    calls.sort(key=lambda c: c["arrival_time"] if c["arrival_time"] != NAT else c["depart_time"])
    # Only the latest open arrival is "in port now"; earlier ones were followed
    # by an arrival elsewhere whose departure was never seen.
    open_idx = [i for i, c in enumerate(calls) if c["in_port_now"]]
    for i in open_idx[:-1]:
        calls[i]["in_port_now"] = False
    return calls


def _start_ns(c) -> int:
    return c["arrival_time"] if c["arrival_time"] != NAT else c["depart_time"]


def _calls_one(calls: list[dict], O: _Obs, lo: int, hi: int) -> list[dict]:
    """State before/after each call, its classification, plus at-sea STS candidates."""
    t = O.t[lo:hi]
    out = []
    for i, c in enumerate(calls):
        start = _start_ns(c)
        prev_end = calls[i - 1]["depart_time"] if i else NAT
        nxt = calls[i + 1] if i + 1 < len(calls) else None
        next_start = _start_ns(nxt) if nxt is not None else NAT

        # before: the last at-sea report after the previous call and before this one
        b = None
        if start != NAT:
            a0 = int(np.searchsorted(t, prev_end, "right")) if prev_end != NAT else 0
            for k in range(int(np.searchsorted(t, start, "left")) - 1, a0 - 1, -1):
                if O.sea[lo + k]:
                    b = lo + k
                    break
        # after: the last report on the next sea leg (or, still in port, the latest)
        a = None
        if c["depart_time"] != NAT:
            a0 = int(np.searchsorted(t, c["depart_time"], "right"))
            a1 = int(np.searchsorted(t, next_start, "left")) if next_start != NAT else len(t)
            if a1 > a0:
                a = lo + a1 - 1
        elif start != NAT and len(t) > int(np.searchsorted(t, start, "left")):
            a = hi - 1

        name, country, region = _split(c["port"])
        sb = O.status[b] if b is not None else None
        sa = O.status[a] if a is not None else None
        db = O.draft[b] if b is not None else np.nan
        da = O.draft[a] if a is not None else np.nan
        delta = da - db if not (np.isnan(da) or np.isnan(db)) else np.nan
        kind, conf = classify(name, sb, sa, delta, c["in_port_now"])
        laden_src = a if sa == "laden" else (b if sb == "laden" else None)
        src = a if a is not None else b
        out.append({
            "port": c["port"], "port_name": name, "country": country, "region": region,
            "arrival_time": c["arrival_time"], "depart_time": c["depart_time"],
            "in_port_now": c["in_port_now"], "status_before": sb, "status_after": sa,
            "draft_before": db, "draft_after": da, "draft_delta": delta,
            "cargo_product": O.product[laden_src] if laden_src is not None else None,
            "cargo_t": O.qty[laden_src] if laden_src is not None else np.nan,
            "kind": kind, "confidence": conf,
            "lat": O.lat[src] if src is not None else np.nan,
            "lon": O.lon[src] if src is not None else np.nan,
        })
    out += _at_sea_changes(O, lo, hi, calls)
    out.sort(key=lambda c: (_start_ns(c) if _start_ns(c) != NAT else NAT))
    return out


def classify(port_name, before, after, delta, in_port_now=False) -> tuple[str, str]:
    """(kind, confidence) for one port call. See the module docstring."""
    thr = C.DRAFT_DELTA_PCT
    big = pd.notna(delta) and abs(delta) >= thr
    if port_name in C.WAYPOINT_PORTS and not big:
        return "TRANSIT", "observed" if before and after else "partial"
    if in_port_now:
        return "IN_PORT", "observed" if before else "partial"
    if before is None and after is None:
        return "UNKNOWN", "none"
    if before is None:  # call ended before tracking started
        if after == "laden" and port_name not in BUNKER_HUBS:
            return "LOAD_ASSUMED", "assumed"
        return "UNKNOWN", "partial"
    if after is None:
        return "UNKNOWN", "partial"
    if before == "ballast" and after == "laden":
        return "LOAD", "observed"
    if before == "laden" and after == "ballast":
        return "DISCHARGE", "observed"
    if big:
        return ("LOAD" if delta > 0 else "DISCHARGE"), "draft"
    return "CALL", "observed"


def _at_sea_changes(O: _Obs, lo: int, hi: int, calls: list[dict]) -> list[dict]:
    """Laden/ballast flips between two consecutive reports at sea on the same
    leg, away from any port call: ship-to-ship transfer candidates (or a late
    draft edit by the crew)."""
    idx = np.arange(lo, hi)[O.sea[lo:hi]]
    if len(idx) < 2:
        return []
    st, dep = O.status[idx], O.dep[idx]
    valid = st != None  # noqa: E711 (object array, elementwise)
    flips = np.flatnonzero(valid[:-1] & valid[1:] & (st[:-1] != st[1:]) & (dep[:-1] == dep[1:]))
    if not len(flips):
        return []
    guard = int(AT_SEA_GUARD.value)
    windows = []
    for c in calls:
        s0 = _start_ns(c)
        e0 = c["depart_time"] if c["depart_time"] != NAT else np.iinfo("int64").max - guard
        windows.append((s0 - guard, e0 + guard))
    out = []
    for k in flips:
        p, r = idx[k], idx[k + 1]
        if any(w0 <= O.t[p] <= w1 or w0 <= O.t[r] <= w1 for w0, w1 in windows):
            continue
        sp, sr = O.status[p], O.status[r]
        src = r if sr == "laden" else p
        out.append({
            "port": None, "port_name": f"At sea ({O.lat[r]:.1f}, {O.lon[r]:.1f})", "country": None,
            "region": None, "arrival_time": int(O.t[p]), "depart_time": int(O.t[r]),
            "in_port_now": False, "status_before": sp, "status_after": sr,
            "draft_before": O.draft[p], "draft_after": O.draft[r],
            "draft_delta": O.draft[r] - O.draft[p],
            "cargo_product": O.product[src], "cargo_t": O.qty[src],
            "kind": "STS_LOAD" if sr == "laden" else "STS_DISCHARGE", "confidence": "sts_candidate",
            "lat": O.lat[r], "lon": O.lon[r],
        })
    return out


def _port_calls(snaps: pd.DataFrame, O: _Obs) -> dict[int, list[dict]]:
    deps = _visits(snaps, "depart_port", "depart_time")
    arrs = _visits(snaps, "arrival_port", "arrival_time")
    out = {}
    for imo in set(deps) | set(arrs) | set(O.slices):
        calls = _match_calls(deps.get(imo, ([], [])), arrs.get(imo, ([], [])))
        lo, hi = O.get(imo)
        out[imo] = _calls_one(calls, O, lo, hi)
    return out


def _calls_frame(by_imo: dict[int, list[dict]]) -> pd.DataFrame:
    rows = [{"imo": imo, **c} for imo, cs in by_imo.items() for c in cs]
    df = pd.DataFrame(rows, columns=CALL_COLS)
    for col in ("arrival_time", "depart_time"):
        df[col] = pd.DatetimeIndex(_dt(df[col].tolist())) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    return df.sort_values(["imo", "arrival_time", "depart_time"], na_position="first").reset_index(drop=True)


def build_port_calls(snaps: pd.DataFrame, obs: pd.DataFrame | None = None) -> pd.DataFrame:
    obs = observations(snaps) if obs is None else obs
    return _calls_frame(_port_calls(snaps, _Obs(obs)))


# --- voyages --------------------------------------------------------------------

LOADS = {"LOAD", "LOAD_ASSUMED", "STS_LOAD"}
DISCHARGES = {"DISCHARGE", "STS_DISCHARGE"}
TIME_COLS = ("load_arrival", "load_departure", "discharge_arrival", "discharge_departure",
             "declared_eta", "last_seen")


def _new_voyage(imo, load_call=None, status="laden_at_sea") -> dict:
    v = {k: None for k in VOYAGE_COLS}
    v.update({"imo": imo, "status": status, "extra_load_ports": [], "extra_discharge_ports": [],
              "via": []})
    for k in TIME_COLS:
        v[k] = NAT
    if load_call is not None:
        v.update({"load_port": load_call["port_name"], "load_country": load_call["country"],
                  "load_region": load_call["region"], "load_arrival": load_call["arrival_time"],
                  "load_departure": load_call["depart_time"], "load_confidence": load_call["confidence"],
                  "cargo_product": load_call["cargo_product"], "cargo_t": load_call["cargo_t"]})
    return v


def _route(v, O: _Obs, lo: int, hi: int, end: int) -> None:
    lats, lons = [], []
    if v["load_departure"] != NAT and hi > lo:
        t = O.t[lo:hi]
        a = lo + int(np.searchsorted(t, v["load_departure"], "left"))
        b = lo + (int(np.searchsorted(t, end, "right")) if end != NAT else len(t))
        lats, lons = O.lat[a:b].tolist(), O.lon[a:b].tolist()
    cps = chokepoints(lats, lons)
    for w in v["via"]:
        cp = C.CHOKEPOINT_PORTS.get(w.replace(" (now)", ""))
        if cp and cp not in cps:
            cps.append(cp)
    v["chokepoints"] = ", ".join(cps)
    v["distance_nm"] = round(track_distance(lats, lons), 0) if len(lats) > 1 else np.nan


def _join_lists(v) -> None:
    for k in ("via", "extra_load_ports", "extra_discharge_ports"):
        v[k] = ", ".join(v[k])


def _finish_open(v, O: _Obs, lo: int, hi: int) -> None:
    if hi > lo:
        k = hi - 1
        v.update({"declared_dest": O.dest[k], "declared_dest_country": O.dest_country[k],
                  "declared_eta": int(O.eta[k]), "lat": O.lat[k], "lon": O.lon[k],
                  "last_seen": int(O.t[k])})
        if v["cargo_product"] is None and O.status[k] == "laden":
            v["cargo_product"], v["cargo_t"] = O.product[k], O.qty[k]
        if v["load_departure"] != NAT:
            v["days_laden"] = round((O.t[k] - v["load_departure"]) / 86400e9, 1)
    _route(v, O, lo, hi, NAT)
    _join_lists(v)


def _close(v, O: _Obs, lo: int, hi: int) -> None:
    v["status"] = "completed" if v["load_port"] else "completed_origin_unknown"
    end = v["discharge_arrival"] if v["discharge_arrival"] != NAT else v["discharge_departure"]
    _route(v, O, lo, hi, end)
    if v["load_departure"] != NAT and end != NAT:
        v["days_laden"] = round((end - v["load_departure"]) / 86400e9, 1)
    _join_lists(v)


def _voyages_one(imo, calls: list[dict], O: _Obs) -> list[dict]:
    lo, hi = O.get(imo)
    out, v = [], None
    for c in calls:
        kind = c["kind"]
        if kind in LOADS:
            if v is None:
                v = _new_voyage(imo, c)
            elif v["discharge_port"] is None:
                v["extra_load_ports"].append(c["port_name"])  # multi-port loading
                if not np.isnan(c["cargo_t"]):
                    v["cargo_t"] = c["cargo_t"]
                v["load_departure"] = c["depart_time"]
            else:  # reloading after a part discharge: close and open anew
                _close(v, O, lo, hi)
                out.append(v)
                v = _new_voyage(imo, c)
        elif kind in DISCHARGES:
            if v is None:  # loaded before tracking started, origin unknown
                v = _new_voyage(imo, status="laden_origin_unknown")
                v["cargo_product"], v["cargo_t"] = c["cargo_product"], c["cargo_t"]
            if v["discharge_port"] is None:
                v.update({"discharge_port": c["port_name"], "discharge_country": c["country"],
                          "discharge_region": c["region"], "discharge_arrival": c["arrival_time"],
                          "discharge_departure": c["depart_time"]})
            else:
                v["extra_discharge_ports"].append(c["port_name"])
                v["discharge_departure"] = c["depart_time"]
            if c["status_after"] == "ballast":
                _close(v, O, lo, hi)
                out.append(v)
                v = None
        elif kind == "IN_PORT" and v is None and c["status_after"] == "laden":
            if c["status_before"] == "ballast":  # arrived in ballast, laden now: loading here
                v = _new_voyage(imo, c, status="loading")
                v["load_confidence"] = "in_port"
            else:  # arrived laden, or arrival state unknown: loading or discharging
                v = _new_voyage(imo, status="in_port_laden")
                v["via"].append(f"{c['port_name']} (now)")
        elif v is not None:
            if kind == "IN_PORT":
                if v["discharge_port"] is None and v["status"] == "laden_at_sea":
                    v["status"] = "in_port_laden"
                v["via"].append(f"{c['port_name']} (now)")
            elif c["port_name"]:
                v["via"].append(c["port_name"])
    if v is not None:
        _finish_open(v, O, lo, hi)
        out.append(v)
    # Laden at the latest report but no voyage open: origin unknown.
    if hi > lo and O.status[hi - 1] == "laden" and (not out or out[-1]["status"].startswith("completed")):
        v = _new_voyage(imo, status="laden_origin_unknown")
        _finish_open(v, O, lo, hi)
        out.append(v)
    return out


def _voyages_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=VOYAGE_COLS)
    for col in TIME_COLS:
        df[col] = pd.DatetimeIndex(_dt(df[col].tolist())) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    order = df["load_arrival"].fillna(df["load_departure"]).fillna(df["discharge_arrival"]).fillna(df["last_seen"])
    df = df.assign(_t=order).sort_values(["imo", "_t"], kind="stable").drop(columns="_t")
    df["voyage_no"] = df.groupby("imo").cumcount() + 1
    return df.reset_index(drop=True)


def rebuild(snaps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(port_calls, voyages) from every stored snapshot."""
    snaps = snaps.copy()
    for col in ("snapshot_time", "last_seen", "depart_time", "arrival_time", "eta"):
        if col in snaps:
            snaps[col] = pd.to_datetime(snaps[col], utc=True)
    O = _Obs(observations(snaps))
    by_imo = _port_calls(snaps, O)
    rows = [v for imo, cs in by_imo.items() for v in _voyages_one(imo, cs, O)]
    return _calls_frame(by_imo), _voyages_frame(rows)
