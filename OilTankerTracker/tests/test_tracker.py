"""Offline tests: synthetic snapshots, no Bloomberg needed.

Run from the repo root:  python -m pytest OilTankerTracker/tests -q
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from OilTankerTracker import registry, snapshot, voyages
from OilTankerTracker import config as C

T0 = pd.Timestamp("2026-12-01", tz="UTC")


def d(days):
    return T0 + pd.Timedelta(days=days)


def snap_row(day, *, lat, lon, status, draft, dep_port=None, dep=None, arr_port=None, arr=None,
             imo=1234567, product=None, qty=np.nan, seen=None):
    in_port = arr is not None and (dep is None or d(arr) > d(dep))
    return {
        "imo": imo, "snapshot_time": d(day), "last_seen": d(seen if seen is not None else day),
        "lat": lat, "lon": lon, "draft_pct": float(draft), "draft_m": np.nan,
        "cargo_status": status, "cargo_product": product, "cargo_t": qty, "in_port": in_port,
        "nav_status": "Moored" if in_port else "Under way using engine",
        "depart_port": dep_port, "depart_time": d(dep) if dep is not None else pd.NaT,
        "arrival_port": arr_port, "arrival_time": d(arr) if arr is not None else pd.NaT,
        "dest": None, "dest_country": None, "eta": pd.NaT,
    }


SG = "Singapore, Singapore, Asia"
RT = "Ras Tanura, Saudi Arabia, Middle East & North Africa"
SC = "Suez Canal, Egypt, Middle East & North Africa"
RO = "Rotterdam, Netherlands, Western Europe"


def voyage_snaps():
    crude = dict(product="Crude/Condensates", qty=280000.0)
    rows = [
        snap_row(0, lat=20.0, lon=62.0, status="ballast", draft=50, dep_port=SG, dep=-10),
        snap_row(1, lat=26.6, lon=50.1, status="ballast", draft=50, dep_port=SG, dep=-10, arr_port=RT, arr=0.5),
        snap_row(3, lat=24.0, lon=56.0, status="laden", draft=90, dep_port=RT, dep=2.5, arr_port=RT, arr=0.5, **crude),
        snap_row(5, lat=13.0, lon=43.3, status="laden", draft=90, dep_port=RT, dep=2.5, arr_port=RT, arr=0.5, **crude),
        snap_row(7, lat=31.5, lon=32.0, status="laden", draft=90, dep_port=SC, dep=6.5, arr_port=SC, arr=6.0, **crude),
        snap_row(12, lat=51.9, lon=4.0, status="laden", draft=90, dep_port=SC, dep=6.5, arr_port=RO, arr=11.5, **crude),
        snap_row(14, lat=50.0, lon=-3.0, status="ballast", draft=52, dep_port=RO, dep=13.0, arr_port=RO, arr=11.5),
    ]
    return pd.DataFrame(rows)


def test_split_port():
    assert snapshot.split_port(SC) == ("Suez Canal", "Egypt", "Middle East & North Africa")
    assert snapshot.split_port("Djeno, Congo, Republic, Sub-Saharan Africa") == (
        "Djeno", "Congo, Republic", "Sub-Saharan Africa")
    assert snapshot.split_port("") == (None, None, None)
    assert snapshot.split_country_region("United States of America, North America") == (
        "United States of America", "North America")


@pytest.mark.parametrize("args,kind", [
    (("Ras Tanura", "ballast", "laden", 40), "LOAD"),
    (("Rotterdam", "laden", "ballast", -40), "DISCHARGE"),
    (("Suez Canal", "laden", "laden", 0), "TRANSIT"),
    (("Suez Canal", "laden", "laden", -30), "DISCHARGE"),  # lightering at a waypoint
    (("Fujairah", "ballast", "ballast", 1), "CALL"),
    (("Primorsk", "laden", "laden", 15), "LOAD"),  # top-up by draft
    (("Primorsk", None, "laden", np.nan), "LOAD_ASSUMED"),
    (("Singapore", None, "laden", np.nan), "UNKNOWN"),  # bunker hub: no assumption
])
def test_classify(args, kind):
    assert voyages.classify(*args)[0] == kind


def test_full_voyage():
    snaps = voyage_snaps()
    calls, voy = voyages.rebuild(snaps)
    kinds = dict(zip(calls["port_name"], calls["kind"]))
    assert kinds == {"Singapore": "UNKNOWN", "Ras Tanura": "LOAD", "Suez Canal": "TRANSIT",
                     "Rotterdam": "DISCHARGE"}
    assert len(voy) == 1
    v = voy.iloc[0]
    assert v["status"] == "completed"
    assert (v["load_port"], v["discharge_port"]) == ("Ras Tanura", "Rotterdam")
    assert v["load_country"] == "Saudi Arabia" and v["discharge_country"] == "Netherlands"
    assert v["via"] == "Suez Canal"
    assert "Bab el-Mandeb" in v["chokepoints"] and "Suez" in v["chokepoints"]
    assert v["cargo_t"] == 280000.0
    assert v["days_laden"] == 9.0  # left Ras Tanura day 2.5, reached Rotterdam day 11.5


def test_open_voyage_and_loading_now():
    snaps = voyage_snaps()
    snaps = snaps[snaps["snapshot_time"] <= d(5)]  # laden at sea, not discharged yet
    _, voy = voyages.rebuild(snaps)
    assert voy.iloc[0]["status"] == "laden_at_sea"
    assert voy.iloc[0]["load_port"] == "Ras Tanura"

    loading = voyage_snaps().iloc[:2].copy()
    loading.loc[1, "cargo_status"] = "laden"  # draft flag flipped while alongside
    _, voy = voyages.rebuild(loading)
    assert voy.iloc[0]["status"] == "loading" and voy.iloc[0]["load_port"] == "Ras Tanura"

    # Laden in port at first sight: loading or discharging, cannot tell yet.
    first = voyage_snaps().iloc[1:2].copy()
    first["cargo_status"] = "laden"
    _, voy = voyages.rebuild(first)
    assert voy.iloc[0]["status"] == "in_port_laden" and voy.iloc[0]["load_port"] is None


def test_laden_at_first_sight_assumes_last_departure():
    rows = [snap_row(0, lat=60.0, lon=27.0, status="laden", draft=88,
                     dep_port="Primorsk, Russia, Eastern Europe", dep=-1, product="Crude/Condensates")]
    calls, voy = voyages.rebuild(pd.DataFrame(rows))
    assert calls.iloc[0]["kind"] == "LOAD_ASSUMED"
    assert voy.iloc[0]["load_port"] == "Primorsk" and voy.iloc[0]["load_confidence"] == "assumed"

    rows = [snap_row(0, lat=1.0, lon=104.0, status="laden", draft=88, dep_port=SG, dep=-1)]
    _, voy = voyages.rebuild(pd.DataFrame(rows))
    assert voy.iloc[0]["status"] == "laden_origin_unknown" and voy.iloc[0]["load_port"] is None


def test_sts_at_sea():
    leg = dict(dep_port=SG, dep=-20)
    rows = [snap_row(k, lat=5.0, lon=105.0 + k * 0.01, status="ballast", draft=45, **leg) for k in range(4)]
    rows += [snap_row(k, lat=5.0, lon=105.05, status="laden", draft=85, **leg) for k in range(5, 8)]
    calls, voy = voyages.rebuild(pd.DataFrame(rows))
    sts = calls[calls["kind"] == "STS_LOAD"]
    assert len(sts) == 1
    assert voy.iloc[0]["load_port"].startswith("At sea")


def test_stale_ship_reports_count_once():
    rows = [snap_row(k, lat=1, lon=1, status="ballast", draft=50, seen=0) for k in range(5)]
    assert len(voyages.observations(pd.DataFrame(rows))) == 1


def test_cape_crossing():
    assert "Cape of Good Hope" in voyages.chokepoints([-36.0, -36.5], [17.0, 24.0])
    assert voyages.chokepoints([10.0, 11.0], [60.0, 62.0]) == []


def _raw(**over):
    """A Bloomberg-labelled raw row with every expected column."""
    row = {lbl: "" for lbl, _ in C.ALL_FIELDS.values()}
    tz = dt.timezone(dt.timedelta(hours=2))
    row.update({"IMO": 9410387, "Vessel Name": "JAYA", "Vessel Type 4": "Crude Oil Tanker",
                "DWT": 310084.0, "Flag": "Mozambique False", "Cargo status": "laden",
                "Last Seen": dt.datetime(2026, 12, 14, 12, 0, tzinfo=tz),
                "Depart port": SC, "Depart time": dt.datetime(2026, 12, 13, 2, 0, tzinfo=tz),
                "Draft %": 85, "Cargo quantity": "", "Build Date": dt.date(2008, 11, 1)})
    row.update(over)
    return pd.DataFrame([row])


def test_normalise():
    s = snapshot.normalise(_raw(), pd.Timestamp("2026-12-14 12:00", tz="UTC"))
    r = s.iloc[0]
    assert r["imo"] == 9410387 and r["false_flag"] and r["flag_country"] == "Mozambique"
    assert r["last_seen"] == pd.Timestamp("2026-12-14 10:00", tz="UTC")  # +02:00 -> UTC
    assert r["depart_port_name"] == "Suez Canal" and r["depart_country"] == "Egypt"
    assert r["laden"] and not r["in_port"] and not r["stale"]
    assert np.isnan(r["cargo_t"])
    with pytest.raises(ValueError):
        snapshot.normalise(_raw().drop(columns=["ETA"]), pd.Timestamp("2026-12-14", tz="UTC"))


def test_registry_logs_changes():
    s1 = snapshot.normalise(_raw(), pd.Timestamp("2026-12-14", tz="UTC"))
    reg, ch = registry.update(None, s1)
    assert len(reg) == 1 and ch.empty
    s2 = snapshot.normalise(_raw(**{"Vessel Name": "JAYA II", "Flag": "Comoros False"}),
                            pd.Timestamp("2026-12-15", tz="UTC"))
    reg, ch = registry.update(reg, s2)
    assert set(ch["field"]) == {"name", "flag"}
    assert reg.iloc[0]["name"] == "JAYA II"
    assert reg.iloc[0]["first_seen"] == pd.Timestamp("2026-12-14", tz="UTC")
