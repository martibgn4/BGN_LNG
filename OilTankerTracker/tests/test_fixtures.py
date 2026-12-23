"""Offline tests for OilTankerTracker.fixtures (no Bloomberg)."""

import numpy as np
import pandas as pd
import pytest

from OilTankerTracker import fixtures as F

T0 = pd.Timestamp("2026-12-14 11:00", tz="UTC")


def raw_rows(rows):
    cols = list(F.RENAME)
    out = pd.DataFrame(rows, columns=["Ship_Name", "Imo_Number", "Fixture_Date", "Loading_Date",
                                      "Normalized_Origin_Region", "Normalized_Destination_Region_1",
                                      "Charterer", "Dwt"])
    out["Cargo_Product"] = "CRUDE"
    out["Source"] = "Gibson"
    out["Imo_Der"] = out["Imo_Number"]
    return out[cols + ["Imo_Der"]]


RAW = raw_rows([
    ["A", "1000001", "2026-12-10", "2026-12-20", "Arabian Gulf", "China", "Unipec", 300000.0],
    ["B", "1000002", "2026-12-10", "2026-12-18", "USAC", "UKC", "BP", 110000.0],
    ["B", "1000002", "2026-12-10", "2026-12-19", "USAC", "UKC", "Unknown", 110000.0],
    ["C", "1000003", "2026-11-20", "2026-12-01", "West Africa", "East", "Shell", 158000.0],
])


def snap_rows(rows):
    cols = ["imo", "name", "vessel_type_4", "vessel_class", "lat", "lon", "laden", "in_port", "stale",
            "nav_status", "dest", "dest_country", "eta", "cargo_t", "cargo_product", "depart_port_name",
            "arrival_port_name", "last_seen", "dwt"]
    df = pd.DataFrame(rows, columns=cols)
    df["snapshot_time"] = T0
    df["imo"] = df["imo"].astype("int64")
    return df


@pytest.mark.parametrize("lat,lon,region", [
    (26.64, 50.16, "Arabian Gulf"),        # Ras Tanura
    (19.6, 57.7, "Arabian Gulf"),          # Duqm
    (51.9, 4.1, "UKC"),                    # Rotterdam
    (37.95, -8.87, "UKC"),                 # Sines
    (44.7, 37.8, "Black Sea"),             # Novorossiysk
    (40.76, 29.9, "West Mediterranean"),   # Izmit (Marmara)
    (36.9, 35.9, "West Mediterranean"),    # Ceyhan
    (60.35, 28.7, "Baltic Sea"),           # Primorsk
    (27.8, -97.4, "USAC"),                 # Corpus Christi
    (10.1, -64.8, "Caribbean"),            # Jose
    (48.86, -122.75, "USWC"),              # Cherry Point
    (49.29, -122.95, "West Canada"),       # Westridge
    (42.73, 133.0, "Russia Far East"),     # Kozmino
    (29.9, 121.9, "China"),                # Ningbo
    (35.5, 129.4, "Korea"),                # Ulsan
    (1.26, 103.8, "South East Asia"),      # Singapore
    (4.4, 7.2, "West Africa"),             # Bonny
    (-22.0, -40.0, "East South America"),  # Campos basin
    (20.0, -40.0, "Other"),                # mid-Atlantic
])
def test_freight_region(lat, lon, region):
    assert F.freight_region([lat], [lon])[0] == region


def test_freight_region_missing_position():
    assert F.freight_region([np.nan], [10.0])[0] is None


def test_dest_freight_region_port_beats_country():
    got = F.dest_freight_region(
        pd.Series(["Primorsk", "Yanbu", "Houston", "Long Beach", "Nowhere", None]),
        pd.Series(["Russia", "Saudi Arabia", "United States of America", "United States of America",
                   "Atlantis", None]))
    assert got.tolist()[:4] == ["Baltic Sea", "Red Sea", "USAC", "USWC"]
    assert pd.isna(got.iloc[4]) and pd.isna(got.iloc[5])


def test_region_matches_groups():
    fx = pd.Series(["East", "East", "UKC", "China"])
    rg = pd.Series(["Japan", "UKC", "UKC", None])
    assert F.region_matches(fx, rg).tolist() == [True, False, True, False]


def test_normalise_and_size_class():
    df = F.normalise(RAW, "crude", T0)
    assert list(df.columns) == F.COLS
    assert df["imo"].dtype == "Int64"
    assert df["size_class"].tolist() == ["VLCC", "Aframax", "Aframax", "Suezmax"]
    assert df["loading_date"].iloc[0] == pd.Timestamp("2026-12-20")


def test_normalise_missing_column_raises():
    with pytest.raises(ValueError, match="Charterer"):
        F.normalise(RAW.drop(columns="Charterer"), "crude", T0)


def test_merge_keeps_first_pulled_and_flags_doubles():
    first = F.merge(None, F.normalise(RAW, "crude", T0))
    later = T0 + pd.Timedelta(days=1)
    nxt = F.normalise(raw_rows([
        ["A", "1000001", "2026-12-10", "2026-12-20", "Arabian Gulf", "China", "Unipec", 300000.0],
        ["D", "1000004", "2026-12-13", "2026-12-25", "Black Sea", "West Mediterranean", "ENI", 157000.0],
    ]), "crude", later)
    out = F.merge(first, nxt)
    assert len(out) == 5  # A deduped, D new, the others kept from the first pull
    a = out[out["imo"] == 1000001].iloc[0]
    assert a["first_pulled"] == T0 and a["last_pulled"] == later
    assert out.loc[out["imo"] == 1000002, "dup_suspect"].all()
    assert not out.loc[out["imo"] == 1000001, "dup_suspect"].any()


def test_link_upcoming_states():
    fx = F.merge(None, F.normalise(RAW, "crude", T0))
    snap = snap_rows([
        # A: VLCC in ballast heading to Ras Tanura from the Indian Ocean
        [1000001, "A", "Crude Oil Tanker", "Tanker-VLCC", 5.0, 80.0, False, False, False, "", "Ras Tanura",
         "Saudi Arabia", T0, np.nan, None, "Ningbo", None, T0, 300000.0],
        # B: Aframax laden off Rotterdam (previous cargo)
        [1000002, "B", "Crude Oil Tanker", "Tanker-Aframax", 51.9, 3.5, True, False, False, "", "Rotterdam",
         "Netherlands", T0, 100000.0, "Crude/Condensates", "Corpus Christi", None, T0, 110000.0],
    ])
    up = F.link_upcoming(fx, snap, T0)
    st = dict(zip(up["ship_name"] + up["charterer"], up["now"]))
    assert st["AUnipec"] == "ballast, heading to load region"
    assert st["BBP"] == "laden (previous cargo or already loaded)"
    assert "C" not in set(up["ship_name"])  # loaded 1 Dec: outside the window


def test_match_voyages_requires_same_region():
    fx = F.merge(None, F.normalise(RAW, "crude", T0))
    t = pd.Timestamp("2026-12-02 06:00", tz="UTC")
    voy = pd.DataFrame({
        "imo": [1000003, 1000003], "voyage_no": [1, 2], "status": ["completed", "laden_at_sea"],
        "load_arrival": [t, t], "load_departure": [t, t],
        "load_port": ["Bonny", "Rotterdam"], "load_country": ["Nigeria", "Netherlands"],
        "discharge_port": ["Ningbo", None], "discharge_country": ["China", None],
        "discharge_arrival": [t + pd.Timedelta(days=40), pd.NaT], "via": ["", ""], "chokepoints": ["", ""],
        "distance_nm": [10000.0, 0.0], "cargo_t": [140000.0, 140000.0], "declared_dest": ["Ningbo", ""]})
    m = F.match_voyages(fx, voy)
    assert m["load_port"].tolist() == ["Bonny"]
    assert m["discharge_port"].iloc[0] == "Ningbo"


def test_tonnage_balance_leaves_out_fixed_ships():
    fx = F.merge(None, F.normalise(RAW, "crude", T0))
    rows = [
        # fixed (A): not supply
        [1000001, "A", "Crude Oil Tanker", "Tanker-VLCC", 26.0, 52.0, False, False, False, "", "Ras Tanura",
         "Saudi Arabia", T0, np.nan, None, "", None, T0, 300000.0],
        # unfixed VLCC heading to the Gulf: supply
        [2000001, "X", "Crude Oil Tanker", "Tanker-VLCC", 5.0, 80.0, False, False, False, "", "Fujairah",
         "United Arab Emirates", T0, np.nan, None, "", None, T0, 310000.0],
        # unfixed but stale: not supply
        [2000002, "Y", "Crude Oil Tanker", "Tanker-VLCC", 26.0, 52.0, False, False, True, "", "Fujairah",
         "United Arab Emirates", T0, np.nan, None, "", None, T0, 310000.0],
    ]
    tb = F.tonnage_balance(fx, snap_rows(rows))
    ag = tb[(tb["origin"] == "Arabian Gulf") & (tb["size_class"] == "VLCC")].iloc[0]
    assert ag["fixtures_next"] == 1 and ag["unfixed_ballasters"] == 1
