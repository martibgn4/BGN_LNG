"""SMARD (Bundesnetzagentur) loader: hourly and quarter-hourly market data for DE-LU.

Data come from the chart-data JSON API (epoch-millisecond timestamps = interval START in UTC, so DST
needs no guessing). Series names and units come from SMARD's own labelled CSV download
(nip-download-manager), checked 2026-11-17 - NOT from the public smard-api docs, which mislabel 258
("Polen"; SMARD's labelled file says Sweden 4).

Units as published: prices EUR/MWh; generation/consumption in MWh per interval (so an hourly value
is also the average MW; a quarter-hourly value x4 is average MW); installed capacity MW (annual).
"""
from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.smard.de/app/chart_data"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "smard"
REGION = "DE-LU"

# filter id -> (name, unit, SMARD label). Label = header of SMARD's labelled CSV download.
SERIES = {
    # day-ahead prices
    4169: ("price_de_lu", "EUR/MWh", "Germany/Luxembourg [EUR/MWh]"),
    4170: ("price_at", "EUR/MWh", "Austria [EUR/MWh]"),
    254: ("price_fr", "EUR/MWh", "France [EUR/MWh]"),
    256: ("price_nl", "EUR/MWh", "Netherlands [EUR/MWh]"),
    4996: ("price_be", "EUR/MWh", "Belgium [EUR/MWh]"),
    259: ("price_ch", "EUR/MWh", "Switzerland [EUR/MWh]"),
    257: ("price_pl", "EUR/MWh", "Poland [EUR/MWh]"),
    261: ("price_cz", "EUR/MWh", "Czech Republic [EUR/MWh]"),
    252: ("price_dk1", "EUR/MWh", "Denmark 1 [EUR/MWh]"),
    253: ("price_dk2", "EUR/MWh", "Denmark 2 [EUR/MWh]"),
    4997: ("price_no2", "EUR/MWh", "Norway 2 [EUR/MWh]"),
    258: ("price_se4", "EUR/MWh", "Sweden 4 [EUR/MWh]"),
    5078: ("price_neighbours_avg", "EUR/MWh", "DE/LU neighbours (average) [EUR/MWh]"),
    # actual generation
    1223: ("gen_lignite", "MWh", "Lignite [MWh]"),
    4069: ("gen_hard_coal", "MWh", "Hard coal [MWh]"),
    4071: ("gen_gas", "MWh", "Fossil gas [MWh]"),
    1227: ("gen_other_conventional", "MWh", "Other conventional [MWh]"),
    1224: ("gen_nuclear", "MWh", "Nuclear [MWh]"),
    4066: ("gen_biomass", "MWh", "Biomass [MWh]"),
    1226: ("gen_hydro", "MWh", "Hydropower [MWh]"),
    1228: ("gen_other_renewable", "MWh", "Other renewable [MWh]"),
    4067: ("gen_wind_onshore", "MWh", "Wind onshore [MWh]"),
    1225: ("gen_wind_offshore", "MWh", "Wind offshore [MWh]"),
    4068: ("gen_solar", "MWh", "Photovoltaics [MWh]"),
    4070: ("gen_pumped_storage", "MWh", "Hydro pumped storage [MWh] (generation)"),
    # actual consumption
    410: ("load_actual", "MWh", "grid load [MWh] (actual consumption)"),
    4359: ("residual_load_actual", "MWh", "Residual load [MWh] (actual consumption)"),
    4387: ("pumped_storage_consumption", "MWh", "Hydro pumped storage [MWh] (consumption)"),
    # day-ahead forecasts
    411: ("load_forecast", "MWh", "grid load [MWh] (forecasted consumption)"),
    4362: ("residual_load_forecast", "MWh", "Residual load [MWh] (forecasted consumption)"),
    123: ("fc_wind_onshore", "MWh", "Wind onshore [MWh] (forecasted generation)"),
    3791: ("fc_wind_offshore", "MWh", "Wind offshore [MWh] (forecasted generation)"),
    125: ("fc_solar", "MWh", "Photovoltaics [MWh] (forecasted generation)"),
    715: ("fc_other", "MWh", "Other [MWh] (forecasted generation)"),
    122: ("fc_total", "MWh", "Total [MWh] (forecasted generation)"),
}

# Installed capacity: labelled download only (annual, MW). Module id -> name.
CAPACITY_MODULES = {
    3000186: "cap_wind_onshore", 3000188: "cap_solar", 3000189: "cap_biomass", 3000194: "cap_other_renewable",
    3000198: "cap_gas", 3000207: "cap_other_conventional", 3004072: "cap_lignite", 3004073: "cap_nuclear",
    3004074: "cap_pumped_storage", 3004075: "cap_hard_coal", 3004076: "cap_wind_offshore",
}


def _get(url: str) -> dict | None:
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
    raise RuntimeError(f"SMARD request failed: {url}")


def fetch_series(fid: int, resolution: str = "hour", start: str = "2023-01-01", workers: int = 8,
                 region: str = REGION, end: str | None = None) -> pd.Series:
    """Download one SMARD series from `start` (UTC) to the latest chunk. Index = interval start, UTC."""
    idx = _get(f"{BASE}/{fid}/{region}/index_{resolution}.json")["timestamps"]
    t0 = pd.Timestamp(start, tz="UTC").value // 10**6 - 7 * 86400 * 1000   # chunks are weekly
    t1 = pd.Timestamp(end, tz="UTC").value // 10**6 if end else float("inf")
    chunks = [t for t in idx if t0 <= t <= t1]
    urls = [f"{BASE}/{fid}/{region}/{fid}_{region}_{resolution}_{t}.json" for t in chunks]
    with cf.ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(_get, urls))
    rows = [v for p in parts if p for v in p["series"] if v[1] is not None]
    if not rows:                                     # e.g. nuclear after its April 2023 closure
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    s = pd.Series([v for _, v in rows], index=pd.to_datetime([t for t, _ in rows], unit="ms", utc=True),
                  dtype="float64").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s.index >= pd.Timestamp(start, tz="Europe/Berlin")]   # start/end are LOCAL calendar dates
    return s[s.index < pd.Timestamp(end, tz="Europe/Berlin")] if end else s


def pull(resolution: str = "hour", start: str = "2023-01-01", ids: list[int] | None = None,
         refresh: bool = False) -> pd.DataFrame:
    """Wide frame (UTC index, one column per series name), cached to data/raw/smard/<res>.parquet."""
    path = RAW / f"smard_{resolution}_from_{start}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    ids = ids or list(SERIES)
    cols = {}
    for fid in ids:
        cols[SERIES[fid][0]] = fetch_series(fid, resolution, start)
        print(f"  smard {resolution} {fid} {SERIES[fid][0]}: {len(cols[SERIES[fid][0]])} rows")
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "utc_start"
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def pull_capacity(refresh: bool = False) -> pd.DataFrame:
    """Annual installed capacity (MW) by type, 2015 onward, from SMARD's labelled download."""
    import io
    path = RAW / "smard_installed_capacity_year.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0)
    body = {"request_form": [{"format": "CSV", "moduleIds": list(CAPACITY_MODULES), "region": "DE",
                              "timestamp_from": int(pd.Timestamp("2015-01-01", tz="Europe/Berlin").value // 10**6),
                              "timestamp_to": int(pd.Timestamp("2027-01-01", tz="Europe/Berlin").value // 10**6),
                              "type": "discrete", "language": "en", "resolution": "year"}]}
    r = requests.post("https://www.smard.de/nip-download-manager/nip/download/market-data", json=body, timeout=60)
    r.raise_for_status()
    raw = r.content.decode("utf-8-sig")
    (RAW / "smard_installed_capacity_year_raw.csv").write_text(raw, encoding="utf-8")
    df = pd.read_csv(io.StringIO(raw), sep=";", thousands=",", na_values="-")
    df["year"] = pd.to_datetime(df["Start date"], format="%b %d, %Y").dt.year
    df = df.drop(columns=["Start date", "End date"]).set_index("year")
    df.columns = [c.split(" [")[0] for c in df.columns]
    df.to_csv(path)
    return df


WEATHER_YEAR_IDS = [4067, 1225, 4068, 410, 1226, 4066, 1228, 1227, 4071, 1223, 4069]


def pull_history_de(refresh: bool = False) -> pd.DataFrame:
    """2015-2022 hourly series for region DE (Germany only; DE-LU starts Oct 2018), used for weather years.
    Same filter ids and units as SERIES."""
    path = RAW / "smard_hour_DE_2015_2022.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    cols = {}
    for fid in WEATHER_YEAR_IDS:
        cols[SERIES[fid][0]] = fetch_series(fid, "hour", "2015-01-01", region="DE", end="2023-01-01")
        print(f"  smard DE hour {fid} {SERIES[fid][0]}: {len(cols[SERIES[fid][0]])} rows", flush=True)
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "utc_start"
    df.to_parquet(path)
    return df
