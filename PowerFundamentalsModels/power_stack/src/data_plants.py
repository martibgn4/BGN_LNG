"""Bundesnetzagentur Kraftwerksliste (source: Marktstammdatenregister, 'Datenstand 05.11.2026').

Raw file cached at data/raw/plants/bnetza_kraftwerksliste_20261117.csv (downloaded 2026-11-17 from
bundesnetzagentur.de .../Kraftwerksliste/_DL/Kraftwerksliste_CSV.csv). Units >= 10 MW are listed per
unit; smaller units are aggregated per Bundesland and fuel. Capacities in MW (net = Nettonennleistung).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "plants"
FILE = RAW / "bnetza_kraftwerksliste_20261117.csv"

COLS = {"EinheitMastrNummer": "mastr_id", "Anlagenbetreiber": "operator", "Anzeigename": "name",
        "Bundesland": "state", "Land": "country", "Jahr_Inbetriebnahme": "year_commissioned",
        "Jahr_Stilllegung": "year_closed", "Kraftwerksstatus": "status", "Energietraeger": "fuel_de",
        "Hauptbrennstoff": "main_fuel_de", "Waermeauskopplung_KWK": "chp", "Erneuerbarer_Energietraeger": "renewable",
        "Bruttoleistung_MW": "gross_mw", "Nettonennleistung_MW": "net_mw", "Technologie_Stromerzeugung": "technology_de",
        "Volleinspeisung_Teileinspeisung": "feed_in", "Spannungsebene": "voltage", "Anschlussnetzbetreiber": "dso_tso",
        "Bestandteil_Grenzkraftwerk": "border_plant", "Grenzkraftwerk_Nettonennleistung_MW": "border_net_mw"}


def load() -> pd.DataFrame:
    import io
    text = FILE.read_bytes().decode("cp1252")
    text = text[text.index("EinheitMastrNummer;"):]          # skip the multi-line title block
    df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    df = df.rename(columns=COLS)
    for c in ("gross_mw", "net_mw", "border_net_mw"):
        df[c] = pd.to_numeric(df[c].str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                              errors="coerce")
    for c in ("year_commissioned", "year_closed"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df.mastr_id.notna()]
