"""Settings for the global oil tanker tracker.

Every Bloomberg field name and column label below was checked live on
2026-12-14 with ``blp.bsrch("COMDTY:SHIP", ...)`` (xbbg 0.10.3, env_local).
A single unknown OUTPUT field makes BSRCH return an *empty* frame with no
error, so add new fields one at a time and check (``bbg.check_fields``).
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# output/ is gitignored; the Egypt LNG monitor keeps its history the same way.
OUT_DIR = REPO / "output" / "oil_tankers"
SNAPSHOT_DIR = OUT_DIR / "snapshots"  # one parquet per run, the raw history
REGISTRY_FILE = OUT_DIR / "registry.parquet"  # one row per IMO: latest specs
REGISTRY_CHANGES_FILE = OUT_DIR / "registry_changes.parquet"  # name/flag/owner changes
PORT_CALLS_FILE = OUT_DIR / "port_calls.parquet"  # derived, rebuilt every run
VOYAGES_FILE = OUT_DIR / "voyages.parquet"  # derived, rebuilt every run
TPD_FILE = OUT_DIR / "tpd_visits.parquet"  # Bloomberg port visits, accumulated
REPORT_DIR = OUT_DIR / "reports"
LOG_DIR = OUT_DIR / "logs"

# --- Which ships -------------------------------------------------------------

DOMAIN = "COMDTY:SHIP"
# VESSEL_TYPE_4 values. The BSRCH filter matches loosely ("Oil Products Tanker"
# also returns "Chemical/Oil Products Tanker"; "Oil Tanker" adds inland and
# vegetable-oil tankers), so results are filtered to these exact values.
# Counts in service on 2026-12-14: 3,278 / 6,071 / 5,638.
VESSEL_TYPES = (
    "Crude Oil Tanker",
    "Oil Products Tanker",
    "Chemical/Oil Products Tanker",
)
OPERATIONAL_STATUS = "In Service/Commission"

# The full field list for ~11,700 product tankers in one request comes back
# empty after ~45 s. Asking for the fleet by IMO list ("IMO": "1|2|3") in
# batches is deterministic and fast; a failed batch is halved and retried.
IMO_BATCH = 1000
MIN_BATCH = 25
# xbbg's bsrch default is 2 s x 50 timeouts; give it more room per batch.
BSRCH_TIMEOUT_MS = 5000
BSRCH_MAX_TIMEOUTS = 60

# --- Fields --------------------------------------------------------------------

# Static specs: go to the registry (one row per ship).
SPEC_FIELDS = {
    "VESSEL_NAME": ("Vessel Name", "name"),
    "VESSEL_TYPE": ("Vessel Type", "vessel_type"),
    "VESSEL_TYPE_4": ("Vessel Type 4", "vessel_type_4"),
    "VESSEL_CLASS": ("Vessel Class", "vessel_class"),
    "DWT": ("DWT", "dwt"),
    "LIQUID_CAPACITY": ("Liquid Capacity (cubic meters)", "capacity_m3"),
    "LOA": ("LOA (meters)", "loa_m"),
    "MAX_DRAFT": ("Max Draft (meters)", "max_draft_m"),
    "SERVICE_SPEED": ("Service Speed (knots)", "service_speed_kn"),
    "BUILD_DATE": ("Build Date", "build_date"),
    "DELIVERY_DATE": ("Delivery Date", "delivery_date"),
    "FLAG": ("Flag", "flag"),
    "MMSI": ("MMSI", "mmsi"),
    "BENEFICIAL_OWNER": ("Beneficial Owner", "beneficial_owner"),
    "REGISTERED_OWNER": ("Registered Owner", "registered_owner"),
    "CHARTERER": ("Charterer", "charterer"),
    "OPERATIONAL_STATUS": ("Operational Status", "operational_status"),
}
# Voyage state: changes every day, kept in every snapshot.
STATE_FIELDS = {
    "LAST_SEEN": ("Last Seen", "last_seen"),
    "NAVIGATION_STATUS": ("Navigation Status", "nav_status"),
    "LATITUDE": ("Latitude", "lat"),
    "LONGITUDE": ("Longitude", "lon"),
    "HEADING": ("Heading", "heading"),
    "CURRENT_DRAFT": ("Current Draft (meters)", "draft_m"),
    "DRAFT_PCT": ("Draft %", "draft_pct"),
    "CARGO_STATUS": ("Cargo status", "cargo_status"),
    "CARGO_PRODUCT": ("Cargo product", "cargo_product"),
    "CARGO_QUANTITY": ("Cargo quantity", "cargo_t"),
    # Last port departed / last port arrived at. NB these include canals and
    # waypoints ("Suez Canal", "Istanbul", "Skagen"), not only cargo ports.
    "DEPART_PORT": ("Depart port", "depart_port"),
    "DEPART_TIME": ("Depart time", "depart_time"),
    "ARRIVAL_PORT": ("Arrival port", "arrival_port"),
    "ARRIVAL_TIME": ("Arrival time", "arrival_time"),
    "DESTINATION": ("Destination", "dest_raw"),
    "NORMALIZED_DESTINATION": ("Destination (normalized)", "dest"),
    "NORMALIZED_COUNTRY_REGION": ("Destination Country/Region (normalized)", "dest_country_region"),
    "ETA": ("ETA", "eta"),
}
ALL_FIELDS = {"IMO": ("IMO", "imo"), **SPEC_FIELDS, **STATE_FIELDS}

DATETIME_COLS = ("last_seen", "depart_time", "arrival_time", "eta")
DATE_COLS = ("build_date", "delivery_date")
NUMERIC_COLS = ("dwt", "capacity_m3", "loa_m", "max_draft_m", "service_speed_kn", "mmsi",
                "lat", "lon", "heading", "draft_m", "draft_pct", "cargo_t")

# --- Inference -------------------------------------------------------------------

# A ship not seen by AIS for longer than this is "stale" (dark, out of
# coverage, or laid up); its state is kept but not trusted for events.
STALE_DAYS = 3
# Minimum change in Draft % across a port call to call it a load/discharge
# when Bloomberg's laden/ballast flag does not change (part cargoes, top-ups).
DRAFT_DELTA_PCT = 10
# Runs closer together than this are skipped unless --force.
MIN_HOURS_BETWEEN_SNAPSHOTS = 3

# Places ships pass through rather than trade at. A call here is a transit
# unless the draft moves by at least DRAFT_DELTA_PCT (lightering does happen).
WAYPOINT_PORTS = {
    "Suez Canal", "Panama Canal", "Kiel Canal", "Istanbul", "Canakkale", "Gelibolu",
    "Skagen", "Balboa", "Cristobal", "Bosphorus", "Dardanelles", "Strait of Hormuz",
}

# Chokepoints a route can be checked against. Boxes are (lat_min, lat_max,
# lon_min, lon_max); a gate is a line two consecutive daily positions must
# cross. Daily positions are ~300 nm apart for a VLCC, so the open-ocean capes
# are detected by crossing, the narrow straits by box or by the port name.
CHOKEPOINT_BOXES = {
    "Suez": (29.8, 31.4, 32.2, 32.7),
    "Panama": (8.8, 9.5, -80.1, -79.4),
    "Bab el-Mandeb": (12.2, 13.2, 42.9, 43.8),
    "Hormuz": (25.8, 27.0, 55.8, 57.0),
    "Bosphorus": (40.9, 41.3, 28.9, 29.2),
    "Gibraltar": (35.8, 36.2, -6.0, -5.2),
    "Malacca/Singapore": (1.0, 2.6, 101.5, 104.5),
    "Danish straits": (54.5, 57.8, 9.8, 12.8),
}
CHOKEPOINT_GATES = {
    # (lat1, lon1, lat2, lon2): the gate segment
    "Cape of Good Hope": (-34.5, 20.0, -48.0, 20.0),
    "Cape Horn": (-55.5, -67.5, -62.0, -67.5),
    "Hormuz": (25.0, 56.6, 27.2, 56.6),
    "Bab el-Mandeb": (12.0, 43.4, 13.6, 43.4),
    "Gibraltar": (35.0, -5.6, 36.2, -5.6),
    "Malacca/Singapore": (1.0, 103.5, 6.0, 103.5),
}
# Port names that mean the ship went through a chokepoint.
CHOKEPOINT_PORTS = {
    "Suez Canal": "Suez", "Port Said": "Suez", "Panama Canal": "Panama", "Balboa": "Panama",
    "Cristobal": "Panama", "Istanbul": "Bosphorus", "Canakkale": "Bosphorus",
    "Gelibolu": "Bosphorus", "Skagen": "Danish straits",
}

# --- Report ---------------------------------------------------------------------

# Ships below this DWT (coastal and bunker-sized, ~6,000 of the ~15,000) are
# kept in the snapshots but left out of the report tables.
REPORT_MIN_DWT = 10_000
# Laden and not discharged after this many days since leaving the load port:
# floating storage, slow steaming, or a cargo without a home.
LONG_LADEN_DAYS = 30
# Rough tonnes -> barrels, for display only (crude ~7.3, clean products ~8.0).
BBL_PER_T = {"Crude/Condensates": 7.33, "Clean Petroleum Products": 8.0,
             "Dirty Petroleum Products": 6.7}

# --- Bloomberg port-visit searches (TPD:DEX) ---------------------------------------

# Saved searches give port visits with berth, volume and the origin of each
# import. Like the LNG ones in Data/bloomberg_bsrch.py they need a BIKEY that
# only the Terminal can create (save the search, the BSRCH formula shows the
# key). Each pull is capped at 2,000 rows, newest first, so they are pulled
# daily and accumulated. Empty = not set up yet, skipped.
TPD_BIKEYS: dict[str, str] = {
    "crude_exports": "",
    "crude_imports": "",
    "products_exports": "",
    "products_imports": "",
}

# --- Fixtures (TPD:DEX saved searches of broker-reported fixtures) -----------------

FIXTURES_FILE = OUT_DIR / "fixtures.parquet"  # accumulated, one row per reported fixture
# Bloomberg's Commodities Trade Flows -> Crude -> Fixtures, saved as a search.
# Source is Gibson; ~1,500 newest fixtures per pull (~11 weeks), so pulled daily.
FIXTURE_BIKEYS: dict[str, str] = {
    "crude": "7EV1TCA9JSGUIGN2F038QI2ZY",
    "products": "",  # same screen, products: save it and paste the key here
}
# Crude freight size classes by DWT (lower bounds), as the market names them.
SIZE_CLASSES = ((200_000, "VLCC"), (125_000, "Suezmax"), (80_000, "Aframax"),
                (55_000, "Panamax"), (0, "Handy"))
# Fixtures loading within this many days are matched to where the ship is now.
FIXTURE_LOOKAHEAD_DAYS = 21
# Tonnage balance: fixtures loading in the next N days vs unfixed ballasters.
TONNAGE_WINDOW_DAYS = 14

# Freight regions, named as the fixture feed names them, so a ship's position
# can be compared with a fixture's load region. Boxes (name, lat_min, lat_max,
# lon_min, lon_max), first match wins; anything else is "Other". "West
# Mediterranean" is the feed's name for the whole Med (Ceyhan, Libya included).
FREIGHT_BOXES = (
    ("Arabian Gulf", 21.0, 31.0, 47.0, 61.5),
    ("Arabian Gulf", 16.0, 21.0, 52.0, 60.0),  # Oman: Duqm, Salalah
    ("Red Sea", 12.0, 30.0, 32.0, 44.5),
    ("Black Sea", 40.95, 47.5, 26.0, 42.0),  # Marmara (Izmit, Tuzla) falls to the Med
    ("Baltic Sea", 53.5, 60.5, 9.5, 31.0),
    ("Baltic Sea", 60.5, 66.0, 16.5, 31.0),
    ("West Mediterranean", 30.0, 46.0, 0.0, 37.0),
    ("West Mediterranean", 35.0, 41.0, -6.0, 0.0),
    ("UKC", 43.0, 72.0, -16.0, 9.5),
    ("UKC", 35.0, 43.0, -16.0, -6.0),  # Atlantic Iberia: Sines, Huelva
    ("UKC", 62.0, 72.0, 9.5, 32.0),
    ("West Canada", 49.0, 60.0, -140.0, -122.0),
    ("USWC", 30.0, 49.0, -130.0, -115.0),  # incl. Puget Sound
    ("USWC", 55.0, 62.0, -160.0, -140.0),  # Alaska: Valdez, Cook Inlet
    ("Caribbean", 7.5, 23.5, -98.0, -58.0),
    ("USAC", 23.5, 47.5, -98.0, -52.0),
    ("East South America", -56.0, 7.5, -69.0, -30.0),
    ("West South America", -56.0, 7.5, -90.0, -69.0),
    ("West Africa", -18.0, 16.0, -20.0, 15.0),
    ("South Africa", -40.0, -18.0, 10.0, 35.0),
    ("India", 5.0, 25.5, 65.0, 92.0),
    ("Russia Far East", 42.0, 48.0, 130.0, 139.5),
    ("Russia Far East", 46.0, 62.0, 139.5, 165.0),
    ("China", 18.0, 41.5, 108.5, 123.0),
    ("Korea", 33.0, 39.0, 124.5, 129.6),
    ("Japan", 24.0, 46.0, 128.0, 146.0),
    ("South East Asia", -11.0, 23.0, 92.0, 141.0),
    ("Australia and New Zealand", -48.0, -9.0, 110.0, 180.0),
)
# Declared destination -> freight region, by Bloomberg's country name. Countries
# on two seas take the default here unless the port is in FREIGHT_PORTS.
FREIGHT_COUNTRY = {
    **dict.fromkeys(["United Arab Emirates", "Iraq", "Kuwait", "Qatar", "Iran", "Bahrain", "Oman",
                     "Saudi Arabia"], "Arabian Gulf"),
    **dict.fromkeys(["Sudan", "Djibouti", "Jordan", "Yemen", "Eritrea"], "Red Sea"),
    **dict.fromkeys(["Romania", "Bulgaria", "Ukraine", "Georgia", "Moldova"], "Black Sea"),
    **dict.fromkeys(["Poland", "Lithuania", "Latvia", "Estonia", "Finland", "Sweden"], "Baltic Sea"),
    **dict.fromkeys(["Italy", "Greece", "Malta", "Cyprus", "Croatia", "Slovenia", "Montenegro",
                     "Albania", "Libya", "Algeria", "Tunisia", "Israel", "Lebanon", "Syria",
                     "Egypt", "Turkey", "Gibraltar", "Spain"], "West Mediterranean"),
    **dict.fromkeys(["United Kingdom", "Netherlands", "Belgium", "Germany", "Denmark", "Norway",
                     "Ireland", "France", "Portugal", "Iceland", "Faeroe Islands", "Isle of Man"], "UKC"),
    **dict.fromkeys(["United States of America"], "USAC"),
    **dict.fromkeys(["Mexico", "Venezuela", "Colombia", "Trinidad & Tobago", "Bahamas", "Panama",
                     "Jamaica", "Curacao", "Aruba", "BES Islands", "Cuba", "Dominican Republic",
                     "Puerto Rico", "Virgin Islands (U.S.A.)", "St. Lucia", "Barbados", "Guatemala",
                     "Honduras", "Costa Rica", "Nicaragua", "Belize", "Haiti", "Martinique",
                     "Guadeloupe", "St. Kitts & Nevis", "Antigua & Barbuda", "Grenada",
                     "Cayman Islands", "St. Maarten (Dutch part)", "Turks & Caicos Islands"],
                    "Caribbean"),
    **dict.fromkeys(["Brazil", "Argentina", "Uruguay", "Guyana", "Suriname", "French Guiana",
                     "Paraguay", "Falkland Islands"], "East South America"),
    **dict.fromkeys(["Peru", "Chile", "Ecuador", "El Salvador"], "West South America"),
    **dict.fromkeys(["Nigeria", "Angola", "Togo", "Ghana", "Cameroon", "Equatorial Guinea",
                     "Gabon", "Congo, Republic", "Congo, Democratic Republic", "Ivory Coast",
                     "Senegal", "Benin", "Guinea", "Liberia", "Sierra Leone", "Mauritania",
                     "Guinea-Bissau", "Gambia", "Cape Verde"], "West Africa"),
    **dict.fromkeys(["South Africa", "Namibia"], "South Africa"),
    **dict.fromkeys(["India", "Pakistan", "Sri Lanka", "Bangladesh", "Maldives"], "India"),
    **dict.fromkeys(["China", "Hong Kong", "Taiwan", "Macau"], "China"),
    **dict.fromkeys(["South Korea"], "Korea"),
    **dict.fromkeys(["Japan"], "Japan"),
    **dict.fromkeys(["Singapore", "Malaysia", "Indonesia", "Thailand", "Vietnam", "Philippines",
                     "Brunei Darussalam", "Myanmar", "Cambodia", "Timor-Leste",
                     "Papua New Guinea"], "South East Asia"),
    **dict.fromkeys(["Australia", "New Zealand"], "Australia and New Zealand"),
}
# Ports on the other sea of a two-sea country.
FREIGHT_PORTS = {
    **dict.fromkeys(["Primorsk", "Ust-Luga", "St Petersburg", "Saint Petersburg", "Vysotsk",
                     "Kaliningrad"], "Baltic Sea"),
    **dict.fromkeys(["Novorossiysk", "Tuapse", "Taman", "Kavkaz", "Novorossiisk", "Samsun",
                     "Trabzon"],
                    "Black Sea"),
    **dict.fromkeys(["Kozmino", "Nakhodka", "Vladivostok", "De-Kastri", "Prigorodnoye",
                     "Vostochny"],
                    "Russia Far East"),
    **dict.fromkeys(["Murmansk", "Archangel"], "UKC"),
    **dict.fromkeys(["Yanbu", "Jeddah", "Rabigh", "Jizan", "Ain Sukhna", "Sokhna", "Suez",
                     "Ras Shukheir", "Aqaba", "Eilat"], "Red Sea"),
    **dict.fromkeys(["Bilbao", "A Coruna", "La Coruna", "Huelva", "Gijon", "Santander", "Ferrol"], "UKC"),
    **dict.fromkeys(["Fos", "Fos-sur-Mer", "Lavera", "Marseille", "Sete"], "West Mediterranean"),
    **dict.fromkeys(["Long Beach", "Los Angeles", "El Segundo", "El Segundo Terminal", "San Francisco",
                     "Richmond (California)", "Stockton", "Nikiski", "Port Angeles",
                     "Martinez", "Benicia", "Rodeo", "Anacortes", "Cherry Point", "Ferndale",
                     "Seattle", "Tacoma", "Portland", "Valdez", "Honolulu", "Barbers Point"], "USWC"),
    **dict.fromkeys(["Vancouver", "Burnaby", "Westridge", "Prince Rupert", "Kitimat"], "West Canada"),
    **dict.fromkeys(["Saint John", "Come By Chance", "Point Tupper", "Halifax", "Montreal",
                     "Quebec", "Whiffen Head"], "USAC"),
    **dict.fromkeys(["Salina Cruz", "Manzanillo (Mexico)", "Lazaro Cardenas"], "West South America"),
    **dict.fromkeys(["Buenaventura", "Tumaco"], "West South America"),
    **dict.fromkeys(["Mohammedia", "Casablanca", "Jorf Lasfar"], "West Africa"),
}

# --- Prices (Bloomberg, for the trading view) ---------------------------------------

PRICES_FILE = OUT_DIR / "prices.parquet"  # daily PX_LAST history of PRICE_TICKERS
PRICE_HISTORY_START = "2024-01-01"
# Bloomberg-composite and exchange tickers that this login is entitled to
# (checked 2026-12-14). Platts (PCRU*, PCPM*, NARI*) and Argus (ARG*, CR*)
# resale tickers return nothing, so there is no Urals, ESPO, CPC, Brazilian,
# West African or North Sea grade differential: Bloomberg does not compose them.
# key: (ticker, label, kind); kind = outright $/bbl, diff $/bbl, osp (monthly
# differential, $/bbl), freight ($/t, spot FFA).
PRICE_TICKERS = {
    # benchmarks
    "dated": ("BCSL0018 Index", "Dated Brent", "outright"),
    "brent_m1": ("CO1 Comdty", "ICE Brent M1", "outright"),
    "wti_m1": ("CL1 Comdty", "NYMEX WTI M1", "outright"),
    "dubai": ("PGCRDUBA Index", "Dubai", "outright"),
    "oman_dubai": ("PGCROMDU Index", "Oman/Dubai average", "outright"),
    "oman": ("PGCROMAN Index", "Oman", "outright"),
    "murban_fut": ("MUCA Comdty", "Murban futures (IFAD) M1", "outright"),
    # spreads
    "efs": ("CEFSM1 Index", "Brent-Dubai EFS M1", "diff"),
    "dfl": ("CDFLM1 Index", "Dated vs front-line Brent (DFL) M1", "diff"),
    "wti_brent": ("CLCO1 Index", "WTI - Brent M1", "diff"),
    "wti_meh_diff": ("WMEHSPOT Index", "WTI Houston (MEH) vs WTI", "diff"),
    "mars_wti": ("PMRSSPOT Index", "Mars vs WTI", "diff"),
    # Gulf and Asia cargo prices (Bloomberg composites)
    "murban": ("PGCRMURB Index", "Murban", "outright"),
    "upper_zakum": ("PGCRUPZK Index", "Upper Zakum", "outright"),
    "qatar_marine": ("PGCRQRMR Index", "Qatar Marine", "outright"),
    "qatar_land": ("PGCRQRLD Index", "Qatar Land", "outright"),
    "kuwait": ("PGCRKUWT Index", "Kuwait Export", "outright"),
    "basrah_heavy": ("PGCRBHAS Index", "Basrah Heavy", "outright"),
    "iran_light": ("PGCRIRLT Index", "Iranian Light", "outright"),
    "tapis": ("APCRTAPI Index", "Tapis", "outright"),
    "minas": ("APCRMINA Index", "Minas", "outright"),
    "labuan": ("APCRLABU Index", "Labuan", "outright"),
    # US grades
    "wti_midland": ("USCRWTIM Index", "WTI Midland", "outright"),
    "lls": ("USCRLLSS Index", "LLS", "outright"),
    # OSPs, monthly, $/bbl differential to each producer's base
    "osp_al_asia": ("SOSPALAS Index", "Arab Light to Asia vs Oman/Dubai", "osp"),
    "osp_am_asia": ("SOSPAMAS Index", "Arab Medium to Asia vs Oman/Dubai", "osp"),
    "osp_ah_asia": ("SOSPAHAS Index", "Arab Heavy to Asia vs Oman/Dubai", "osp"),
    "osp_axl_asia": ("SOSPELAS Index", "Arab Extra Light to Asia vs Oman/Dubai", "osp"),
    "osp_al_nwe": ("SOSPALEU Index", "Arab Light to NWE vs ICE Bwave", "osp"),
    "osp_al_med": ("SOSPALME Index", "Arab Light to Med vs ICE Bwave", "osp"),
    "osp_al_us": ("SOSPALUS Index", "Arab Light to US vs ASCI", "osp"),
    "osp_bm_asia": ("ZOSPBMAS Index", "Basrah Medium to Asia vs Oman/Dubai", "osp"),
    "osp_bh_asia": ("ZOSPBHAS Index", "Basrah Heavy to Asia vs Oman/Dubai", "osp"),
    "osp_kirkuk_eu": ("ZOSPKKEU Index", "Kirkuk to Europe vs Dated", "osp"),
    "osp_iran_light_asia": ("AOSPLTAS Index", "Iranian Light to Asia vs Oman/Dubai", "osp"),
    "osp_iran_heavy_asia": ("AOSPHVAS Index", "Iranian Heavy to Asia vs Oman/Dubai", "osp"),
    "osp_kslc_asia": ("KOSPKSLC Index", "Kuwait Super Light to Asia vs Oman/Dubai", "osp"),
    "osp_murban": ("OSPPMURP Index", "Murban vs Dubai", "osp"),
    "osp_upper_zakum": ("OSPPUZKP Index", "Upper Zakum vs Dubai", "osp"),
    "osp_qatar_marine": ("QOSPMAOD Index", "Qatar Marine vs Oman/Dubai", "osp"),
    "osp_es_sider": ("LOSPESSI Index", "Es Sider vs Dated", "osp"),
    "osp_saharan": ("GOSPSAHA Index", "Saharan Blend vs Dated", "osp"),
    "osp_bonny": ("NOSPBONN Index", "Bonny Light vs Dated", "osp"),
    # freight, spot FFA $/t
    "td3c": ("DD3CSPOT Index", "TD3C VLCC Gulf-China", "freight"),
    "td22": ("DD22SPOT Index", "TD22 VLCC US Gulf-China", "freight"),
    "td25": ("DD25SPOT Index", "TD25 Aframax US Gulf-Europe", "freight"),
    "td20": ("DD20SPOT Index", "TD20 Suezmax W Africa-Europe", "freight"),
    "td7": ("DD7FSPOT Index", "TD7 Aframax North Sea-Continent", "freight"),
}
# Barrels per tonne of the crude each freight route usually carries, to turn
# $/t into $/bbl (approximate: Arab Light ~7.3, WTI ~7.6, Bonny/Forties ~7.5).
FREIGHT_BBL_PER_T = {"td3c": 7.3, "td22": 7.6, "td25": 7.6, "td20": 7.5, "td7": 7.5}

# Load terminal (Bloomberg port name) -> crude grade. Only terminals where one
# grade (or one family) dominates; anything else is "grade unknown". The price
# key, when Bloomberg has the grade, points into PRICE_TICKERS.
GRADE_PORTS = {
    **dict.fromkeys(["Ras Tanura", "Juaymah", "Ju'aymah", "Ras al Khafji"], "Arab Light/Medium (Gulf)"),
    **dict.fromkeys(["Yanbu", "Yanbu al Bahr", "Muajjiz"], "Arab Light (Red Sea)"),
    **dict.fromkeys(["Al Basra Oil Terminal", "Basrah", "Khor al Amaya", "Khor Al Amaya"], "Basrah Medium/Heavy"),
    **dict.fromkeys(["Mina al Ahmadi", "Mina Al Ahmadi"], "Kuwait Export"),
    **dict.fromkeys(["Jebel Dhanna", "Ruwais", "Jebel Dhanna/Ruwais"], "Murban"),
    **dict.fromkeys(["Zirku Island"], "Upper Zakum"),
    **dict.fromkeys(["Das Island"], "Das"),
    **dict.fromkeys(["Halul Island"], "Qatar Marine"),
    **dict.fromkeys(["Mesaieed", "Umm Said"], "Qatar Land"),
    **dict.fromkeys(["Mina al Fahal"], "Oman"),
    **dict.fromkeys(["Kharg Island", "Bandar Jask", "Goreh"], "Iranian Light/Heavy"),
    **dict.fromkeys(["Primorsk", "Ust-Luga", "Novorossiysk"], "Urals"),
    **dict.fromkeys(["CPC Terminal", "Yuzhnaya Ozereyevka", "Ozereyevka"], "CPC Blend"),
    **dict.fromkeys(["Kozmino", "Nakhodka"], "ESPO"),
    **dict.fromkeys(["De-Kastri"], "Sokol"),
    **dict.fromkeys(["Prigorodnoye"], "Sakhalin Blend"),
    **dict.fromkeys(["Utrenniy", "Murmansk"], "Russian Arctic (ARCO/Novy Port)"),
    **dict.fromkeys(["BTC Terminal Ceyhan", "Supsa"], "Azeri BTC"),
    **dict.fromkeys(["Ceyhan", "Botas Ceyhan"], "Kirkuk"),
    **dict.fromkeys(["Es Sider"], "Es Sider"),
    **dict.fromkeys(["Ras Lanuf", "Zueitina", "Marsa al Hariga", "Marsa El Brega", "Zawia Terminal",
                     "Mellitah"], "Libyan sweet (other)"),
    **dict.fromkeys(["Bejaia", "Arzew", "Skikda"], "Saharan Blend"),
    **dict.fromkeys(["Forcados Oil Terminal"], "Forcados"),
    **dict.fromkeys(["Bonny Offshore Terminal", "Bonny Inshore Terminal"], "Bonny Light"),
    **dict.fromkeys(["Qua Iboe"], "Qua Iboe"),
    **dict.fromkeys(["Escravos Oil Terminal"], "Escravos"),
    **dict.fromkeys(["Brass", "Brass River"], "Brass River"),
    **dict.fromkeys(["FPSO 'Akpo'", "FPSO 'Bonga'", "FPSO 'Agbami'", "FPSO 'Egina'", "FSO 'Virini Prem'",
                     "FSO 'Tulja Kalyani'", "FSO 'Tulja Bhavani'"], "Nigerian (other)"),
    **dict.fromkeys(["FPSO 'Dalia'", "FPSO 'Pazflor'", "FPSO CLOV", "FPSO 'Kizomba A FPSO'", "Kizomba C Terminal",
                     "FPSO Greater Plutonio", "FPSO 'Kaombo Norte'", "FPSO 'Kaombo Sul'", "FPSO 'N'Goma FPSO'",
                     "FPSO 'Agogo FPSO'", "FPSO 'Girassol'"], "Angolan"),
    **dict.fromkeys(["Malongo Terminal"], "Cabinda"),
    **dict.fromkeys(["Djeno"], "Djeno"),
    **dict.fromkeys(["Cap Lopez", "Gamba"], "Gabon (Rabi/Mandji)"),
    **dict.fromkeys(["FSO 'Kome Kribi 1'"], "Doba"),
    **dict.fromkeys(["FPSO 'Sendje Ceiba'", "Zafiro"], "Equatorial Guinea"),
    **dict.fromkeys(["Hound Point"], "Forties"),
    **dict.fromkeys(["Sullom Voe"], "Brent"),
    **dict.fromkeys(["Scapa Flow", "Flotta"], "Flotta Gold"),
    **dict.fromkeys(["Mongstad"], "Johan Sverdrup/Troll"),
    **dict.fromkeys(["Sture"], "Oseberg/Grane"),
    **dict.fromkeys(["Teesside", "Seal Sands"], "Ekofisk"),
    **dict.fromkeys(["Corpus Christi", "Ingleside", "Jacintoport", "Houston", "Texas City", "Port Freeport",
                     "Bayport", "South Sabine Point", "Nederland", "Beaumont", "Smith's Bluff"], "WTI Midland/US light"),
    **dict.fromkeys(["LOOP Terminal", "St James"], "Mars/US Gulf sour"),
    **dict.fromkeys(["Burnaby", "Vancouver (Canada)", "Westridge"], "Canadian heavy (TMX)"),
    **dict.fromkeys(["Come By Chance", "Whiffen Head"], "Canadian offshore (Hibernia/Hebron)"),
    **dict.fromkeys(["Valdez"], "ANS"),
    **dict.fromkeys(["Gebig", "Porto do Acu", "Sepetiba", "Sao Sebastiao", "Angra dos Reis",
                     "FPSO Cidade de Caraguatatuba MV27", "FPSO 'Peregrino'"], "Brazilian pre-salt"),
    **dict.fromkeys(["FPSO 'Liza Unity'", "FPSO 'Liza Destiny'", "FPSO 'Prosperity'", "FPSO 'One Guyana'",
                     "FPSO 'Errea Wittu'"], "Guyana (Liza/Unity/Yellowtail)"),
    **dict.fromkeys(["Punta Ciguena", "Bahia Blanca", "Puerto Rosales"], "Medanito (Vaca Muerta)"),
    **dict.fromkeys(["Caleta Cordova"], "Escalante"),
    **dict.fromkeys(["Covenas Offshore Terminal"], "Vasconia/Castilla"),
    **dict.fromkeys(["Jose Terminal", "Punta Cardon"], "Merey"),
    **dict.fromkeys(["FPSO 'Yuum K'ak' Naab'", "Dos Bocas", "Cayo Arcas"], "Maya/Isthmus"),
    **dict.fromkeys(["Esmeraldas"], "Oriente/Napo"),
    **dict.fromkeys(["Kerteh"], "Tapis"),
    **dict.fromkeys(["Labuan"], "Labuan"),
    **dict.fromkeys(["Dumai"], "Minas"),
    **dict.fromkeys(["Bashayer 2 Oil Terminal", "Port Sudan"], "Nile/Dar Blend"),
    **dict.fromkeys(["Sidi Kerir Terminal"], "SUMED (Gulf crude via Egypt)"),
    # Not loading terminals: laden departures here are ship-to-ship transfers or storage.
    **dict.fromkeys(["Sohar", "Khor Fakkan"], "Gulf of Oman STS/storage"),
    **dict.fromkeys(["Malacca", "Johor", "Sungai Linggi Transhipment Area", "Tanjung Pelepas"],
                    "Malaysia STS/storage"),
}
# Grade -> (price key in PRICE_TICKERS or None, benchmark key it is quoted against).
GRADE_PRICE = {
    "Arab Light/Medium (Gulf)": ("osp_al_asia", "oman_dubai"),
    "Arab Light (Red Sea)": ("osp_al_med", None),
    "Basrah Medium/Heavy": ("basrah_heavy", "dubai"),
    "Kuwait Export": ("kuwait", "dubai"),
    "Murban": ("murban", "dubai"),
    "Upper Zakum": ("upper_zakum", "dubai"),
    "Qatar Marine": ("qatar_marine", "dubai"),
    "Qatar Land": ("qatar_land", "dubai"),
    "Oman": ("oman", "dubai"),
    "Iranian Light/Heavy": ("iran_light", "dubai"),
    "Tapis": ("tapis", "dubai"),
    "Minas": ("minas", "dubai"),
    "Labuan": ("labuan", "dubai"),
    "WTI Midland/US light": ("wti_midland", "dated"),
    "Es Sider": ("osp_es_sider", None),
    "Saharan Blend": ("osp_saharan", None),
    "Bonny Light": ("osp_bonny", None),
    "Kirkuk": ("osp_kirkuk_eu", None),
}
