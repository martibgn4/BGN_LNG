# Global oil tanker tracker

Tracks every in-service crude, products and chemical/products tanker in the
world, day by day. For each ship it records specs, position, draft,
laden/ballast state, cargo and destination. From those daily snapshots it
builds port calls (load / discharge / transit), voyages (load port to
discharge port, with the route and chokepoints) and a daily HTML report.

```
python -m OilTankerTracker.run_daily                 # pull + rebuild + report
python -m OilTankerTracker.run_daily --rebuild-only  # no Bloomberg: recompute from stored snapshots
python -m OilTankerTracker.run_daily --check-fields  # which BSRCH fields Bloomberg still accepts
python -m OilTankerTracker.run_daily --no-fixtures   # skip the crude fixtures search
python -m OilTankerTracker.run_daily --no-prices     # skip the price/freight top-up
python -m pytest OilTankerTracker/tests -q           # offline tests
```

Run from the repo root with `env_local` (xbbg 0.10.3, plotly, pyarrow) and the
Terminal logged in. `run_oil_tankers.cmd` is the batch file for a Windows
scheduled task. A full run takes 1-3 minutes, almost all of it the Bloomberg pull.

## Data source: what Bloomberg gives, and what it doesn't

**BSRCH `COMDTY:SHIP`** (the same domain the Egypt LNG monitor uses) returns
the whole fleet without a saved search. On 2026-12-14: 3,278 crude, 6,071
products and 5,638 chemical/products tankers, 14,987 in all.

| Group | Fields (Bloomberg name) |
|---|---|
| Specs | `VESSEL_TYPE`, `VESSEL_TYPE_4`, `VESSEL_CLASS` (VLCC, Suezmax, Aframax, LR2, LR1, MR2…), `DWT`, `LIQUID_CAPACITY` m³, `LOA`, `MAX_DRAFT`, `SERVICE_SPEED`, `BUILD_DATE`, `DELIVERY_DATE`, `FLAG`, `MMSI`, `BENEFICIAL_OWNER`, `REGISTERED_OWNER`, `CHARTERER` |
| State | `LAST_SEEN`, `NAVIGATION_STATUS`, `LATITUDE`, `LONGITUDE`, `HEADING`, `CURRENT_DRAFT`, `DRAFT_PCT`, `CARGO_STATUS` (laden/ballast), `CARGO_PRODUCT` (Crude/Condensates, Clean, Dirty), `CARGO_QUANTITY` (t, every laden ship) |
| Voyage | `DEPART_PORT`/`DEPART_TIME` (last port left), `ARRIVAL_PORT`/`ARRIVAL_TIME` (last port reached), `DESTINATION` (raw AIS), `NORMALIZED_DESTINATION`, `NORMALIZED_COUNTRY_REGION`, `ETA` |

Not available (tried 2026-12-14): speed over ground, previous/load/discharge
port, beam, gross tonnage, operator/manager, ice class, sanctions flags.
Bloomberg does write `"<Country> False"` in `FLAG` for flags it believes are
fraudulent (245 ships ≥10k dwt on day one). The report counts these.

Things that bite:
- **One unknown OUTPUT field blanks the whole result, with no error.** Add
  fields one at a time; `--check-fields` finds a field Bloomberg has dropped.
- **Size limit.** All fields for 11,700 product tankers in one request comes
  back empty after ~45 s. The pull therefore lists the fleet first (IMO only,
  ~1 s a type), then asks for details by IMO list (`"IMO": "1|2|3"`) in
  batches of 1,000. A batch that comes back empty is halved and retried.
  Ships the detail pull loses are reported in the log and the report.
- `VESSEL_TYPE_4` filters loosely: "Oil Products Tanker" also returns
  chemical/products tankers, "Oil Tanker" adds inland and vegetable-oil
  tankers. Results are filtered to the exact type.
- `DEPART_PORT` includes canals and straits (Suez Canal, Istanbul, Skagen), so
  "last port" is not "load port".
- AIS ETAs can be year 1 or 9999; these become missing.

**BSRCH `TPD:DEX`** (port visits with berth, quantity and the origin of each
import) needs a saved search's BIKEY, like the LNG ones in
`Data/bloomberg_bsrch.py`. It accepts no other parameters (overrides on a BIKEY
are ignored) and returns at most 2,000 rows, newest first. `tpd.py` pulls every
key in `config.TPD_BIKEYS` daily and accumulates them in `tpd_visits.parquet`.
**No oil port-visit keys are set yet.** The module has been tested on the LNG imports key.

**Crude fixtures** come through the same domain: Bloomberg's Commodities Trade
Flows → Crude → Fixtures, saved as a search (`config.FIXTURE_BIKEYS["crude"]`).
Each row is one Gibson-reported fixture: ship, IMO, fixture date, loading date,
load region, discharge region, charterer, DWT. There are no rates and no ports.
A pull returns the newest 1,500 (fixed 24 Sep to 11 Dec on 2026-12-14, ~130 a
week), so `fixtures.py` pulls it daily and accumulates. The cap cuts the oldest
day partway, and rows within a day come back in a different order, so a re-pull
adds a few rows at that edge. That is expected. The same ship, day and route
reported twice (often "Unknown" charterer, then a name) is kept and flagged
`dup_suspect`. 99.7% of fixture IMOs are in the fleet pull. **No products
fixtures key yet**: save the products version of the screen and paste its key
into `FIXTURE_BIKEYS["products"]`.

**Prices** (`prices.py`, `config.PRICE_TICKERS`) are Bloomberg tickers this
login is entitled to, checked 2026-12-14. The Platts and Argus resale tickers
(`PCRU*`, `PCPM*`, `NARI*`, `ARG*`, `CR*`) return nothing, and the Platts API
account serves only one LNG symbol. So:
- **Available:**
  - benchmarks: Dated, ICE Brent, WTI, Dubai, Oman, Murban futures;
  - spreads: EFS, DFL, WTI-Brent, WTI at Houston (MEH) vs WTI, Mars vs WTI;
  - Bloomberg cargo composites: Murban, Upper Zakum, Qatar Marine and Land, Kuwait, Basrah Heavy, Iranian Light, Tapis, Minas, Labuan, WTI Midland, LLS;
  - monthly OSPs: Saudi, Iraqi, Iranian, Kuwaiti, Abu Dhabi, Qatari, Libyan, Algerian, Nigerian;
  - Baltic spot freight FFAs in $/t: TD3C, TD22, TD25, TD20, TD7.
- **Not available:** Urals, ESPO, CPC, Brazilian, Guyanese, West African and North Sea grade differentials.
- **Several Bloomberg Gulf "cargo" prices are formulas.** Qatar Marine and Land, Kuwait, Basrah Heavy and Iranian Light equal the Oman/Dubai average plus the monthly OSP: the differential took 4-5 distinct values in 3 months. `prices.price_basis` detects this, and the report labels each grade "market" or "formula". A formula price is the term price, not a spot discount.

History since 2024 is stored in `prices.parquet` and the last 45 days are
re-read each run (~5 s).

## How load and discharge ports are found

Bloomberg keeps no voyage history for this domain, so our snapshots are the
history (`voyages.py`):

1. **Port calls.** Each distinct departure seen in any snapshot is a finished
   call. Its arrival is the latest arrival at the same port before it. An
   arrival with no later departure is a call still going on.
2. **What happened.** The state on the sea leg before the call is compared with
   the state on the leg after it. Ballast → laden is a LOAD, laden → ballast a
   DISCHARGE. With no flag change, a Draft % move of ≥10 points is a part
   load or part discharge. Otherwise it is a CALL (bunkers, waiting) or, at a
   canal or strait, a TRANSIT. A flag flip at sea, ≥48 h from any call, is an
   STS candidate.
3. **Voyages.** A voyage opens at a load and closes at the discharge that leaves
   the ship in ballast. Calls in between are its `via`. Daily positions give
   `distance_nm` and `chokepoints`: Suez, Panama, Bab el-Mandeb, Hormuz,
   Bosphorus, Gibraltar, Malacca/Singapore and the Danish straits by box or
   port name; the Cape of Good Hope and Cape Horn by gate crossing.

Every call carries a `confidence`: `observed` (states seen on both sides),
`draft` (by draft move only), `assumed`, `partial`, `in_port`, or
`sts_candidate`.

**Day one is weaker than every day after it.** For a ship laden on the first
snapshot, its last departure is taken as the load port (`LOAD_ASSUMED`), unless
that port is a bunker hub or waypoint (Singapore, Fujairah, Port Said,
Gibraltar…). Then the origin is unknown. Ships laden in port on day one may be
loading or discharging (`in_port_laden`). From the second snapshot on, loads
and discharges are observed. In the day-one report about 107 of the 236 Mt
on water still had an unknown origin. This fills in as voyages turn over
(about 3-6 weeks for most of the fleet).

**Snapshot frequency limits accuracy, but Bloomberg updates cargo state once a
day.** If a ship calls at two ports between snapshots, Bloomberg reports only
the later one. Two snapshots 3.5 hours apart on 2026-12-14 showed new
positions, drafts, destinations and ETAs for thousands of ships, but **not one
laden/ballast flag or cargo quantity changed**. The newest port arrival or
departure in both was the previous day's 23:58. Cargo state and port events
therefore come from a daily batch, so more than one run a day adds positions
but no loads or discharges. Run it daily.

## Files (`output/oil_tankers/`, gitignored)

| File | What |
|---|---|
| `snapshots/YYYY-MM-DD_HHMM.parquet` | every ship, every field, one per run (~1.6 MB) |
| `registry.parquet` | one row per IMO: latest specs, `first_seen`, `last_in_roster` |
| `registry_changes.parquet` | name / flag / owner / charterer / type changes |
| `port_calls.parquet` | every call: port, times, state before/after, `kind`, `confidence` |
| `voyages.parquet` | load port → discharge port, cargo, via, chokepoints, distance, days laden |
| `tpd_visits.parquet` | Bloomberg port visits (once BIKEYs are set) |
| `fixtures.parquet` | crude fixtures, accumulated; `first_pulled` / `last_pulled` per row |
| `prices.parquet` | daily PX_LAST of `PRICE_TICKERS` since 2024 |
| `reports/oil_tankers_latest.html` | the daily report |

Port calls and voyages are rebuilt from all snapshots on every run (under 1 s
on day one), so a change to the inference rules applies to the whole history.

## Report

One dark page with a sticky header and links to each section, in the order a
trader reads it: Today → Prices → Arbitrage → Flows → Fixtures → Fleet → Map →
Notes. Long tables are folded (click "Show"); changes carry an arrow and a
sign as well as green/red, and "1y range" is a bar showing where today sits in
its last year.

- **Today**: tiles (Dated, Dubai, EFS, WTI−Brent, the two US arbs, TD3C, crude
  on water, crude fixtures this week vs average) and a list of rule-based
  bullets (`report.headline`), each quoting its numbers: price and spread moves,
  arbs open or shut, cheapest crude landed in China, OSP changes, the biggest
  freight move, fixing pace, the tightest tonnage region, the largest grades on
  the water, crude laden over 30 days.
- **Charts**: key spreads over 12 months, the three arbs, landed China against
  Dubai landed, and the largest known grades on the water. Plotly is loaded from
  `reports/plotly.min.js` (written on the first run), with the CDN as fallback;
  keep that file next to the reports if you move them.
- The tables leave out ships under 10,000 dwt (≈6,000 coastal/bunker tankers,
  still stored) and ships AIS has not heard from in 3 days.

To look at a report in the Claude desktop browser pane, serve the folder
(`oil-tankers-report` in `.claude/launch.json`, port 8766): the pane will not
open the file directly.

Prices and arbitrage (`prices.py`) and crude flows by grade (`grades.py`):
- benchmarks and spreads, with 1d/1w/1m changes and where each sits in its last year;
- arbitrage indicators, $/bbl. "Landed" = FOB + spot freight; no insurance, losses, port costs or quality adjustment:
  - US Gulf→Europe: Dated - (WTI MEH + TD25);
  - US Gulf→China: (Dubai + TD3C) - (WTI MEH + TD22), and the same against Murban;
- the same arbs and the EFS by week, next to the crude fixtures they should move (US→Europe, US→East, WAF→East/Europe, AG→East);
- landed cost in China against Dubai landed;
- grade differentials (market / formula), OSPs month on month, freight in $/t and $/bbl;
- crude on the water by grade × declared destination region (mb), with each grade's price differential where one exists;
- crude loads in the last 30 days by grade (kb/d). This undercounts until a month of history exists.

The grade comes from the load terminal (`GRADE_PORTS`, about 150 terminals),
else from the fixture's load region. On day one the grade was known for 41% of
crude on water: most ships last called at a bunker hub (Fujairah, Singapore) or
a ship-to-ship area (Sohar, Malaysia). The share rises as voyages are observed
from load.

Crude fixtures section (`fixtures.py`, regions are the feed's freight regions; tonnage balance is sorted tightest first):
- fixing activity by load region and class (last 7 days, prior 7 days, weekly average);
- loading programme by load region × loading week;
- routes fixed in the last 30 days vs the 30 before, and charterers;
- laden crude tankers by fixture route: each laden tanker matched to the latest
  fixture loading in the last 70 days, and, where the tracker saw the load,
  within 10 days of it and in the fixture's region. About 30% of laden crude by
  tonnes matches; the rest was fixed privately, under COA or on own tonnage;
- tonnage balance: fixtures loading in the next 14 days vs crude tankers in
  ballast heading to or sitting in that region and not on a fixture still to
  load, by class. "Unfixed" means not in this feed, so supply is an upper bound;
- fixed tankers loading in the next 21 days, with where each is now (ballast
  heading to the load region, in it, laden elsewhere, silent);
- fixtures matched to loads the tracker saw, with load port and, once seen,
  discharge port.

Freight regions for positions come from lat/lon boxes (`FREIGHT_BOXES`), and for
declared destinations from port then country (`FREIGHT_PORTS`, `FREIGHT_COUNTRY`).
"West Mediterranean" is the feed's name for the whole Med, and the Sea of
Marmara counts as Med.

## Settings

All in `config.py`: vessel types, fields, batch size, `DRAFT_DELTA_PCT`,
`STALE_DAYS`, waypoint names, chokepoint boxes and gates, `REPORT_MIN_DWT`,
`TPD_BIKEYS`, `FIXTURE_BIKEYS`, `SIZE_CLASSES`, `FREIGHT_*`, `FIXTURE_LOOKAHEAD_DAYS`,
`TONNAGE_WINDOW_DAYS`, `PRICE_TICKERS`, `FREIGHT_BBL_PER_T`, `GRADE_PORTS`, `GRADE_PRICE`.
`BUNKER_HUBS` is in `voyages.py`.
