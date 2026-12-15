# OilRouteModel: forecasting crude tanker freight and crude differentials

Started 2026-12-14. Question: given the oil tanker tracker and what else Bloomberg holds, can
we forecast freight on specific routes (TD3C, TD20, TD7, TD22, TD25) or crude differentials
(Dubai EFS, Dubai−Dated, WTI Midland−Dated, Murban−Dubai, Mars−WTI, WTI−Brent) 1 to 4 weeks
out, better than the market curve and the series' own past?

Results: `output/freight_findings.md`, `output/diffs_findings.md`, and the review in
`output/validation.md`. This file covers the set-up.

## Layout

| Path | What |
|---|---|
| `bench.py` | the shared walk-forward bench; every reported number comes from it |
| `data_cache/catalogue.csv` | every Bloomberg ticker tried: first date, obs, entitlement, family |
| `data_cache/raw_prices.parquet` | daily, business days, unfilled |
| `data_cache/raw_lowfreq.parquet` | weekly / monthly series on their own dates |
| `scripts/scout_*.py` | the data pull; `python OilRouteModel/scripts/scout_build.py` rebuilds the cache |
| `features_freight.py`, `features_diffs.py`, `scripts/run_*.py` | one feature module and runner per family |
| `tests/test_bench.py` | the bench rejects noise, finds planted look-ahead, recovers mean reversion |

The agents that built it are in `.claude/agents/`:
- `oil-data-scout` finds and caches the data;
- `route-forecaster` runs one family on the bench;
- `model-validator` re-runs the numbers and hunts leakage.

## Protocol (`bench.py`)

- **Targets are changes.** For freight, the log change over h business days; for $/bbl
  spreads, the level change. Horizons are 5, 10 and 21 bd.
- **Expanding window, refitted monthly.** The first two years are training only. Training
  origins within h + 5 days of the test block are purged.
- **Three benchmarks on identical origins:**
  - `rw`: no change.
  - `own_lags`: ridge on the target's own 1/5/21-day changes and its gap to the 63-day mean.
  - `forward`: the change the curve implies, for FFA M1 `(h/21)·log(M2/M1)` and for the EFS
    swap `(h/21)·(M3−M2)`. Skill against `own_lags` is the number that matters. Persistence
    and mean reversion in an assessed series are cheap, and partly the assessor's smoothing.
    LNGFreightModel learnt that the hard way.
- **Significance:** Diebold-Mariano with Newey-West (h−1 lags), with results by calendar year.

## Data: what exists (checked 2026-12-14)

- **Freight**:
  - Baltic FFA front months: TD7 from 2016; TD3C and TD20 from 2023-02; TD22 and TD25 from
    2024-10, too short for the bench.
  - The route "spot" FFA tickers (DD*SPOT) only start 2026-10.
  - The Baltic Dirty and Clean Tanker indices (BIDY, BITY) run from 2010.
  - Baltic Worldscale (BAIX*) and TCE (BTCE*) tickers answer with a name but no data, and the
    exchange-traded freight tickers are not entitled.
  - The generic M1 rolls. Check the roll finding in the freight results before trading on a
    generic-M1 number.
- **Prices**:
  - Dated, Dubai, Oman, Murban, WTI Midland, LLS and the CO/CL curves from 2010.
  - Dubai EFS swap M2 (DEIBM2) from 2010; Mars vs WTI from 2019.
  - DFL and EFS M1 only from 2023.
  - No Platts or Argus grade assessments on this login.
- **Drivers**:
  - Tanker equities (FRO, DHT, TNK, NAT, CMBT from 2010).
  - VLSFO bunkers from 2019-10.
  - Dubai and Brent cracks.
  - EIA weekly stocks and exports.
  - Weekly crude on water and floating storage by region (FZ*, from 2016).
  - OPEC and Saudi output, China imports (monthly).
  - OSPs (monthly).
  - DXY, VIX, OVX.
- **Missing**:
  - Daily chokepoint transits for Hormuz, Bab el-Mandeb and the Cape.
  - A tanker equity index.
  - A Singapore complex margin.
- **Bad prints**: the 2026-12-14 freight prints were partial (TD7 M1 13.70 → 23.33 $/t in
  one day). The runs stop at 2026-12-11.

## The tracker's own data

Ship positions have no history on Bloomberg. The tracker's supply-side signals therefore
start on its first day, 2026-12-14:
- ballasters heading to each load region by class;
- the tonnage balance against fixtures;
- crude on the water;
- long-laden ships.

`OilTankerTracker/features_log.py` writes them daily to
`output/oil_tankers/daily_features.parquet`. They can be tested on this bench once there
are about 9-12 months of history. The Gibson fixtures feed reaches back about 11 weeks, so
fixture counts are a little longer, but still short.

## Results, first round (2026-12-14)

**Headline: nothing beats the market curve and each series' own past robustly enough to trade.**
Two candidates survived the forecasters' checks. The validator rated both weak.
Details: `output/freight_findings.md`, `output/diffs_findings.md`, `output/validation.md`.

- **Freight.**
  - Nothing robust beats the FFA curve or the route's own past at 1-4 weeks.
  - TD3C/TD20 changes leading TD7 by 10 bd is real in 2025-26 (+0.06 vs a CV own-lag
    control, p 0.04). It is one regime, though, and the predicted move (about 0.06 $/t) is
    below a realistic FFA bid/offer.
  - The curve roll-down looks skilful only because of the generic-M1 roll.
  - Tanker equities, bunkers, crude structure, oil on water and EIA exports add nothing.
- **Differentials.**
  - Mars−WTI over 5-10 bd from US crude stock changes: +0.022 vs the CV own-lag control
    (p 0.008). 2023 carries it.
  - It is gone with a 1-2 week extra lag, and its skill rises if the data is assumed to arrive
    earlier than it does. Pin down release vintages first.
  - Dubai−Dated, Murban−Dubai and WTI Midland−Dated are only their own persistence. For
    Dubai−Dated that persistence is the Singapore-vs-London close timing, not a trade.
  - Dearer freight did not widen WTI's discount at these horizons.
- **What would change the answer.**
  - Route-level spot freight history (Baltic TCE/WS, not entitled here).
  - Real FFA and Mars swap bid/offer.
  - Release-time vintages for EIA.
  - A year of the tracker's own supply features (`daily_features.parquet`): ballasters per
    cargo by region is the one supply measure no Bloomberg series gives.
