# Data inventory (brief Section 3), pulled 2026-11-17

Full per-series table: `data/inventory.csv`. Regenerate it with `python -m scripts.inventory`. Tickers,
fields, units and how each was found: `data/SOURCES.md`. Dates are Europe/Berlin delivery or trading days.
Storage is UTC.

| Need | Source used | Ticker / endpoint | First | Last | Rows | Unit | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DE-LU day-ahead, hourly | Bloomberg EPEX | LPXBHR01..25 Index | 2023-01-01 00:00 | 2026-11-18 23:00 | 34,030 | EUR/MWh | OK. Gap: 29 Mar 2026 03:00-05:00 (2 h) |
| DE-LU day-ahead, hourly (cross-check) | SMARD | chart_data 4169 | 2023-01-01 00:00 | 2026-11-18 23:00 | 34,032 | EUR/MWh | Complete. Equal to Bloomberg in 99.9% of hours |
| DE-LU day-ahead, 15-min | Bloomberg EPEX | DEDAQH01..96, DEDAQ100 | 2025-10-01 00:00 | 2026-11-18 23:45 | 39,742 | EUR/MWh | 3 of 4 repeated autumn QHs do not exist on Bloomberg |
| DE-LU day-ahead, 15-min | SMARD | chart_data 4169 quarterhour | 2025-09-29 00:00 | 2026-11-18 23:45 | 39,940 | EUR/MWh | Complete (92 / 100 QH on DST days) |
| Neighbour day-ahead FR, NL, AT, BE, CH, PL, CZ, DK1 (+DK2, NO2, SE4) | SMARD | 254, 256, 4170, 4996, 259, 257, 261, 252 (+253, 4997, 258) | 2023-01-01 | 2026-11-18 | 34,032 each (hourly); 39,940 each (15-min) | EUR/MWh | Complete. **Needs your OK**: the brief named Bloomberg/ENTSO-E for prices |
| DE power futures, base + peak, M / Q / Cal | Bloomberg EEX | DET/JXT/JXY, KLE/KQE/KYE | 2023-01-02 | 2026-11-16 | 4,496-10,771 per series | EUR/MWh | 54 M, 20 Q, 7 Cal contracts each, all resolved |
| DE front week, base + peak | Bloomberg EEX | GER/GEP <ww>W<yy> | 2023-01-02 | 2026-11-16 | 5,130 each | EUR/MWh | 206 weekly contracts each |
| FR power futures, base + peak, W / M / Q / Cal | Bloomberg EEX | FAC/FAB/FAA, FIC/FIB/FIA, FIB/FIP weeks | 2023-01-02 | 2026-11-16 | 3,694-8,562 | EUR/MWh | OK. FR peak week: 204 of 206 weeks have prices |
| TTF day-ahead | Bloomberg | EGSITFAD Index (EEDATTF1 cross-check) | 2023-01-01 | 2026-11-16 | 1,415 | EUR/MWh | OK |
| TTF month, Cal | Bloomberg ICE Endex | TZT, QTT | 2023-01-02 | 2026-11-17 | 30,133 / 4,542 | EUR/MWh (HHV) | OK |
| EUA December | Bloomberg ICE Endex | MOZ23..MOZ29 | 2023-01-02 | 2026-11-17 | 5,517 | EUR/t | OK |
| Coal API2 month, Cal | Bloomberg ICE | XA, TM | 2023-01-03 | 2026-11-16 | 31,137 / 4,371 | USD/t → EUR/MWh_th at 6.978 MWh/t | OK |
| EURUSD | Bloomberg | EUR Curncy | 2023-01-02 | 2026-11-17 | 1,012 | USD per EUR | OK |
| Load, actual + day-ahead forecast | SMARD | 410, 411 (+ residual 4359, 4362) | 2023-01-01 | 2026-11-17 (actual) / 11-18 (forecast) | ~34,000 | MWh per hour = MW | OK |
| Wind on/offshore, solar: actual + day-ahead forecast | SMARD | 4067, 1225, 4068; 123, 3791, 125 | 2023-01-01 | 2026-11-17 | ~34,000 | MWh per hour | OK |
| Generation by type, actual | SMARD | 1223, 4069, 4071, 1227, 1224, 4066, 1226, 1228, 4070 (+ storage use 4387) | 2023-01-01 | 2026-11-17 | ~34,000 | MWh per hour | OK. Nuclear ends Apr 2023 |
| Installed capacity by type | SMARD | 3000186..3004076 (annual) | 2015 | 2026 | 12 per type | MW | Annual only |
| Solar capacity, monthly | BNetzA EE-Statistik (MaStR) | EEStatistikMaStR_XLS.xlsx, Tab. 1 | 2025-10 | 2026-10 | 13 | MW added | **Gap**: no monthly series before Oct 2025 |
| Plant list | BNetzA Kraftwerksliste (MaStR, as of 05.11.2026) | Kraftwerksliste_CSV.csv | - | 2026-11-05 | 2,672 units | MW net | OK. Status column separates market from reserve |
| Unavailability (REMIT) | Bloomberg BSRCH | ASSET_OUTAGE:POWER_PLANT, DE | 2025-11-18 | 2028-11-17 (plan) | 1,096 days | MW by fuel, daily | **Gap**: nothing before 18 Nov 2025 (rolling 1 y), so none for the 2024-25 backtest |
| Cross-border flows | Bloomberg | BF1C<nn>AV Index, 10 borders | 2023-01-01 | 2026-11-16 | 1,409-1,415 each | MW, daily average | **Daily only**. Hourly needs ENTSO-E A11 |
| Temperature (optional) | - | - | - | - | - | - | **Not pulled**: Bloomberg BQL weather not entitled on the API; Open-Meteo free tier is non-commercial |
| ENTSO-E (A44, A65, A68, A69, A75, A80, A11) | - | web-api.tp.entsoe.eu | - | - | - | - | **Blocked**: reachable, but HTTP 401 without a token (no `ENTSOE_API_KEY` set) |

## Checks already run (no modelling)

- **Sanity vs SMARD's published 2025 figures**: SMARD hourly DE-LU 2025 mean **89.32 EUR/MWh, 573
  negative hours**. This matches the published 89.3 / 573. Bloomberg gives the same (89.32, 573).
  Other years (SMARD): 2023 95.18 / 301; 2024 78.51 / 457; 2026 YTD 121.04 / 462.
- **Bloomberg dating trap (fixed)**: the EPEX hourly and 15-minute tickers are dated by **auction day
  (D-1)**. Unshifted, 0.1% of hours match SMARD; shifted +1 day, 99.9% match.
- **One real disagreement**: delivery day **26 Jun 2024**, all 24 hours. Bloomberg/EPEX is up to
  +2,218 EUR/MWh above SMARD, which moves the 2024 mean (Bloomberg 79.57 vs SMARD 78.51). This looks like
  the EPEX partial-decoupling incident that day. The source of truth for that day is your call.
- **DST**: SMARD has 23/25 hours and 92/100 quarter-hours on every DST day. Bloomberg hourly is correct
  except 29 Mar 2026 (21 h). Bloomberg 15-min has 97 slots on autumn days.
- **Balance**: generation by type − Bloomberg net exports vs SMARD load, by year:
  - 2023: +2.8 TWh (+0.6% of load)
  - 2024: −2.4 TWh (−0.5%)
  - 2025: −11.1 TWh (−2.4%)
  - 2026 YTD: −7.6 TWh (−1.8%)

  Single-day gaps reach −11.9 GW, clustered in Aug-Sep 2025, so something is missing in one source
  there. That gets diagnosed in step 4.
- `pytest tests`: 13 pass (unit conversions, DST day lengths, DST hour mapping).

## Bloomberg roots that were rejected

The first "German Base Power Month/Quarter/Year" hits (FPA/FPR/FPY, FWC/FWD/FWE) and French FWT/KGW are
**ICE Endex** contracts with thin open interest. They are not EEX. ttf_forecaster's `FPA2` is one of
them. EEX roots are used instead (see SOURCES.md).
