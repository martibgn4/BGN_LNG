# ttf_forecaster: project status (handoff, 2026-10-21)

Read this first in any new session, then `CLAUDE.md`, `docs/research_specification.md` (§8 criteria +
amendments A1–A6), `docs/point_in_time_policy.md`, and the latest entries of `docs/modelling_log.md`
(D-001 … D-078; D-052 is the renumbered derived-power entry, dated 2026-10-19).

## State in one paragraph
- **Pipeline:** point-in-time research platform. It is synthetic-tested, about 770+ tests pass
  (`..\..\env_local\Scripts\python.exe -m pytest -o addopts=""` from `ttf_forecaster/`).
- **Version control:** committed on `feature/7-5-2027/local_branch_continuous_work` (not pushed).
- **Data:** licensed data lives only in the git-ignored `data/live/` store.
- **First real result:** H1 (EU storage → TTF fixed-contract returns, h = 5/20) FAILED. It is recorded
  as a negative result (D-037, `outputs/real_h1_report.md`).
- **Second real result:** H3 (LNG supply + cross-commodity arbitrage; T3b, T3c, T7a) FAILED: no target beats the
  forward curve, and LNG adds nothing over price-only (D-059, `outputs/real_h3_report.md`, `outputs/real_h3_t7a_report.md`).
- **Third real result:** H5 (realised volatility, T8) FAILED: HAR beats every fundamentals model; fundamentals vs
  the price-only twin not significant (p 0.11-0.35) (D-061, `outputs/real_h5_report.md`). T9 tails not run yet.
- **Fourth real result:** H6 (regime dependence) REJECTED: no regime cell is significant after Holm (56 tests);
  tight/crisis regimes coincide with the 2021-23 crisis window in the H3/H5 samples (D-063, `outputs/real_h6_report.md`).
- **Exploratory model search (user-directed, D-064/D-065):** 468 specs (all data/features, 7 models, 3 windows, 7
  targets); 0 of 21 frozen top specs confirmed on 2024-01..2025-09 (all Holm p = 1.00). `outputs/model_search_report.md`.
- **Model search v2 (D-066/D-067):** combinations, shrinkage, HAR + features, large-move classifiers. One item
  beats HAR by 3 % but is HAR in disguise and loses 47 % to trailing vol; nothing else confirms. `outputs/model_search_v2_report.md`.
  BQL weather / EFOR inputs need accumulated history (BQL vintages 2025-01+, holdout from 2025-10; EFOR from 2026-10-12).
- **Model search v3 (D-068/D-069):** M2/M3/M4 outright returns and M2-M3/M2-M4 spreads, 1,092 specs; 0 of 52 confirmed.
  20-day spread winners (+0.40 in search) collapse in 2024-25. Lead (post hoc): M2-M4 h20 sign right 72 % with negative R2.
- **Behaviour states chill/normal/hot (D-070/D-071):** 3-state duration-bounded HMM, stable; no price/spread/vol forecast
  conditioned on or fed with the states confirms; 'hot ahead' beats the base rate but not the HMM's own persistence. `outputs/behaviour_states_report.md`.
- **Holdout:** origins from 2025-10-01 are locked and never evaluated.
- **LNG morning brief (D-072, operational):** one step: `scripts\run_morning_brief.bat` (refresh + build, log in
  `data/live/logs/morning_brief.log`; `--skip-refresh`, `--strict`, `--open`). Separately: `..\..\env_local\Scripts\python.exe -m ttf_forecaster.cli brief` writes
  `outputs/brief/lng_brief_<date>.html` (~40 s, read-only, no vendor calls): headline insights, prices/curves/spreads, US netback
  arb, storage projection, supply, global LNG, freight, weather/EFOR, fuel switching, vol cone and behaviour state. Assumptions in
  `configs/brief.yaml`. Refresh prices, storage, flows and LNG imports first with `scripts/refresh_market_data.py` (live
  Bloomberg, temporary authorised config; ~6 min); weather/EFOR/outages/fleet come from the daily snapshot.

## Data in the store (all pulled with explicit user authorisation)
| Family | Content | History | Notes |
|---|---|---|---|
| TTF curve | TZT monthly settles, vendor LAST_TRADEABLE_DT, px_volume/open_int | 2015+ | vendor expiry authoritative (D-035) |
| Hubs | JKM, HH, Brent, NBP; THE (ICE `LFT`); PEG/PSV/PVB/VTP (PNX, expired tickers `NCGX6M16`) | 2015+ | PNX curves have many near-zero repeated settles; needs a liquidity filter |
| Storage | CGIEEU ST/WG/IN/WI + 8 countries | 2011+ | grade B; WGV perimeter grows to 2016, so use % of WGV |
| Flows / production / demand | Gassco (GAANTOTL/GAANTOTI 2020-12+, NO→DE 2012+), Russia→CE/SE, IUK, NL production, TSO demand, BNEF gas-for-power BE/IT/ES/GB | varies | registry: `configs/sources/bloomberg_fundamentals.yaml` |
| Power (BNEF, 278 series) | generation by fuel, load, capacity, day-ahead auctions (DE = LPXBHRBS), gas day-ahead hubs | 2014+ (prices 2000+) | `configs/sources/bloomberg_bnef.yaml` |
| Power outages | BSRCH `ASSET_OUTAGE:POWER_PLANT` FR/DE/NORDPOOL | rolling 1y; plan snapshots from 2026-10-13 | FR nuclear availability = 63 GW (ASSUMED) − unavailable (D-044) |
| LNG | LNGG*/AHOY* aggregates (2017+); Spark (freight, netbacks, slots); per-country imports (15 BIKEYs, 13,019 cargoes, `configs/sources/lng_bsrch.yaml`); fleet snapshots `COMDTY:SHIP` | snapshots from 2026-10-20 | ES/FR capped at 2,000 rows; AHOY one day earlier than port arrival (D-051) |
| Weather | Bloomberg WSI: daily through BSRCH `COMDTY:WEATHER` from Python (D-077, identical to the earlier BQL-through-Excel route, D-042): ECMWF/GFS forecasts, every run 2025-01-01+, leads 0–14d; 8 countries + 4 regions; actuals 2011+; normals | forecasts only 2025+ | no Excel needed any more |
| Gas/LNG outages | user's Bloomberg sheet in `data/raw/extracts/outages/`, snapshot loader (D-046) | from 2026-10-20 | user updates it manually |
| Energy forecasts (EFOR) | BSRCH `COMDTY:MODEL`: wind 19 countries, solar 11, load DE/FR/GB, gas ResCom demand 9, hydro balance 9; ECMWF/GFS, deterministic + ensemble mean | vintages from 2026-10-12 (served ~9.5 days back) | D-057; publication lags ASSUMED; NO wind/hydro LATEST-only, not used |

## Known negatives and caveats
- Implied Norwegian outages from flow shortfalls FAILED validation (D-047); not used.
- H4 relies on flow surprises plus outage-sheet snapshots going forward.
- The BQL weather vintage history is under 2 heating seasons, so H2 will be preliminary.
- Clark–West over-rejects with ridge; HLN-DM is the only gate (D-020, D-032).
- Criterion 1 needs at least 4 folds; pass/fail must also hold on the executable label r(t+1, t+1+h)
  (amendments A1/A2).

## Next steps (in order)
1. **Commit:** DONE (2026-10-20/21, not pushed). Data stays ignored.
2. **Schedule** `scripts/run_daily_snapshot.bat` (wraps the .py, logs to `data/live/logs/`; exits 2 with a clear message if the Terminal is not logged in, D-053): outages, BQL weather (needs Excel) and the LNG fleet.
   SCHEDULED 2026-10-20 as the Claude Code scheduled task `ttf-daily-snapshot` (daily 18:00 local, app must be open; Auto mode). The Windows Task Scheduler alternative is in `docs/bloomberg_discovery.md` §8.
3. **Feature wiring: DONE for flows, cross-commodity, LNG imports and power (D-054..D-056, merged 2026-10-21, families
   enabled).** Columns and signs pre-registered in `docs/feature_signs.md` Amendment 1. Still open: BQL weather revisions (H2) and
   the EFOR series (D-057) are not in any feature yet; the runners pick families from `configs/pipeline.yaml` `evaluation.feature_families` (now `[price, curve, calendar, storage]`, the H1 set), so the real runner must list the new families explicitly per hypothesis. Known empty
   columns: DE wind/solar forecast anomalies (Bloomberg TSO stamps D 08:00), FR nuclear anomaly (one-year history), every outage-plan
   and Norwegian-outage column (history from mid-October 2026). Open data checks: LNG imports `vs_normal` medians strongly positive;
   `lng.eu.sendout_gwhd` 2026-10-04 bad print (holdout); zero placeholders in TSO wind/solar; widening the gen quality rule.
4. **General real runner: DONE** (`configs/hypotheses.yaml`, `cli real-run <name>`, D-058). H3: DONE, negative (D-059).
   H5 (T8): DONE, negative (D-061); T9 deferred (needs a logistic model). H6: DONE, rejected (D-063). Next: H2 (weather revisions, preliminary; needs the BQL weather features wired).
   Same harness, holdout locked. Open from H3: the A5 power estimate for criterion 3; an H1 rerun under the target-hub fix.
5. **Housekeeping:** lockfile, code version in manifests, ruff/mypy.

## Open user inputs
- Bloomberg BQL API entitlement (requested by the user).
- Split BIKEYs for ES/FR imports (2,000-row cap).
- A Norwegian technical/nominated capacity field (would let realised outages be reconstructed).
- German load and national solar forecasts; TTF implied vol before 2025-10.
- Confirm: costs, plant efficiencies (gas 45% GCV, coal 38% NCV), FR nuclear capacity 63 GW.

## Working conventions
- **Models:** the orchestrator runs on Opus; subagents and side sessions run on Haiku (memory
  `agents-run-on-haiku`).
- **Linked sessions:** "Bloomberg pull and EU fundamentals discovery"
  (local_a7d08f17-2696-459e-a6b9-d5851a7ca0c4) owns the Bloomberg configs and pulls.
- **Live vendor calls:** only with explicit user authorisation, via a temporary authorised config copy.
  Never set `live_calls_authorised` in the committed configs.
