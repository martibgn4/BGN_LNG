# Pre-registered expected signs (spec §8 criterion 6)

Fixed on 2026-10-17, **before any real-data run**. These signs come from the gas-fundamentals review,
reconciled with the LNG and weather-power agents' reports. A real-data model whose main fundamental
effects contradict this table fails criterion 6 unless the contradiction is explained physically and
logged in `modelling_log.md` *before* the result is used. Do not edit this table after seeing results:
add a dated amendment below instead.

Columns:
- **Return** is the sign on the prompt TTF excess return (T3/T5).
- **M1–M2** is the sign on the front-minus-second-month spread (T7a); + means backwardation widening.
- **Signs apply to the surprise or update at the origin.** A known level should already be priced
  (expected ≈ 0).

| Feature | Return | M1–M2 | Mechanism | Notes |
|---|---|---|---|---|
| `storage__deviation_pct_pts`, `_z`, `_twh` | − | − | more gas than normal loosens prompt | expected largely priced; loads on curve spreads more than on returns |
| `storage__injection_vs_normal_gwhd` | − | − | flow surprise vs seasonal normal | **main incremental candidate** for H1 |
| `storage__days_of_cover` | − | − | buffer | nonlinear below ~30 days |
| `storage__policy_gap_pct_pts`, `_required_injection_gwhd` | + | − in summer | mandated injection demand | required injection must be capped or logged near the deadline |
| `storage__prob_eos_below_*` | + | + | shortage tail risk | seasonal NaN by design; never impute 0 |
| `storage__proj_eos_dev_vs_normal_pct_pts` | − | − | projected end-of-season looseness | H1 "vs projected path" variable |
| `flows__no_unavailable_next7d_gwhd` | + | + | announced loss of Norwegian supply | unplanned part is the signal (H4); no source yet |
| `flows__lng_sendout_gwhd` (surprise) | − | − | regas supply | endogenous: high TTF attracts cargoes, so the raw level can show + via momentum |
| `weather__hdd_rev_*` | + | + (winter) | colder revision means unpriced demand | the H2 news variable; heating season only |
| `weather__hdd_fc_*`, `_fc_anom_*` | ≈0 | ≈0 | levels are priced | controls only |
| `weather__hdd_ens_spread_*` | none | none | predicts volatility (T8) | flag any directional coefficient |
| `weather__obs_hdd_anom_*` | ≈0 / + | + | already in storage | collinear with storage deviation |
| `power__de_wind_fc_anom_gw` | − | − | less gas burn | |
| `power__de_residual_load_rev_gw` | + | + | more gas burn | revision is the signal |
| `power__fr_nuclear_avail_anom_gw`, `_rev_gw` | − | − | nuclear shortfall raises gas burn | |
| `power__hydro_reservoir_anom_pct_*` | − | weak | thermal call | slow-moving, likely priced |
| `lng__arb_nea_minus_nwe_usd_mmbtu` (+ `_chg7d`) | + | + | Asia pulls flexible cargoes | grade A (Spark) |
| `lng__slots_m1_available` (+ `_chg20d`) | − | − | regas room means weak EU pull | grade A |
| `lng__arrivals_eu_*_chg7d` | − | − | more expected supply | **grade C** until vintaged vessel data exists |
| `lng__arrivals_nwe_cargoes_14d_err` | − | − | supply surprise | needs PIT source |
| `lng__diversions_eu_away_14d` | + | + | cargoes leave Europe | grade C |

**Columns with no defensible sign.** The model may use them, but they cannot support an economic
claim:
- `lng__onwater*_volume_t`: incoming supply vs contango floating storage.
- `lng__transits_*`: low information.
- `flows__no_utilisation_pct`: demand pull vs no spare capacity.
- `lng__destination_undeclared_share`: a volatility input.

**Price-derived, not fundamental.** These columns contain the TTF price itself, so they count as price
information in the criterion-3 twin (H0):
- `power__clean_spark_eur_mwh`, `power__clean_dark_eur_mwh`, `power__spark_minus_dark_eur_mwh`
- `power__switch_gas_price_eur_mwh`, `power__gas_minus_switch_eur_mwh`
- every `cross_commodity__*` spread against TTF

**Excluded from models.** Calendar or deterministic transforms:
- `storage__normal_*`
- `storage__proj_eos_{cold,mild,low_lng,high_outage}_pct`

## Amendments

### Amendment 1 · 2026-10-21 · new columns from the real-data wiring (orchestrator), before any real-data run on them

Fixed before the wiring code exists and before any result on these columns. Column names are binding: a
column that cannot be built is left out and reported, never renamed or re-signed. Signs follow the same
conventions as the table above (surprise/update at the origin; levels ≈ 0).

**Cross-commodity and LNG (D-054)**

| Feature | Return | M1–M2 | Mechanism | Notes |
|---|---|---|---|---|
| `cross_commodity__jkm_minus_ttf_usd_mmbtu` (+ `_chg5d`) | + | + | Asia premium pulls flexible cargoes away | price-derived (H0 twin); stands in for the Spark arb, which is not in the store |
| `cross_commodity__ttf_minus_hh_netback_usd_mmbtu` (+ `_chg5d`) | − | − | TTF rich to the US netback attracts US cargoes | price-derived; netback constants are [CONFIRM] |
| `cross_commodity__brent_*` | none | none | oil indexation is weak and lagged | no defensible sign |
| `cross_commodity__basis_<hub>_eur_mwh` (+ `_chg5d`), hub ∈ NBP, THE, PEG, PSV, PVB, VTP; hub minus TTF | none | none | relative value between hubs | price-derived; PNX hubs pass the liquidity filter below first |
| `lng__imports_nwe_mcm_7d_vs_normal`, `lng__imports_eu_mcm_28d_vs_normal` | − | − | delivered LNG above the seasonal normal loosens supply | grade B; normal from prior gas years only; NaN before the ES/FR truncation dates where they are in the region |
| `lng__imports_nwe_mcm_7d_surprise` (last 7 d minus the mean of the 28 d before) | − | − | supply surprise | grade B |
| `lng__imports_nwe_cargoes_7d` | ≈0 | ≈0 | level, mostly priced | control |
| `lng__freight_blng*_chg5d` | none | none | freight moves the arb both ways | no defensible sign |

**PNX liquidity filter (fixed rule, D-054):** a PEG, PSV, PVB or VTP monthly settle is NaN when it is below
0.5 EUR/MWh, or equal to the previous session's settle for 5 or more consecutive sessions (each of those
sessions). Not tuned afterwards.

**Flows and balance (D-055)**

| Feature | Return | M1–M2 | Mechanism | Notes |
|---|---|---|---|---|
| `flows__no_flow_chg_{1,5}d_gwhd` | − | − | more Norwegian supply loosens the prompt | existing builder column; mapped to the measured exit flow |
| `flows__supply_surprise_gwhd`, `flows__supply_cum_dev_30d_twh` | − | − | supply above recent/normal | existing columns; supply = Norway exit + LNG send-out |
| `flows__ru_to_eu_mcmd_chg5d` | − | − | Russian pipeline supply change | grade B; near zero after 2022 |
| `flows__nl_production_chg5d_mcmd` | − | − | domestic supply change | grade B |
| `flows__demand_fr_total_vs_normal_gwhd`, `flows__demand_be_total_vs_normal_mcmd` | + | + | demand above the seasonal normal tightens | grade B; normal from prior gas years only |
| `flows__no_unavailable_next7d_gwhd` | + | + | announced Norwegian loss | from the outage-sheet forecast (planned + unplanned); exists only from 2026-10-20, so NaN in every backtest |

**Power (D-056)**

| Feature | Return | M1–M2 | Mechanism | Notes |
|---|---|---|---|---|
| `power__gas_burn_vs_normal_gwhd` (DE, FR, IT, ES, GB, NL gas-fired generation / burn) | + | + | more gas burn tightens | grade B; normal from prior years |
| `power__de_wind_fc_anom_gw`, `power__de_solar_fc_anom_gw` | − | − | renewables displace gas | from the TSO forecasts in the store |
| `power__de_residual_load_obs_anom_gw` (load actual minus wind and solar actual, vs normal) | + | + | more thermal call | observed, not a forecast; grade B |
| `power__fr_nuclear_avail_anom_gw` | − | − | as the table above | outage history is one rolling year only |
| `power__de_gas_unavail_next7d_gw` | − | − | gas plant outages cut gas burn | BSRCH plan; exists from 2026-10-13 only |
| `power__de_coal_lignite_unavail_next7d_gw` | + | + | coal/lignite outages shift burn to gas | as above |
| `power__hydro_reservoir_anom_pct_fr` | − | weak | as the table above | |
| `power__de_da_*`, spark/dark/switch columns | — | — | price-derived (H0 twin) | as listed above |

**Unchanged:** `power__de_residual_load_rev_gw` stays NaN until a national German load forecast exists (open
user input); it is not proxied by one TSO's forecast.
