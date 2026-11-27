# German power stack on real data: report

As of **17 Nov 2026** (last complete EEX/ICE settlement day). Data sources and tickers are in
`data/SOURCES.md`; the data inventory is in `data/INVENTORY.md`. All figures are in `figures/`.

**Bottom line (version 2, 18 Nov 2026).**
- The current model is **v2_gas**. Version 1 over-dispatched lignite (+2-3 GW) and hard coal
  (+1-2 GW) every quarter, because REMIT understated the summer outage season. Lignite and coal
  availability is now estimated from hours when those plants were clearly in the money.
  - The 2026 out-of-sample bias halves, from −14.8 to **−8.1 EUR/MWh** (MAE 28.3 → **26.7**).
  - Training (2024-25) is slightly worse: MAE 21.3 → 22.7. Version 1's parameters had been
    compensating for the wrong availability.
- **The neighbour block is built** (version v2_nb): Germany's import curve is anchored on a forward
  index of 11 neighbouring zones.
  - It fits 2024-25 best (MAE 19.5) but is **worse out of sample** (2026 bias −17.3).
  - The neighbour forwards it relies on under-forecast 2026 themselves: the index stood ~9 EUR/MWh
    below outturn on average, and 20-25 below in several 2026 months.
  - So it is kept as a **relative-value lens** ("German fair value given neighbours' forwards"), not
    as the forecasting model.
- **My earlier claim was wrong**: I said "the 2026 miss is mostly neighbour coupling".
  - That came from a diagnostic using *same-day* neighbour prices, which leak Germany's own outcome.
  - With a monthly anchor, even from *realised* prices, the 2026 bias stays −11 to −16.
  - The bigger cause was the lignite/coal availability above.
- **Cal-27 base**: EEX 145.46 against model fair value **118.4** (v2_gas, weather p10-p90
  110.5-127.4), a gap of **+27**.
  - The neighbour index for Cal-27 is ~130, or ~142 if the Nordic system price is excluded as a proxy
    for NO2/SE4.
  - The **whole region's forwards** sit well above what German fundamentals give at today's fuel
    forwards. It is not a German-specific premium.
  - The Cal+1 gap has been positive on every date for a year. A year ago the model said 77 for
    Cal-26 (v1: 74), EEX said 90, and outturn so far is 121: the market was closer than the model.
- **FR-DE Q1-27** (Task E): each extra GW of French nuclear unavailable narrows the FR−DE spread by
  ~1.0 EUR/MWh (s.e. 0.8, from one year of REMIT data). Almost all of it lands on the French price;
  Germany moves < 0.1 EUR/MWh per GW. EEX spread today: −17.2.
- Version 1 results are kept in `data/derived/v1/` and `figures/v1/`.

Decisions you made on 2026-11-18:
1. Daily flows are acceptable (no ENTSO-E token).
2. SMARD is the source for neighbour hourly prices.
3. SMARD is the main DE-LU hourly series, with Bloomberg as cross-check. On 26 Jun 2024 (EPEX
   decoupling) SMARD is used.
4. Monthly solar capacity is extrapolated at the observed pace.
5. Weather/temperature is skipped for now.

---

## Step 4: data checks

- **Time**: everything is stored in UTC. DST days have 23/25 hours and 92/100 quarter-hours in SMARD.
  - Bloomberg 29 Mar 2026 is missing 2 hours.
  - Bloomberg has only 1 of the 4 repeated autumn quarter-hours.
  - Tested in `tests/test_units_dst.py` (13 tests pass).
- **Bloomberg dating trap**: EPEX hourly and 15-minute tickers are dated by auction day (D-1). After the
  shift, 99.9% of hours equal SMARD. The one exception is 26 Jun 2024, where EPEX's decoupled auction
  ran up to +2,218 EUR/MWh above SMARD.
- **Units**:
  - Power and gas in EUR/MWh; EUA in EUR/t.
  - API2 converted at 6.978 MWh/t (6,000 kcal/kg NAR) with the same-day EUR Curncy.
  - Gasoil (oil peakers) converted at 11.86 MWh/t LHV.
  - **TTF is HHV, and plant efficiencies are LHV**: gas cost per MWh_LHV = TTF / 0.9.
  - Emission factors are per MWh of fuel (LHV).
- **Published averages reproduced (SMARD)**:

  | Year | Mean DE-LU (EUR/MWh) | Negative hours | Published |
  | --- | --- | --- | --- |
  | 2023 | 95.18 | 301 | |
  | 2024 | 78.51 | 457 | |
  | 2025 | **89.32** | **573** | 89.3 / 573 |
  | 2026 YTD | 121.04 | 462 | |

- **Balance**: generation by type − Bloomberg net exports vs SMARD grid load. SMARD grid load excludes
  pumped-storage pumping.

  | Year | Gap (TWh) | Share of load |
  | --- | --- | --- |
  | 2023 | +2.8 | +0.6% |
  | 2024 | −2.4 | −0.5% |
  | 2025 | −11.1 | −2.4% |
  | 2026 YTD | −7.6 | −1.8% |

  Single days reach −11.9 GW, for example 28 Aug 2025. SMARD looks internally consistent that day
  (solar matches its forecast). The daily Bloomberg flow aggregate swings by GWs, so the gap is most
  likely in the daily flows. It can only be resolved with ENTSO-E hourly flows.

## Task A: real fleet and stack

**A1. Fleet** (`src/fleet.py`, Bundesnetzagentur Kraftwerksliste, data as of 5 Nov 2026):
- Rules:
  - A unit is in the market if its status is "InBetrieb", or if it closed later than the year in question.
  - Netzreserve, Kapazitätsreserve, "besonderes netztechnisches Betriebsmittel" and the KVBG stand-by
    are excluded.
  - Exception: reserve coal, lignite and oil units count as in the market until 31 Mar 2024
    (Ersatzkraftwerkebereithaltungsgesetz market return). Without it, Q1-24 hard-coal output (11.4 GW
    peak) would exceed the fleet.
- In the market today: 50.2 GW.

  | Technology | GW | Efficiency LHV (min-mean-max) |
  | --- | --- | --- |
  | Lignite | 14.2 | 0.31-0.38-0.43 |
  | Hard coal | 7.6 | 0.33-0.41-0.46 |
  | CCGT | 10.6 | 0.42-0.54-0.60 |
  | Gas CHP turbines (GT with heat-recovery boiler) | 6.6 | 0.30-0.35-0.39 |
  | Gas steam | 6.4 | 0.32-0.37-0.40 |
  | Gas engines | 2.1 | 0.38-0.41-0.43 |
  | OCGT | 0.8 | 0.28-0.31-0.40 |
  | Oil | 1.8 | 0.28-0.35-0.38 |

- Out of the market: 7.4 GW of hard coal in reserve.
- Jan 2024 fleet: 60.6 GW (including the EKBG units).
- Cal-27 fleet:
  - Adds Bundesnetzagentur expected additions: gas +1.8 GW (modelled as new CCGT), batteries +2.6 GW.
  - Removes expected closures of units operating today, other than KVBG. KVBG closures start in 2028.
  - Hard coal falls to 6.2 GW.

**A2. Efficiencies, emissions, VOM** (assumptions):
- Efficiency rises linearly with commissioning year within each technology, clipped to a range.
  Ranges follow typical German fleet values (DIW Data Documentation 68; OPSD efficiency estimates).
  Mapping in `fleet.TECH`.
- Emission factors in tCO2 per MWh of fuel (UBA Climate Change 29/2022): gas 0.202, hard coal 0.338,
  lignite 0.400, light oil 0.267.
- VOM in EUR/MWh_el:

  | Technology | VOM |
  | --- | --- |
  | Lignite | 3.5 |
  | Hard coal | 3.5 |
  | CCGT | 2.5 |
  | Gas CHP turbine | 3.5 |
  | Gas steam | 3.0 |
  | OCGT | 4.0 |
  | Gas engine | 6.0 |
  | Oil | 5.0 |

- Fuel adders: gas plant-gate +2 EUR/MWh (HHV), coal transport +1 EUR/MWh_th, lignite 3 EUR/MWh_th.

**A3. Availability.**
- Bloomberg REMIT outages (BSRCH) **include reserve units**. In summer 2026, coal outages (3.8 GW) plus
  actual peak output (5.6 GW) exceed the 7.6 GW market fleet. So REMIT cannot be subtracted from the
  market fleet directly.
- REMIT also only exists from 18 Nov 2025.
- The factor used is level × shape:
  - **Level**: peak hourly output in 2024-25 / fleet capacity. Peak months are when the fleet is needed.
  - **Seasonal shape**: REMIT unavailability (actual and planned) normalised by market + reserve capacity.
- Version 1 result: lignite 0.89-0.95; hard coal 0.84-0.95; gas 0.65-0.74 (the gas level includes
  industrial units that do not feed the grid); oil 0.9 (assumed).
- Taking availability straight from observed peak generation by month (my very first attempt) was
  wrong. It confuses "not needed" with "not available" and put gas at 36% available in July.
- **Version 2 (current) for lignite and hard coal**:
  - Availability by calendar month = 90th percentile of hourly output in the hours when price ≥ the
    fleet-average SRMC + 25 EUR/MWh (the plants should be running), / fleet capacity.
  - Estimated on 2024-25 only; months with fewer than 20 such hours keep the version 1 value.
  - Result:

    | Fuel | Summer (Apr-Sep) | Winter |
    | --- | --- | --- |
    | Lignite | 0.68-0.76 | 0.85-0.93 |
    | Hard coal | 0.41-0.78 | 0.68-0.95 |

  - Why: comparing model dispatch with SMARD generation, version 1 ran 2-3 GW too much lignite and
    1-2 GW too much coal in **every** quarter of 2025 and 2026.
  - Version 2 cuts that to +0.5-1.6 GW and +0.3-1.0 GW.
  - Some surplus remains by construction, because the data itself is 1-2 GW short of load (step 4).
  - Gas is unchanged.
- The error hid in 2024-25 because gas and lignite cost about the same, so whichever was marginal the
  price barely moved. In H2 2026, TTF at 60-87 opened a ~60 EUR/MWh step between lignite/coal
  (~100-115) and gas (~165-210), and the surplus lignite let the model clear on the cheap step.

**A4. Must-run.**
- Biomass, hydro, other renewables and other conventional come from actual hourly SMARD generation.
- Thermal must-run is estimated by month as the median output in hours with price < 0.6 × the cost of a
  50% CCGT (4,818 hours). Estimated MW:

  | Fuel | Summer | Winter |
  | --- | --- | --- |
  | Lignite | 3.3-4.3 | 4.2-5.8 |
  | Hard coal | 0.7-0.9 | 2.5-3.2 |
  | Gas (heat-led CHP) | 2.3-2.6 | 5.3-5.9 |

- Calibration scales gas CHP by κ: 1.3 in version 1 and **1.6 in version 2**. Both times κ landed at
  the top of the grid tried, which points to more gas inflexibility than the median suggests.
- Thermal must-run bids −50 EUR/MWh (assumption).

**A5. Renewables.**
- Backtest: actual hourly wind and solar.
- Forward runs: monthly capacity × weather-year load factors (`src/capacity.py`):
  - Capacity comes from SMARD's 1-January values, interpolated monthly.
  - From 2026, Bundesnetzagentur monthly net additions are added.
  - Beyond Oct 2026, capacity is extrapolated at the trailing-12-month pace (your decision 4).
  - Solar: 116 GW in Oct 2026, about 130 GW on average over 2027 (SMARD basis).
- Grid-fed load factors break after 2022:
  - Solar falls from 0.104 to 0.091 (self-consumption, negative-price curtailment).
  - Offshore falls from 0.40 to 0.33 (curtailment, wakes).
  - The 2015-22 weather years are rescaled to the 2023-25 level (assumption).
- **Non-curtailable solar is frozen in forward runs** (assumption, made after a failed first run):
  - Calibration puts 90% of solar as non-curtailable, at the bound.
  - Applying 90% to all future solar dumped so much output at the −500 floor that the model solar
    capture rate went to −0.75 at +40 GW.
  - New PV loses support at negative prices (EEG 2023 §51; Solarspitzengesetz, Feb 2025). So the
    non-curtailable stock is frozen at its 2024-25 average capacity (87.6 GW SMARD basis), and all
    solar beyond that bids like supported renewables.
  - In Cal-27 this means about 60-68% of solar output is non-curtailable, instead of 90%.

**A6. Imports/exports.**
- The toy's 72 EUR/MWh step is its first import tranche at 0.75 × ccgt_ref: at TTF 30 / EUA 85,
  ccgt_ref = 95.8, so 4 GW of imports enters at exactly 72. It is removed.
- It is replaced by one continuous net-import curve, NI(p) = 5,346 + 84 × (p − c_ref) MW, clipped to
  [−12.4, +13.9] GW:
  - c_ref is the cost of a 50% CCGT.
  - Fitted by OLS on 718 training days of daily Bloomberg net flows; R² 0.34.
- The empirical relation to the neighbour spread (daily) is steeper: +285 MW of German net imports
  per EUR/MWh of (DE − neighbour average).
- **Neighbour block (version v2_nb, `src/neighbours.py`)**:
  - The curve becomes NI(p) = ni0 + k × (p − N_m), where N_m is a forward neighbour index for the
    delivery month.
  - The index mirrors SMARD's "DE/LU neighbours" price: an equal-weight mean of 11 zones (checked to
    0.01 EUR/MWh).
  - Zones with Bloomberg forwards: FR (FAC/FAB/FAA), NL (DFP month), AT (UTD/UTE/UTI),
    CH (JUY/JUT/JUW), CZ (PCB, PXE), DK1 (RAR/RUE/RUL) and the EEX Nordic system price (JIY/JIT/JIW).
  - Proxies (stated): BE → mean(FR, NL); PL → CZ; DK2 → DK1; NO2 and SE4 → Nordic system price.
  - Each zone uses its month contract, else quarter, else year.
  - A ticker trap on the way: the DK1 month root RAR collides with an equity future ("AIR Russell 2k
    TR") in Mar/Jun/Sep/Dec. Contracts now also have to be power-sized (≥ 600 delivery hours).
  - Backtest: the index as settled the day **before** each delivery month (ex-ante).
  - Fair value: the index on the pricing date.
  - ni0 and k are calibrated on prices (fit: ni0 = 4,561 MW, k = 145 MW per EUR/MWh); daily flows only
    validate.
  - Ex-ante index vs realised neighbour average, 2024-26: correlation 0.96, MAE 12.3, **bias −9.2**
    (forwards below outturn).

**A7. Storage.**
- Pumped hydro:
  - 9.9 GW is listed, but the most it ever produced is 5.9 GW (99.5th percentile), so 5.9 GW is used.
  - Energy uses the brief's 40 GWh. SMARD cannot verify it: daily pumping reaches 66 GWh, which is
    several cycles, not reservoir size.
  - Round trip 0.75.
- Large batteries (≥10 MW, plant list): 1.3 GW (2024) → 2.0 GW (2025) → 3.4 GW (2026) → 6.0 GW (Cal-27).
  1.5 h duration and 0.88 round trip are assumed.
- Dispatch is a greedy daily arbitrage against pre-storage prices, then a re-clear.

## Task B: calibration and backtest

Calibrated on 2024-01-01 .. 2025-12-31 (every 2nd day, Nelder-Mead on hourly MAE, outer grid on κ).
Out of sample: 2026-01-01 .. 2026-11-16. All three versions use the same data and the same
train/test split.

| Version | 2024 MAE / bias | 2025 MAE / bias | **2026 YTD MAE / bias** (out of sample) | 2026 from May, bias | Negative hours 2025 (actual 573) |
| --- | --- | --- | --- | --- | --- |
| v1 (first report) | 21.7 / +1.6 | 20.9 / −0.1 | 28.3 / −14.8 | −22.1 | 94 |
| **v2_gas (current)**: availability fix | 23.5 / +4.3 | 21.8 / +2.4 | **26.7 / −8.1** | −12.1 | 155 |
| v2_nb: availability fix + neighbour anchor | 19.2 / −0.9 | 19.9 / −3.3 | 28.4 / −17.3 | −25.5 | 9 |

The ranking flips between training and test. The neighbour anchor fits history best and forecasts
worst: it borrows the neighbour forwards' own under-forecast of 2026. Model selection uses the
out-of-sample year, so v2_gas is the current model.

Free parameters in v2_gas (7; the import curve's 2 parameters are fitted on daily flows):

| Parameter | v2_gas | v2_nb | v1 | Note |
| --- | --- | --- | --- | --- |
| Share of solar that cannot be curtailed | 0.90 | 0.00 | 0.90 | at the bound in v2_gas and v1 |
| Share of wind that cannot be curtailed | 0.20 | 0.16 | 0.20 | |
| Bid of supported renewables | −0.85 | −0.92 | −0.84 EUR/MWh | |
| Share of merchant renewables (bid 0) | 0.19 | 0.22 | 0.19 | |
| Scarcity mark-up A / threshold m0 | 3,061 / 0.004 | 3,253 / 0.003 | 3,072 / 0.004 | mark-up effectively off in all three |
| CHP must-run scale κ | 1.6 | 1.0 | 1.3 | v2_gas at the top of grid {1.0, 1.3, 1.6} |
| Import curve ni0 / k | 5,346 / 84 (flows) | 4,561 / 145 (calibrated) | 5,346 / 84 | |

The renewable-bid parameters are **weakly identified**. In v2_nb, κ = 1.0, 1.3 and 1.6 give training
MAE 19.69, 19.75 and 19.78, with the non-curtailable solar share swinging from 0.0 to 0.85 to 0.9.
Do not read these parameters as estimates of market structure.

Errors by hour and residual load, v2_gas (`data/derived/backtest_metrics_*_v2_gas.csv`):
- **Evenings**: local 17:00-21:00 are under-priced by 12-27 EUR/MWh (v1: 16-35). The model has no
  ramping or start-up costs, and the mark-up calibrates to zero.
- **Midday**: 11:00-15:00 local are over-priced by 9-17 EUR/MWh. Real negative hours are deeper and more
  frequent.
- **Residual load > 50 GW**: MAE 70, bias −17 (v1: −35). 40-50 GW: bias +0.6 (v1: −7.5).
- **Residual load < −10 GW**: 33% negative hours in the model against 79% actual.
- **Zero prices**: the model still piles ~9% of hours at about 0 EUR/MWh (actual < 1%).

**What explains 2026, corrected.**
- My first diagnostic anchored the import curve on the *same-day* actual neighbour average. That cut
  the 2026 bias to −2.8, but same-day neighbour prices contain Germany's own outcome through coupling,
  so it was leakage, not an explanation.
- With a **monthly** neighbour anchor, even from *realised* prices, the 2026 bias stays at −11 to −16.
- The dispatch comparison found the real error: lignite and coal over-available in summer (Task A3).
  Fixing it removes about 7 EUR/MWh of the 2026 bias.
- The remaining −8 is concentrated in evenings, in Q4 2026 (coal still over-dispatched by 2 GW), and in
  months where neighbours were tight.

Figure 0 (`figures/0_model_vs_actual.png`): scatter and monthly means.

## Task C: the five figures on real data

1. `1_merit_order.png`, two real hours with that day's fuels and availability:
   - Sat 11 Apr 2026, 12:00: load 48 GW, wind+solar 61 GW; model −0.5, actual −40 EUR/MWh.
   - Wed 15 Jan 2025, 18:00: wind+solar 2 GW; model 239, actual 325 EUR/MWh (v1: 224).
   - The spring hour clears on renewable bids; the January evening clears on the last gas units plus
     imports. The missing 86 EUR/MWh is the scarcity the model does not capture.
2. `2_price_vs_residual_load.png`, 2025 actual hourly prices against residual load:
   - The model's median curve follows the actual median within ~5 EUR/MWh from 8 to 36 GW.
   - Above 36 GW the model *median* runs 10-26 EUR/MWh high, while its *mean* is low because it misses
     the spikes.
   - Below 0-4 GW the model sits at 0 while actual goes negative; 96% of the 573 negative hours had
     residual load < 5 GW.
3. `3_gas_carbon_sensitivity.png`: Cal-27 base under 11 weather years, v2_gas. The forward curve's
   monthly TTF shape is kept and the level shifted; coal is at today's API2 Cal-27.

   | TTF Cal-27 \ EUA | 70 | 90.68 (Dec-27 today) | 110 |
   | --- | --- | --- | --- |
   | 20 | 53.6 | 61.5 | 68.7 |
   | 30 | 63.8 | 72.4 | 80.4 |
   | 50 | 85.7 | 94.6 | 103.2 |
   | 70 | 110.9 | 120.1 | 128.8 |
   | 90 | 139.2 | 148.4 | 157.2 |

   - **dCal/dTTF**: 1.07-1.14 over TTF 20-50, and **1.34-1.36 over 60-80** (v1: 0.95-1.06 and 1.21).
     - The response is convex: at today's gas price, gas sets the price in more hours, and a 50% CCGT
       passes on 2.2 EUR/MWh_el per EUR/MWh of TTF (1/(0.9 × 0.5)).
     - Version 2 is steeper because less lignite and coal is available in summer, so gas is marginal
       more often.
   - **dCal/dEUA**: 0.42 per EUR/t at TTF 30, 0.45 at TTF 70.
   - **Fuel switching** at today's forwards (TTF Cal-27 68.7, API2 Cal-27 → 17.7 EUR/MWh_th incl.
     transport):
     - A 55% CCGT only beats 40% hard coal above EUA **204 EUR/t**, and beats 38% lignite above
       **195 EUR/t**.
     - At EUA 91, coal and lignite are firmly ahead of gas in the merit order.
   - This model needs **TTF ≈ 88** at EUA 91 to reach the EEX Cal-27 base (145.5).
4. `4_shape_and_capture.png`:
   - **15-minute shape**: the 15-minute market starts 1 Oct 2025, so there is no 15-minute summer
     2025. Winter Dec 25-Feb 26 and summer Jun-Aug 26 are used. Hourly 2025 numbers are in the toy
     table.
     - Summer 2026 weekday: 12:00 **51**, 02:00 **131**, 19:00 **190** EUR/MWh.
     - Winter weekday: 12:00 98, 02:00 78, 19:00 119.
   - **Actual capture rates** (mean of monthly rates):

     | Year | Solar | Wind |
     | --- | --- | --- |
     | 2023 | 0.83 | 0.86 |
     | 2024 | 0.73 | 0.84 |
     | 2025 | 0.66 | 0.89 |
     | 2026 YTD | 0.64 | 0.89 |

   - **Model Cal-27 solar capture rate** (v2_gas, 11 weather years):

     | Average 2027 solar (GW) | 110 | 130 (base case) | 150 | 170 | 190 |
     | --- | --- | --- | --- | --- | --- |
     | Capture rate | 0.65 | 0.52 | 0.41 | 0.34 | 0.28 |
     | Negative hours | 366 | 562 | 819 | 1,102 | 1,356 |

     These depend on the frozen non-curtailable stock (Task A5).
5. `5_weather_years.png`: Cal-27 monthly fair value across 11 weather years (2015-2025), with EEX
   month and quarter settlements.
   - Cal-27 base fair value (v2_gas): mean 118.4, p10-p90 **110.5-127.4**.
   - July: p10-p90 **89-118**.
   - Winter months are the most weather-sensitive (February p10-p90: 72-175).
   - EEX month settlements sit above the model median in all 12 months, and above p90 in 8. The
     exceptions are March, May, June and October.

## Task D: fair value vs market (as of 17 Nov 2026)

Fair value = mean of 11 weather-year runs on today's fleet and forwards. Peak = Mon-Fri 08:00-20:00
local. Gap = settlement − fair value. Files: `data/derived/v2_gas/`, `data/derived/v2_nb/`.

| Product | Load | EEX 17 Nov | **v2_gas FV** (p10-p90) | Gap | v2_nb FV | Gap | v2_nb ex-Nordic FV | v1 FV |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dec-26 (M+1) | base | 205.04 | **165.1** (110.6-201.3) | **+39.9** | 178.9 | +26.1 | 184.6 | 158.2 |
| Dec-26 (M+1) | peak | 249.12 | 214.5 (141.1-311.6) | +34.6 | 225.1 | +24.0 | 230.9 | 194.2 |
| Q1-27 (Q+1) | base | 190.47 | **144.0** (121.2-172.6) | **+46.5** | 149.6 | +40.9 | 154.6 | 143.2 |
| Q1-27 (Q+1) | peak | 215.02 | 162.8 (135.0-196.3) | +52.2 | 166.1 | +48.9 | 171.1 | 159.7 |
| Q2-27 (Q+2) | base | 120.52 | **105.9** (99.4-113.8) | **+14.7** | 84.5 | +36.0 | 88.5 | 96.9 |
| Q2-27 (Q+2) | peak | 99.82 | 80.0 (67.6-91.4) | +19.8 | 64.4 | +35.5 | 68.2 | 75.2 |
| Cal-27 | base | 145.46 | **118.4** (110.5-127.4) | **+27.1** | 109.3 | +36.1 | 115.3 | 112.8 |
| Cal-27 | peak | 152.92 | 116.0 (107.5-125.1) | +36.9 | 108.5 | +44.5 | 114.4 | 110.8 |

How to read it:
- **v2_gas** is the German-fundamentals value. Every settlement is above its weather p90 except
  Dec-26 peak.
- **v2_nb** is the German value *given neighbours' forwards*. The Cal-27 neighbour index is 130 (142
  without the Nordic system proxy for NO2/SE4), against German EEX at 145.5. Neighbours price Cal-27
  about as high as Germany (ex-Nordic), so the premium over German fundamentals is **regional, not
  German-specific**.
  - The neighbour model is *lower* in Q2-27, because the Nordic and French forwards are cheap in
    summer (Nordic system 43-65, FR 57-92).
- The gap pattern (largest in winter, smallest in Q2) matches the model's known weaknesses: missing
  evening and scarcity premium, winter tightness, and the residual 2026 under-pricing (−8 out of
  sample).
- The model's peak price is below its base in Q2 and Cal, because solar depresses the peak block. EEX
  prices peak above base in every product, another sign the evening premium is too low.
- Not a trade signal.

**Gap history**, last 12 months (`figures/6_gap_history.png`, `data/derived/v2_gas|v2_nb/forward_gap_history.csv`):
- The model was re-run every 14 days (27 dates) with the forward curves settled on that date, the
  fleet in place at delivery, and the trailing load level known then.
- Calibration (2024-25) and capacity data are today's, which is a look-ahead for dates before Jan 2026.
- The products roll: Cal+1 switches from Cal-26 to Cal-27 on 2026-01-13.

| Gap (settle − FV) | v2_gas mean | v2_gas min / max | v2_gas latest | v2_nb mean | v2_nb latest |
| --- | --- | --- | --- | --- | --- |
| Cal+1 base | 20.0 | 10.4 / 27.1 | 27.1 | 22.9 | 36.1 |
| Cal+1 peak | 26.9 | 10.5 / 37.6 | 36.9 | 29.3 | 44.5 |
| M+1 base | 13.6 | −8.6 / 40.0 | 39.9 | 17.1 | 26.1 |
| Q+1 base | 14.6 | −2.9 / 46.5 | 46.5 | 18.1 | 40.9 |
| Q+2 base | 14.9 | −0.6 / 35.7 | 14.7 | 19.3 | 36.0 |

- **Cal+1 base**: EEX above model fair value on every date in both versions. The v2_gas gap was
  ~10-13 in Nov-Dec 2025, ~18-23 in H1 2026, and 22-27 since July.
- **Front products swing both ways**: in spring 2026 the M+1 and Q+1 base gaps went negative (to
  −8.6): the market priced late spring 2026 below the model's fundamentals at the time.
- **Ex-post check**: on 18 Nov 2025 the model valued Cal-26 base at 76.9 (v1: 74.4) and EEX settled
  90.4. 2026 so far has averaged **121.0** (SMARD, to 18 Nov). Both were too low, and the market was
  much closer.
- A persistent positive Cal+1 gap measures what the model leaves out. It is not mispricing.

**Day-on-day attribution**, fair value 16 Nov → 17 Nov 2026:
- Method: Shapley, a symmetric average over all orderings of the input groups that changed.
- Input changes:
  - Fuels: TTF +0.61 EUR/MWh on average along the Dec-26..Dec-27 curve; API2 coal +0.10 EUR/MWh_th;
    gasoil −2.6 EUR/MWh_th.
  - Carbon: EUA +0.05 EUR/t.
  - Outages: REMIT plan as of 16 vs 17 Nov (Bloomberg BSRCH vintages). It did not change for these
    months.
  - Demand: trailing-12-month load, rolled one day.
  - Neighbours: v2_nb only; the neighbour forward index.
  - Weather/renewables: unchanged between the dates, so 0 by construction.

| Product | Model | Fuels | Carbon | Outages | Demand | Neighbours | Model change | EEX change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dec-26 base | v2_gas | +0.97 | +0.03 | 0.00 | −0.04 | – | **+0.96** | +0.34 |
| | v2_nb | +0.30 | +0.02 | 0.00 | −0.05 | +0.43 | **+0.71** | |
| Q1-27 base | v2_gas | +1.10 | +0.02 | 0.00 | −0.03 | – | **+1.09** | +3.41 |
| | v2_nb | +0.32 | +0.01 | 0.00 | −0.03 | +1.05 | **+1.35** | |
| Q2-27 base | v2_gas | +1.06 | +0.02 | 0.00 | −0.03 | – | **+1.05** | +1.36 |
| | v2_nb | +0.15 | +0.02 | 0.00 | −0.02 | +0.61 | **+0.75** | |
| Cal-27 base | v2_gas | +0.82 | +0.02 | 0.00 | −0.03 | – | **+0.81** | +1.65 |
| | v2_nb | +0.18 | +0.01 | 0.00 | −0.02 | +0.55 | **+0.73** | |
| Cal-27 peak | v2_gas | +0.77 | +0.02 | 0.00 | −0.03 | – | **+0.75** | +0.77 |

- In the fundamentals model, fuels explain the whole move.
- In the neighbour model, most of the move arrives through the neighbour forwards. Neighbour forwards
  themselves react to the same gas move, so "fuels" and "neighbours" overlap in v2_nb.
- Neither model explains EEX Q1-27's +3.4: most of that day's market move was not fuel-driven.

## Task E (stretch): FR-DE Q+1 spread vs French nuclear availability

`scripts/run_fr_de.py`, `figures/7_fr_de_nuclear_scenarios.png`, `data/derived/v2_nb/fr_de_q1_*.csv`.

**Method: a two-zone "lite".** France is not modelled as a stack: it would need French load,
renewables, hydro and the nuclear fleet.
1. **Spread sensitivity.** OLS of the daily FR − DE spread on French nuclear *unavailability*, with
   year-month fixed effects. Data: Bloomberg REMIT (BSRCH `LOCATION=FR`, "Nuclear"), 19 Nov 2025 -
   16 Nov 2026, 360 days.
   - Result: **+1.05 EUR/MWh per GW unavailable, robust s.e. 0.78**.
   - Nuclear *output* (RTE, 2023-26) gives the wrong sign within months, because French nuclear
     modulates down when prices are low. So outages, not output, are the shock. One year of history
     makes this imprecise.
2. **Germany's response.** The French price change moves the neighbour index by 1.5/11 of the change
   (France plus half of the Belgian proxy). That shifts Germany's import curve in the neighbour-anchored
   model, and the German change and spread change are solved jointly (fixed point).
3. **Scenarios.** Relative to the REMIT plan as of 18 Nov 2026: **7.1 GW unavailable on average in
   Q1-27**. For comparison, Q1-26 turned out at 11.3 GW.

| Scenario | French nuclear out (GW) | FR − DE Q1-27 (EUR/MWh) | ±1 s.e. | Germany Δ | France Δ |
| --- | --- | --- | --- | --- | --- |
| Plan −2 GW | 5.1 | −19.3 | −20.9 to −17.8 | −0.15 | −2.2 |
| **REMIT plan (EEX today)** | **7.1** | **−17.2** | | 0 | 0 |
| Plan +4 GW (like Q1-26 vs its plan) | 11.1 | −13.0 | −16.1 to −9.9 | +0.30 | +4.5 |
| Plan +8 GW | 15.1 | −8.9 | −15.1 to −2.6 | +0.59 | +9.0 |

How to read it:
- EEX prices France 17 EUR/MWh under Germany for Q1-27 (FR 173.25, DE 190.47). The spread only
  reaches zero with roughly 17-24 GW of French nuclear out: 24 at the point estimate, 17 at +1 s.e.
- A French shock barely reaches Germany in this model: +0.07 EUR/MWh per GW, against the direct REMIT
  estimate of +0.4 per GW (s.e. 1.4).
- If French nuclear disappoints the way Q1-26 did, the spread narrows by about 4 EUR/MWh.

**Weekly balance and week-ahead value: not done.** It needs the latest wind, solar and load forecasts
for next week. SMARD only publishes the day-ahead forecast, and weather is skipped (decision 5).

## Toy numbers vs real numbers

Model values are v2_gas (the current model); version 1 values are in brackets where they differ.

| Quantity | Toy value | Real value | Note |
| --- | --- | --- | --- |
| Cal base at TTF 30, EUA 85 | ~81-83 | **70.0** (v1 69.5) | Cal-27 model; EUA 85 interpolated between 70 and 90.68; coal at today's forward |
| dCal base / dTTF at EUA 85 | ~0.97 | **~1.1** (TTF 20-50); **1.35** (TTF 60-80) (v1 0.98 / 1.21) | convex: steeper at today's gas price |
| dCal base / dEUA | ~0.5 per EUR/t | **0.42** (TTF 30), **0.45** (TTF 70) | |
| Coal-gas switch (55% CCGT vs 40% coal) | ~61 EUR/t at TTF 30, coal 11 | **76 EUR/t** at the same inputs; **204 EUR/t** at today's TTF 68.7 / coal 17.7 | the toy put HHV gas into an LHV efficiency; ÷0.9 raises the switch |
| Gas-lignite switch | ~90 EUR/t | **81 EUR/t** at TTF 30; **195 EUR/t** today | lignite EF 0.40, coal EF 0.338 (UBA) |
| Solar capture rate at ~118 GW | 0.60 | model **0.60** (interpolated, Cal-27, SMARD capacity basis); actual 2025 **0.66**, 2026 YTD **0.64** at 87-116 GW | |
| Capture at +40 GW solar (~158 GW) | ~0.41 | model **0.38** | depends on the frozen non-curtailable stock |
| Negative hours per year | 150-230 | actual **301 / 457 / 573** (2023 / 24 / 25), 2026 YTD 462; backtest model 230 / 155 (2024 / 25); Cal-27 model 562 | the model still gets too few in backtest |
| Summer weekday price, 12:00 vs night | ~27 vs ~93 | 2025: **32** at 12:00 vs **87** at 00:00-06:00 (153 at 20:00); 2026 (15-min): 51 vs 131 at 02:00 (190 at 19:00) | |
| Cal p10-p90 across weather years | 80-84 | **110.5-127.4** (Cal-27, 11 years) | 4x wider than the toy |
| July monthly p10-p90 | 59-75 | **89-118** | |

## Where the real data contradict the toy design, and what changed

1. **Imports**: the discrete import and export steps created the 72 EUR/MWh step. They are replaced by
   a continuous curve fitted on data. A version anchored on neighbour forwards is built too (v2_nb). It
   fits history better and forecasts 2026 worse, because neighbour forwards also under-forecast 2026.
2. **Too few spikes**: evening hours are under-priced by 12-27 EUR/MWh, and hours above 50 GW of
   residual load by 17 on average (v1: 16-35 and 35). The toy's scarcity mark-up calibrates to zero on real data. Missing pieces are
   start-up costs, ramping and minimum-down times.
3. **Negative prices**: the toy's fixed −25 / −15 / 0 renewable bids give too few and too shallow
   negative hours. Real 2025 had 573 negative hours; the calibrated model gets 155 (v1: 94) and stacks
   ~9% of hours at 0.
4. **Must-run**: the toy's flat 7.5 GW plus a 3-5.5 GW CHP band understates thermal inflexibility.
   Lignite, coal and gas together run 6-15 GW even when prices are below gas cost.
5. **Availability**: REMIT on Bloomberg includes reserve units, and its history only starts in Nov 2025.
   Observed peak output by month confuses economics with availability. A REMIT seasonal shape
   understated the lignite/coal summer outage season by 20-40 percentage points. This was the largest
   single error in version 1, and it was invisible while gas and lignite cost the same.
6. **Fleet**: 7.4 GW of hard coal sits in reserve today and was in the market until Mar 2024 (EKBG).
   Gas is 26.6 GW across five technologies, of which only 10.6 GW are CCGTs.
7. **Storage**: pumped hydro delivers 5.9 GW, not the listed 9.9. Batteries quadruple between 2024 and
   Cal-27.
8. **Weather years**: grid-fed solar and offshore load factors break after 2022, so old weather years
   need rescaling.
9. **Data**: Bloomberg dates EPEX hourly prices by auction day. Bloomberg's first "German Base Power"
   hits are ICE Endex contracts, not EEX.

## Next steps (in order of value)

1. **Evening and scarcity block**: start-up costs, or a ramp premium as a function of the net-load
   ramp. Evenings are the largest remaining error (−12 to −27 EUR/MWh).
2. **Renewable bid curve**: a distribution of negative bids, not one level. The model still makes
   only a quarter to a half of the actual negative hours and parks ~9% of hours at 0.
3. **Nordic area prices for NO2/SE4**: Nasdaq/EEX EPADs, replacing the Nordic system proxy. It moves
   the Cal-27 neighbour index by ~12 EUR/MWh (130 → 142).
4. **ENTSO-E token**: hourly flows (A11), outage history (A80), installed capacity (A68). This would fix
   the daily-flow balance gaps and give more than one year of REMIT for the French nuclear slope.
5. **A real French stack** (load, nuclear, hydro, renewables) to replace the two-zone lite in Task E.
6. **Temperature-driven demand**: needs a weather source (skipped by decision 5).
