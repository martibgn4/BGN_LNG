# BGN_LNG

The BGN LNG desk's toolbox: the morning mails, deal pricing, risk, and the
research behind them.

It is one repo with 19 projects in it. They share a Python
environment, a Bloomberg Terminal and the Spark and Platts logins, but each one
answers its own question and can be run alone. This page says what each project
is for, how it works and where it stands, **from the most recent work to the
oldest**. Each project's own README has the full method.

```mermaid
flowchart LR
    subgraph IN[Market data]
        BBG[Bloomberg]
        SPK[Spark]
        PLA[Platts]
        JKM[JKM settlement master]
    end
    subgraph DESK[Desk tools]
        MAIL[Daily mails<br/>Data/lng_report]
        BRIEF[Morning brief<br/>ttf_forecaster]
        EGY[Egypt queue monitor<br/>Data/lng_report]
        TANK[Oil tanker tracker<br/>OilTankerTracker]
        BSP[Brent spread workbook<br/>BrentSpreadModel]
        FOB[FOB refresh and deals<br/>LNGDesk]
        OPT[Option pricers<br/>DeliveryOptionModel, Pricers,<br/>VenezuelaOptionality]
        VAR[VaR<br/>VaR_Engine_BGN]
    end
    subgraph RES[Research]
        FCST[Forecast tests<br/>TTF, NWE basis, freight,<br/>weather, intraday]
        FUND[Fundamentals<br/>gas balance, power stack]
        OIL[Oil freight and crude tests<br/>OilRouteModel]
    end
    IN --> DESK
    IN --> RES
    FUND -- German power stack --> BRIEF
    TANK -. once it has a year of data .-> OIL
```

## At a glance

| Last worked on | Project | What it does | Where it stands |
|---|---|---|---|
| Dec 2026 | [1. Daily desk mails](#1-daily-desk-mails) | Settlements, oil products and chart report by email | In use |
| Dec 2026 | [2. Oil tanker tracker](#2-oil-tanker-tracker) | Where every oil tanker is, and what it loaded where | Built for a daily run |
| Dec 2026 | [3. Oil freight and crude forecasts](#3-oil-freight-and-crude-forecasts) | Can tanker freight or crude spreads be forecast? | Not in the first round |
| Dec 2026 | [4. LNGDesk](#4-lngdesk-fob-refresh-deals-and-the-analyst-agents) | FOB US fair value, deal workbooks, AI analyst agents | In use |
| Dec 2026 | [5. Brent spread workbook](#5-brent-spread-workbook) | Trade and risk-manage Brent calendar spreads in Excel | Rebuilt from the 2013 version |
| Nov 2026 | [6. Egypt LNG queue monitor](#6-egypt-lng-queue-monitor) | Is a queue building at Egypt's import terminals? | Built for a daily run |
| Nov 2026 | [7. Morning brief and TTF forecaster](#7-lng-morning-brief-and-ttf-forecaster) | One-page market brief; tests of TTF forecasts | Brief built; no forecast beats the forward |
| Nov 2026 | [8. Corn options history](#8-corn-options-history) | Past prices and vols of out-of-the-money corn options | Data tool |
| Nov 2026 | [9. German power stack](#9-german-power-stack) | Fair value of German power from plant costs | Version 2, backtested |
| Nov 2026 | [10. Venezuela FOB option](#10-venezuela-fob-option) | Value and hedge of a "lowest 2-day Brent" price clause | Backtested 2010–2026 |
| Oct 2026 | [11. VaR engine](#11-var-engine) | VaR on the Egypt book and paper | Works, but the book is a placeholder |
| Oct 2026 | [12. Intraday forecaster](#12-intraday-price-forecaster) | Can 10–60 minute moves be forecast? | Direction no, volatility yes |
| Oct 2026 | [13. Delivery and India deal options](#13-delivery-options-and-the-india-deal) | Value of choosing month M or M+1, and of cancelling | Priced on real calibrations |
| Autumn 2026 | [14. StockPicker](#14-stockpicker) | Five S&P 500 stocks a week, on paper | Roughly matches the index |
| Sep 2026 | [15. LNG freight model](#15-lng-freight-model) | Forecast Spark30S 1 day to 3 weeks ahead | No significant skill |
| Sep 2026 | [16. Weather and returns](#16-weather-and-returns) | Do forecast changes move gas and crop prices? | Phase 1 done, no result yet |
| Sep 2026 | [17. NWE basis model](#17-nwe-basis-model) | Forecast the NWE discount to TTF | Loses to the forward; parameters useful |
| Aug 2026 | [18. European gas balance](#18-european-gas-balance) | Supply and demand, call on LNG, storage | Phase 1 of 6 |
| Dec 2025 – Sep 2026 | [19. Excel pricers and early tools](#19-excel-pricers-and-early-tools) | Option pricing functions in Excel, one-off pricers | In place |

Dates come from each project's own logs, reports and outputs, because several
projects were committed together in bulk. StockPicker records no date, so it is
placed between its two commits (24-Sep and 27-Nov-2026).

> **Not everything runs on every PC.** Licensed data and some files are not in
> git. See [What is missing on this PC](#what-is-missing-on-this-pc) first.

**Running anything:** start from the repo root with the desk interpreter,
written as `python` below. That is
`C:\Marti\env_local\Scripts\python.exe` on this PC and
`C:\Marti\python_tests_2\env_local\Scripts\python.exe` on the other one. Where a
block starts with `cd`, run it from that folder. `$env:PYTHONPATH="src"` is
PowerShell.

---

## 1. Daily desk mails

[`Data/lng_report/`](Data/lng_report/) · January to December 2026 · [setup guide](Data/lng_report/SETUP.md)

One morning job sends three separate emails through Outlook. If one fails, the
others still go out.

| Mail | What is in it |
|---|---|
| **Settlements** | TTF front month at the top (latest settlement, average since it became front, projected average at expiry). Below it, a 75-month strip of TTF, JKM, Brent, Henry Hub, the NWE discount (Spark and Platts), Spark30/25 and Baltic freight. An Excel copy is attached. |
| **Oil products** | Two years of forward curves for refined products, with Brent as the lead column. |
| **Chart report** | European hub prices and spreads to TTF, historical prices, US LNG flows, freight, LNG on the water, and who is buying and selling in the Platts JKM window. |

**Latest work:** the TTF front-month table (23-Dec) and the European hub table
(3-Dec).

```powershell
python -m Data.lng_report.preflight                      # is this machine ready?
python -m Data.lng_report.daily_job --dry-run            # build everything, send nothing
python -m Data.lng_report.daily_job                      # build and send
python -m Data.lng_report.daily_job --only settlements   # just one mail
```

`--dry-run` sends no email, but it still saves the dated copies to the shared
report folder.

In the same folder, `options_oi.py` charts option open interest by strike and
delta, the put-call ratio, and the history of one strike range.

---

## 2. Oil tanker tracker

[`OilTankerTracker/`](OilTankerTracker/) · 14–15 December 2026 · [README](OilTankerTracker/README.md)

**Question:** where is every oil tanker in the world, what is it carrying and
where is it going?

Each day it saves a Bloomberg picture of about 15,000 crude and products
tankers. Bloomberg keeps no history of these, so the daily pictures *are* the
history. By comparing them it works out where ships loaded and discharged and
which route they took. It then links them to reported crude fixtures, prices
and freight, and writes one HTML report: arbitrage, flows, fixtures, and
which regions are short of ships.

**Keep in mind:** it improves with time. On the first day many ships had no known
load port, and that takes about 3 to 6 weeks to fill in. **A missed day cannot be
recovered.**

```powershell
python -m OilTankerTracker.run_daily                  # pull, rebuild, report
python -m OilTankerTracker.run_daily --rebuild-only   # from saved data, no Bloomberg
```

The report is saved in `output/oil_tankers/reports/`.

---

## 3. Oil freight and crude forecasts

[`OilRouteModel/`](OilRouteModel/) · 14–15 December 2026 · [README](OilRouteModel/README.md)

**Question:** can tanker freight on five main routes, or crude price differences
such as WTI against Brent, be forecast 1 to 4 weeks ahead?

**Result of the first round: no.** Nothing beats the market curve and each
price's own past by enough to trade. Two weak signals survived the first checks,
and the review rated both as weak.

**Next:** test the tanker tracker's own data, such as empty ships heading to each
region. That needs 9 to 12 months of daily history first.

```powershell
python OilRouteModel\scripts\scout_build.py     # pull the data from Bloomberg
python OilRouteModel\scripts\run_freight.py     # freight tests
python OilRouteModel\scripts\run_diffs.py       # crude difference tests
```

---

## 4. LNGDesk: FOB refresh, deals and the analyst agents

[`LNGDesk/`](LNGDesk/) · 23 November to 14 December 2026 · [README](LNGDesk/README.md)

**FOB US fair value.** Works out what a US cargo is worth at the load port: the
delivered price in Europe or Asia, less freight, boil-off, port and carbon
costs. It fills the desk's Excel template for 2027–2029. In the workbook you can
switch the discharge port, load port and delivery blend, or add a sale at
TTF + x. Every refresh recalculates the workbook in Excel and checks it against
Python.

```powershell
python -m LNGDesk.refresh_fobs              # TTF from Bloomberg settlements
python -m LNGDesk.refresh_fobs --ttf live   # TTF live
```

The workbook is saved in `LNGDesk/output/fobs/`.

**Deals.** Each deal has its own folder under `LNGDesk/deals/`, with its inputs
(who decided what, and when) and the script that builds its workbook:

| Started | Deal | Question |
|---|---|---|
| 4-Dec | FOB to three destinations | Rotterdam, Italy or Egypt: which gives the best netback? |
| 2-Dec | Delivered sale to Turkey, long term | Breakeven price indexed to Henry Hub or Brent |
| 2-Dec | Delivered sale to Turkey, mid term | What discount to TTF makes it worth the same as NWE? |
| 25-Nov | FOB on the TTF monthly average | How many lots to sell each day as the price fixes |
| 24-Nov | US cargo split between two ports | Breakeven price for the second part |
| 23-Nov | Delivered Asia on a Brent slope | Is the slope fair against the JKM curve? |

The Turkey deals also have an options tab (9-Dec): the value of cancelling
cargoes, changing volumes and choosing the delivery month.

A related study, `adhoc_scripts/jkm_vs_brent301.py`, compares JKM with a
12.5% Brent formula over the last ten years.

Open and answered questions for the desk are in
[`questions.md`](LNGDesk/questions.md). Port distances and costs are in
`LNGDesk/database/`, each with its source and date.

**The analyst agents.** Claude Code agents that know the desk's data and rules.
Start one with `claude --agent marti`.

| Agent | Job |
|---|---|
| `marti` | Lead analyst: pulls data, refreshes FOBs, values deals |
| `lng-data-analyst` | Pulls and checks data, always with source and date |
| `lng-deal-pricer` | Values a deal from its terms, assumptions first |
| `risk-officer` | Reviews risk numbers before anyone sees them; read-only |
| `senior-dev` | Data feeds, reports and tests |
| `oil-data-scout`, `route-forecaster`, `model-validator` | Find oil data, test forecasts and check the results, for [OilRouteModel](#3-oil-freight-and-crude-forecasts) |

Marti can also answer in a Teams channel; see the
[Teams setup](LNGDesk/teams_bot/SETUP.md).

---

## 5. Brent spread workbook

[`BrentSpreadModel/`](BrentSpreadModel/) · December 2026 · [README](BrentSpreadModel/README.md) · [trader guide (PDF)](BrentSpreadModel/docs/Brent_Spread_Model_Trader_Guide.pdf)

An Excel workbook to trade Brent calendar spreads, rebuilt from a 2013 version.
It values a book of trades at live prices, shows which spreads look rich or cheap
against their recent range, says when to take profit, and measures VaR with
stress tests.

A Python script rebuilds it from Bloomberg after each settlement and keeps your
trades and settings. **Close the workbook before running it.**

```powershell
cd BrentSpreadModel
python build_model.py
```

The fee per lot is still a placeholder; set your own in the Settings tab.

---

## 6. Egypt LNG queue monitor

[`Data/lng_report/egypt_lng_delays.py`](Data/lng_report/egypt_lng_delays.py) · November 2026

**Question:** is a queue building at Egypt's floating import terminals, and how
long will the next cargoes wait?

It combines ship positions near Egypt, the terminals, the log of past discharges
and the agents' daily line-up file. Bloomberg only shows where ships are *now*,
so each run also saves the day to a local history. The result is an HTML report
in `output/egypt_lng/`.

```powershell
python -m Data.lng_report.egypt_lng_delays --no-email    # report only
python -m Data.lng_report.egypt_lng_delays               # report, then emails it
```

---

## 7. LNG morning brief and TTF forecaster

[`ttf_forecaster/`](ttf_forecaster/) · October to November 2026 · [README](ttf_forecaster/README.md) · [status](ttf_forecaster/docs/STATUS.md)

Two things live here, on the same data store.

**The morning brief** is one HTML page a day: headlines, prices and spreads, the
US arbitrage, storage, LNG supply and importers, freight, weather, power,
positioning, options activity and Platts JKM window trades. If Bloomberg is not
available it is built from stored data, and it marks what is stale. The latest
additions were the power section and headline prices in $/MMBtu (20-Nov).

```powershell
cd ttf_forecaster
scripts\run_morning_brief.bat                              # refresh the data, then build
python scripts\run_morning_brief.py --skip-refresh --open  # build from stored data
python scripts\run_daily_snapshot.py                       # outages, weather, LNG fleet
```

**The forecaster** asks whether storage, LNG flows, weather or other markets
predict TTF better than the forward curve does. **So far, no.** Four planned
tests failed, and so did wide searches over many models. Prices from
October 2025 on are kept locked for a final test. Every decision is recorded in
the [modelling log](ttf_forecaster/docs/modelling_log.md).

---

## 8. Corn options history

[`Data/corn_options/`](Data/corn_options/) · 18–19 November 2026

Pulls past settlement prices and open interest for out-of-the-money CBOT corn
options from Bloomberg, and works out the implied volatility from the
settlements. On a check of 18 options, those vols were within 0.07 points of
Bloomberg's own.

```powershell
python -m Data.corn_options.corn_otm_options --start 2023-09-01 --n-front 6
```

---

## 9. German power stack

[`PowerFundamentalsModels/power_stack/`](PowerFundamentalsModels/power_stack/) · 17–18 November 2026 · [report](PowerFundamentalsModels/power_stack/REPORT.md)

Prices German power by ranking the real power plants from cheapest to most
expensive and finding which one meets demand each hour. It was fitted on
2024–25 and tested on 2026. It also gives forward fair values under 11 different
weather years, and the effect of French nuclear outages on the France–Germany
spread.

**Result:** on 2026 it still prices too low, by 8 EUR/MWh on average (15 in
version 1). For 2027 it said 118 EUR/MWh against a market of 145 on 17-Nov.
The report warns that a year earlier the market had been closer than the model,
so the gap is not a trade signal by itself.

```powershell
cd PowerFundamentalsModels\power_stack
python -m scripts.run_backtest gas
python -m scripts.run_forward all
```

---

## 10. Venezuela FOB option

[`VenezuelaOptionality/`](VenezuelaOptionality/) · September to November 2026 · [README](VenezuelaOptionality/README.md)

We buy a cargo at the **lowest two-day average of Brent** in the 18 days after
loading. That clause is an option we own. The project values it and tests ways
to hedge it.

**Result, 2010–2026:**
- The clause is worth about 0.12 × implied volatility × the Brent price.
- Selling the cargo evenly over the window made $2.70/bbl on average and never
  lost money on any of 6,066 loading dates.
- Smarter hedges mostly reduce risk. They add little profit.

```powershell
cd VenezuelaOptionality
python backtest.py                        # the basic strategy
python research.py --quick                # hedging strategies, last two years
python research_b2b.py                    # sale fixed on the first three days
python cargo_pnl.py --bl 2026-11-06       # one real cargo
```

---

## 11. VaR engine

[`VaR_Engine_BGN/`](VaR_Engine_BGN/) · 28–29 October 2026 · [README](VaR_Engine_BGN/README.md)

How much could the book lose in a day? The engine replays the last 250 days of
market moves on today's positions: cargoes sold into Egypt on TTF, plus TTF,
JKM and Henry Hub paper. It also reports a 2022 stress period, which trades drive
the risk, the cost of the payment terms, and a backtest.

> **The book in `config/book.yaml` is still a placeholder.** The numbers show
> that the engine works; they are not the desk's risk.

```powershell
cd VaR_Engine_BGN; $env:PYTHONPATH="src"
python -m varengine.cli daily             # pull data and run
```

---

## 12. Intraday price forecaster

[`IntradayPrice_forecaster/`](IntradayPrice_forecaster/) · October 2026 · [README](IntradayPrice_forecaster/README.md)

**Question:** can the next 10 to 60 minutes of TTF, Henry Hub or Brent be
forecast? It was tested on a year of intraday data, from simple rules to modern
AI forecasting models.

**Result:**
- **Direction: no.** Nothing held up in about 5,400 combinations, including 13
  classic technical indicators.
- **Volatility: yes.** Forecasts beat a time-of-day average, also on data kept
  aside for a final test. Useful for position sizing.
- **Options:** implied volatility was already the better forecast.

Two last tests, with rules fixed in advance, are waiting for enough new data.

---

## 13. Delivery options and the India deal

[`DeliveryOptionModel/`](DeliveryOptionModel/) · September to October 2026 · [README](DeliveryOptionModel/README.md)

Values the right to deliver a cargo in **month M or M+1**, and optionally to
cancel it. The value comes from how much the spread between the two markets can
move between the two months.

It works in two steps, so that a trader can check or edit the inputs in between:
1. **Calibrate:** volatilities and correlations from Bloomberg, saved to files.
2. **Price:** from those files, without Bloomberg.

It started with Henry Hub to TTF, then added Brent, dates out to 2031, and the
ten-year Brent-linked **India** deal. The India deal's cancellation, extra-cargo
and extension rights are valued in separate workbooks, built by
`adhoc_scripts/build_india_*.py`.

```powershell
cd DeliveryOptionModel
python calibrate.py
python price.py
python diagnose.py                        # plots of the calibration data
```

---

## 14. StockPicker

[`StockPicker/`](StockPicker/) · Autumn 2026 · [README](StockPicker/README.md)

Not LNG. Picks five S&P 500 stocks a week and tracks a paper portfolio. Most of
the work went into a fair backtest: it includes companies that later left the
index, and it uses only information known at the time.

**Result, 2008–2026:** 10.3% a year against 10.7% for the index, with about 30%
less market exposure. The outperformance is not statistically significant.

```powershell
python -m StockPicker.scripts.run_friday --dry-run     # show the trades, change nothing
```

---

## 15. LNG freight model

[`LNGFreightModel/`](LNGFreightModel/) · September 2026 · [README](LNGFreightModel/README.md)

Forecasts the Spark30S Atlantic freight rate from 1 day to 3 weeks ahead, using
arbitrage, ships on the water, routes and Baltic freight.

**Result:** none of that adds significantly to what freight's own recent moves
already say. The assessment follows the market with a delay, which makes it look
predictable, and that effect had mostly gone by 2026.

```powershell
cd LNGFreightModel; $env:PYTHONPATH="src"
python -m lngfreight.cli backtest
```

---

## 16. Weather and returns

[`WeatherReturnsModel/`](WeatherReturnsModel/) · September 2026 · [README](WeatherReturnsModel/README.md)

**Idea:** a cold forecast is already in the price; a forecast that *turns*
colder is news. The project measures how weather forecasts change from run to run
and will test whether that predicts gas and crop futures over 1 to 30 days.

**Status:** the data collection works, and it caught the January 2025 US cold
spell with the right sign. The test on returns has not been run, so there is no
result yet.

---

## 17. NWE basis model

[`NWEBasisModel/`](NWEBasisModel/) · September 2026 · [README](NWEBasisModel/README.md)

Forecasts the discount of LNG delivered in Northwest Europe to TTF.

**Result:** it loses to the forward market at every maturity tested. What is
useful is the fitted behaviour of the discount: how fast it returns to normal,
how volatile it is and its seasonality. The README shows that these differ
clearly from what the Egypt cancellation pricer assumes.

---

## 18. European gas balance

[`GasImbalanceModel/`](GasImbalanceModel/) · August 2026 · [spec](GasImbalanceModel/SPEC.md) · [phase 1 notes](GasImbalanceModel/PHASE1_NOTES.md)

A daily supply and demand balance for the EU, UK and Switzerland. The goal is to
estimate how much LNG Europe needs and where storage ends the winter.

**Status:** phase 1 of 6, the data. Storage reconciles very well over three
years. Pipeline flows do not pass their check yet, because the public data has
gaps. The demand, supply, storage and simulation phases are specified in the
spec.

---

## 19. Excel pricers and early tools

December 2025 to September 2026. This is where the repo started.

**Excel functions**, in [`Pricers/`](Pricers/), through xlwings:

| Family | Functions |
|---|---|
| Options on one price (Black-76) | `BGNBlack76Price`, plus delta, gamma, vega, theta and implied vol |
| Options on a spread (Kirk) | `BGNKirkPrice`, plus Greeks, correlation risk and `BGNKirkAllRisks` |
| LNG cargo options (Monte Carlo) | `BGNLNGOption_mc`, `BGNLNGBasketOption_mc` |

**Pricers for single deals**

| When | File | What |
|---|---|---|
| May 2026 | `adhoc_scripts/NWE_option_pricer.py` | Right to cancel Egypt cargoes |
| Mar 2026 | `Utils/chooser_option_brent.py` | Choosing the cheapest of three Brent months |
| Jan 2026 | `Pricers/cancelation_option.py`, `adhoc_scripts/bounded_lng_pricer.py` | Cargo cancellation; prices kept within limits |
| Dec 2025 | `adhoc_scripts/OmanDec25.py` | Option on three prices for Oman |

**Shared building blocks**
- `Utils/utils_spark.py`: Spark data client.
- `Utils/datetime_utils.py`: delivery months and contract codes.
- `Data/forward_curve_interpolator.py`, `Data/vol_surface.py`: curves and vol
  surfaces.
- `Data/bloomberg_bsrch.py`: LNG imports, routes and cargoes at sea.

`calibration_help/` is reference code that depends on libraries not in this
repo, so it does not run here.

<details>
<summary><b>Setting up the Excel functions</b></summary>

1. Install Python and add `python` and `python\Scripts` to the PATH.
2. Create the virtual environment next to this repo and install
   `requirements.txt`.
3. Activate it and run `xlwings addin install`. Check that the add-in is in
   `%AppData%\Microsoft\Remote\Addins`.
4. Save the workbook next to the repo. In Excel's xlwings tab set:
   - **Interpreter**: the environment's `python.exe`
   - **UDF Modules**: `BGN_LNG.Pricers.excel_functions`
5. Enable macros. In Developer → Visual Basic → Tools → References, tick
   `xlwings`.
6. In the xlwings tab, click **Import Functions**. `=BGNKirkPrice(...)` should
   now work.

</details>

---

## Setup

- **Python** 3.11 or later; the desk environment uses 3.14. Install
  `requirements.txt`.
- **Bloomberg Terminal**, logged in on the same PC, with `xbbg` and `blpapi`.
  `blpapi` is not on PyPI; see the [setup guide](Data/lng_report/SETUP.md).
- **Spark and Platts** logins for the feeds that use them.
- **Outlook**, signed in, for the mails.

> **Treat this repo as public.** Do not commit passwords, licensed market data or
> deal numbers. `.gitignore` already keeps out the data caches and deal workbooks.

### What is missing on this PC

Checked on 23-Dec-2026 on the PC with the repo in `C:\Marti\BGN_LNG`. Part of the
work was done on another PC, in `C:\Marti\python_tests_2\BGN_LNG`, so look there
first for these files.

| Project | What is missing here | Effect |
|---|---|---|
| Daily mails (1) | The JKM file path in the code is the other PC's | The JKM column is blank and the chart report stops. `JKM_MASTER_PATH` fixes the settlements mail only |
| Tanker tracker (2) | The saved daily snapshots; its `.cmd` uses the other PC's Python | A run here starts a new history |
| Oil forecasts (3) | The data cache and the detailed findings | Run `scout_build.py` first |
| LNGDesk (4) | `PLAYBOOK.md`, which the agents are told to read | The agents work without it |
| Egypt monitor (6) | Its `.cmd` uses the other PC's Python | A scheduled run fails here; the command above works |
| Morning brief and forecaster (7) | Most of the data store: only one refresh, from 2-Dec | A brief built here will have gaps; the forecast tests cannot be repeated |
| Power stack (9) | `src/fuels.py`, never committed, and most of the raw data | The runs do not work; the report is complete |
| Venezuela (10) | `data/` (Brent prices) and `tests/` | The backtests do not run; `cargo_pnl.py` pulls its own prices |
| Intraday (12) | The raw price files, its `.venv` and its modelling log | Does not run; its 16 tests are skipped |
| Delivery options (13) | `trades_india_2028_2037.yaml`, `trades_turkey_2027_2031.yaml`, `platts_lt_curves.csv` | The India and Turkey runs in its README do not work |
| StockPicker (14) | The local price cache | Run `build_universe` and `ingest_history` first |
| Weather (16), NWE basis (17) | The `typer` package | The command line does not start |
| Gas balance (18) | The `typer` and `duckdb` packages | Does not start |

### Tests

None of these need Bloomberg. From the repo root:

```powershell
python -m pytest LNGDesk/tests -q
python -m pytest OilTankerTracker/tests -q
python -m pytest OilRouteModel/tests -q
cd DeliveryOptionModel; python -m pytest tests -q
```

For `VaR_Engine_BGN`, `LNGFreightModel`, `NWEBasisModel`, `WeatherReturnsModel`
and `PowerFundamentalsModels/power_stack`, go to the project folder, set
`$env:PYTHONPATH="src"` and run `python -m pytest -q`. All of these passed
on 23-Dec-2026.
