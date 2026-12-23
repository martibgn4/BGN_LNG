# BGN_LNG

The BGN LNG desk's toolbox: the morning mails, deal pricing, risk, and the
research behind them.

It is one repo with about fifteen small projects in it. They share a Python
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
        FOB[FOB refresh and deals<br/>LNGDesk]
        OPT[Option pricers<br/>DeliveryOptionModel, Pricers,<br/>VenezuelaOptionality]
        VAR[VaR<br/>VaR_Engine_BGN]
    end
    subgraph RES[Research]
        FCST[Forecast tests<br/>TTF, NWE basis, freight,<br/>weather, intraday]
        FUND[Fundamentals<br/>gas balance, power stack]
    end
    IN --> DESK
    IN --> RES
    FUND -- German power stack --> BRIEF
```

## At a glance

| Last worked on | Project | What it does | Where it stands |
|---|---|---|---|
| Dec 2026 | [1. Daily desk mails](#1-daily-desk-mails) | Settlements, oil products and chart report by email | In use |
| Dec 2026 | [2. LNGDesk](#2-lngdesk-fob-refresh-deals-and-the-analyst-agents) | FOB US fair value, deal workbooks, AI analyst agents | In use |
| Nov 2026 | [3. Egypt LNG queue monitor](#3-egypt-lng-queue-monitor) | Is a queue building at Egypt's import terminals? | Built for a daily run |
| Nov 2026 | [4. Morning brief and TTF forecaster](#4-lng-morning-brief-and-ttf-forecaster) | One-page market brief; tests of TTF forecasts | Brief built; no forecast beats the forward |
| Nov 2026 | [5. Corn options history](#5-corn-options-history) | Past prices and vols of out-of-the-money corn options | Data tool |
| Nov 2026 | [6. German power stack](#6-german-power-stack) | Fair value of German power from plant costs | Version 2, backtested |
| Nov 2026 | [7. Venezuela FOB option](#7-venezuela-fob-option) | Value and hedge of a "lowest 2-day Brent" price clause | Backtested 2010–2026 |
| Oct 2026 | [8. VaR engine](#8-var-engine) | VaR on the Egypt book and paper | Works, but the book is a placeholder |
| Oct 2026 | [9. Intraday forecaster](#9-intraday-price-forecaster) | Can 10–60 minute moves be forecast? | Direction no, volatility yes |
| Oct 2026 | [10. Delivery and India deal options](#10-delivery-options-and-the-india-deal) | Value of choosing month M or M+1, and of cancelling | Priced on real calibrations |
| Autumn 2026 | [11. StockPicker](#11-stockpicker) | Five S&P 500 stocks a week, on paper | Roughly matches the index |
| Sep 2026 | [12. LNG freight model](#12-lng-freight-model) | Forecast Spark30S 1 day to 3 weeks ahead | No significant skill |
| Sep 2026 | [13. Weather and returns](#13-weather-and-returns) | Do forecast changes move gas and crop prices? | Phase 1 done, no result yet |
| Sep 2026 | [14. NWE basis model](#14-nwe-basis-model) | Forecast the NWE discount to TTF | Loses to the forward; parameters useful |
| Aug 2026 | [15. European gas balance](#15-european-gas-balance) | Supply and demand, call on LNG, storage | Phase 1 of 6 |
| Dec 2025 – Sep 2026 | [16. Excel pricers and early tools](#16-excel-pricers-and-early-tools) | Option pricing functions in Excel, one-off pricers | In place |

Dates come from each project's own logs, reports and outputs, because several
projects were committed together in bulk. StockPicker records no date, so it is
placed between its two commits (24-Sep and 27-Nov-2026).

> **On the current desk PC, some projects need files or packages that are not in
> this checkout.** Check [What is missing on this PC](#what-is-missing-on-this-pc)
> before running any project from 3 onwards.

**Running anything:** start from the repo root with the desk interpreter,
`C:\Marti\env_local\Scripts\python.exe`, written as `python` below. Where a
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
delta, and the put-call ratio over time.

---

## 2. LNGDesk: FOB refresh, deals and the analyst agents

[`LNGDesk/`](LNGDesk/) · 23 November to 8 December 2026 · [README](LNGDesk/README.md)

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

**Deals.** Each deal has its own folder with its inputs (who decided what, and
when) and the script that builds its workbook:

| Date | Deal | Question |
|---|---|---|
| 4-Dec | [FOB to three destinations](LNGDesk/deals/2026-12-04_fob-des-alternatives/) | Gate, Rovigo or Ain Sukhna: which gives the best netback? |
| 2-Dec | [DES Turkey, long term](LNGDesk/deals/2026-12-02_botas-lt-des-turkey/) | Breakeven price indexed to Henry Hub or Brent, with hedging costs |
| 2-Dec | [DES Turkey, mid term](LNGDesk/deals/2026-12-02_botas-mt-des-turkey/) | What discount to TTF makes Turkey worth the same as NWE? |
| 25-Nov | [FOB on the TTF monthly average](LNGDesk/deals/2026-11-25_fob-jan27-ttf-avg-hedge/) | How many lots to sell each day as the price fixes |
| 24-Nov | [US Gulf cargo split UK / Senegal](LNGDesk/deals/2026-11-24_usgc-grain-senegal/) | Breakeven price for the Senegal part |
| 23-Nov | [DES Asia on a Brent slope](LNGDesk/deals/2026-11-23_des-jktc-12.5pct-brent/) | Is the slope fair against the JKM curve? |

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

Marti can also answer in a Teams channel; see the
[Teams setup](LNGDesk/teams_bot/SETUP.md).

---

## 3. Egypt LNG queue monitor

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

## 4. LNG morning brief and TTF forecaster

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

## 5. Corn options history

[`Data/corn_options/`](Data/corn_options/) · 18–19 November 2026

Pulls past settlement prices and open interest for out-of-the-money CBOT corn
options from Bloomberg, and works out the implied volatility from the
settlements. On a check of 18 options, those vols were within 0.07 points of
Bloomberg's own.

```powershell
python -m Data.corn_options.corn_otm_options --start 2023-09-01 --n-front 6
```

---

## 6. German power stack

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

## 7. Venezuela FOB option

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

## 8. VaR engine

[`VaR_Engine_BGN/`](VaR_Engine_BGN/) · 28–29 October 2026 · [README](VaR_Engine_BGN/README.md)

How much could the book lose in a day? The engine replays the last 250 days of
market moves on today's positions: 24 cargoes sold into Egypt on TTF, plus TTF,
JKM and Henry Hub paper. It also reports a 2022 stress period, which trades drive
the risk, the cost of the payment terms, and a backtest.

> **The book in `config/book.yaml` is still a placeholder.** The numbers show
> that the engine works; they are not the desk's risk.

```powershell
cd VaR_Engine_BGN; $env:PYTHONPATH="src"
python -m varengine.cli daily             # pull data and run
```

---

## 9. Intraday price forecaster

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

## 10. Delivery options and the India deal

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

## 11. StockPicker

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

## 12. LNG freight model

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

## 13. Weather and returns

[`WeatherReturnsModel/`](WeatherReturnsModel/) · September 2026 · [README](WeatherReturnsModel/README.md)

**Idea:** a cold forecast is already in the price; a forecast that *turns*
colder is news. The project measures how weather forecasts change from run to run
and will test whether that predicts gas and crop futures over 1 to 30 days.

**Status:** the data collection works, and it caught the January 2025 US cold
spell with the right sign. The test on returns has not been run, so there is no
result yet.

---

## 14. NWE basis model

[`NWEBasisModel/`](NWEBasisModel/) · September 2026 · [README](NWEBasisModel/README.md)

Forecasts the discount of LNG delivered in Northwest Europe to TTF.

**Result:** it loses to the forward market at every maturity tested. What is
useful is the fitted behaviour of the discount: how fast it returns to normal,
how volatile it is and its seasonality. The README shows that these differ
clearly from what the Egypt cancellation pricer assumes.

---

## 15. European gas balance

[`GasImbalanceModel/`](GasImbalanceModel/) · August 2026 · [spec](GasImbalanceModel/SPEC.md) · [phase 1 notes](GasImbalanceModel/PHASE1_NOTES.md)

A daily supply and demand balance for the EU, UK and Switzerland. The goal is to
estimate how much LNG Europe needs and where storage ends the winter.

**Status:** phase 1 of 6, the data. Storage reconciles very well over three
years. Pipeline flows do not pass their check yet, because the public data has
gaps. The demand, supply, storage and simulation phases are specified in the
spec.

---

## 16. Excel pricers and early tools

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

### What is missing on this PC

Checked on 23-Dec-2026. The work moved from another folder
(`C:\Marti\python_tests_2`), and some files did not come with it.

| Project | What is missing | Effect |
|---|---|---|
| Egypt monitor (3) | `run_egypt_lng_delays.cmd` points to the old Python folder | The scheduled run fails; the command above works |
| Morning brief and forecaster (4) | Most of the data store: only one refresh, from 2-Dec, is here | A brief built here will have gaps; the forecast tests cannot be repeated |
| Power stack (6) | `src/fuels.py` and most of the raw data (German hourly prices, outages, flows, futures) | The backtest and forward runs do not work; the report is complete |
| Venezuela (7) | `data/` (Brent prices) and `tests/` | The backtests do not run; `cargo_pnl.py` pulls its own prices |
| Intraday (9) | The raw price files in `C:\Marti`, its `.venv` and its modelling log | Does not run; its 16 tests are skipped |
| Delivery options (10) | `trades_india_2028_2037.yaml`, `trades_turkey_2027_2031.yaml`, `platts_lt_curves.csv` | The India and Turkey runs in its README do not work |
| StockPicker (11) | The local price cache | Run `build_universe` and `ingest_history` first |
| Weather (13), NWE basis (14) | The `typer` package | The command line does not start |
| Gas balance (15) | The `typer` and `duckdb` packages | Does not start |
| LNGDesk (2) | `PLAYBOOK.md`, which the agents are told to read | The agents work without it |

The `lng-brief` preview in `.claude/launch.json` points to the old folder too.
Several project READMEs still give the old Python path; use
`C:\Marti\env_local\Scripts\python.exe` instead.

### Tests

None of these need Bloomberg. From the repo root:

```powershell
python -m pytest LNGDesk/tests -q
cd DeliveryOptionModel; python -m pytest tests -q
```

For `VaR_Engine_BGN`, `LNGFreightModel`, `NWEBasisModel`, `WeatherReturnsModel`
and `PowerFundamentalsModels/power_stack`, go to the project folder, set
`$env:PYTHONPATH="src"` and run `python -m pytest -q`. All seven passed on
23-Dec-2026.
