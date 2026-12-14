# BGN_LNG

Pricing, risk, market-data and research tools for the BGN LNG desk.

The repo is a collection of self-contained projects that share one desk Python
environment, a Bloomberg Terminal, and the Spark / Platts credentials. Each
project has its own README with the full method and results; this page says
what each one does and how to start it.

## What you can do here

| I want to... | Go to | Start with |
|---|---|---|
| Send the daily desk mails (settlements, oil products, chart report) | [`Data/lng_report`](Data/lng_report/SETUP.md) | `python -m Data.lng_report.daily_job` |
| Build the LNG morning brief (HTML) | [`ttf_forecaster`](ttf_forecaster/README.md) | `scripts\run_morning_brief.bat` |
| Refresh the FOB US fair-value workbook | [`LNGDesk`](LNGDesk/README.md) | `python -m LNGDesk.refresh_fobs` |
| Ask the desk analyst agents for data or a deal valuation | [`LNGDesk`](LNGDesk/README.md) | `claude --agent marti` |
| Monitor the Egypt LNG discharge queue | [`Data/lng_report`](Data/lng_report/egypt_lng_delays.py) | `python -m Data.lng_report.egypt_lng_delays` |
| Track every oil tanker worldwide (specs, load/discharge ports, routes) | [`OilTankerTracker`](OilTankerTracker/README.md) | `python -m OilTankerTracker.run_daily` |
| Price spread / Black-76 / Kirk / MC options from Excel | [`Pricers`](Pricers/excel_functions.py) | xlwings UDFs, see [Excel setup](#excel-pricing-functions-xlwings) |
| Value an M / M+1 delivery option on HH–TTF | [`DeliveryOptionModel`](DeliveryOptionModel/README.md) | `python calibrate.py` then `python price.py` |
| Value the Venezuela Brent min-2-day-average FOB option | [`VenezuelaOptionality`](VenezuelaOptionality/README.md) | `python backtest.py` |
| Run VaR on the Egypt DES book + paper | [`VaR_Engine_BGN`](VaR_Engine_BGN/README.md) | `python -m varengine.cli daily` |
| Run the EU gas supply-demand balance | [`GasImbalanceModel`](GasImbalanceModel/SPEC.md) | `gasbalance status` |
| Run the German power stack / fair value | [`PowerFundamentalsModels/power_stack`](PowerFundamentalsModels/power_stack/REPORT.md) | `python -m scripts.run_backtest` |
| Research forecasts (TTF, NWE basis, freight, weather, intraday) | see [Research models](#research-models) | per project |
| Trade Brent calendar spreads (live MtM, rich/cheap bands, VaR) | [`BrentSpreadModel`](BrentSpreadModel/README.md) | `python build_model.py` (from that folder) |
| Pull historical OTM corn options | [`Data/corn_options`](Data/corn_options/corn_otm_options.py) | `python -m Data.corn_options.corn_otm_options` |
| Pick five S&P 500 stocks a week | [`StockPicker`](StockPicker/README.md) | `python -m StockPicker.scripts.run_friday` |

Commands assume the repo root as working directory and the desk interpreter
`C:\Marti\python_tests_2\env_local\Scripts\python.exe` unless a project's
README says otherwise (some projects run from their own folder with
`PYTHONPATH=src`, or have their own `.venv`).

---

## Desk operations

### Daily desk mails — `Data/lng_report/`

The morning job sends the settlement snapshot, the refined products curves and
the chart report as three separate emails through the local Outlook:

```
python -m Data.lng_report.daily_job                      # all three
python -m Data.lng_report.daily_job --only settlements   # just one
python -m Data.lng_report.daily_job --dry-run            # build, send nothing
```

A new machine needs a Bloomberg Terminal, Outlook, Spark credentials, the JKM
settlement master and one non-PyPI package (`blpapi`). Check the machine first:

```
python -m Data.lng_report.preflight
```

See **[Data/lng_report/SETUP.md](Data/lng_report/SETUP.md)** for the full
walkthrough, what resolves automatically, and which blank columns are normal.

Also in this folder:
- `options_oi.py` — open-interest by strike / delta grids and put-call ratio
  history from Bloomberg option chains (standalone matplotlib charts).
- `bloomberg.py`, `spark.py`, `platts.py` — the data access the reports use.

### Egypt LNG delay monitor — `Data/lng_report/egypt_lng_*.py`

Answers "is a queue building at Egypt's FSRUs, and how long will the next
cargoes wait?". It combines Bloomberg BSRCH vessel positions in the Egypt
polygon, the FSRU fleet, the TPD:DEX discharge log and the agents' daily FSRU
line-up Excel. Each run appends to a local day-by-day history (Bloomberg only
serves the current state) and writes an HTML report to `output/egypt_lng/`.

```
python -m Data.lng_report.egypt_lng_delays              # report + email
python -m Data.lng_report.egypt_lng_delays --no-email   # report only
```

`run_egypt_lng_delays.cmd` is what the daily 10:00 Windows scheduled task runs.

### Global oil tanker tracker — `OilTankerTracker/`

Daily Bloomberg BSRCH snapshot of the ~15,000 in-service crude, products and
chemical/products tankers: specs, position, draft, laden/ballast, cargo,
destination. Port calls (load/discharge/transit) and voyages (load port to
discharge port, route, chokepoints) are rebuilt from the stored snapshots, and
an HTML report is written to `output/oil_tankers/`. Gibson crude fixtures
(Bloomberg trade flows) are accumulated and linked to the ships: loading
programme, routes, charterers, where each fixed ship is now, tonnage balance. See its
[README](OilTankerTracker/README.md) for what Bloomberg does and does not give.

```
python -m OilTankerTracker.run_daily
```

### LNG morning brief — `ttf_forecaster/`

One HTML brief per day (`ttf_forecaster/outputs/brief/lng_brief_<date>.html`):
refreshes Bloomberg curves and series, weather runs, EEX DE/FR power settles,
SMARD hourly power, Platts liquefaction and the JKM MOC tape, then builds the
brief. If the refresh fails it still builds from stored data and flags what is
stale.

```
cd ttf_forecaster
scripts\run_morning_brief.bat                                  # double-click or schedule
..\..\env_local\Scripts\python.exe scripts\run_morning_brief.py --skip-refresh --open
..\..\env_local\Scripts\python.exe scripts\run_daily_snapshot.py   # power outages, weather, fleet, EFOR
```

The `lng-brief` entry in `.claude/launch.json` serves the brief folder on
`http://127.0.0.1:8765` for preview.

### LNG analyst team and FOB refresh — `LNGDesk/`

`LNGDesk/` holds the desk's analyst agents, the FOB US fair-value refresh and
the port distance and port cost database. See [LNGDesk/README.md](LNGDesk/README.md).

```
python -m LNGDesk.refresh_fobs              # TTF = Bloomberg settlements
python -m LNGDesk.refresh_fobs --ttf live   # TTF = live TZT x EUR/USD forward
python -m LNGDesk.ports list
python -m LNGDesk.ports add-distance "Sabine Pass" "Dunkirk" 4890 --source "desk, 23-Nov-26"
python -m LNGDesk.platts_access check
```

The refresh writes `LNGDesk/output/fobs/FOBs_2027_2029_<date>.xlsx`, a filled
copy of the desk template with NWE port, M+1 blend and load-port switches.

**Agents** (in `.claude/agents/`, run with `claude --agent <name>` from this repo):

| Agent | Role |
|---|---|
| `marti` | Lead LNG analyst: pulls data, refreshes FOBs, values deals, keeps the port database. |
| `lng-data-analyst` | Pulls and checks Bloomberg / Spark / Platts / JKM master data with full provenance. Never prices. |
| `lng-deal-pricer` | Values a specific physical or paper deal from its terms; lists assumptions first. |
| `risk-officer` | Reviews and signs off risk numbers (VaR, ES, backtests, Greeks). Read-only. |
| `senior-dev` | Data plumbing, caching, reports, CLI and tests, mainly for `VaR_Engine_BGN`. |

---

## Pricing and risk

### Excel pricing functions (xlwings) — `Pricers/`

`Pricers/excel_functions.py` exposes the desk pricers to Excel as UDFs:

| Family | Functions |
|---|---|
| Black-76 | `BGNBlack76Price`, `…Delta`, `…Gamma`, `…Vega`, `…Theta`, `…VolFromPremium` |
| Kirk spread options | `BGNKirkPrice`, `BGNKirkPrice_Array`, `…Delta`, `…Gamma`, `…Vega`, `…VegaByLeg`, `…Theta`, `…CorrSensitivity`, `…AllRisks` |
| Monte Carlo LNG options | `BGNLNGOption_mc`, `BGNLNGOption_mc_Array`, `BGNLNGBasketOption_mc` |

The Python side also has a Bachelier (normal) pricer, a Gaussian-copula spread
pricer, a local-vol surface builder, a vol/correlation term-structure object
(`volcorr.py`) and the LNG cancellation-option Monte Carlo
(`cancelation_option.py`, NWE and freight drivers). The vol/correlation
calibration helpers live in `calibration_help/`.

**Excel setup**

1. Install Python and add `python` and `python\Scripts` to the PATH, so
   `python` and `pip` work.
2. Create (or clone) the virtual environment at the same level as this repo
   (`{env_path}`) and install `requirements.txt` — at least pandas, numpy,
   matplotlib, requests, xlwings.
3. Clone this repo at `{bgn_lng_path}`.
4. Activate the environment and run `xlwings addin install`. Check the
   installed add-in is in `%AppData%\Microsoft\Remote\Addins`.
5. Save the workbook at the same level as the repo, and in the xlwings tab set:
   - **Interpreter**: the `python.exe` of the environment;
   - **UDF Modules**: `BGN_LNG.Pricers.excel_functions`.
6. Enable macros. In the Developer tab: Visual Basic → Tools → References →
   tick `xlwings`.
7. xlwings tab → **Import Functions**. `=BGNKirkPrice(...)` should now exist.

### M / M+1 delivery option — `DeliveryOptionModel/`

Values the right to deliver a cargo in month M or M+1 (optionally to cancel)
on an HH–TTF margin: a calendar spread option on the inter-hub spread.
Calibration (Bloomberg → files) and pricing (files → output, no Bloomberg) are
separate jobs, so a calibration can be edited by hand and re-priced.

```
cd DeliveryOptionModel
python calibrate.py
python price.py --calib 2026-09-23_edited --only NovDec26,DecJan27
python calibrate.py --market config/market_india.yaml --trades config/trades_india_2028_2037.yaml
python diagnose.py
```

`apply_lt_curves.py` extends the curves with the Platts long-term view.

### Venezuela FOB optionality — `VenezuelaOptionality/`

Backtests the option embedded in a Brent-indexed FOB priced at the minimum,
over BL+1…BL+18, of two consecutive front-line quotes, hedged by selling the
window average.

```
cd VenezuelaOptionality
python backtest.py --cargo-bbl 500000
python research.py --quick       # longer history: python research.py
python research_b2b.py           # back-to-back variant, 2010-2026
```

### VaR engine — `VaR_Engine_BGN/`

Historical-simulation VaR / ES, stressed VaR and backtest for the Egypt DES
book (TTF-indexed sales, covered and open) plus TTF / JKM / HH paper, with
full revaluation, component ES, per-risk-class VaR and payment-terms
financing. **The book in `config/book.yaml` is still a placeholder.**

```
cd VaR_Engine_BGN
PYTHONPATH=src python -m varengine.cli daily              # refresh + run
PYTHONPATH=src python -m varengine.cli run --asof 2026-10-28
```

Writes `output/<asof>/summary.md` and the CSV breakdowns. Have `risk-officer`
review any number before it is shown.

### Other pricers and scripts

- `Utils/chooser_option_brent.py` — Dated Brent chooser (min of M-1, M, M+1),
  with `Utils/bbg_market_data.py` for its Bloomberg inputs.
- `simple_spread_pricer.py` — standalone spread option pricer.
- `adhoc_scripts/` — one-off deal work: Egypt cancellation option
  (`NWE_option_pricer.py`), Oman basket options, bounded LNG pricer, the India
  GEL 10-year Brent econs and options workbooks, Platts LT-curve application,
  Spark API notebooks (freight, NWE) and the Platts MOC processor.

---

## Fundamentals models

### EU gas balance — `GasImbalanceModel/`

Daily and monthly supply-demand balance for EU27 + UK + CH, giving the call on
LNG and the storage trajectory (end-March / end-October), deterministic and
Monte Carlo. Built in phases with acceptance gates; see `SPEC.md` and
`PHASE1_NOTES.md` for where it stands.

```
gasbalance status
gasbalance fetch bloomberg --start 2022-10-01 --end 2025-09-30
gasbalance reconcile-storage --start 2022-10-01 --end 2025-09-30
```

Other commands: `resolve-points`, `fetch entsog`, `reconcile`, `build`, `run`,
`backtest`, `report`.

### German power stack — `PowerFundamentalsModels/power_stack/`

Merit-order model of DE-LU on real data (Bloomberg EEX/ICE, SMARD, REMIT),
calibrated on 2024-25 and backtested on 2026, with forward fair value under 11
weather years and an FR–DE spread vs French nuclear availability. Results are
in `REPORT.md` / `REPORT.pdf`; the stack feeds the morning brief's Power Mix
section.

```
cd PowerFundamentalsModels/power_stack
python -m scripts.inventory
python -m scripts.run_backtest gas
python -m scripts.run_forward all
python -m scripts.run_fr_de
python -m scripts.build_report_pdf
```

---

## Research models

Each of these is an honest, walk-forward test of whether something beats the
market or a naive benchmark. Most of the answers are "no", and the READMEs say
why. Read the headline section of each before using any output.

| Project | Question | Headline | Start |
|---|---|---|---|
| [`ttf_forecaster`](ttf_forecaster/README.md) | Do fundamentals, LNG flows and weather forecast TTF better than the forward? | No spec survives out of sample; read [`docs/STATUS.md`](ttf_forecaster/docs/STATUS.md) first. Also hosts the morning brief. | `python -m ttf_forecaster.cli check-config` |
| [`NWEBasisModel`](NWEBasisModel/README.md) | Forecast the NWE DES discount to TTF | Loses to the forward on Spark-only features | `python -m nwebasis.cli backtest --tenor "M+2" --horizon 21` |
| [`LNGFreightModel`](LNGFreightModel/README.md) | Forecast Spark30S freight 1 day to 3 weeks out | Fundamentals add no significant skill over freight's own lags | `python -m lngfreight.cli backtest` |
| [`WeatherReturnsModel`](WeatherReturnsModel/README.md) | Do weather-forecast revisions predict gas and ags returns? | See README for what Phase 1 proved | `python -m wxreturns.cli info` |
| [`IntradayPrice_forecaster`](IntradayPrice_forecaster/README.md) | 10-60 min TTF / HH / Brent moves | No return alpha; volatility is forecastable | `scripts\search_run.py`, `scripts\run_vol.py` |
| [`StockPicker`](StockPicker/README.md) | Weekly 5-stock S&P 500 selection | Survivorship-free, VWAP execution | `python -m StockPicker.scripts.run_friday --dry-run` |

---

## Data utilities

- `Data/forward_curve_interpolator.py`, `Data/vol_surface.py` — forward curve
  and vol surface objects.
- `Data/bloomberg_bsrch.py`, `Data/running_lng_on_water.py` — LNG imports by
  region, origin–destination flows (Sankey), LNG on transit from Bloomberg BSRCH.
- `Data/corn_options/` — historical OTM CBOT corn options (settle, OI,
  settlement-implied vol):
  `python -m Data.corn_options.corn_otm_options --start 2023-09-01 --n-front 6`
- `Utils/utils_spark.py` — Spark API client (netbacks, freight, FFAs, terminals,
  price releases). `Utils/datetime_utils.py` — tenor and month-code helpers.

## Requirements

- Python 3.11+ (the desk environment `env_local` runs 3.14), with the packages
  in `requirements.txt`. Projects with a `pyproject.toml` can be installed with
  `pip install -e .` from their folder.
- Bloomberg Terminal logged in on the same machine, plus `xbbg` and `blpapi`
  (not on PyPI; see [SETUP.md](Data/lng_report/SETUP.md)).
- Spark API credentials and S&P Global (Platts) credentials for the feeds that
  use them, in the environment — never committed.
- Outlook for the mailed reports.

## Tests

Most projects have a `tests/` folder; the ones checked so far run without
Bloomberg:

```
python -m pytest LNGDesk/tests -q
cd DeliveryOptionModel; python -m pytest tests -q
```
