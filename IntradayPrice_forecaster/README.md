# IntradayPrice_forecaster

Can 10-, 30- and 60-minute moves in TTF, Henry Hub and Brent futures, outrights
and spreads, be forecast better than "no change"? One year of Bloomberg intraday
bars, walk-forward tested. Traditional, machine-learning and foundation models
(Chronos-2, Mistral Timestral) all run on the same origins and folds.

**Status (2026-10-22): exploration done, holdout spent (D-014), paper tracking and pre-registered tests set up (D-017).**
- **Returns (10-60 min):** no alpha in about 5,400 searched cells, including
  foundation models, fine-tuning and event windows.
- **Volatility:** forecastable, and it passed the holdout. The pooled LightGBM
  beats a time-of-day vol profile by +7.5% (p10) and +5.1% (p30) R² on log RV.
  HAR does as well, so the edge is vol forecasting itself, not the tree model.
- **Technical rules (D-019, D-020):** 13 classic indicators × 25 parameter sets
  × 3 exits, scored in cold/normal/hot vol and down/flat/up trend states. They
  show no edge before costs; 0 of 29 search survivors confirm.
- **COT positioning (D-021, D-022):** CFTC NG, ICE Brent and ICE Endex TTF
  reports vs 1-day and 1-week front returns: 4 of 36 search passes (all TTF),
  0 confirm in 2024-25.
- **For sizing (D-018):** against trailing realised vol, the forecasts halve how
  often realised risk is double the budget. Against a time-of-day profile they
  add about 1 percentage point.
- **Options (D-015, D-016):** implied vol beats our forecasts for monthly NG, CO
  and FJS and for HH weeklies (GKW). Short delta-hedged straddles earn a
  variance risk premium that is not significant over one year.
- **Open:** two confirmatory tests on data from 2026-10-22, scored once at a
  fixed n (D-017):
  - P1, selling the last day of HH weeklies, n = 111 Thursdays;
  - E1, the API Brent reversal, n = 82 Tuesdays.
  
  The D-016 "EIA-in-life" effect turned out to be the last-day effect itself.

See [docs/results_phase2.md](docs/results_phase2.md),
[docs/results_dev.md](docs/results_dev.md) and
[docs/modelling_log.md](docs/modelling_log.md) (D-001..D-020).

Exploration, confirmation, holdout and tracking scripts:
```
.\.venv\Scripts\python.exe scripts\search_run.py A|B|C          # feature/model/hparam search (search folds only)
.\.venv\Scripts\python.exe scripts\run_foundation_cache.py       # zero-shot Timestral / Chronos-2 caches (GPU)
.\.venv\Scripts\python.exe scripts\run_finetune.py timestral_28M_ft
.\.venv\Scripts\python.exe scripts\run_vol.py                    # volatility study, search + confirm
.\.venv\Scripts\python.exe scripts\confirm_returns.py            # frozen return candidates on confirm folds
$env:IPF_HOLDOUT_SIGNED_OFF="yes"; .\.venv\Scripts\python.exe scripts\holdout.py   # spent (D-014); do not rerun
.\.venv\Scripts\python.exe scripts\options_study.py              # monthly options vs forecasts (D-015)
.\.venv\Scripts\python.exe scripts\weekly_options_study.py       # HH weekly options (D-016)
.\.venv\Scripts\python.exe scripts\vol_sizing.py                 # vol forecasts for sizing/stops (D-018)
.\.venv\Scripts\python.exe scripts\rules_run.py [score]          # technical rules x regimes (D-019, D-020)
.\.venv\Scripts\python.exe scripts\prereg.py status|baseline|score|vol   # D-017: counts, baselines, final test, V1 tracking
```
Live Bloomberg pulls (`scripts\pull_options.py`, `scripts\pull_weekly_options.py`)
run from `..\..\env_local` and only on the user's instruction.

## Data

Six files in `C:/Marti`, Bloomberg generics slots 1-36 (OHLC, volume, trades,
value):

| | 30-min file | 10-min file |
|---|---|---|
| TTF (TZT) | `TTF_intraday_data.csv` 2025-10-08 → 2026-04-21 | `new_intraday_10mins_TTF.csv` 2026-04-09 → 2026-10-21 |
| HH (NG) | `HH_intraday_data.csv` | `new_intraday_10mins_NG.csv` |
| Brent (CO) | `Brent_intraday_data.csv` | `new_intraday_10mins_CO.csv` |

The files agree exactly where they overlap. They stitch into:
- **p30**: the full year at 30 minutes, for 30- and 60-minute horizons;
- **p10**: Apr-Oct 2026 at 10 minutes, for 10-, 30- and 60-minute horizons.

## What is forecast

| kind | instruments | value | target |
|---|---|---|---|
| outright | TTF M1-M3, HH M1-M3, Brent M1, M2, M4 | log price | log return |
| calendar | TTF M1M2, M2M3; HH M1M2, M2M3; Brent M1M2, M2M4 | leg1 − leg2 | change in spread (price units) |
| cross | TTF/HH, TTF/Brent, HH/Brent (fronts) | log ratio | return difference (FX-free intraday) |

Three pieces of plumbing decide whether any result is real. All three are tested in
`tests/test_core.py`:

1. **Rolls.** Generics jump contracts at expiry. Roll bars are found from the
   slot-1/slot-2 volume crossover (41/42 match the exchange rule; the exception
   is logged). Every return is on a *fixed contract*; nothing is differenced
   across a roll.
2. **Sessions and staleness.** Origins and exits sit inside each leg's core
   session (TTF 07:00-17:30 London, HH 08:00-15:00 ET, Brent 08:00-19:30
   London). Every leg must have printed in the origin bar.
3. **Two labels.**
   - `close`: close(t) → close(t+h).
   - `exec`: wait one bar first.

   A model must beat zero on both. On `close`, TTF calendar spreads show −0.4
   autocorrelation from bid-ask bounce. Ridge and LightGBM learn it and post
   out-of-sample R² of +0.3, which vanishes on `exec`.

## Models

| family | model | why it is in the menu |
|---|---|---|
| benchmark | zero | the futures price is the market's own forecast; anything must beat it |
| baseline | mean, hourly mean | drift and intraday seasonality (settlement windows, US open) |
| statistical | AR on own lags | short-horizon momentum / reversal |
| statistical | OU on level z-scores | spread mean reversion, the classic intraday spread trade |
| statistical | ridge, all features | linear lead-lag across tenors and markets, events, microstructure |
| ML | LightGBM (Huber), ens | non-linear interactions, e.g. vol regime × time of day × flow |
| foundation | Chronos-2 (Amazon, 2025) | zero-shot SOTA; univariate and with cross-market covariates |
| foundation | Timestral (Mistral, 14 Oct 2026) | newest zero-shot leader on GIFT-Eval/TIME/fev-bench; adapter ready, install pending |

Features (about 45 per instrument, `features/build.py`):
- own changes over 1 bar to 4 h, scaled by volatility;
- session return and overnight gap;
- 1-day and 5-day level z-scores;
- VWAP deviation, relative volume and bar range of each leg;
- returns of all nine outrights over 1 bar and 60 min (lead-lag);
- time of day, day of week and minutes to each settlement window;
- minutes since/to the EIA gas (Thu 10:30 ET), EIA oil (Wed) and API (Tue)
  releases;
- days to the next roll.

## Evaluation

The walk-forward uses expanding windows with monthly refits and a purge of the
horizon plus 6 bars:
- p30: test months Feb-Aug 2026, 7 folds;
- p10: Jun-Aug 2026, 3 folds.

The **holdout, 2026-09-01 → 2026-10-21, is locked**.

The gate, on both labels:
- OOS R² vs zero > 0;
- one-sided HLN-DM p < 0.05 on daily sums of the loss differential (robust to
  overlap and intraday correlation);
- at least 60% of folds positive.

Hit rate, rank IC and a non-overlapping, cost-aware sign strategy are reported
but do not gate. The costs are assumptions in `config/experiment.yaml`.

## Run

```
.\.venv\Scripts\python.exe -m pytest
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m ipf.cli rolls
.\.venv\Scripts\python.exe -m ipf.cli run --panel p30          # ~1 min, 6 processes
.\.venv\Scripts\python.exe -m ipf.cli run --panel p10
.\.venv\Scripts\python.exe -m ipf.cli foundation --panel p30 --model chronos2      # GPU, ~1 min
.\.venv\Scripts\python.exe -m ipf.cli foundation --panel p30 --model chronos2_cov
.\.venv\Scripts\python.exe scripts\report.py                   # docs/results_dev.md
```

The holdout needs `IPF_HOLDOUT_SIGNED_OFF=yes` and `--holdout`. Use it once,
after the candidate list is frozen in the modelling log.

## Layout

```
config/          data.yaml (files, sessions, ticks), instruments.yaml, experiment.yaml (protocol, costs, gate)
src/ipf/data/    loader (read, stitch), rolls (volume-crossover detector), panel (fixed-contract matrices)
src/ipf/         instruments.py, targets.py, pipeline.py (walk-forward), cli.py
src/ipf/features build.py
src/ipf/models   tabular.py (baselines, AR, OU, ridge, LightGBM), foundation.py (Chronos-2, Timestral)
src/ipf/evaluation splits.py (folds, holdout lock, paper fold), metrics.py (R², HLN-DM, hit, IC, strategy)
src/ipf/         search.py (exploration), vol.py (realised-vol models), events.py (event windows)
src/ipf/options  black.py (Black-76), study.py (IV vs forecasts, delta-hedged straddle engine)
docs/            modelling_log.md, results_dev.md, results_phase2.md
output/, data_cache/   git-ignored (derived from licensed Bloomberg data)
```
