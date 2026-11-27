# IntradayPrice_forecaster — working rules for Claude

Forecasts 10/30/60-minute changes of TTF, Henry Hub and Brent outrights and
spreads from one year of Bloomberg intraday bars. Read `README.md` and
`docs/modelling_log.md` before changing data, targets or evaluation.

## Run (from this folder)

    .\.venv\Scripts\python.exe -m pytest
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m ipf.cli run --panel p30
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m ipf.cli foundation --panel p30 --model chronos2

The project has its own venv (`.venv`, Python 3.14, torch 2.11 + CUDA 12.8,
chronos-forecasting 2.3) so the shared `..\..\env_local` is untouched.

## Non-negotiables

- **Fixed contracts.** Bloomberg generics roll; never difference a generic
  across a roll. Use `Panel.fixed` / `Instrument.value_at` with the origin's
  contracts. Roll bars come from the volume crossover (`data/rolls.py`).
- **Benchmark is zero.** Skill is OOS R² and the daily-clustered HLN-DM test
  against the no-change forecast. A model passes only on *both* labels
  (`close` and `exec`); the `close` label alone is contaminated by bid-ask
  bounce (see D-005).
- **Holdout locked** from 2026-09-01. Only `--holdout` with
  `IPF_HOLDOUT_SIGNED_OFF=yes` reads it, after the candidate list is frozen in
  the modelling log and the user has signed off.
- **No tuning on test folds.** Hyperparameters are fixed in code; any change is
  logged as a decision with its reason, before the rerun.
- **Negative results are results.** Report failed gates with numbers.
- **No licensed data in Git.** `data_cache/` and `output/` are git-ignored.
- **No installs** without telling the user why.
