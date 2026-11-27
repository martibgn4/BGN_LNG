# Modelling decision log

Format per entry: date · decision · alternatives · rationale · evidence · consequences · revisit?

---

### D-001 · 2026-10-16 · Project location and name
- **Decision:** new self-contained project `BGN_LNG/ttf_forecaster/`, package `ttf_forecaster`, `src/` layout.
- **Alternatives:** extend `NWEBasisModel` or `GasImbalanceModel`; shared library across siblings.
- **Rationale:** siblings are each self-contained research projects with their own config and
  cache; coupling would make reproduction depend on another project's fetch state.
- **Consequences:** some adapter code duplicates sibling patterns. Identifiers are re-used by
  reference (documented provenance), not by import.
- **Revisit:** when productionising — a shared `bgn_marketdata` package would remove duplication.

### D-002 · 2026-10-16 · Python environment
- **Decision:** run in the existing `..\env_local` (Python 3.14.2); `requires-python = ">=3.11"`.
- **Alternatives:** create a 3.11 venv as the brief suggests.
- **Rationale:** env_local already holds pandas, scikit-learn, statsmodels, LightGBM, pyarrow,
  pytest, blpapi/xbbg; creating a new environment means installing packages, which the brief says
  not to do without justification. Code avoids 3.12+ only syntax so 3.11 remains supported.
- **Revisit:** at productionisation (pin a lockfile; CI on 3.11 and current).

### D-003 · 2026-10-16 · pandas, not polars
- **Decision:** pandas 2.x for all frames.
- **Rationale:** installed; scikit-learn/statsmodels/LightGBM interop; every sibling uses it; data is
  small (daily, tens of thousands of rows per series). xbbg 1.x returns polars — we do not use 1.x.
- **Revisit:** if feature building on intraday or vessel-level data becomes slow.

### D-004 · 2026-10-16 · Storage: Parquet via pyarrow; DuckDB optional, not installed
- **Decision:** Parquet files behind a `Store` interface; no DuckDB dependency in v1.
- **Rationale:** pyarrow installed; DuckDB not; nothing in v1 needs SQL. The interface allows a
  DuckDB or database backend later.

### D-005 · 2026-10-16 · Schema validation in-house, not pandera; no new installs
- **Decision:** a small typed column-contract validator in `data/base.py` / `data/validation.py`.
  ruff, mypy, pre-commit, xgboost, catboost, hmmlearn, optuna, mlflow are declared as *optional*
  extras in `pyproject.toml` but not installed.
- **Rationale:** brief forbids installs without justification; the validator needed is ~100 lines.
  XGBoost/CatBoost add nothing to a first test that LightGBM cannot answer.
- **Consequences:** lint/type-check cannot be run until the user approves installing ruff/mypy
  (requested at the data boundary). Tests run.
- **Revisit:** at the data boundary.

### D-006 · 2026-10-16 · Primary targets are excess returns vs the forward, on fixed contracts
- **Decision:** primary targets T3b/T3c (5/20d front-month log return on a single held contract) and
  T5 (delivery excess vs forward). Benchmark = zero excess return.
- **Alternatives:** price levels; continuous-series returns.
- **Rationale:** levels are dominated by persistence; continuous-series returns contain roll jumps
  that are not P&L.
- **Revisit:** no.

### D-007 · 2026-10-16 · Spark credentials via client id/secret env vars
- **Decision:** `.env.example` uses `SPARK_CLIENT_ID`, `SPARK_CLIENT_SECRET`, `SPARK_BASE_URL`;
  the brief's `SPARK_API_KEY` is not used.
- **Evidence:** existing desk code authenticates with OAuth2 client credentials
  (`Utils/utils_spark.py`), which reads exactly these env var names.
- **Consequences:** the tracked `adhoc_scripts/client_credentials.csv` is not read by default
  (security finding in `environment_audit.md`).

### D-008 · 2026-10-16 · Clean backtest = PIT grades A and B only
- **Decision:** grade C features are excluded from the headline backtest; grade B features require a
  publication-lag sensitivity.
- **Rationale:** see `point_in_time_policy.md` §3.

### D-009 · 2026-10-16 · No Level 5 (deep) models in v1
- **Decision:** deep sequence models are out of scope until a Level 1/2 model passes the success
  criteria on at least one primary target.
- **Rationale:** ~5 PIT heating seasons cannot support them; spec §9 stop criteria.

### D-010 · 2026-10-16 · LLM text events: extraction only, reviewed, excluded from clean backtest
- **Decision:** the LLM only extracts and classifies events. A numeric impact stays null unless a verbatim
  quote with a literal mcm/d unit, or a registered asset-capacity reference, supports it. Human review is
  mandatory in v1. Text PIT grades: live = A; historical back-fill = B (24 h review lag, assumed);
  assembled with hindsight = C (the default until shown otherwise). The `text` family is ablation-only
  (`clean_backtest_eligible: false`).
- **Alternatives:** convert MSm3/d, GWh/d or kWh/h to mcm/d with a configured GCV (open question for the user).
- **Rationale:** spec §8; a historical event set assembled after the fact cannot be point-in-time.
- **Governance:** no proprietary text goes to any external model, including Anthropic's API, without a
  recorded user/compliance approval.
- **Source:** llm-news-agent report.
- **Revisit:** once a live UMM archive exists.

### D-011 · 2026-10-16 · Model interface and in-fit tuning
- **Decision:** one `ForecastModel` fit/predict interface (`models/interface.py`); every tuning step
  (alpha, AR order, early stopping, calibration, conformal residuals) happens inside `fit`, using
  time-ordered inner splits from the training tail with a gap of `horizon` rows. `SimpleImputer` always runs
  with `keep_empty_features=True`.
- **Rationale:** information from outside the training window cannot enter a fit; the desk lesson on
  silently dropped all-NaN columns.
- **Consequence / open:** gaps are counted in rows, so the runner must pass a contiguous trading-day grid,
  or purge by `label_known_time` itself (it does). Revisit if rows are dropped inside the training window.
- **Source:** forecasting-agent.

### D-012 · 2026-10-16 · ARIMAX not implemented; ECM gated
- **Decision:** no ARIMAX. With overlapping h-day labels, its autoregressive terms use y(t−1, h), which is
  not known at the origin when h > 1. An AR(p) on lags known at the origin replaces it. The error-correction
  model fits only if an Engle–Granger test on the training window gives p < 0.05; otherwise it refuses.
- **Revisit:** no.

### D-013 · 2026-10-16 · Classifier predictions
- **Decision:** for classification models the PREDICTION_SCHEMA `prediction` column holds P(event), and
  metrics read `prediction`. The optional `prob` column is not used. The threshold and calibration method
  are identified through `model_id`, which hashes the parameters.
- **Source:** forecasting-agent challenge to the contract.

### D-014 · 2026-10-16 · Level 6 ensembles deferred
- **Decision:** the stacking and weighting code exists, with leakage guards, but stays unused until a
  single model passes Levels 1–2 on a primary target (spec §9).

### D-015 · 2026-10-16 · Contract fixes from the data-architecture review
- **Decisions:**
  - `.gitignore` uses `/data/`. Plain `data/` also ignored the source package `src/ttf_forecaster/data/`.
  - In `apply_publication_lag`, an ambiguous wall time (the repeated hour at the autumn DST change)
    resolves to the later, standard-time instant: the conservative choice. It no longer becomes NaT.
  - The resolvers raise `DataError` when rows match in key, revision and `publication_time` but differ in
    value. Row order must never decide the as-of view. `ingestion_time` is the last sort key, and the sort
    is stable.
  - New `resolve_curves_as_of`, so curve reads also go through the point-in-time module (challenge from the
    regime agent).
- **Evidence:** strict-xfail tests in `tests/unit/data_arch/test_pit_edge_cases.py`, now passing.

### D-016 · 2026-10-16 · Daily event_time convention
- **Decision:** a daily fact labelled with date D (settlement date, gas day D, storage day D) has
  `event_time` = D 00:00 Europe/Amsterdam, stored in UTC. The gas-day 06:00 start is a labelling convention
  of the source, recorded in its config, not shifted into `event_time`. Hourly and forecast `valid_time`
  values keep their true instant.
- **Consequence:** the synthetic weather generator (UTC midnight) is aligned during integration.

### D-017 · 2026-10-16 · Observations dated after as_of
- **Decision:** `resolve_as_of` keeps observation rows with `event_time > as_of` when they were published by
  `as_of` (for example, published maintenance schedules). Value-of-today feature helpers
  (`latest_value_per_series`) take only `event_time <= as_of`. The policy wording "data error" applies only
  to series whose config says they cannot be forward-dated.

### D-018 · 2026-10-16 · Regimes
- **Decision:** rule-based score regimes with thresholds fixed in advance in `configs/regimes.yaml`.
  Anti-flicker is a band of 1 plus a minimum duration of 3 days, applied forward-only. Markov and HMM
  features use filtered probabilities only; smoothed output is a diagnostic. The 2021-07..2023-06 crisis
  window exists only as an evaluation label and is rejected on the feature path. T9c uses the hysteresis
  `code`.
- **Accepted weakness:** trailing-percentile indicators stop looking extreme during a multi-year crisis.
  This is accepted and will not be "fixed" with hindsight.
- **Pending:** the gas-fundamentals challenge pass must sign off thresholds and signs before any real-data
  run. The regime CUSUM `h_var` = 12 was set on synthetic data.

### D-019 · 2026-10-16 · Locked holdout fixed in advance
- **Decision:** `holdout.start = 2025-10-01` (`configs/backtests.yaml`), the ~12 months before the audit
  date. It was set before any real data was pulled, so no result can have influenced it.
- **Alternative:** derive the holdout from the data range. Rejected: a derived holdout drifts as data
  accrues and is not a lock.
- **Revisit:** only if the real history ends before 2026-06, in which case the user decides. Never after
  seeing results.

### D-020 · 2026-10-16 · Success criterion 1 tests: DM and Clark–West
- **Decision:** spec §8 criterion 1 stays as written: the per-fold win share must be ≥ 75%, and the
  pass/fail reads the HLN-corrected DM test. Clark–West (CW) is always reported next to it. A result with
  CW p < 0.05 but DM not significant is reported as "population predictability, not demonstrated as
  exploitable". It never counts as a pass.
- **Evidence:** in the backtesting agent's synthetic planted world (β = 0.004, h = 1), OOS R² was +0.1%,
  HLN-DM p = 0.47 and CW p = 0.009. A real but weak signal is invisible to DM.
- **Rationale:** changing the criterion to CW before any result exists would be legitimate. Keeping DM
  as the gate is the more conservative choice for a trading claim, because CW measures predictability,
  not exploitable skill.

### D-021 · 2026-10-16 · Evaluation conventions
- **Fill timing:** next-settlement fill (delay 1); same-settlement execution is refused.
- **P&L:** marked on the held contract only, and a roll trades both legs.
- **Criterion 4 (net Sharpe > 0.5 at 2× cost)** uses NON-overlapping h-day trades (`rebalance_every = h`)
  and must be reported with the top-5% P&L concentration. On the synthetic null world, a daily-rebalanced
  tilt reached a net Sharpe of 0.53–0.70.
- **Costs** (0.025 half bid-offer + 0.005 fee EUR/MWh per side) are ASSUMPTIONS until the user supplies a
  spread history. A regime-scaled cost run is a required sensitivity.
- **Pending:** one tuning-split implementation. Models tune on row-based tails of what the runner passes
  them; the runner purges by `label_known_time` before calling fit. That holds while the training grid is
  contiguous. The software-quality review should check it.

### D-022 · 2026-10-16 · Weather conventions
- **Degree days:** Eurostat convention, HDD = 18 − T when T ≤ 15 °C, else 0; CDD = T − 21 when T ≥ 24 °C,
  else 0. Computed per point, then weighted. The sibling project's "15.5 °C Eurostat" is the UK base.
- **Normals:** for gas year G, resolved as of the start of G (confirmed as the reading of PIT §5.3).
- **Open-Meteo `_previous_dayN` publication:** end of day V−N + 8 h. Conservative; it costs one day of
  lead.
- **Revisions:** NaN, never 0, when no newer run exists.
- **Region weights:** `requires_user_input`.
- **Ensemble features:** live accumulation only; there is no historical archive.
- **CSS/CDS efficiencies:** null until the desk supplies them.

### D-023 · 2026-10-16 · LNG data rules
- **Bloomberg LNG aggregates (`LNGG*`, `AHOY*`):** grade B, usable from D+1 23:00 Amsterdam (transits from
  D+2), with a ±1-day sensitivity. Revision behaviour is unknown until live snapshotting measures it.
- **Spark assessments:** 19:00 London on the release date, grade A [CONFIRM].
- **Arrival forecasts:** built only from destinations and ETAs as declared at the issue time. They are
  grade C until a vintaged vessel source exists, so they are excluded from the clean backtest and appear
  only in a labelled contaminated experiment.
- **Realised arrivals:** kept separately as grade-B observations and used only for the lagged
  forecast-error feature.
- **Usage limits:**
  - An empty netback payload is a hard error.
  - AHOY legs and LNGGTR counts are used only as rolling sums and shares.
  - IKA1/IKD1/IKI1 are never used as raw returns, because they roll.
- **Contract:** realised arrivals and destination statistics are documented backend extensions of
  `LngDataAdapter`, not part of the protocol. `PROVENANCE_COLUMNS` is now public.

### D-024 · 2026-10-16 · Fundamentals and balance
- **Note on references:** section references "§4A–D" in the agent briefs mean the user's original brief
  (§4 Data universe), not `research_specification.md`.
- **Storage:** AGSI via Bloomberg `CGIE*` is grade B at D+2 07:00, with a +1/+3-day sensitivity. Seasonal
  normals use only gas years before min(origin gas year, last-data gas year).
- **Balance:** one GCV, 10.55 kWh/m³ (the GasImbalanceModel decision). The residual is explicit; a missing
  component makes it NaN with a reason; linepack is absorbed in the residual.
- **Projection:**
  - A profile in % of working gas volume, from prior gas years only, adjusted per scenario, plus a seeded
    same-season 10-day block bootstrap.
  - Scenario magnitudes are assumptions awaiting desk sign-off.
  - Scenario-variant columns are deterministic transforms of the normal projection, so they are excluded
    as model inputs and kept for reporting only.
  - H1's "vs scenario-projected path" feature is `storage__proj_eos_dev_vs_normal_pct_pts`.
- **Uninformative or unstable columns:** `storage__normal_*` (pure calendar) and
  `flows__no_utilisation_pct` (sign not identifiable) are excluded from models.
  `storage__policy_required_injection_gwhd` must be capped or logged near the deadline.
- **Flows:** implemented but inert on real data until a Norwegian flow and UMM source exists. H4 is
  blocked on data, not on code.
- **Contract:** the `sign` conversion in `bloomberg_fundamentals.yaml` is applied once, in
  `data/fundamentals.py`, never in the Bloomberg adapter.
- **Seasonal NaNs:** NaN in season-specific features (e.g. `prob_eos_below_*` in winter) is meaningful and
  must not be imputed as 0.

### D-025 · 2026-10-16 · Feature assembly
- **Computation:** features are computed per trading date, with `available_time` = cumulative maximum of
  the inputs' publication times, and joined onto origins with a 7-day staleness cap.
- **Revised settlements:** a revision is used only from its own publication time, never back-filled.
- **Cross-commodity pairing:** pairs are formed by session date on the same delivery month and become
  usable at the latest component publication. Never aligned by calendar date.
- **Interactions:**
  - The feature matrix uses an expanding z-score.
  - `InteractionTransformer` is refitted on training rows inside each fold.
  - Positive means bullish tightness.
  - Grade = worst of the inputs.
- **Leakage canary:** `pipelines.build_features.leakage_canary` (perturb and drop modes, rebuild on
  origins ≤ o, bit-identical required) is the gate a family must pass before it is enabled in
  `configs/features.yaml`.
- **One roll definition:** `contracts/rolls.py` is the canonical roll. `features/prices.py` uses it through
  `return_series_provider`; its own reference splice is a fallback only. Aligned at integration.
- **Placeholders:** the HH netback constants (1.15, 3.0) and the maintenance-season months are
  illustrative [CONFIRM with desk].

### D-026 · 2026-10-16 · Synthetic end-to-end run: what it showed
- **Built:** `pipelines/synthetic_e2e.py` plus the `ttf_forecaster.cli synthetic-e2e` command.
  - Synthetic vendor frames go through the real ingest path into the Parquet store and are read back.
  - Then: point-in-time features, T3 h=5 fixed-contract targets, purged walk-forward, §8 criteria 1–3,
    trading at 1× and 2× cost, immutable run artefacts.
  - Report: `outputs/synthetic_e2e_report.md`.
- **Null world:** every model fails criterion 1, as it should (ridge: HLN-DM p ≈ 0.48, OOS R² ≈ 0.001).
  **But** Clark–West for full vs price-only gave p = 0.014: a false positive in a world with no signal.
  This is direct support for D-020: Clark–West alone never counts as a pass.
- **Planted world:** ridge and LightGBM pass criteria 1–2. So does the **price-only twin**, and
  criterion 3 fails (HLN-DM p = 0.98). Cause: both planted drivers tried, the storage level and the
  flow change, are serially correlated in the synthetic world, so past returns carry them through
  momentum. This is a property of the generator, not a leak (the price features fail in the null world).
- **Consequences:**
  1. The planted world validates criteria 1–2 detection, but it is **not** yet a positive control for
     criterion 3. The model-risk review owns building one (a white, storage-only driver).
  2. The lesson transfers to real data: any persistent fundamental is partly visible in price history,
     so criterion 3 (beat the price-only twin) is the binding test, not criterion 1.
- **Fixes made along the way:** `walk_forward` adds a default zero benchmark to every call, so the
  pipeline keeps benchmarks from the first call only. The software-quality review should decide whether
  `walk_forward` should do this itself.

### D-027 · 2026-10-16 · Target definition corrections (from the market-data review)
- **T1:** the label is the *next* day-ahead assessment (session t+1). As first written, the label was
  already known at the origin.
- **Held contract:** the held contract respects the roll rule (front under R, unless it expires before
  exit). The literal rule held expiring contracts during expiry week.
- **T5:** not emitted for origins on or after the last trading day.
- **Strips:** a strip is used only when every constituent month settles on both dates; otherwise the
  listed contract, otherwise NaN.
- **Expiry rule:** the TTF last trading day is cross-checked against the vendor's `LAST_TRADEABLE_DT`.
  The field is marked known: it is used via `bdp` in `adhoc_scripts/build_india_options_xlsm.py:130`.
  A wrong field fails loudly through `ExpiryMismatchError`.
- **Config:** Bloomberg roots live in `configs/sources/bloomberg.yaml`, not `instruments.yaml`.
- **Open [CONFIRM]:** ICE Endex expiry rule and holidays, `px_settle` = official settlement, the T4
  weekend gas-day treatment, and the NBP quote unit.

### D-028 · 2026-10-17 · Backtesting challenge: decisions
- **`walk_forward(benchmark_factories={})` now means no benchmarks.** Only `None` adds the default zero
  benchmark.
- **Pipeline changes:**
  - Benchmarks are zero, rolling mean (60) and AR on the target's own known lags. Criteria are reported
    both vs zero and vs the best benchmark (lowest pooled OOS MSE, chosen ex post, so conservative
    against the model).
  - Feature coverage selection uses only rows before the first test fold. Previously it used the full
    sample (a PIT §5.4 breach, small in effect).
  - `clean_pit` is derived from the features' PIT grades, never asserted.
  - Breakdowns by year and by PIT rule regime are added.
  - The price-only twin gets its own `feature_hash`.
  - Report caveats: the ex-crisis column means nothing in the synthetic world; planted P&L scales
    with β; a positive DM statistic means the full model is worse.
- **Forecasting agent asked to make `horizon` mandatory and to purge inner, early-stopping and
  calibration splits on `label_known_time`.** The row gap is wrong for T4/T5. This affects model
  selection, not the outer OOS metrics.
- **Clark–West:** before it is quoted even as supplementary, its size must be checked with the actual
  estimators over many null seeds (model-risk).
- **Minimum outputs for any real-data result:**
  - backtesting challenge §4: per fold vs zero and vs best benchmark, DM + CW and the number of specs
    tried;
  - by year and regime, with and without the crisis, and with the best year dropped;
  - lag sensitivity, canaries, PIT grades;
  - trading at 1× and 2× cost plus regime-scaled cost;
  - calibration by regime;
  - full provenance.

### D-029 · 2026-10-17 · Gas-fundamentals physical review: decisions
- **Interaction sign bug** (products of z-scores make warm-and-full "bullish"): every leg becomes
  one-sided (relu) before multiplying. The real input columns replace the placeholders.
  Low wind × demand is replaced by residual-load revision × gas-in-merit. The terminal interaction is
  redefined as no spare capacity × high arrivals. Expiry × prompt stress uses a deseasonalised M1–M2.
  (Feature-engineering agent.)
- **Regimes:**
  - storage z in % of working gas volume with a 2.5 pp floor and ≥ 3 prior gas years;
  - the gas-year boundary bug is fixed;
  - M1–M2 is scored as a deviation from the same-month normal;
  - price + vol contribution is capped at +2, and tight or crisis requires a physical indicator;
  - the price percentile is relabelled "market stress" (504 days);
  - the freight-adjusted Spark arb replaces raw JKM–TTF. (Regime agent.)
- **Expected feature signs are pre-registered** in `docs/feature_signs.md`.
- **Price-derived columns count as price information in the criterion-3 twin:** spark, dark and switch
  spreads, and cross-commodity spreads against TTF.
- **The price-only twin always includes the curve family.** Storage levels are expected to be priced,
  so the incremental candidates are flow surprise vs normal, tail probabilities, the policy gap, and
  storage × weather-revision.

### D-030 · 2026-10-17 · Runner passes label_known_time into model fits
- **Decision:** `walk_forward` passes `label_known_time` (aligned to the training rows) to every model whose
  `fit` accepts it. Inner CV, early stopping, calibration and conformal tails then purge by when labels
  are known, not only by a row gap. `horizon` is now mandatory in every model.
- **Effect on the synthetic planted world:** ridge's fold win share fell from 0.83 to 0.67, so ridge no
  longer passes criterion 1; LightGBM and the price-only twin still pass. Reported as measured.
- **Invariant check:** across 4,662 full-run predictions, `train_end > origin` occurred 0 times and
  `label_known_time ≤ origin` occurred 0 times.

### D-031 · 2026-10-17 · Software-quality review: decisions
- **`success_criteria.min_folds = 4`.** Below that, criterion 1 is "not evaluable" and fails.
  Evidence: a 2-fold synthetic NULL world "passed" (HLN-DM p = 0.004).
- **Run manifest config hash** now covers every resolved config (pipeline, features, models,
  backtests, targets, instruments, regimes).
- **Still open, assigned:**
  - SQ-01 credential file tracked in the parent repo: **user action**.
  - SQ-04 thread `config_dir` through every loader in `run_world`: orchestrator.
  - SQ-05 reconcile the power/coal/EUA/FX ids between `power.yaml` and `bloomberg.yaml`: market-data and
    weather-power. Until then, power price features cannot resolve.
  - SQ-06 wire `return_series_provider` to `contracts/rolls.py`, with holidays from `instruments.yaml`.
    Today the two rolls agree on 1,565 synthetic sessions.
  - SQ-07 one tuning-split owner.
  - SQ-09 run_id derived from the config hash.
  - Git SHA and package versions in the manifest; a lockfile frozen from env_local before the first
    real result.
- **Accepted:** no module rejected; two runs are bit-identical; 0 Future/DeprecationWarnings.

### D-032 · 2026-10-17 · Model-risk review: decisions
- **No feature leak found.** The leakage canary (perturb and drop modes, check origins on DST days)
  passes on every family:
  - price, curve, cross_commodity, calendar, interactions;
  - storage, flows, lng, weather, power;
  - regime, including filtered Markov;
  - text.
- **F1, month-based horizons (High).** T4/T5 store `horizon` in months, while overlap is ~21 sessions per
  month. Until fixed, **T4/T5 must not be run.** The model horizon, `make_target_lags` and the DM/CW HAC
  lag must use `label_overlap_rows + 1`, never the month count. Owners: backtesting and forecasting
  agents. T3 (session horizon) is unaffected.
- **F4, Clark–West size.** ridge 11% vs OLS 5% at nominal 5% (100 null replications). This confirms D-020:
  DM is the only gate, and CW is printed with a size caveat.
- **F5, short-window ridge overfit.** An inner-CV alpha of 3e-4 at p/n ≈ 0.14 gave a pooled OOS R² of −1.2.
  Required before real data:
  - a minimum penalty or one-standard-error alpha rule (forecasting);
  - drop one of each near-duplicate curve pair, e.g. `curve__sum_minus_win` / `curve__win_minus_sum`
    (feature engineering).
- **F6, criterion 3 is under-powered.** Same 5%-of-variance signal: it fails over 2.5 years (DM
  p ≈ 0.47), passes over 7 years. Spec amendment: a failed criterion 3 is reported with a power estimate
  and is not by itself evidence of "no fundamental effect" (stop criterion §9 then needs ≥ 5 years).
- **F7, executable label (Medium; adopted).** Criteria 1–3 score r(t, t+h), but trading fills at t+1.
  A signal priced at the next settlement scores as skill and cannot be traded. Spec amendment:
  criteria 1–3 are reported on both labels, and **a pass requires the executable label
  r(t+1, t+1+h)** (`diagnostics.delay_targets(1)`). The synthetic planted world is exactly this case.
- **F8, weather run visibility flips with DST at the 19:00 origin.** Real availability times must be
  evidenced (weather-power agent).
- **F9:**
  - add missingness indicators for MNAR features;
  - register the regime family for ablation;
  - DA `event_time` convention vs D-016.
- **Positive control for criterion 3:** a white storage driver passes for 2 of 3 seeds; the failing seed
  is the F5 overfit.

### D-033 · 2026-10-19 · Pre-real-data remediation (D-031 / D-032 must-close items)
Implements the blockers and majors that had to close before any real-data run. Nothing live was
called, no identifier was added, nothing was installed or committed. Synthetic results are reported
as measured; the `null` world still has no criterion-1 pass.

- **F1, session horizon (D-032).** `targets/common.py` now owns `label_overlap_rows` (re-exported by
  `evaluation/diagnostics.py`) and `session_horizon(targets, declared)` = overlap + 1.
  `session_horizon` refuses a declared horizon that disagrees with the overlap, which is what a
  month count looks like. Used by:
  - `pipelines/synthetic_e2e.py`: the model horizon is derived after the targets are built;
  - `evaluation/statistical_tests.py:session_hac_lag`: DM / CW HAC lag = h − 1;
  - `models/baselines.py:lag_horizon`: the `make_target_lags` horizon.
  T4/T5 stay unrun. T3 is unchanged (overlap = h − 1, so session horizon = h).
- **F5, short-window ridge (D-032).** The active fix is the minimum penalty.
  - `models/linear.py`: `min_alpha` floors the penalised-linear grid (values below it are dropped; an
    all-below grid raises). Default 0 in code; `configs/models.yaml` sets `min_alpha: 1e-2` for ridge
    and ridge_family_pca. The F5 failing alpha (3e-4) is below the floor.
  - Curve pair: `curve__win_minus_sum` dropped; `curve__sum_minus_win` kept (corr −0.99, disjoint
    NaN patterns).
  - The strict xfail in `tests/unit/model_risk/test_positive_control.py` is removed. The probe now
    passes as a plain test with the floor.
  - **One-standard-error rule: implemented, tested, NOT the default.** `grid_search_time_cv(rule="one_se")`
    exists and is unit-tested, but `selection` defaults to `"min"` everywhere. Reason: with
    `one_se` and `min_alpha`, the **short null world** (integration test, 4 outer folds) gave ridge a
    criterion-1 pass (fold win share 0.75, HLN-DM p 0.042), a false positive. With the floor alone,
    ridge fails (p 0.46), as it did before. The review allowed either remedy; the floor is the minimal
    change that addresses the documented failure. One-SE was not kept because it was not needed for
    it and it adds shrinkage that the null world punishes. Single draw, single seed: this is evidence
    of how the rule behaves here, not a size study.
  - No test threshold was changed for F5. An intermediate threshold change in
    `test_diagnostics.py` was reverted when the floor-only fix kept the toy signal above 0.1.
- **F7 / amendment A1, executable label.** `pipelines/synthetic_e2e.py`:
  - `_executable_predictions` re-scores the same forecasts on `delay_targets(targets, 1)`. Models are
    not re-fitted on the shifted label; this is a conservative check, not a re-estimation.
  - `WorldResult.criteria_exec`, `price_only_test_exec` and `headline_pass` are new.
  - `headline_pass` = criteria 1 and 2 pass on BOTH labels. Criterion 3 is reported on both labels.
  - `reporting/research_report.py` shows the headline table, the executable criteria table and the
    executable criterion-3 line.
  - Synthetic result (`outputs/synthetic_e2e_report.md`, regenerated after the F5 change). `null`:
    no headline pass (ridge and lightgbm fail); criterion 3 HLN-DM p = 0.53 on r(t, t+h) and 0.51
    on r(t+1, t+1+h). `planted`: lightgbm passes the headline (both labels); ridge fails; the
    price-only ridge twin passes criterion 1 on r(t, t+h) (it is not in the headline table, which covers
    the full models only); criterion 3 HLN-DM p = 0.96 on r(t, t+h) and 0.93 on r(t+1, t+1+h), i.e. the full model
    does not beat its price-only twin in this planted run. All numbers are SYNTHETIC and are not
    evidence about TTF.
- **SQ-04, config_dir threaded.** `run_world` passes `config_dir` to `CurveContext.from_curve`,
  `make_model` (pipeline, benchmarks, price-only twin), `SplitConfig.from_config`,
  `TradingConventions.from_config`, `load_regime_config`, the feature config
  (`features.yaml` from the directory) and the price family's roll provider. The manifest hash
  (`full_cfg`) is unchanged in this entry; widening it is SQ-02, not done here.
- **SQ-05, source ids (single owner = `bloomberg.yaml`, no tickers invented).**
  - `power.yaml` no longer defines the five duplicated series. `features.prices` now references
    `price.power_de.base_m1_eur_mwh`, `price.ttf.m1_eur_mwh`, `price.coal_api2.m1_usd_t`,
    `price.eua.front_eur_t` and `fx.eurusd.spot_usd_per_eur`.
  - `bloomberg.yaml` gains `price.ttf.m1_eur_mwh` (`requires_discovery`, no ticker). It is the TTF M1
    settle from the curve store; no adapter serves it yet.
  - **EUA decision:** front, not Dec. `bloomberg.yaml` has no Dec EUA id and none is invented; a Dec
    series needs a user-supplied identifier.
  - Open: until an adapter serves these series, power price features still cannot resolve live. The
    config test enforces the single owner and that the references resolve in the config, not that a
    vendor serves them.
  - Test: `tests/unit/model_risk/test_review_remediation.py`.
- **SQ-06, roll splice.** `contracts/rolls.py:canonical_front_series` wraps `targets.common.CurveContext`:
  - the same chain, roll rule R (`targets.yaml`) and session calendar (`instruments.yaml`) as the targets;
  - availability and PIT grade come from `features.prices.prepare_curve`, so the reference
    availability semantics are kept;
  - `front_month` is the delivery start of the front contract on each observed trade date.
  `configs/features.yaml: price.params.return_series_provider` now points to it. The reference
  splice in `features/prices.py` remains as a cross-check (set the key to null to run it).
  `features.common.holidays` equals `instruments.calendars.TTF.future_holidays` (both `[]`); a test
  pins the equality, since the price family's `holidays` no longer affects the provider.
- **Tests.** Changed test code:
  - `test_prices.py::test_curve_features_and_strip_weights` now checks `sum_minus_win` against an
    origin whose following winter is in the fixture (its old check used `win_minus_sum`, removed);
  - `tests/unit/weather/test_power_features.py` builds its synthetic price observations under the
    owned ids (SQ-05);
  - `test_positive_control.py`: xfail marker removed.
  New tests: `tests/unit/model_risk/test_review_remediation.py`.
  Result after the final change: full suite **685 passed, 0 xfailed** (673 passed + 1 xfail before; +11 new
  tests, the xfail is now a plain test). `outputs/synthetic_e2e_report.md` regenerated with
  `python -m ttf_forecaster.cli synthetic-e2e` (run with `PYTHONPATH=src`).
- **Not done (out of this brief):** SQ-02 manifest hash and code version, SQ-07 single tuning split,
  SQ-09 run_id from the config hash, SQ-01 credential (user action), F6 power analysis.

### D-034 · 2026-10-19 · User-supplied tickers, Bloomberg discovery, power sources
- **Inputs:**
  - User instruction (2026-10-19): use the found API2 and EUA candidates; German power `DEDAILY`;
    Dutch power `DFB`; TTF day-ahead = exchange spot index; no bid/ask; volume and OI via the API.
  - The user asked for Bloomberg and online research on power fundamentals, and for "decent"
    assumptions elsewhere.
- **Method:** read-only `//blp/instruments` discovery plus reference-data checks (NAME, PX_LAST,
  LAST_UPDATE_DT, QUOTE_UNITS) on 2026-10-19. **No history was pulled**, so history depth is
  unverified everywhere.
- **Accepted as given:**
  - API2 = `XA1 Comdty` (live, OI 2,267).
  - EUA = `MO1 Comdty`: this is the Dec26 benchmark (OI 308k), so it covers the Dec-vs-front question.
  - TZT `px_volume` and `open_int` are live.
  - Bid/ask is marked NOT AVAILABLE; costs stay assumptions.
- **User tickers that did not work as given, and the substitutions:**
  - `DEDAILY` resolves to Nasdaq "NOMX DE Base Futures Day", but there is **no price and no update date**
    on the index or on its dated contracts: not entitled, or dormant. Kept on record as
    `price.power_de.daily_eur_mwh` (requires_user_input).
    - German M1 = `FPA2 Comdty`. FPA is EEX German Base Month, OI 4,951, listed 2016. FPA1 is the
      current delivery month, so M1 is FPA2 (assumption, to confirm).
    - German day-ahead = `ELGBDAHD Index`.
  - `DFB` is the EEX Dutch Power Base **Week** future. Registered as `price.power_nl.base_w1_eur_mwh` =
    `DFBAW Comdty`. `DFB1 Comdty` is a USD/RIN future.
    - Dutch M1 = `ELHB1MON Index`, a Bloomberg OTC assessment chosen over the thin EEX KGR (OI 6) and
      ENDEX DUB (OI 155).
  - The ICE Endex TTF spot index `TTFDDAHD` stopped on 2020-09-29.
    - TTF day-ahead = **EEX EGSI `EGSITFAD Index`**, the exchange spot index, live.
    - Cross-check: `EEDATTF1 Index` (PEGAS day-ahead).
    - Balance-of-month = `TTFGBOM Index`.
    - Implied vol = `FJS1 Comdty` `hist_call_imp_vol` (assumption: approximates front ATM).
- **Power fundamentals:** new `configs/sources/bloomberg_power.yaml` with 15 live series:
  - DE wind on/offshore EEX forecasts and actuals; DE solar day-ahead for 3 of 4 TSOs and actual;
  - DE load actual; FR nuclear generation;
  - weekly reservoirs for NO, SE, CH, AT, FR.
  - All grade B. Forecasts are conservatively usable only from D 08:00, which loses the day-ahead
    lead until Bloomberg's update time is measured.
- **Not on Bloomberg:**
  - German load forecast;
  - French nuclear availability (only generation, used as a labelled proxy);
  - TransnetBW solar (dead since 2021);
  - live capacities.
  - Dead series not used: Nord Pool `NPER*` reservoirs (stopped 2025-02), `TGD DE` gas burn (2011),
    and the `PZ*` capacity series (no data).
- **Best online sources (`power.yaml non_bloomberg_sources`):**
  - ENTSO-E Transparency API: load forecast A65, wind/solar forecast A69, capacity. Free token needed.
  - SMARD (CC BY 4.0).
  - EDF REMIT archive since 2015. Its original timestamps make a **grade-A** history of French nuclear
    availability possible.
  - ENTSO-E and SMARD forecasts are overwritten, so they are grade B unless snapshotted from now on.
- **Assumptions:**
  - gas plant 45% on a GCV basis (50% NCV × 0.901), consistent with GCV-priced TTF;
  - gas emission factor converted to GCV, 0.182 t/MWh;
  - coal plant 38% on an NCV basis, consistent with API2's 6,000 kcal/kg NAR.
- **Open:**
  - `power.yaml derived:` (wind = onshore + offshore, MW→GW, the 3-TSO solar sum, the reservoir sum) is
    declared but **not implemented**: no derivation step exists in the data layer. Until it does, the
    power features stay NaN with a flag.
  - FR nuclear availability, the DE load forecast and full-coverage DE solar need non-Bloomberg
    connectors.

### D-035 · 2026-10-19 · TTF expiry: vendor LAST_TRADEABLE_DT is authoritative
- **Evidence:** from the authorised pull, vendor last-trade dates for 159 TZT contracts (2015-02 to 2028-04).
  - The configured rule (2 business days before delivery, weekdays only) matched **151/159**.
  - The 8 misses all involve England bank holidays: Good Friday, Spring BH, Summer BH. TTF *settles* on
    Spring and Summer BH, but expiry skips them from 2020; in 2015–16 the same holidays were counted
    as business days (2015-09 expired 28 Aug, 2016-06 on 30 May).
  - No single holiday calendar reproduces the history. Tested: an `exchange_calendars` XLON calendar
    also adds year-end closures that are not bank holidays.
  - The 33 weekdays without any TTF settlement since 2015 are all London holidays.
- **Decision:**
  - `instruments.yaml hubs.TTF.expiry.vendor_authoritative: true`. Listed contracts use the vendor
    date. Rule disagreements go into `contract_metadata(...).attrs["expiry_mismatches"]`, not an error.
  - Without vendor data (projection beyond the listed strip) the rule plus the hard cross-check still
    apply.
  - The trading-session calendar stays empirical (dates with a settlement).
- **Effect:** targets and rolls on real data use the true expiry of every contract. For the 8
  contracts, the rule alone would have mis-dated expiry week by one session.

### D-036 · 2026-10-19 · Real-data H1 runner
- **Refactor:** `synthetic_e2e.evaluate_bundle()` now holds pipeline steps 3–7. Synthetic `run_world`
  and the real runner share it unchanged. Behaviour is preserved: 34/34 integration and remediation
  tests, including the null-world and determinism checks.
- **Real runner:** `pipelines/real_h1.py` plus `cli real-h1`. It reads only the git-ignored
  `data/live` store and passes vendor contract metadata to the targets. Settings: `is_synthetic=False`,
  first origin 2016-01-01, horizons 5 and 20 (T3b, T3c). The holdout from 2025-10-01 is excluded by
  the splitter.
- **Report:** the real-data banner replaces the synthetic one, and the synthetic-only caveats are
  suppressed.
- **Storage data note:** EU working gas volume rises 579 → ~1,110 TWh over 2010–2016. That is GIE
  reporting coverage, not capacity, so storage features use % of WGV; TWh normals before 2016 are not
  comparable. The identity ΔInventory vs injection − withdrawal has p95 |residual| ≈ 660 GWh/d
  (perimeter, revisions, GCV); it is not used as an input.

### D-052 · 2026-10-19 · Derived power series implemented (D-034 `derived:`)
_Renumbered 2026-10-20 from a duplicate D-035; all other references to D-035 mean the expiry entry._
- **Decision:** the `derived:` block of `configs/sources/power.yaml` is implemented in
  `src/ttf_forecaster/data/derived.py` and applied inside `features/power.py` (`build_power_features`).
  Each GW / GWh id is built from its raw MW / MWh components, with the rules below. `power.py`
  templates are unchanged.
  - **event_time:** the components' shared event time. A component with no row at an event time
    gives NaN for that event time, never a partial sum.
  - **publication_time:** the latest publication among the component rows of that vintage. A derived
    value is never visible before its last component is published, including revisions.
  - **pit_grade:** the worst grade among the component rows of that vintage. Grade C propagates and
    is excluded by the readers' default `resolve_as_of`.
  - **unit:** from the id suffix (`_gw` -> GW, `_gwh` -> GWh). Components must carry MW / MWh, and
    the scale must be 0.001, or the config is refused.
- **Forecast view:** `power.py` reads wind and solar forecasts from `bundle.forecasts`, so the two
  `schema: forecast` ids are also exposed as FORECAST_SCHEMA rows. `valid_time` is the market-local
  day at UTC midnight (the daily convention of `features/weather.py`). `issue_time` = publication.
  The OBSERVATION_SCHEMA rows are kept as specified.
- **Alternatives:**
  - Derive at ingest and store GW rows: rejected. It would freeze a derivation into stored vintages
    and duplicate ids.
  - Sum at feature time inside each feature: rejected. The as-of logic would be repeated per feature.
  - Stamp the derived vintage at its **earliest** component publication: rejected. It lets the sum be
    seen before the last component is published. The canary catches it (positive control in tests).
- **Method:** the derived vintage at each publication step is the as-of state of the components, the
  same rule as `resolve_as_of`. It is computed in a vectorised form. A test checks it against
  `resolve_as_of` at every 2 hours over random vintages and gaps.
- **Evidence:** `tests/unit/data_arch/test_derived_power.py` (26 tests, all SYNTHETIC): sums and
  scale, NaN for missing components, publication = latest component, revisions, grade, unit guards,
  the forecast view, power-builder wiring, and the leakage canary on the power family with raw MW
  components. The canary passes; the positive control fails as intended.
- **Test fixtures changed:** `tests/unit/weather/test_power_features.py` and
  `tests/unit/model_risk/test_leakage_audit.py` fed the GW ids straight into the bundle. The builder
  now refuses a bundle that already carries a derived id, so those fixtures now supply the raw MW
  components. The forecast components have an earlier vintage (revision 0, two days out) and the
  day-ahead value (revision 1). Expected feature values are unchanged.
- **Consequences / open:**
  - **Publication lag blocks the forecast features on real data.** `bloomberg_power.yaml` stamps the
    EEX day-ahead for day D at D 08:00. The renewables window is day D+1 at origin D-1 19:00, so no
    window origin can see it. The wind, solar and residual-load features therefore stay NaN until
    Bloomberg's update time is measured and the lag is changed (D-034). This is the intended
    conservative behaviour, not a derivation fault.
  - **Revisions need prior vintages.** One day-ahead value per day gives no earlier vintage, so the
    `*_rev_gw` features are NaN. Snapshotting from now on is the only route.
  - **Vintages = revisions.** `OBSERVATION_SCHEMA` has no forecast-run dimension, so successive
    runs for the same day must be stored as successive revisions of that event time.
  - **Timezone convention (not fixed here).** The Bloomberg adapter stamps daily values at Amsterdam
    midnight (22:00 or 23:00 UTC the day before). `features/power.py` reads observations on UTC
    days. The forecast view normalises its valid day, but the actual series (`_gen_gw`,
    `nuclear_avail_gw`, hydro) keep the adapter's stamp and are shifted one day in the normals.
    Needs a decision before real data.
  - Not yet run against live data. No vendor call was made.

### D-037 · 2026-10-19 · H1 RESULT on real data: storage does NOT beat the forward curve (T3, h = 5, 20)
- **Run:** `cli real-h1` (run ids `real_T3_h5_v4`, `real_T3_h20_v4`; v2 and v4 give identical numbers, same
  code before the report-only fix).
  - Origins 2016-01-01..2025-09 (holdout locked); 2,781 origins (h = 5), 2,766 (h = 20); 18 outer folds.
  - Families price + curve + calendar + storage; 55 features, all grade A/B (`clean_pit` true).
- **Criteria 1–2:** no model passes for either horizon, on either label, against any benchmark. The
  zero (forward) benchmark is also the best benchmark at both horizons.

  | h | model | fold win share | HLN-DM p | OOS R² vs zero | OOS R² ex-crisis |
  |---|---|---|---|---|---|
  | 5 | ridge | 0.50 | 0.63 | −0.010 | −0.029 |
  | 5 | lightgbm | 0.39 | 0.79 | −0.009 | −0.014 |
  | 5 | ridge price-only | 0.50 | 0.75 | −0.008 | −0.006 |
  | 20 | ridge | 0.47 | 0.93 | −0.203 | +0.037 |
  | 20 | lightgbm | 0.35 | 0.97 | −0.055 | −0.140 |
  | 20 | ridge price-only | 0.47 | 0.87 | −0.146 | −0.052 |

  AR on own lags and the rolling mean also lose to zero: −0.018 / −0.029 at h = 5.
- **Criterion 3 (storage vs price-only twin):**

  | h | HLN-DM p | DM statistic | executable-label p | Clark–West p |
  |---|---|---|---|---|
  | 5 | 0.52 | 0.05 | 0.46 | 0.26 |
  | 20 | 0.65 | 0.39 (full model worse) | 0.67 | 0.033 |

  - The h = 20 Clark–West p of 0.033 is the pattern D-020/D-032 F4 warn about (ridge CW over-rejects
    at 11% under the null). It does not count.
- **Stability:**
  - Single-year OOS R² swings between about −0.9 and +0.17 at h = 20. The h = 20 ridge loss is
    concentrated in one fold-year (OOS R² −0.90).
  - The positive ex-crisis R² for ridge at h = 20 (+0.037) sits next to −0.20 all-in: not a stable
    edge.
- **Trading** (non-overlapping h-day trades, assumed costs):
  - Net Sharpe 0.01–0.13 at h = 5.
  - h = 20: ridge 0.29, lightgbm −0.05.
  - All far below criterion 4's 0.5, and P&L is concentrated (top-5% days ≫ total).
- **Conclusion (per spec §9):** with daily EU storage features (level, % full, deviation vs normal,
  injection vs normal, projected end-of-season, threshold probabilities, policy gap), H1 is **not
  supported** at 5 and 20 days. This is consistent with D-029: storage levels are public, watched
  daily and largely priced.
  - Per spec amendment A5 this is a **failed result, not merely "inconclusive"**: the history is
    ~10 years, more than the 5-year power threshold.
  - The stop criterion applies to H1 in this form. Do not tune features, add interactions or switch
    estimators on this sample to rescue it; any further storage test needs a NEW pre-registered
    hypothesis (e.g. storage × weather-revision, H2 × H1), judged on the same harness.
- **Caveats:**
  - storage is grade B (no vintages);
  - costs are assumptions;
  - executable-label scores reuse the fixed-label forecasts;
  - the holdout is untouched and stays locked.

### D-038 · 2026-10-19 · Spark credential file stays in Git (user decision)
- The user decided that `adhoc_scripts/client_credentials.csv` stays tracked in the parent repo for now.
  SQ-01 is closed as accepted risk. This project still reads Spark credentials from env vars and never
  reads that file.

### D-039 · 2026-10-19 · Bloomberg discovery and authorised live pull (Task 1 and Task 2)
- **Authority:** user instruction 2026-10-19: live pulls of `known` series and read-only discovery. The
  pulls used a temporary copy of `configs/` with `live_calls_authorised: true`. The committed
  `configs/local_data_sources.yaml` stays `false`. Data went only to the git-ignored `data/live/` store.
- **Pulled (all returned data unless noted):**
  - 128 observation series from 2011 (or from when the series exists): 103 existing `known` series, 16
    fundamentals and LNG series added the same day, 6 weather station series, 2 Amprion zone load series,
    1 Bacton IUK flow. Earlier-year gaps are empty responses before each series' first date, not errors.
  - Monthly curves 2015 to 2026, monthly root only: TTF volume and open interest (129,279 rows),
    JKM, HH, Brent, NBP, TTF_USD settle (51k to 70k rows each).
  - Contract metadata (vendor LAST_TRADEABLE_DT) for HH, NBP, TTF_USD (159, 159, 130 contracts).
    JKM and Brent have no expiry rule, so their 159 vendor dates each are saved raw under
    `data/live/vendor_expiry/`, not as contract metadata.
  - **Failed:** THE, PEG, PSV, PVB, VTP monthly settle (no data for any year). See Evidence 2.
- **Evidence:**
  1. **Expiry (D-035 applied to HH, NBP, TTF_USD).** Vendor LAST_TRADEABLE_DT against the configured rule:
     TTF 8 of 159 (already authoritative), HH 14 of 159, NBP 10 of 159, TTF_USD 21 of 130. The HH and NBP
     misses are one-session holiday effects of the same kind as D-035. The TTF_USD misses are larger
     (2015-03 contract: rule 26 Feb, vendor 16 Mar), so that root's rule does not describe it.
  2. **THE, PEG, PSV, PVB, VTP.** The configured monthly ticker rule (2-digit year, period suffix, e.g.
     `NCGF26M Comdty`) returns "Unknown/Invalid Security". The Terminal's working form is 1-digit year plus
     `M` (e.g. `NCGX6M Comdty` = Nov26, verified, LAST_TRADEABLE_DT 2026-10-29). That form has data only for
     the listed contract: no rows for 2011, 2016 or 2021. Other forms tried (`NCGX16M`, `NCGX26M`,
     `NCGX16`, `NCGX6`) returned nothing either.
  3. **Revisions.** Bloomberg revised 18 TTF volume rows (last trade day) between two pulls on the same day.
     The store keeps the first vintage (`on_conflict="keep_existing"`, reported in the pull log).
  4. **Anomaly, Amprion load.** `power.de.amprion_load_fc_mw` peaks at 31,863 MW against 19,279 MW for the
     actual of the same zone; 5 outlier-suspect rows. Not used until the unit or period is checked.
- **Decisions:**
  1. `configs/instruments.yaml`: `vendor_authoritative: true` for HH, NBP and TTF_USD (the same policy as
     TTF). Mismatches are reported in this entry. The rule itself is unchanged.
  2. JKM and Brent: no expiry rule (`requires_user_input`). Raw vendor dates only. Not used for targets.
  3. THE, PEG, PSV, PVB, VTP: **not pulled and no ticker rule changed.** The 1-digit-year form cannot give
     history without a decision on how to map the year, and changing the rule for five hubs is a
     vendor-identifier decision. A user action is listed in `docs/bloomberg_discovery.md` section 3, item 6.
  4. New `known` series, each with cited provenance, unit, `pit_grade: B` and a conservative lag:
     - `bloomberg_fundamentals.yaml`: 8 flow series (Gassco totals, Norway to Germany, UK and others;
       Dornum; Russia to CE and SE Europe; Bacton IUK), 2 production (NL daily; Troll monthly), 1 demand
       (German SLP weekly), 6 WSI station temperatures (observed only).
     - `bloomberg_lng.yaml`: 6 terminal series (Montoir, Dunkerque, Swinoujscie, Rovigo, Bilbao regas,
       Zeebrugge net entry).
     - `bloomberg_power.yaml`: 2 Amprion zone series (forecast and actual), labelled zone-only.
  5. Known series with no usable history are kept `known` in config, with the history start recorded in
     `docs/bloomberg_discovery.md`: DFBAW weekly (20 rows, active contract only), FJS1 implied vol (from
     2025-10-31), NLGDMINH (from 2022-07).
  6. `tests/unit/fundamentals/test_data_fundamentals.py`: the provenance assertion accepts "Bloomberg
     discovery" as well as "GasImbalanceModel". The intent (a known series must cite where it came from)
     is unchanged.
- **Effect:** the live store now holds the full known-series set, except the five hubs above. Nothing was
  modelled: no model, feature, target or backtest was run or changed, and the stored H1 outputs (D-037) are
  not regenerated.
- **Open:** the 14 gaps and the to-do list in `docs/bloomberg_discovery.md` section 3 (German national load
  and solar forecasts, French nuclear availability, European HDD and temperature forecasts, historical
  THE/PEG/PSV/PVB/VTP tickers, DFBAW history, FJS1 history, Grain and Huelva send-out, UK production,
  TurkStream, Medgaz/Transmed, pre-2020 Gassco totals).

### D-040 · 2026-10-19 · THE, PEG, PSV, PVB, VTP monthly history: ticker forms resolved, pulled, post-expiry rows dropped
- **Trigger:** orchestrator follow-up. D-039 had recorded "no monthly history" for these five hubs. The cause
  was ticker naming, not missing data. Re-verified here with short bdh windows before any change.
- **Evidence (bdh PX_SETTLE, 2026-10-19):**
  - THE is ICE Endex root `LFT` with the TZT 2-digit rule: `LFTX16` 2016-10-03..07 (5 rows, 15.82), `LFTX21`
    2021-10-04..08 (5 rows, 96.84), `LFTX26` 2026-10-01..08 (6 rows, 74.98). `LFTX6` also returns the live
    contract (6 rows) but nothing for 2016. The 2-digit form works in every window.
  - PNX/EEX hubs: the listed contract is root + month + 1-digit year + `M` (`NCGX6M`, `PSRX6M`: 2026 only).
    An expired contract is root + month + 1-digit year + `M` + 2-digit year (`PNGX6M16` 15.88, `PSRX1M21` 96.68,
    `NCGX6M16` 15.65). The listed form returns nothing for 2016 or 2021.
- **Decisions:**
  1. `configs/sources/bloomberg.yaml`: THE moved to root `LFT`, `period_suffix: false`, monthly root only. The
     PNX `NCG` form is kept as a documented alternative. Q/S/Y LFT roots are not verified and are not configured.
  2. PEG, PSV, PVB, VTP: `ticker_form: pnx`, monthly roots only (PNG, PSR, PXB, CEG). Q/S/Y are refused for the pnx form.
  3. `contracts/futures.py`: `BloombergCurveIds.form`. `bloomberg_ticker_candidates` returns the listed and
     expired tickers for a pnx contract. `parse_bloomberg_ticker` accepts only the expired form (the listed form
     has no decade). `bloomberg_ticker` refuses pnx hubs and points to the candidates.
  4. `data/bloomberg.py` (live adapter). Curve pulls request both candidates. A contract with data under one
     form uses that form. Under both: if the two series agree on every common day, one security, the expired
     form is kept. If they disagree, the pull raises. Static reference data (`LAST_TRADEABLE_DT`) uses the expired
     form whenever it has a value, because the listed 1-digit form can name a later security once expired
     (PEG.M.2015-12 disagreed). `last_ticker_counts` records which ticker resolved each contract.
  5. **Post-expiry rows dropped before ingest (counts):** THE 1, PEG 2,134, PSV 2,157, PVB 1,685, VTP 2,288. Rows
     dated after the vendor last-trade date carry a flat, carried-forward value (PEG.M.2017-12: 13 rows at 20.78
     after 2017-11-28). TTF, TTF_USD, HH, NBP, JKM and Brent have none. The five curve partitions were rebuilt
     from this session's pulls only (the raw pulls stay in the raw layer).
  6. Vendor-authoritative expiry (D-035) for the five hubs in `configs/instruments.yaml`. Mismatches vs the
     configured rule: THE 9 of 159, PEG 19 of 158, PSV 4 of 151, PVB 2 of 95, VTP 7 of 122.
  7. Not changed: the committed `local_data_sources.yaml` (still false), targets, features and models.
- **Pulled (store totals):** THE 71,139 settle rows, 159 contracts; PEG 19,850 rows, 158 contracts; PSV 16,958, 151;
  PVB 13,748, 95; VTP 16,476, 122. Contract metadata: THE 159, PEG 158, PSV 151, PVB 95, VTP 123.
- **Open (not resolved here):**
  - PNX hubs carry many settles below 0.5 EUR/MWh (PEG 2,205 rows across 61 contracts; PSV 3,425 / 62; PVB
    1,665 / 42; VTP 1,682 / 45) and repeated values. These are not removed. They need a liquidity or price-floor
    rule decided before any PNX curve feature.
  - VTP metadata lists 123 contracts, the curve has 122: one contract has only post-expiry rows.
  - THE Q/S/Y LFT roots are unverified.
- **Effect:** the five hubs are now pullable with a verified form and can feed the curve store. Nothing was
  modelled. The H1 result (D-037) and all stored features are unchanged.

**D-040 addendum (2026-10-19, user decision):** the daily report (`Data/lng_report`) keeps THE on root `NCG`
(EEX PNX H-Cal). The research store and `configs/sources/bloomberg.yaml` use root `LFT` (ICE Endex). The two are
different contracts and will not match. Do not compare report THE prices with store THE settles without that
caveat. Report change: the year part of PNX-hub tickers is one digit (`_year_code`), so five-year strips no longer
build `NCGX10M`.

### D-041 · 2026-10-19 · BloombergNEF workbook: 278 series registered, pulled and cross-checked; German day-ahead repointed
- **Source:** the user-supplied BNEF European Power Market Monitor workbook. Only its extracted ticker list and
  long daily table were used (git-ignored under `data/raw/extracts/bnef/`). The `.xlsm` was not opened.
- **Registered:** 278 series in `configs/sources/bloomberg_bnef.yaml`, one entry each, provenance "BloombergNEF European
  Power Market Monitor workbook ticker list (user-supplied 2026-10-19)". Each was reference-checked on 2026-10-19
  (NAME, PX_LAST, LAST_UPDATE_DT). Known only where live. Two dead tickers were excluded (GT1CBECO, GT1CDENU).
  Breakdown: generation by fuel 184, load 22, capacity 16, gas consumption and gas for power 5, power day-ahead
  prices 41, gas day-ahead prices 9, carbon 1.
  The three existing ids that match an already-registered ticker were reused, not duplicated: `power.de.gen_solar_mw`
  (GT1CDESL), `power.de.gen_wind_on_mw` (GT1CDEWS), `power.de.load_act_mw` (LD1CDE).
- **Pulled:** all 278 series, 2000 to 2026 in year chunks, through a temporary authorised config. Stored rows
  1,245,058. Every series returned data. Earliest history 2000 (33 series), median start 2015 for power and 2012
  for gas. Full table in `docs/bloomberg_discovery.md` section 6.
- **Cross-check against the BNEF long table:** 246 of 278 overlap. 242 match on at least 99% of overlap days.
  Four disagree and are annotated in the registry (not removed):
  - `price.power_gb.da_apx_gbp_mwh` (PXPXBASE): not the same series or averaging (mean 114 vs 134 GBP/MWh).
  - `price.power_pl.da_pln_mwh` (PXPEIDTB): BNEF values are EUR-scale under a PLN label. The Bloomberg PLN series is kept.
  - `price.gas_gb.da_nbp_gbp_therm` (NBPGDAHD): unit or definition differs (GBp vs GBP/therm).
  - `carbon.gb.price_support_gbp_t` (CARBPRIC): five overlap days only.
  32 registered series are in the workbook list but not in the long table, so they have no BNEF check.
- **Decision (user-directed: "point the DE day-ahead at it if its history is better; record the choice"):**
  `price.power_de.da_eur_mwh` now points at **LPXBHRBS** (EPEX Germany day-ahead baseload index). Its history
  starts 2000-06-15 (9,623 rows). The previous target **ELGBDAHD** (OTC forward day-ahead assessment) starts
  2011-02-01. The probe returned LPXBHRBS rows for 2001, 2008 and 2011-01 windows, and ELGBDAHD none before 2011-02.
  ELGBDAHD is kept as `price.power_de.da_otc_elgb_eur_mwh`, and its stored partition was moved to that id (same file,
  series_id column rewritten). DEDAILY stays `requires_user_input`.
- **Not registered:** interconnector flows (257 rows, deferred per request), spark and dark spreads and carbon or coal
  calculated fields (no Bloomberg ticker; derive them from registered prices), pumped-storage consumption, other fuels,
  and gas subtypes (CCGT/OCGT). Listed in the doc.
- **Pit:** exchange auction and gas hub prices grade A, lag delivery day 19:00 (conservative: the auction publishes at
  D-1 noon). Generation, load and gas flows grade B, D+1 12:00. Capacity grade B, D+7 12:00.
- **Gaps closed:** gas-for-power for ES, IT, GB and BE (BE is a burn figure, not confirmed power-only); load actuals
  for 22 more countries and zones; national solar generation for other countries; German day-ahead power.
  **Not closed:** national German load and solar forecasts, French nuclear availability, European HDD or
  temperature forecasts. The workbook has no forecast metrics.
- **Effect:** configs and store gain 278 verified series. The DE day-ahead id changes its source, so any feature
  that reads `price.power_de.da_eur_mwh` now sees LPXBHRBS. No model, feature, target or backtest was run or changed.
  The H1 result (D-037) and the stored outputs are unchanged.
- **Test change:** `tests/unit/fundamentals/test_data_fundamentals.py` accepts "BloombergNEF" in provenance, as it
  already accepted "Bloomberg discovery". The intent (cite the source of every known series) is unchanged.

### D-043 · 2026-10-19 · BSRCH power-plant outages: snapshot adapter, daily snapshot; nuclear availability wired in D-044
- **Source:** BSRCH `ASSET_OUTAGE:POWER_PLANT` (user-supplied domain), via the Python API (`xbbg.blp.bsrch`), live path, `known`
  series only, through a temporary authorised config. The Excel route was not needed.
- **Measured (docs/bloomberg_discovery.md section 8):** FR, DE and NORDPOOL return data. AS_OF_DATE is honoured from 2026-10-13.
  Vintages are real: the same future day differs between as-of dates, and realised days can be revised. History is one rolling year.
  A window longer than about three years returns nothing, so each snapshot is two requests.
- **Stored:** series `power.<geo>.outage_<fuel>_unavail_mw` (32 series, `configs/sources/bloomberg_outages.yaml`, ticker null, so the
  ticker adapter refuses them). Forward plan = FORECAST rows: issue = as-of 00:00 UTC, publication = request time (conservative), grade A.
  Realised days = OBSERVATION rows, grade B, publication = max(D+1 12:00 UTC, request time), revision = as-of offset from 2026-10-13.
  Snapshots written: as-of 2026-10-13 and 2026-10-19 (today).
- **Deviation from the brief, stated:** the brief said issue = publication = the as-of, using the request time. Using the request time as
  issue made two as-of snapshots taken together share a key with different values (a store conflict), so issue is the as-of date and
  publication is the request time. Publication is still the conservative stamp.
- **Consequence for backtests:** no outage vintage is visible before 2026-10-13, and each snapshot is visible only from its request time.
  Daily accumulation builds the vintage history from now on. No backtest was run.
- **Gas-asset outages:** no domain found; none invented.
- **Daily job:** `scripts/run_daily_snapshot.py` (outages always; BQL weather only while Excel is open). Idempotent per request date.
  Not scheduled: the user decides (command in docs/bloomberg_discovery.md section 8).


### D-042 · 2026-10-19 · Bloomberg weather through BQL via Excel: vintaged forecasts, actuals, normals
- **Route:** `weather()` through the user's Excel BQL add-in (scratch books only, closed unsaved; the user's workbooks are never
  touched or recalculated). The Python API login is not entitled to BQL, so this route is the only one. Section 7 of
  docs/bloomberg_discovery.md has the detail.
- **Lead mapping proved:** `as_of_date = D`, `offset = range(1,16)`: row i = valid day D+i. Pinned in tests; dates audited on every pull.
- **Stored:** forecasts for every daily as-of 2025-01-01 to 2026-10-19 (650 issue days, ECMWF and GFS, 0z), 4,168,500 rows after
  dedup. Actuals 2011-01-01 to 2026-10-16. Normals NORMALS_10Y and NORMALS_30Y, grade C.
- **Publication-time assumption (ASSUMED):** forecast publication = issue (as-of) 00:00 UTC + 10 h. Sensitivity to this assumption
  was NOT run. It matters for any backtest that reads a forecast at its publication time.
- **Normals grade C:** they use hindsight, so they never enter a clean backtest.
- **Lead 0 null for HDD, CDD and solar:** a data fact, not a bug. Models must not use lead 0 for those fields.
- **Bundled queries:** several model types per query (one `let` alias each), so 2 queries per as-of day instead of 7. Verified against
  single-model queries.
- **Config refusal:** the 204 weather series have no ticker, so the ticker adapter refuses them (tested).
- **Sanity:** DE HDD error grows with lead (RMSE 1.73 at 24 h, 2.61 at 336 h). Lead 0 has the smallest temperature error (consistent
  with row 0 = the as-of day). DE HDD January 15.5, July 0.5.
- **Backtest consequence:** about 1.8 heating seasons of vintaged history. Enough for a short H2 backtest only; no backtest was run.
- **Daily accumulation:** `scripts/run_daily_snapshot.py` runs this extractor for today's as-of (BQL needs Excel open; it is skipped otherwise).

### D-044 · 2026-10-19 · Derived series: signed terms, a constant and forecast components; French nuclear availability wired
- **Rule:** a derived series = scale x (constant + sum of coef x component). Components are observations (as before) or, with
  `components_kind: forecast`, FORECAST rows joined on (issue, valid). A derived forecast exists only where every component has a row
  for that issue; it is published at the latest component publication and carries the worst grade. A missing observation component gives
  NaN, as before. Plain `sum` declarations behave exactly as before.
- **Wired:** `power.fr.nuclear_avail_gw` (observation) and `power.fr.nuclear_avail_fc_gw` (forecast) = (63000 minus the BSRCH
  `power.fr.outage_nuclear_unavail_mw`) x 0.001 GW. The former generation proxy (`power.fr.nuclear_gen_mw`) is no longer used.
- **Constant, ASSUMED:** 63,000 MW, French nuclear installed capacity (about 63.0 GW incl. Flamanville 3). Recalled, not verified.
  Marked `constant_status: assumed`, with provenance "CONFIRM". No FR nuclear capacity series was found in the registry, and a
  live Bloomberg lookup was NOT run. If one exists, it should replace this constant.
- **Tests:** subtraction, the constant applied once, missing component NaN, forecast join on the same issue only, no join across issues,
  publication and grade rules, a leakage canary (a later component revision moves the derived publication forward), config refusals,
  and the committed config.
- **Effect:** the nuclear feature and its test fixtures now read the outage components. The fixtures were repointed to MW outage
  components with the same implied availability, so their expected values are unchanged. The full suite passes (770 tests). No model was run.


### D-045 · 2026-10-19 · BUG: BQL actuals stored on the requested day, one day early for DE; fixed and re-pulled
- **Bug:** `observation_frame` stamped row i of an actual block with the requested start + i. BQL labels the value of a requested
  day with the observed day, and that label is one day later than the request for DE Country (GB Country is labelled on the request).
  So every DE actual was stored one day early. With the rule publication = D+1 12:00, the real day's value became visible at noon on
  that same day: a future leak.
- **Evidence (2026-10-19, Amsterdam dates):** BQL DE t2m vs the WSI regional series `weather.de.regional_t2m_obs_degc`: correlation
  0.9995 when the BQL value of D is paired with WSI D+1, 0.964 at the same date. MAE 0.06 vs 1.47. The forecast cross-check (ECMWF
  mean, 24 h lead vs WSI) gave MAE 0.50 at the same date versus 1.37-1.54 at +-1 day, so the WSI dating is the reference.
- **Fix:** a dates-only actuals query for every location, labels per location. `actual_event_dates` accepts a location's first label
  at the request or the next day, strictly increasing, within the period. `observation_frame` uses the labels as observed days and
  refuses a count mismatch between values and labels (no trimming). Each year's block is checked against WSI before storage.
- **Permanent data check** (`pipelines/bql_weather.check_actuals_alignment`, run in every actuals pull): each BQL actual must correlate
  best with its WSI reference at lag 0. Pairs: DE (regional), GB (Heathrow), NL (Schiphol). It raises otherwise.
- **Result on the full stored actuals (2011-2026):** DE best lag 0, correlation 1.000. GB best lag 0, 0.995. NL best lag 0, 0.998.
- **Missing observations:** 2026-08-05 is absent from the BQL result for most locations (DE, NL, FR, IT and others, 290 rows against 291 days).
  The gap is kept and reported, not filled.
- **Quarantine, not deleted:** the wrong-day raw files are in `data/live/quarantine/bql_weather_obs_wrong_day_2026-10-19/`. The
  first fixed pull (shared labels from DE, not per location) is in `data/live/quarantine/bql_weather_obs_shared_labels_2026-10-19/`.
  The store was rebuilt from the per-location pull; the 48 BQL actual partitions were replaced, not re-ingested as revisions.
- **Normals:** NOT shifted. The 10Y HDD normal matches the 2016-2025 actual climatology by day of year (correlation 0.990, MAE 0.60 HDD
  days). Monthly means agree to 0.05 (January 15.75 vs 15.76). Caveat: climatology is smooth, so a one-day shift cannot be excluded
  by this test alone. The normals' dating matches the verified forecast dating (the normals dates query labels row 0 as the block start).
- **Forecast vs actual, recomputed (ECMWF mean, DE, 2025-01-01 to 2026-10-19):** HDD MAE rises with lead: 0.46 at 24 h, 0.50 at 48 h,
  1.16 at 168 h, 1.83 at 336 h. Temperature MAE: 0.39 at lead 0, 0.51 at 24 h, 2.39 at 336 h. (RMSE, before the fix at 24 h: 1.69; after: 0.64.)
- **Consequence:** every backtest or feature built on BQL actuals before this fix must be rerun. Nothing was rerun here (no model run).


### D-046 · 2026-10-20 · Gas/LNG outage spreadsheet: snapshot loader, aggregates, side table
- Source: user-maintained Bloomberg export `data/raw/extracts/outages/LNG_Gas_Outages_20Sep26.xlsx` (name wrong; rows to 2026-10-19).
  Snapshot time = file modification time (user rule). Each snapshot writes forward-plan aggregates (grade A) and the event side table.
- Result on the current file: 125 events. Units: 110 mcm/d, 2 mtpa (not converted, side table only), 13 with no quantity.
  Aggregates from 2026-10-20: planned 82.3 mcm/d on 23 Oct, unplanned 5.2 on 20 Oct. LNG terminal (Hammerfest) rows: 58.
- Decisions: aggregate issue = snapshot time (an aggregate is a snapshot total; event Last Update kept in the side table). Sign: stored
  reduction positive = capacity lost. Gas days inclusive. GWh/d twins use the balance GCV (10.55, DEFAULT_UNVERIFIED in the source).
- Idempotent by file SHA-256; the side table is written last. Tests: 8 on a synthetic sheet (units, categories, zero fill, reload, revision).

### D-047 · 2026-10-20 · Implied realised Norwegian outage from GAANTOTI: built, NOT validated, feature partly mapped
- Flow: GAANTOTI (Norway total exit intraday nominations), 2149 rows, usable from D+1 07:00 Amsterdam (grade B).
- Rule: proxy = 95th percentile of the previous 30 days (min 20, strictly past); outage = max(0, proxy - flow); event = shortfall > 10.
- **Validation FAILED** against the spreadsheet: correlation -0.86 (1 Sep to 19 Oct) and -0.29 (28 Sep to 19 Oct). The Nyhamna -19.8 mcm/d
  outage from 28 Sep is not visible: implied 3.4 mcm/d against the sheet's 25.8 mcm/d on 28 Sep to 19 Oct. Mean flow rose from 272 (September)
  to 333 (1 to 19 Oct), so the rolling 95th percentile set by late-summer flows (mean 320, p95 335 for 15 Jul to 31 Aug) reads September as an
  outage. This is a regime effect of the method, not a measurement. Not tuned to rescue the result.
- Mapping: `flows_features.norway_flow_series` -> `flow.no.exit_total_intraday_gwhd` (measured flow). `norway_unavailable_series` NOT mapped
  (kept on the placeholder): the implied outage did not validate. Decision for the user.
- Open: a proxy that does not depend on a percentile of past flows (e.g. the sheet's technical capacity, or a nominated-capacity series), and
  an explicit regime check before any outage feature uses the implied series.

### D-048 · 2026-10-20 · LNG cargo imports by country (BSRCH TPD:DEX): NL registered and pulled; side table per cargo
- NL BIKEY 41UT24O9ARLJ60ST27JSQI3N6: 1,377 import cargoes, 2016-12-11 to 2026-10-19, **14 columns** (not the 30 expected). Quantities: tonnes
  (negative for imports, absolute value kept) and mcm.
- Only keys verified to return rows are `known` in `configs/sources/lng_bsrch.yaml`. The other 13 keys return 0 rows (user to explain): not listed.
- Series per country and arrival day: cargo count, tonnes, mcm (zero on days with no arrival in the span). Grade B, published D+1 12:00 UTC.
- Side table keyed (country, IMO, arrival). Idempotent: a second pull adds no cargo. Tests: 5 (cargo rows, zero fill, publication, known-only, idempotence).

### D-049 · 2026-10-20 · LNG fleet snapshot (BSRCH COMDTY:SHIP) to vessel snapshots, arrival forecasts and destination observations
- Source: user-supplied BSRCH COMDTY:SHIP (LNG tankers in service), verified 2026-10-20: 883 rows, 17 columns.
- Mapping to VESSEL_SNAPSHOT_SCHEMA (`data/fleet.py`): snapshot = request time (= publication time, conservative); vessel = IMO;
  laden from Cargo status; destination = normalized port (FOR ORDERS / Unknown = null); region from the destination country via config
  (NWE: NL, BE, FR, DE, UK; EU: other EU countries listed; all else unmapped); ETA before the snapshot = unknown; vessels with Last Seen older
  than 3 days are excluded from forecasts (kept in the side table); origin null (no departure-port field).
- **Volume unit ASSUMED t_LNG** (magnitude ~70 kt per laden cargo). Not confirmed from a DES field description. A conversion to m3 would need a
  stated density, so none is applied.
- PIT: grade A from the first snapshot date; no row before it (NaN, never back-filled); later snapshots never change earlier forecasts (tested).
- Forecasts (`lng.arrivals.<nwe|eu>.cargoes_{7,14,30,45}d` and `volume_<h>d_t_lng`) and destination observations (`lng.diversions.eu.*`,
  `lng.destination.global.undeclared_share`) stored from today's snapshot. Daily job: `scripts/run_daily_snapshot.py` (idempotent per UTC day).
- Limits: a single current snapshot per day gives no history for the destination features, and EU here excludes NWE countries. The
  diversion observations need at least two days of snapshots to be non-trivial.
- Tests: 7 on a synthetic result (mapping, ETA unknown, staleness, no back-fill, vintage, missing column, daily idempotence).

### D-050 · 2026-10-20 · LNG imports: 15 countries with new keys, truncation for ES and FR, regional totals, AHOY cross-check
- The user supplied new BIKEYs, all 15 verified with TPD:DEX on 2026-10-20 (NL unchanged). The old NL-only config is superseded.
- ES and FR return the BSRCH cap (2,000 rows). `history_truncated_before` (ES 2018-07-16, FR 2020-02-19): earlier days are NOT stored, so a
  feature gets NaN, not zero imports. Regional totals containing them start on the truncation date.
- Regions (config): NWE (NL, BE, FR, GB, DE), IBERIA (ES, PT), MED (IT, HR, GI), NORDIC_BALTIC (FI, SE, PL, LT), TURKEY.
- Cross-check: NWE total vs AHOYIMEU, 2,433 days: ratio 0.87 in sums, same-day correlation 0.08. Shifting AHOY by one day gives 0.94. So the
  AHOY series is dated one day before the port arrival date (or uses another convention). Not corrected: the arrival date is the port date. Decision
  for the user before comparing the two series. All 15 countries vs AHOYIMTL (global): ratio 0.26 (expected: global includes Asia).
- Side table: 13,019 cargoes, keyed (country, IMO, arrival). Multi-key merge and de-duplication are tested.
- Tests: 9 in the LNG section (cargo rows, zero fill, truncation, merge, regional NaN propagation, configuration, idempotent pull).

### D-051 · 2026-10-20 · LNG import dates: port-arrival convention kept; AHOY timing documented (orchestrator)
- **Evidence (D-050 cross-check):** cargo-level NWE imports from the per-country BSRCH searches against
  `AHOYIMEU`.
  - Totals: 355 vs 407 Mt over 2,433 days, a ratio of 0.87.
  - Daily correlation is 0.08 on the same day and 0.94 with AHOY shifted back one day. AHOY dates the same
    flows one day earlier than our berth-arrival date.
- **Decision:**
  - The cargo series keep `event_time` = the berth-arrival date from the vessel's port call. It is the
    later and more conservative date, and it comes straight from the source.
  - AHOY series are kept as published. Their existing publication lag (D+1 23:00, D-023) already makes
    them visible only after our arrival date, so there is no leak in either series.
  - Rule: never compare or combine the cargo series with AHOY on the same day without the one-day
    alignment. A feature mixing both must apply it explicitly and test it.
- **Level gap (13%):** most likely a perimeter difference; AHOYIMEU covers more countries than NL/BE/FR/GB/DE.
  Not used to rescale either series.
- **Revisit:** if the vendor documents AHOY's date convention.

### D-053 · 2026-10-20 · Daily snapshot: Terminal preflight with a clear failure, and a logging wrapper
- **User decision:** the daily job may fail when the Bloomberg Terminal is not logged in, but the message must say so plainly.
- **Change:** `pipelines/daily_snapshot.check_terminal` opens a desktop-API session (localhost:8194, one attempt, 5 s timeout)
  and `//blp/refdata`, then closes it. It requests no data. On failure `scripts/run_daily_snapshot.py` prints
  "Bloomberg Terminal not connected: log in to the Terminal and re-run. Nothing was pulled today ..." to stderr and exits 2,
  before any config copy, store write or pull.
- **Wrapper:** `scripts/run_daily_snapshot.bat` appends stdout/stderr and the exit code to `data\live\logs\daily_snapshot.log`
  (git-ignored). The Task Scheduler command in `docs/bloomberg_discovery.md` §8 now points at it. No task is created.
- **Not changed:** a failure inside one part still stops the later parts (user accepted). The LNG fleet snapshot of a missed
  day is lost for good; outages and BQL weather can be re-pulled late.
- **Tests:** 5 (connected, not started, refdata refused, exception wrapped, script exits 2 with nothing touched).

### D-054 · 2026-10-21 · Cross-commodity and LNG features wired

**Branch:** `claude/wire-cross-lng-dddeda`-based worktree `exciting-archimedes-f5413e`, commit `90353b5` (not pushed, not merged).
**Suite:** `python -m pytest -o addopts=""` → **836 passed**, exit 0. `synthetic-e2e` exit 0.

**Decisions**
- Cross-commodity columns follow Amendment 1 names: `jkm_minus_ttf_usd_mmbtu`, `ttf_minus_hh_netback_usd_mmbtu` (renamed from `ttf_minus_hh_cost_usd_mmbtu`, same formula), `basis_<hub>_eur_mwh` for NBP, THE, PEG, PSV, PVB, VTP (hub kept in the config's upper-case form), each with `_chg5d`.
- `_chg5d` = level at session t minus level at t−5 TTF sessions; NaN where the TTF front delivery month differs between t and t−5 (no spread across a front roll).
- PNX rule implemented as pre-registered: a settle is NaN if < 0.5 EUR/MWh, or if it belongs to a run of ≥5 sessions each equal to the previous quoted session (all sessions of the run). Parameters live in `configs/features.yaml` → `cross_commodity.pnx_liquidity`.
- PIT for the run rule: a run is only identifiable at its 5th session, so every session of the run gets `available_time` = the confirming session's publication (conservative; features fall back to older rows until then).
- LNG import columns: NWE = `lng.region.nwe.imports_mcm`; EU = sum of all five configured regions, NaN when any member is NaN; normal = `prior_gas_year_deviation` on the rolling sums (same calendar month, strictly earlier gas years); surprise = 7-day sum − 7 × mean daily NWE over the 28 days before those 7; cargoes = 7-day NWE cargo count. Cargo series only (AHOY not mixed). Availability = publication of the latest day (D+1 12:00 UTC from the BSRCH rule); grade B.
- **Left disabled:** `lng` family stays `enabled: false`. The family's other columns are Spark/AHOY-derived or grade C (all NaN in the store), and the interactions `jkm_premium_x_falling_arrivals` and `no_spare_slots_x_high_arrivals` reference them. `test_build_features` also pins the enabled-family list. Enabling is your call once you have seen the table below.

**Deviations / open items**
1. **`freight_blng*_chg5d` NOT built.** The generic 1st Baltic futures (IKA1/IKD1/IKI1) roll monthly and the store has no roll dates; the yaml says levels or roll-masked returns only. A 5-day change would cross rolls. Left out, not proxied.
2. **Brent column:** no column named `brent_*` was pre-registered by name; kept the existing `ttf_pct_brent`. Confirm the name you want.
3. **EU includes TURKEY** because Amendment 1 says "EU = all configured regions". Turkey is not in the EU. Column name is misleading; decide whether to drop TURKEY from `imports_eu_regions` (a one-line config change, the code handles it).
4. Spark netback/slot columns: not built, not proxied (as instructed).
5. `hh_slope` / `hh_constant_usd_mmbtu` remain [CONFIRM] as before.
6. Basis availability is per session date (max over months), so a masked PNX month can delay a neighbouring month's basis by a few sessions. Conservative only.

**Step 7: real-store read-only coverage** (main checkout store, 2939 origins 19:00 local from 2015-06-01 to 2026-10-16, nothing written, no models, no returns; NaN share measured from 2016-01-01)

| column | first non-NaN origin | NaN share since 2016 | n non-NaN | min | median | max | grade |
|---|---|---|---|---|---|---|---|
| jkm_minus_ttf_usd_mmbtu | 2015-06-01 | 0.050 | 2785 | -32.41 | 0.69 | 11.82 | A |
| jkm_minus_ttf_usd_mmbtu_chg5d | 2015-06-01 | 0.234 | 2235 | -19.77 | 0.04 | 26.29 | A |
| ttf_minus_hh_netback_usd_mmbtu | 2015-06-01 | 0.000 | 2939 | -3.81 | 1.47 | 87.55 | A |
| ttf_minus_hh_netback_usd_mmbtu_chg5d | 2015-06-01 | 0.103 | 2638 | -38.03 | -0.005 | 39.36 | A |
| basis_NBP_eur_mwh | 2015-06-01 | 0.000 | 2939 | -79.66 | -0.11 | 4.32 | A |
| basis_NBP_eur_mwh_chg5d | 2015-06-01 | 0.098 | 2652 | -29.06 | -0.018 | 24.37 | A |
| basis_THE_eur_mwh | 2015-06-01 | 0.000 | 2939 | -0.69 | 0.35 | 2.89 | A |
| basis_THE_eur_mwh_chg5d | 2015-06-01 | 0.051 | 2788 | -1.84 | -0.008 | 1.36 | A |
| basis_PEG_eur_mwh | 2015-06-01 | 0.010 | 2911 | -70.25 | -0.14 | 1.37 | A |
| basis_PEG_eur_mwh_chg5d | 2015-06-01 | 0.067 | 2745 | -27.61 | -0.016 | 23.60 | A |
| basis_PSV_eur_mwh | 2015-09-18 | 0.004 | 2849 | -17.43 | 1.65 | 10.27 | A |
| basis_PSV_eur_mwh_chg5d | 2015-09-29 | 0.061 | 2679 | -12.29 | -0.009 | 11.17 | A |
| basis_PVB_eur_mwh | 2019-10-23 | 0.355 | 1798 | -66.00 | -0.29 | 4.17 | A |
| basis_PVB_eur_mwh_chg5d | 2019-10-30 | 0.392 | 1695 | -37.67 | 0.005 | 23.74 | A |
| basis_VTP_eur_mwh | 2016-12-01 | 0.262 | 2057 | -7.66 | 1.13 | 5.45 | A |
| basis_VTP_eur_mwh_chg5d | 2016-12-08 | 0.314 | 1912 | -6.10 | 0.015 | 5.35 | A |
| lng__imports_nwe_mcm_7d_vs_normal | 2021-02-02 | 0.471 | 1474 | -1288.6 | 327.5 | 1803.9 | B |
| lng__imports_eu_mcm_28d_vs_normal | 2021-03-02 | 0.478 | 1454 | -3353.1 | 2112.4 | 7261.3 | B |
| lng__imports_nwe_mcm_7d_surprise | 2020-03-25 | 0.392 | 1695 | -945.7 | -8.0 | 1072.2 | B |
| lng__imports_nwe_cargoes_7d | 2020-02-26 | 0.384 | 1715 | 2 | 16 | 29 | B |

Reading notes for the orchestrator (not analysis): the imports NaN share is the BSRCH start dates (NWE from 2020-02-19, EU normal needs one prior gas year) plus the normal warm-up. The `vs_normal` medians (327 and 2112) are large and positive. I have not explained this; the cause (level drift in the region series, the normal construction, or the region mix) is unchecked. Worth looking at before any use.

**Open:** items 1–3 above need your decision. Step 9 hand-over is this note.

### Review fixes (orchestrator review of 90353b5)

**Commits:** `90353b5` (wiring), `9b784b4` (PIT fallback; TURKEY removed), then a revert of the TURKEY removal (commit after `9b784b4`). Branch head is the revert. **Suite: 837 passed**, exit 0.

1. **PIT fix (done).** `build_lng_features` no longer relies on one last-origin view when import rows are revised. `_import_frame` checks the raw import rows: if any has `revision > 0` or shares `(series_id, event_time)` with another row, every origin is resolved separately with `resolve_as_of` at that origin. Otherwise the single last-origin view is used (exact when nothing was revised). New test `test_revised_import_row_is_invisible_before_its_publication` adds a revision published 25 June 2021: features at the 20 June origin are unchanged, at 30 June they move.
   - **Real store check (read-only):** 216,396 import rows across 63 series; **0 rows with revision > 0, 0 duplicated (series, event_time)**. So the fast path is what runs on live data today; the fallback is for future revisions.
2. **TURKEY: conflict with the orchestrator, resolved by the user.** The orchestrator asked to drop TURKEY from `imports_eu_regions`. The user then instructed to keep it, as pre-registered ("EU = all configured regions"). I committed the drop (`9b784b4`) and then reverted it on the user's instruction. **Current code keeps TURKEY.** TURKEY is not an EU member, so the column name `imports_eu_mcm_28d_vs_normal` remains misleading. Dropping it is a one-line config change if the orchestrator still wants it.
3. **Brent:** kept `ttf_pct_brent` as the Brent column (no change).
4. **Freight `chg5d`:** still not built (no roll dates in store).
5. **`lng` family:** still disabled. `features.yaml` `lng` block unchanged and `test_build_features.py` not edited.

**Step-7 coverage, re-run after the fixes (TURKEY kept):** all lines identical to the table above, including `lng__imports_eu_mcm_28d_vs_normal` (first non-NaN 2021-03-02, NaN share since 2016 0.478, min -3353.12, median 2112.40, max 7261.31, grade B). The stale runs with TURKEY dropped (median 1998) are superseded and should not be used.

**Orchestrator review (2026-10-21):** accepted. PIT checked: pairs usable at the latest component publication; `_chg5d` masked across
TTF front rolls; the PNX run rule delays a run until it is confirmable (a hidden row equals the previous session's settle, so only
staleness timing depends on it). TURKEY stays in the EU imports sum by user decision (the column name is a known misnomer).
Open before use: the positive `vs_normal` medians (likely post-2022 import growth against a short prior-years normal; unchecked).
Merged into the feature branch; the `lng` family is enabled.

### D-055 · 2026-10-21 · Flows and balance features wired

**Branch:** `claude/wire-flows-971a6c`, commit `c46ca5d` (not pushed, not merged).
**Suite:** 830 passed, 0 failed (flows family disabled, see decisions).
**Synthetic e2e:** passed with `flows` enabled (exit 0), before the family was switched back off. Not re-run with the final config.

**Decisions**
1. Norway supply = `flow.no.exit_total_intraday_gwhd` (GAANTOTI x GCV, grade B) + `lng.eu.sendout_gwhd`. The placeholder `flows.no.pipeline_exports_gwhd` is removed from `supply_series`.
2. `no_unavailable_next7d_gwhd` reads `outage.no.gassco_planned_gwhd` + `outage.no.gassco_unplanned_gwhd` through `resolve_forecasts_as_of`. A day missing either component is NaN. The window must be fully published. No back-fill.
3. RU = `flow.ru.to_ce_europe_mcmd` + `flow.ru.to_se_europe_mcmd`, 5-day change (MCM/d). NL = `prod.nl.gas_production_mcmd`, 5-day change.
4. Demand FR = `demand.fr.total_gwhd` vs its normal. Demand BE = industry + LDZ + power, summed, vs its normal. Normals use prior gas years only, with the existing `seasonal_normal`. Latest value within `max_staleness_days`.
5. Capacity and observed unavailability do not exist in the store. `no_utilisation_pct`, `no_outage_adj_capacity_gwhd` and `lng_utilisation_pct` stay NaN. `norway_unavailable_series` is `null`.
6. No lag is hard-coded. The builder reads `publication_time` from the stored rows.
7. **Deviation (sign):** the store holds `demand.be.*` as negative offtake (every value < 0). The config sign -1 is applied only by `LiveFundamentalsAdapter`. I added an explicit `read_sign` map in `flows_features` (-1 for the three BE series). Set it to +1 once the store is re-normalised. Otherwise the BE column sign flips.
8. **Family left disabled:** `features.yaml` `flows` is `enabled: false`. Reason: `tests/unit/features/test_build_features.py` (`test_matrix_contract`, `test_default_config_enables_only_delivered_families`) pins the enabled family set and fails with flows on. That file is outside my area. To enable: update that test's expected set, then flip the flag.
9. `norway_outage_x_low_storage` stays `enabled: false`. Its flows input now exists but is NaN on every backtest origin (the sheet starts 2026-10-20). Its `storage__` input needs the storage family, which is disabled.

**Tests**
- `tests/unit/fundamentals/test_flows_d055.py` (new): column names, RU and NL 5-day changes, demand vs normal (prior-years-only check: 900 vs 720 if the current year leaked), BE sign correction, BE partial-day gap falls back to the previous full day rather than a partial sum, all-missing gives NaN, short history gives NaN, forecast window needs every day, latest issue wins, grade C forecasts excluded, grade propagation, grade C observations excluded, leakage canary (observations and forecasts published after origin), and NaN-not-0 on the synthetic world.
- `tests/unit/fundamentals/test_features.py`: the obsolete observation-based outage test is replaced by the forecast-based tests in the new file. `test_utilisation_bounds` now asserts outage-adjusted capacity is all NaN.

**Step 6: real store coverage (read-only, daily origins 2016-01-01 to 2026-10-20 19:00 local)**

| column | first non-NaN origin | NaN share since 2016 | min | median | max | grade |
|---|---|---|---|---|---|---|
| ru_to_eu_mcmd_chg5d | 2020-01-07 | 0.379 | -93.46 | 0.05 | 171.86 | B |
| nl_production_chg5d_mcmd | 2016-01-01 | 0.001 | -65.44 | -0.14 | 82.68 | B |
| demand_fr_total_vs_normal_gwhd | 2016-01-01 | 0.000 | -1338.96 | -72.17 | 1093.83 | B |
| demand_be_total_vs_normal_mcmd | 2016-01-01 | 0.000 | -40.34 | -0.93 | 52.37 | B |
| no_unavailable_next7d_gwhd | 2026-10-20 | 0.9997 | 690.12 | 690.12 | 690.12 | A |
| supply_surprise_gwhd | 2020-12-21 | 0.460 | -3357.03 | -19.67 | 20652.83 | B |
| supply_cum_dev_30d_twh | 2023-12-29 | 0.746 | -10.22 | 20.28 | 128.74 | B |
| no_flow_chg_1d_gwhd | 2020-12-03 | 0.456 | -1499.16 | 4.22 | 881.98 | B |
| no_flow_chg_5d_gwhd | 2020-12-07 | 0.457 | -1574.06 | 5.28 | 1243.85 | B |
| no_flow_gwhd | 2020-12-02 | 0.455 | 1293.43 | 3419.26 | 3801.17 | B |
| no_utilisation_pct | none | 1.000 | - | - | - | B |
| no_outage_adj_capacity_gwhd | none | 1.000 | - | - | - | B |
| lng_sendout_gwhd | 2016-01-01 | 0.000 | 601.00 | 2859.85 | 103636.80 | B |
| lng_utilisation_pct | none | 1.000 | - | - | - | B |

**Open items**
- **Data quality (LNG):** `lng.eu.sendout_gwhd` reaches 103,637 GWh/d. That is implausible for EU send-out and feeds `supply_surprise` and `supply_cum_dev`. Needs a check against the raw GIE/ALSI rows before any supply column is evaluated.
- **Sign convention:** decide whether to re-normalise the store's `demand.be.*` rows, then drop `read_sign`. Otherwise the stored convention remains a builder-side correction.
- **Outage sheet:** only one origin (2026-10-20) has a value. `no_unavailable_next7d_gwhd` cannot be evaluated; it is NaN in every backtest, as the amendment anticipated.
- **Capacity:** no Norwegian technical-capacity series exists. Utilisation and outage-adjusted capacity stay NaN until one is sourced.
- **Enabling the family:** requires updating `test_build_features.py`'s expected set (outside this area), then flipping `flows.enabled` to true and re-running the e2e.
- **Not done:** no model fitted, no returns looked at, nothing pushed or merged.

**Orchestrator review (2026-10-21):** accepted. Forecast rows read through `resolve_forecasts_as_of`, NaN on missing components,
prior-years-only normals. The `lng.eu.sendout_gwhd` max (103,637 GWh/d) is one row, 2026-10-04, about 25x the usual level: inside the
locked holdout, so it touches no backtest, but it needs a quality flag before the holdout is ever evaluated. `read_sign` for the BE
demand rows stays until the store convention is decided. Merged; the `flows` family is enabled.

### D-056 · 2026-10-21 · Power features wired; Nordpool gas-generation quality rule

**Branch:** `claude/wire-power-767527`, commits `4f3f5a0` (wiring) and `ef9bb86` (removes the day-ahead override). Not pushed, not merged.
**Suite:** 832 passed, 0 failed, power family DISABLED (final state). With the family enabled: 831 passed, 2 failed (below).
**Synthetic e2e:** exit 0 with `power` enabled (run before `ef9bb86`). Not re-run on the final config; the final config has `power` disabled.
**Family state:** `configs/features.yaml` `power` stays `enabled: false`. Reason: `tests/unit/features/test_build_features.py::test_matrix_contract` and `::test_default_config_enables_only_delivered_families` pin the family set and fail with `power` on. That file is outside this area. To enable: update the expected set there, flip the flag, re-run the e2e.

**Decisions and deviations**

1. **Publication stamps are the store's, unchanged.** The TSO wind/solar forecasts are stored as OBSERVATION rows (not in the forecast partition). Their stored publication is delivery day D at 08:00 Amsterdam. I briefly moved visibility to D-1 18:00 Brussels; removed in `ef9bb86` after review (a feature never sees a row before its stored publication). Consequence: the only window is D+1, which is never visible at a daily origin. `power__de_wind_fc_anom_gw` and `power__de_solar_fc_anom_gw` are NaN at every origin. Their levels (`power__de_wind_fc_gw`, `power__de_solar_fc_gw`) are NaN too, and so is the `rev` column. Not switched to a same-day window. Real vintaged day-ahead forecasts are for a separate EFOR source.
2. **Local-day indexing (bug fixed).** Observed series are indexed by LOCAL day stamped at UTC midnight. The store stamps local midnight as 22:00 UTC (summer) or 23:00 UTC (winter) of the previous day, so the old UTC floor shifted every actual one day back. Affects all observed inputs (residual load, gas burn, nuclear actual, hydro).
3. **Renewable normal from the same forecast.** The normal for wind and solar is the prior-years forecast for the same valid days (strictly before the gas year), so the three-TSO solar sum is compared with itself and the TransnetBW gap cancels. Capacity scaling uses derived capacity GW (wind on+off, solar).
4. **Gas burn, one rule per country.** DE, FR, NL, GB: gas-fired MW daily mean × 24 / 1000 / gas efficiency (GCV 0.45, assumed, D-034). ES and IT: the store's own `gas.{es,it}.power_burn_gwhd`, native GWh/d. The total needs all six countries on a day; a partial total is never used. GB uses the generation series, not `gas.gb.power_station_mcmd` (MCM/d, not converted). ES/IT basis not checked against the generation-derived one.
5. **Seven-day trailing window** for residual load and gas burn (mean over the last 7 visible local days, normal over the same 7 calendar days). This is my choice, not in Amendment 1. Single-day anomalies are noisy.
6. **Quality rule, scope as ACCEPTED by the orchestrator.** `quality_rules.gen_outlier`: value above k × seasonal prior-years median, k=5, ±30-day window, strictly earlier calendar years, min 30 points; scope `power.nordpool.gen_gas_mw` only. Removed rows: **2** (2020-02-26 44,241.1 MW; 2020-02-27 15,498.9 MW). The features do not use Nordpool, so no feature value changes.
7. **Hydro is FR only.** `power__hydro_reservoir_anom_pct_fr` reads `power.fr.hydro_reservoir_gwh` (derived). The `alp_nord` derived sum stays declared but is unused.
8. **Not wired (NaN, as pre-registered):** `power__de_residual_load_rev_gw` (no national DE load forecast). `power__fr_nuclear_avail_anom_gw` is NaN everywhere: the BSRCH realised history is one rolling year, below `min_years=3`.

**Open items**

- **Quality rule scope (for review).** On the wider `gen_*` set the rule removes many rows, mostly small series (SK wind, SK pumped storage). Gas series: **FR 78 rows** (2016–2022, 4–5 GW spring/summer days, likely real seasonal output); **DE 2 rows** (2018-08-20 and 2018-08-30, 7.4 GW, doubtful). Not widened. The rule is generic, so widening is a config change plus a decision.
- **Zeros in the TSO forecasts.** Several daily zeros in wind and solar forecast/actual series (e.g. wind onshore forecast 2026-10-18: 0.0; solar TenneT 5, 50Hertz 3, Amprion 4). Daily-mean wind of exactly 0 looks like a placeholder. Not converted to NaN here; needs a decision under "unavailable = NaN, never 0".
- **Efficiency dependence.** Gas burn scales with the assumed 0.45. The anomaly scales linearly with it; the sign does not change.
- **Hydro staleness.** Last FR reservoir value: event 2026-09-29, published 2026-10-07. At origin 2026-10-21 it is 22 days old, over `max_staleness_days=21`, so NaN until the next weekly point.
- **EFOR not used**, as instructed.

**Step-6 coverage (read-only, main-checkout store; nothing written)**

Coverage restricted to **month-end origins since 2016** (130 origins, 19:00 Amsterdam; allowed by the orchestrator). Outage columns were checked on **daily origins 2026-10-10 to 2026-10-21**, because their forecast rows start 2026-10-13 and no month-end origin falls in that range.

| column | first non-NaN origin | NaN share since 2016 (month-ends) | min | median | max | grade | main NaN reason |
|---|---|---|---|---|---|---|---|
| `power__gas_burn_vs_normal_gwhd` | 2017-12-31 | 0.223 | -1105.4 | -44.8 | 990.5 | B | normal_unavailable |
| `power__de_wind_fc_anom_gw` | none | 1.000 | - | - | - | B | missing_or_stale_forecast (D+1 stamp after origin) |
| `power__de_solar_fc_anom_gw` | none | 1.000 | - | - | - | B | missing_or_stale_forecast |
| `power__de_residual_load_obs_anom_gw` | 2017-12-31 | 0.238 | -20.86 | -4.19 | 8.80 | B | normal_unavailable |
| `power__fr_nuclear_avail_anom_gw` | none | 1.000 | - | - | - | B | normal_unavailable (one-year history) |
| `power__de_gas_unavail_next7d_gw` | 2026-10-19 (daily check) | 1.000 (month-ends) | 2.30 (10-19) | 2.53 (10-21) | - | A | missing_or_stale_forecast before 10-19 |
| `power__de_coal_lignite_unavail_next7d_gw` | 2026-10-19 (daily check) | 1.000 (month-ends) | 4.18 (10-19) | 3.81 (10-21) | - | A | as above |
| `power__hydro_reservoir_anom_pct_fr` | 2018-01-31 | 0.192 | -43.7 | 3.26 | 80.4 | B | normal_unavailable, stale |
| `power__de_residual_load_rev_gw` | none | 1.000 | - | - | - | B | missing_component (no load forecast) |

The outage-column min/max are over the daily sample, not since 2016.

**Tests:** `tests/unit/weather/test_power_d056.py` (new, 18 test functions), with updates to `test_power_features.py` and `test_derived_power.py`. Coverage: each column, NaN not 0, prior-years-only normals, forecast vintages (plans visible only from publication), the quality rule (scope, past-only, no-baseline), grade C exclusion, null efficiency, a leakage canary on stored publication, and no feature using a row published after the origin.

**Not done:** no model fitted, no returns looked at, nothing pushed or merged.

**Orchestrator review (2026-10-21):** one must-fix, done in `ef9bb86`: the day-ahead visibility override (D-1 18:00, earlier than the
stored D 08:00 stamp) was removed. A feature never sees a row before its stored publication_time; the DE wind/solar forecast anomalies
are therefore NaN, not rescued with a same-day window. Accepted: gas burn, observed residual load, outage plans, FR hydro, nuclear,
and the Nordpool quality rule scoped to one series (widening is open). Merged; the `power` family is enabled.

### D-057 · 2026-10-21 · Bloomberg energy forecasts (EFOR) via BSRCH COMDTY:MODEL: registered, backfilled, daily (orchestrator)
- **Source (user-supplied 2026-10-21):** workbook `BBG_EU_power_forecasts.xlsx`; only formulas and cached values read, no macro run.
  Every tab calls `BSRCH("COMDTY:MODEL", model, location, weather_model, subtype, ensemble_type, provider, weather_publication_date)`.
- **Coverage measured (992 calls):** 52 series, 173 variants: wind 19 countries, solar 11, load **DE/FR/GB only**, gas ResCom demand 9,
  hydro balance 9 (Wattsight), GB embedded wind. No gas/coal/nuclear generation forecasts; no other country returns rows.
- **Vintages:** `weather_publication_date` is the init time (an ECMWF 00Z request starts at 07:00, GFS at 05:00). Runs are served back
  about 9.5 days; re-requested runs are identical. So: genuine vintages, **no backtest history** (starts 2026-10-12).
- **PIT:** FORECAST rows, issue = init, publication = init + 9 h (ECMWF) / + 6 h (GFS), ASSUMED, `publication_time_estimated`, grade A.
  Sensitivity to these lags NOT run.
- **Backfill:** 1,021,139 rows, 50 series, 102 batches, 4,653 calls. NO wind and NO hydro answer `LATEST` only (no dated init):
  set `requires_discovery`, never requested. A first pull under off-convention ids is quarantined, not deleted.
- **Daily:** `scripts/run_daily_snapshot.py` pulls every served init not yet stored; a missed day is recovered for ~9 days.
- **Not done:** no feature uses EFOR yet. Candidate use: H2 (ResCom gas-demand forecast revisions, wind/solar revisions) once history
  accumulates; the vintage history is far too short for any test now.
- Files: `configs/sources/bloomberg_efor.yaml`, `data/efor.py`, `pipelines/efor.py`, `tests/unit/market/test_efor.py` (8 tests),
  `docs/bloomberg_discovery.md` section 12.

### D-058 · 2026-10-21 · Data checks before H3; general real runner; H3 design fixed before any H3 result (orchestrator)
- **LNG imports `vs_normal` (D-054 open item), explained, not changed.** NWE imports average 108-130 mcm/d in gas years 2020-21
  and 186-226 mcm/d from 2022 (Russian pipeline loss). The normal uses strictly earlier gas years and the series starts 2020-02,
  so from 2022 it still contains the pre-crisis years: the 7-day deviation sits several hundred mcm above zero for years (median
  +327). The `vs_normal` columns therefore mostly encode the post-2022 level shift, which the curve prices; the `_surprise` column
  (7 days vs the 28 before) is the cleaner news variable. Pre-registered features are kept as they are; expect `vs_normal` ≈ priced.
- **TSO zero placeholders: rule `zero_as_missing` (power.yaml quality_rules), fixed before any return.** An exact-zero daily German
  wind or solar generation/forecast value is NaN (`missing_input`). Store: forecasts 0 on 2026-10-16..18 (solar, the three TSOs;
  wind 2026-10-18), actuals 2016-06-24 (wind total) and 2015-10-24 (solar). Test: `tests/unit/weather/test_power_zero_rule.py`.
- **`lng.eu.sendout_gwhd` 2026-10-04 = 103,637 GWh/d:** inside the locked holdout; no backtest reads it. Must be flagged before the
  holdout is ever evaluated (open).
- **General runner:** `configs/hypotheses.yaml` + `pipelines/real_run.py` + `cli real-run <name>`. `evaluate_bundle` takes
  `evaluation_overrides` / `target_overrides` (with `builder_kwargs`, and `trading: false` for a spread target, criterion 4 then
  not evaluated). The H1 entry reproduces the D-037 configuration (tested). H1 itself is not re-run.
- **H3 design, fixed now, before any H3 run:**
  - families `[price, curve, calendar, cross_commodity, lng]`; price-only twin `[price, curve, calendar, ar, cross_commodity]`
    (cross-commodity spreads against TTF are price information, `feature_signs.md`). Criterion 3 thus asks whether the LNG
    columns add value over prices including JKM-TTF.
  - first origin 2020-04-01: the cargo imports start 2020-02-19 (NWE), and with an earlier origin the coverage filter (measured
    before the first test fold) would drop every LNG column. Chosen from data availability only.
  - targets T3b/T3c (`m1_logret`, h = 5, 20), then T7a (`spread_change`, m1m2, h = 5, 20) as `H3_T7a`.
  - LNG columns that are empty in the store (Spark arb/slots, fleet arrivals, diversions) are dropped by the coverage filter.
    The forward-looking arrival part of H3 is NOT testable yet. *(Correction after the run, D-059: the LNG content was not only
    the cargo imports; 20 grade-B Bloomberg LNG aggregates also survived.)*
  - Stop rules (spec §9) apply as written; a negative result is reported as is.

### D-059 · 2026-10-21 · H3 RESULT on real data: LNG supply and cross-commodity arbitrage do NOT beat the forward curve (T3b, T3c, T7a)
- **Runs:** `cli real-run H3` and `H3_T7a`, run tag `v1`, configuration as fixed in D-058. Reports: `outputs/real_h3_report.md`,
  `outputs/real_h3_t7a_report.md`. 1,685 (h5) / 1,670 (h20) origins, 2020-04-01 to 2025-09, 9 outer folds, 81 features, all grade
  A/B (`clean_pit` true). Locked holdout not evaluated.
- **Features that survived the coverage filter:** lng 24 (the 4 cargo-import columns plus 20 Bloomberg LNG aggregates: on-water
  20/30-day volume and vessels with 7-day changes, origin shares, Panama/Suez/Cape/NSR transits, Americas-to-NWE share), cross
  commodity 17, price 12, curve 9, calendar 14, AR lags 5. Spark, fleet-arrival and diversion columns were empty and dropped.
- **Pre-run fix:** `evaluate_bundle` built the target roll chain from every hub's contract metadata in the live store (D-040 added
  THE/PNX/JKM/HH/...), which raised "last trading days are not monotone". Targets now use the target hub's curve and metadata only
  (TTF). This affected any real run once the other hubs' metadata was in the store (D-040). D-037 precedes D-040 in the log, so the recorded H1 result is believed unaffected; a rerun of H1 under this fix (`cli real-run H1`) would confirm it (not done).
- **T3b (h = 5), vs zero:** ridge fold win 0.44, HLN-DM p 0.80, OOS R2 -0.012 (ex-crisis -0.006); lightgbm p 0.96, R2 -0.020;
  price-only ridge p 0.84, R2 -0.016. Executable label the same. Criterion 3 (full vs price-only twin): HLN-DM p 0.19 (CW 0.07,
  supplementary). Trading: ridge Sharpe -0.16, lightgbm -0.39 at 1x cost. **Fail.**
- **T3c (h = 20), vs zero:** ridge win 0.44, p 0.79, R2 -0.049 (ex-crisis -0.13); lightgbm p 0.89, R2 -0.086. Also fails vs the best
  benchmark (rolling mean 60). **Fail.**
- **T7a (M1-M2 change), h = 5, vs zero:** ridge R2 -1.03 (2022: MSE 20.3 vs 9.6, an unstable linear fit in the crisis), lightgbm
  R2 -0.03, win 0.22 for both. **Fail.**
- **T7a, h = 20:** vs zero, ridge R2 +0.21 overall but -0.50 ex-crisis, win 0.33, p 0.086: fails criteria 1 and 2. Against the best
  benchmark (`ar`, own lags: M1-M2 changes mean-revert), ridge passes criteria 1-2 (win 1.00, p 0.044, R2 0.11, ex-crisis 0.17),
  **but its price-only twin passes more strongly** (p 0.029, R2 0.125, ex-crisis 0.28), and criterion 3 is HLN-DM p 0.95 (statistic
  +1.66: the full model is worse than the price-only one). The predictable part of the spread is price information (curve,
  cross-commodity spreads, own lags), not LNG. **H3 fails; H0 (price-only) stands for T7a h20.**
- **Verdict:** no H3 target passes criterion 1 against the forward-curve benchmark on either label; the LNG family adds nothing
  DM-significant over price-only at any horizon (criterion 3). The history behind the criterion-3 failure is 5.5 years (> 5), so
  under spec §9 this is a stop for H3 on these targets at Levels 1-2, not "inconclusive". Not done: the A5 positive-control power
  estimate for criterion 3, and within-LNG ablations. Nothing was tuned, re-signed or re-defined after the result.
- **Not testable yet:** the forward-looking part of H3 (fleet arrival forecasts, diversions; vintages only from 2026-10-20) and the
  Spark freight-adjusted arbitrage (not in the store).
- **Reporting fix:** the real-data banner was hard-coded to H1's sources; it is now generic, and the two H3 reports were patched.

### D-060 · 2026-10-21 · H5 design (volatility, T8), fixed before any H5 result (orchestrator)
- **Question (spec H5):** do fundamentals predict the realised volatility of fixed-contract TTF returns better than price-only
  volatility models? Direction is not asked; a pass here must not be relabelled as directional skill.
- **Target:** T8 `build_realised_vol`, annualised realised vol of the held front contract over (t, t+h], h = 5 and 20.
- **Losses:** primary **QLIKE on variance**, L = a/f - ln(a/f) - 1 with a = RV^2, f = forecast^2 (robust to a noisy RV proxy,
  Patton 2011). Secondary, reported only: MSE on variance.
- **Benchmarks (spec §4.7):** `trailing_vol` with the h-matched trailing realised vol (`price__rvol_5d` for h = 5,
  `price__rvol_20d` for h = 20) and `har` HAR(1,5,22) in logs on `price__rvol_1d`, `price__rvol_5d`, `price__rvol_22d`
  (`price.vol_windows` set to [1, 5, 20, 22, 60] for H5 only; `rvol_1d` = |r_1d| x sqrt(252)). EWMA is not available as a feature
  and is not used. The best benchmark is the one with the lowest pooled QLIKE (chosen ex post, conservative).
- **Models:** ridge and lightgbm fitted on ln(RV), forecast = exp(prediction) (no bias correction; the same for every model).
  Price-only twin: ridge on `[price, curve, calendar, cross_commodity]`.
- **Fundamental families:** storage, flows, lng, power (+ cross_commodity as price information). First origin 2021-01-01 (Norway
  flows from 2020-12; earlier origins would let the coverage filter drop the flows/LNG columns).
- **Pass (all needed):** (1) vs the best benchmark, QLIKE lower in >= 75 % of >= 4 outer folds and HLN-DM on the QLIKE differential
  p < 0.05 (one-sided, HAC lag h-1); (2) pooled QLIKE reduction > 0 both including and excluding 2021-07..2023-06; (3) full model vs
  price-only twin, HLN-DM on QLIKE p < 0.10. Criteria 4-5 do not apply to a volatility forecast here.
- **T9 (tail probability) is deferred:** the spec benchmark is a price-only logit, and no logistic model exists in the ladder yet.
- Same folds, purge/embargo and locked holdout as every run.
- **D-060 amendment (2026-10-21, before any H5 result; the first run failed before scoring):** the daily HAR input
  `price__rvol_1d` = |r| x sqrt(252) is exactly 0 on unchanged-settle days, so log-HAR cannot fit. HAR inputs are floored at
  0.01 (1 % annualised) before logs (`har_log_floor`, model param `log_floor`). Nothing else changed. Features are now built once
  for both horizons and cached in the git-ignored store (`data/live/features/real_H5_cache/`).

### D-061 · 2026-10-21 · H5 RESULT (T8 realised vol): fundamentals do NOT beat HAR; not significant against the price-only twin
- **Run:** `cli real-run H5` (design D-060 with its amendment), report `outputs/real_h5_report.md`. Test origins 2022-2025-09
  (955 at h = 5, 8 folds; 811 at h = 20, 7 folds), 112 features, all grade A/B. Locked holdout not evaluated. Best benchmark at
  both horizons: `har` (lowest pooled QLIKE).
- **h = 5 (pooled QLIKE, lower is better):** HAR 0.508, lightgbm 0.847, ridge 0.875, trailing vol 0.882, price-only ridge 1.129.
  Fold win share vs HAR: ridge 0.25, lightgbm 0.12; HLN-DM p 0.998 / 0.992. Full vs price-only twin: p 0.109 (ridge), 0.109
  (lightgbm). HAR wins in every calendar year.
- **h = 20:** HAR 0.301, ridge 0.326, lightgbm 0.342, price-only ridge 0.360, trailing vol 0.446. Win share vs HAR 0.29 / 0.43,
  p 0.83 / 0.90. Full vs twin p 0.160 / 0.348. Ex-crisis the trailing vol is lowest (0.206); HAR stays the pooled best.
- **Verdict:** criteria 1-3 fail for both models at both horizons. The fundamental model has a lower pooled QLIKE than its
  price-only twin (ridge, both horizons), but the gap is not significant at the pre-registered 0.10 level, and both lose clearly
  to a three-term HAR. The learned models (log-RV ridge / lightgbm) are worse vol forecasters than HAR; fundamentals narrow the
  gap but do not close it. Reported as found; nothing tuned after the result.
- **Not done:** T9 (tail probability; needs a logistic model), the A5 power estimate, a HAR-augmented model (HAR terms plus
  fundamentals in one regression), which would be the natural next specification and must be pre-registered as a new entry.
- **Engineering (same session, before this run):** the power family re-scanned the whole bundle per series and origin (~3.7 s
  per origin, ~75 min for H5). `features/power.py` `SeriesIndex` splits the frames once; output verified identical (frames and
  grades) on 15 origins, 56.3 s -> 9.9 s. A latent `derived.py` bug (min over str/NaN quality flags, exposed by the D-058 zero rule)
  was fixed with a regression test. H5 features are cached in `data/live/features/real_H5_cache/`.

### D-062 · 2026-10-21 · H6 design (regime dependence), fixed before any H6 number (orchestrator)
- **Scope (spec §9):** H1, H3 and H5 failed Levels 1-2, so no regime model (Level 3) is built for them. H6 is evaluated as the
  spec's mandatory regime-conditional evaluation of the out-of-sample forecasts those runs already produced. No refit, no new
  model, no feature change.
- **Runs:** H1 (`real_T3_h5_v4`, `real_T3_h20_v4`), H3 T3 (`real_H3_m1_logret_h{5,20}_v1`), H3 T7a
  (`real_H3_T7a_spread_change_h{5,20}_v1`), H5 (`real_H5_rv_h{5,20}`, per-origin losses persisted by a rerun from the feature
  cache; the pooled numbers must match D-061). Models: ridge and lightgbm. Outer-test origins only; holdout not touched.
- **Regimes:** the PIT rule label of `configs/regimes.yaml` at each origin (oversupplied, normal, tight, crisis), the same labels
  the reports already break down by; unlabelled origins are excluded.
- **Per (run, model, regime):** n; loss reduction vs the run's principal benchmark (MSE vs `zero` for returns and spread changes;
  QLIKE vs `har` for H5); one-sided HLN-DM p on that regime's origins in time order (HAC lag h-1; the subsequence has gaps, a
  stated approximation). A cell with n < 60 is reported, not tested (criterion 5's threshold).
- **Multiple testing:** Holm across every tested cell.
- **H6 supported** only if at least one cell has Holm-adjusted p < 0.05, a positive loss reduction, and a positive loss reduction
  in the same regime after removing 2021-07-01..2023-06-30 (spec rejection evidence: "entirely from 2021-H2-2022"). Otherwise
  H6 is rejected for these targets.

### D-063 · 2026-10-21 · H6 RESULT: no regime-conditional predictability (design D-062)
- **Run:** `cli real-regimes`, report `outputs/real_h6_report.md` (+ `.csv`). 8 stored runs x 2 models x 4 PIT regimes; 56 cells
  with n >= 60 tested, 4 cells (H5 h5 tight/crisis, n = 30-32) reported only. The H5 rerun from the feature cache reproduced the
  D-061 tables exactly before its per-origin forecasts were stored.
- **Result:** no cell supports H6. Smallest raw one-sided HLN-DM p: 0.040 (ridge, crisis, H3 T7a h20 and h5) and 0.045 (ridge,
  tight, H3 T3b); every Holm-adjusted p is 1.00. Three raw p < 0.05 among 56 tests is about what chance alone gives (2.8).
- **Crisis-driven cells:** the H3 T7a h20 "normal" regime shows a loss reduction of +0.23 (lightgbm) / +0.28 (ridge), but
  -3.54 / -1.67 once 2021-07..2023-06 is removed: the gain is the crisis window, which is the spec's rejection evidence.
- **Confound, recorded:** in the H3 and H5 samples (origins from 2020-04 / 2021-01) every tight and crisis origin falls inside the
  2021-07..2023-06 window (ex-crisis n = 0), so regime and crisis window cannot be separated there. Only H1 (origins from 2017)
  has tight origins outside it (232 at h20, 305 at h5); none is significant.
- **Verdict:** H6 rejected for H1, H3 and H5. Per spec §9 no regime model (Level 3) is built for these targets.

### D-064 · 2026-10-21 · Exploratory model search: protocol fixed before any search result (orchestrator, user-directed)
- **User direction (2026-10-21):** no more hypotheses; use every available dataset and feature, train many models under different
  training specifications and parameters, and measure predictive power for TTF. This is an explicit specification search, so it
  carries a data-mining risk the hypothesis runs did not. The protocol below controls it; nothing here changes H1-H6.
- **Targets:** T3 fixed-contract front-month log return h = 1, 5, 20 (the price forecast is F_t x exp(forecast): a level
  forecast and a return forecast are the same object against the forward curve); T7a M1-M2 change h = 5, 20; T8 realised vol
  h = 5, 20.
- **Feature sets:** P = price + curve + calendar (+ own AR lags); PX = P + cross_commodity; PXS = PX + storage; ALL = PXS + flows +
  lng + power. **Samples / windows:** `long_exp` (origins from 2017-01-01, expanding), `long_roll3y` (from 2017-01-01, rolling
  3 years), `short_exp` (from 2021-01-01, expanding; the only sample where flows/LNG/power survive the coverage filter).
- **Models (returns, spreads):** ridge, lasso, elasticnet, ridge_family_pca, lightgbm (conservative, as configured),
  lightgbm_shallow (num_leaves 3, max_depth 2, min_child_samples 200), lightgbm_deep (num_leaves 15, max_depth 4, min_child_samples 50).
  **Models (vol):** ridge and lightgbm on ln(RV), HAR as benchmark (D-060). Hyperparameters inside each model are chosen by its
  own time-ordered inner CV on training data only, as everywhere else.
- **Benchmarks:** zero (forward curve) for T3 and T7a, plus rolling mean 60 and AR on own lags; HAR for T8.
- **Search vs confirmation:** the search scores every spec on outer-test origins **before 2024-01-01** only. Ranking metric: OOS
  R2 vs zero (MSE) for T3/T7a; QLIKE reduction vs HAR for T8. For each target the **top 3 specs** by search-period metric are
  frozen in a file (with its hash logged) before any confirmation-period row is read. **Confirmation:** those specs are scored once
  on 2024-01-01..2025-09-30: one-sided HLN-DM vs the principal benchmark, Holm across all confirmed specs (7 targets x 3), plus
  the same against the best benchmark. Origins from 2025-10-01 stay locked.
- **Also reported:** the full search distribution (share of specs beating the benchmark in the search period), so a "winner" can
  be read against how many specs were tried.
- A spec that wins the search and loses in confirmation is a search artefact and is reported as such.
- **D-064 freeze record (2026-10-21):** search run `data/live/search/v1`, 468 specs, 0 errors (lasso/elasticnet printed sklearn
  convergence warnings, mostly on the M1-M2 spread target). Top-3 list frozen in `top_specs.json`, SHA-256
  `e596f54916af65c3ab19bd96cbcaa9d1ac49d2b4a7def47b760fdaf2f362c5d2`, written before any confirmation row was read.

### D-065 · 2026-10-21 · Exploratory model search RESULT: no specification survives confirmation (protocol D-064)
- **Run:** `data/live/search/v1`, 468 specs (7 targets x 4 feature sets x up to 7 models x 3 samples/windows), report
  `outputs/model_search_report.md`. Search scored on outer-test origins before 2024-01-01; top 3 per target frozen (SHA-256
  e596f549...) and then scored once on 2024-01-01..2025-09-30 (424-448 origins per target). Holdout not evaluated.
- **Search period:** returns rarely beat the forward curve (share of specs with R2 > 0: 0.20 at h1, 0.02 at h5, 0.04 at h20; best
  +0.008 / +0.011 / +0.094). M1-M2 spread changes at h20 beat "no change" in 83 % of specs (best R2 +0.29): mean reversion of the
  spread, which own-lag AR also captures. Vol: no spec beats HAR at h5; 5 of 24 beat it at h20 (best +0.14, all on the short
  2021+ sample).
- **Confirmation:** 0 of 21 confirmed; every Holm-adjusted p = 1.00. The search winners shrink or reverse: T3 h20 best +0.094 ->
  -0.077; T7a h20 best +0.289 -> -3.77 (the learned spread mean reversion is crisis-sized, and 2024-25 spreads were calm, so the
  forecasts overshoot); T8 h20 best +0.14 -> -0.56 vs HAR. Best confirmation numbers: T3 h5 lightgbm_deep ALL rolling +0.004
  (p 0.44), T3 h1 lightgbm P rolling +0.0006 (p 0.44). Directional hit rates 0.45-0.54.
- **Reading:** this is the classic signature of selection on noise: the ranking of specs in 2017-2023 carries no information about
  2024-25. Across 468 specs the factor medians (feature set, model, window) are all near or below zero for returns; tree models
  lose less than linear ones (they shrink towards zero), not more skill. With everything currently in the store, no tested model
  forecasts TTF returns, M1-M2 changes or realised vol better than the forward curve / HAR out of sample.
- **Not tried (would each be a new pre-registered search):** forecast combination of many specs (Level 6), shrinkage of
  forecasts towards zero, HAR plus fundamentals for vol, classification of large moves (T9), BQL weather/EFOR inputs (history too
  short), intraday or event-time sampling.

### D-066 · 2026-10-22 · Model search v2 protocol (user-directed follow-ups to D-065), fixed before any v2 number
- **Same split as D-064:** everything chosen or fitted on outer-test origins before 2024-01-01 (search period); each confirmed
  item scored once on 2024-01-01..2025-09-30; one Holm across ALL v2 confirmed items; holdout locked. The v1 confirmation numbers
  are known, so no v2 choice may use them: v2 selection reads search-period rows only (enforced in code as in v1).
- **A. Forecast combination** (stored v1 forecasts, all 7 targets): (A1) equal-weight mean of every v1 spec of the target;
  (A2) mean of the 10 best v1 specs by search-period metric. Vol combinations average log forecasts (geometric mean).
- **B. Shrinkage towards the benchmark:** for A2 and for the search-best single spec, a factor lambda in [0, 1] = no-intercept OLS
  of the actual on the forecast over the search period (returns, spreads: forecast x lambda; vol: log forecast pulled towards
  HAR's log forecast by lambda). Applied unchanged in confirmation.
- **C. HAR plus fundamentals (T8 h5, h20):** new model `har_ridge`: log-HAR(1,5,22) by OLS (floor 0.01), then ridge on HAR's
  log residuals with the feature set (inner-CV alpha; a large alpha returns HAR). Feature sets PX and ALL; samples long_exp and
  short_exp; 8 specs. Top 1 per horizon by search-period QLIKE reduction vs HAR is confirmed.
- **D. Large-move classification (T9b `build_tail`, |r(t,h)| > 1.5 sigma_t sqrt(h), h = 5, 20):** models `threshold_logistic`
  and `lightgbm_event` (both calibrated); feature sets P, PX, PXS, ALL; samples long_exp and short_exp; 32 specs. Loss: Brier.
  Benchmarks: base rate (expanding) and the price-only logit (`threshold_logistic` on P, same sample). Top 2 per horizon by
  search-period Brier skill vs base rate are confirmed, against both benchmarks.
- **Confirmed items:** A 14, B 14, C 2, D 4 = 34; Holm across the 34 (D items count twice, once per benchmark: 38 tests).
- **E. BQL weather and EFOR forecasts: not run.** BQL forecast vintages start 2025-01-01 and the holdout starts 2025-10-01, so the
  pre-holdout sample is one partial heating season; EFOR vintages start 2026-10-12. Both need accumulated history (see STATUS).
- **D-066 freeze record (2026-10-22):** v2 run `data/live/search/v2` (40 C/D specs + 4 base-rate benchmarks, 0 errors; same
  cached feature matrix as v1, `features_b65b6dbb79a14910`). All choices written to `frozen.json` before any confirmation row
  was read, SHA-256 `2693eba17eb93ea916b001c02c226fa0df654ec4f6418adec2d6734cfa125aa3`.

### D-067 · 2026-10-22 · Model search v2 RESULT: one item passes vs HAR but loses to trailing vol; nothing else confirms
- **Run:** protocol D-066, frozen SHA-256 2693eba1..., report `outputs/model_search_v2_report.md`, 38 tests (34 items, the 4
  classifier items against two benchmarks), Holm across all. Confirmation 2024-01-01..2025-09-30; holdout not evaluated.
- **A (combinations) and B (shrinkage), returns and spreads:** nothing confirms. Best: T3 h5 mean of all 84 specs, R2 +0.011
  (fold wins 0.75, p 0.25); the search-best T3 h5 spec shrunk by lambda 0.68, +0.009 (p 0.31). All T3 h20 and T7a items are
  negative (T7a h20 combinations -1.3 to -1.5). The search-period lambdas were about 1 for returns and spreads, so shrinkage had
  little to remove; the problem is the sign and timing of the forecasts, not only their size.
- **B, vol:** shrinking the top-10 vol combination towards HAR (lambda 0.14 at h5, 0.06 at h20) gives +3.8 % QLIKE vs HAR at h5
  (raw p 0.009, Holm 0.33, not confirmed) and +0.9 % at h20. In effect the shrunk forecast is HAR.
- **C, HAR + PX (`T8_h20|PX|har_ridge|short_exp`): passes the pre-registered rule vs HAR** (QLIKE +3.35 %, all 4 folds, HLN-DM p
  1e-6, Holm p ~0, block-bootstrap p ~0). Scrutiny:
  - PX is price + curve + calendar + cross-commodity: price information, not fundamentals.
  - It lost to HAR in the search period (2022 -2.2 %, 2023 -8.7 %), and was frozen only as the least-bad of four negative specs.
  - It is HAR in disguise: correlation of log forecasts with HAR 0.999, median ratio 0.989. In calm 2024-25 the crisis-fitted
    HAR over-forecasts, and the ridge stage trims it by about 1 %.
  - Against the best benchmark in the confirmation period, the plain trailing 20-day vol, it is 47 % WORSE (p 0.97).
  - Verdict: a small, regime-dependent level correction to HAR; not a useful vol forecaster and no evidence for fundamentals.
- **D (large-move classification):** vs the base rate, T9 h20 lightgbm_event has Brier skill +0.147 (PXS, raw p 0.006, Holm 0.23)
  and +0.148 (P, raw p 0.04), but both lose to the price-only logit (-0.012, -0.011). T9 h5 classifiers lose to the base rate.
  Large-move risk at 20 days is partly predictable from prices alone; fundamentals add nothing.
- **E (BQL weather, EFOR):** not run, as D-066 states.
- **Overall (v1 + v2, 506 specs and 72 confirmed tests):** no model built from the store forecasts TTF returns or M1-M2 changes
  better than the forward curve, or realised vol better than the best simple benchmark, out of sample. The only reproducible
  predictability is price-based: vol clustering (HAR, trailing vol) and large-move probability from price features.

### D-068 · 2026-10-22 · Model search v3 protocol: later outright months and later month spreads (user-directed)
- **User direction:** predict outright months other than the front (M2, M3, M4) and later month spreads (M2-M3, M2-M4).
- **New targets (code + tests in this entry):** `build_mk_logret(k)`: fixed-contract log return of the contract k-1 positions
  after the held front (no roll inside a return, same rule as T3); `build_spread_change("m<i>m<j>")`: change of M_i - M_j with both
  legs fixed at t (m1m2 unchanged). Targets: M2, M3, M4 returns at h = 1, 5, 20 (9) and M2-M3, M2-M4 changes at h = 5, 20 (4).
- **Same grid and protocol as D-064:** 4 feature sets x 7 models x 3 samples per target = 1,092 specs; benchmarks zero (forward
  curve / no change), rolling mean 60, AR on own lags; ranking on outer-test origins before 2024-01-01 only; top 3 per target
  frozen with its SHA-256 before any confirmation row is read; plus (A1) the equal-weight mean of all 84 specs of each target.
  Confirmation once on 2024-01-01..2025-09-30, Holm across all 52 tests (13 x 3 + 13). Holdout locked.
- **Caveat stated before the run:** M2..M4 returns are highly correlated with M1 returns, and the T3/T7a results (D-065, D-067)
  are known; the v3 choices use v3 search-period rows only, so they are not selected on those results.
- **D-068 freeze record (2026-10-22):** v3 run `data/live/search/v3`, 1,092 specs, 0 errors, feature cache
  `features_b65b6dbb79a14910` (same as v1/v2). Top-3 list frozen before any confirmation row was read, SHA-256
  `3eb328d5461aafa752a37d6795de9a0aafd39cef8ee350cbeda4eddb79ff217b`.

### D-069 · 2026-10-22 · Model search v3 RESULT: later months and later spreads, nothing confirms
- **Run:** protocol D-068, frozen SHA-256 3eb328d5..., report `outputs/model_search_v3_report.md`. 1,092 specs; 52 confirmation
  tests on 2024-01-01..2025-09-30 (431-450 origins each), Holm across all. Holdout not evaluated.
- **Search period:** outright M2-M4 returns behave like the front: 2-18 % of specs beat the forward curve, best R2 +0.005..+0.10.
  20-day later spreads looked strong (M2-M3 h20: 64 % of specs positive, best +0.40; M2-M4 h20: 49 %, best +0.40); 5-day spreads
  weak (best +0.05..+0.07).
- **Confirmation:** 0 of 52 confirmed; every Holm p = 1.00. The 20-day spread winners collapse exactly as M1-M2 did in v1:
  M2-M3 h20 +0.40 -> -1.60, M2-M4 h20 +0.40 -> -0.64 (the learned crisis-sized mean reversion overshoots calm 2024-25 spreads;
  even a 60-day rolling mean beats them). Outright returns: best M3 h1 ridge PX +0.0013 (p 0.37); the equal-weight means of all 84
  specs are within +-0.01 for h1/h5 (best M2 h5 +0.0064, p 0.36) and negative at h20.
- **One observation, not a result:** M2-M4 h20 forecasts got the sign right on 72 % of confirmation origins (63-66 % for the other
  top specs and the mean) while their R2 was strongly negative: direction partly right, magnitude far too large. The 431 origins
  overlap by 20 sessions (about 22 independent windows), and this was noticed after the confirmation, so it is a lead for a new
  pre-registered test (sign-only or magnitude-calibrated spread forecasts), not evidence.
- **Overall (v1-v3, 1,598 specs, 124 confirmation tests):** no outright month (M1-M4) and no month spread (M1-M2, M2-M3, M2-M4)
  is forecast better than the forward curve / no-change benchmark out of sample with the data in the store.

### D-070 · 2026-10-22 · Market-behaviour states "chill / normal / hot" (3 to 10 sessions): design and tests, fixed before any number
- **User direction:** cluster market behaviour into "very chill", "normal" and "hot" episodes lasting 3 days to 2 weeks,
  calibrate, and redo the earlier tests with these states in mind.
- **Behaviour measures (daily, from the point-in-time feature matrix, all known at the origin):** v = ln(rvol_5d / median of
  rvol_5d over the 250 previous sessions) (relative volatility); s = ln(mean of |r_1d| over 3 sessions / rvol_60d-implied daily
  sd) (shock intensity); c = ln(mean |daily change of M1-M2| over 5 sessions / its 250-session median) (curve activity). Relative
  measures make the states episodic (a hot week inside a calm year, a calm week inside 2022), not one long 2022 regime.
- **Model:** 3-state Gaussian HMM with diagonal covariances, Baum-Welch EM, with every self-transition clamped to [2/3, 0.9] after
  each M-step, so the expected episode length 1/(1 - p_ii) is 3 to 10 sessions (3 days to 2 weeks). States ordered by the mean of
  v: chill < normal < hot. Measures standardised with training-window moments only.
- **Point in time:** refitted every 1 January and 1 July from 2018 on all observations strictly before that date; the filtered
  probabilities (forward recursion only, never smoothed) for origins in the following half-year use that fit. No smoothed state
  ever enters a feature or a test.
- **R1 calibration report:** per refit: state means, transition matrix, expected durations; on the search period: empirical run
  lengths of the most-probable filtered state, time shares, and label agreement between consecutive refits.
- **R2 regime-conditional evaluation (stored v1 + v3 forecasts, 20 targets):** per target, the frozen top-1 spec and the mean of all
  specs, scored per state (argmax filtered at the origin) on the confirmation period vs the target's principal benchmark;
  Holm across all tested cells (n >= 60).
- **R3 regime-aware search:** add p_chill, p_hot and days-in-current-state to the feature sets PX and ALL; models ridge, lightgbm,
  lightgbm_deep (vol targets: ridge, lightgbm on ln RV); samples long_exp, long_roll3y; all 20 targets. Top 3 per target by
  search-period metric frozen (SHA-256) and confirmed once; Holm across them.
- **R4 forecasting the state itself:** y = 1[at least 60 % of the next h sessions (h = 5, 10) are "hot"], label from the same
  point-in-time filtered states. Benchmarks: base rate, and the HMM's own Markov forecast (mean over j = 1..h of P(hot at t+j) from
  the filtered probabilities and the transition matrix). Models threshold_logistic, lightgbm_event on PX+R and ALL+R, long_exp.
  Top 1 per h confirmed against both benchmarks (Brier), Holm across them.
- Same search/confirmation split (before 2024-01-01 / 2024-01-01..2025-09-30); holdout locked.
- **D-070 amendment (2026-10-22, before any R3/R4 number):** state probabilities exist from 2018-07-02 (the first refit with >= 250
  training sessions is 2018-07-01). With samples from 2017 the coverage filter (measured before the first test fold, ~2018-01)
  would drop every regime column. R3 samples are therefore `r_exp` and `r_roll3y`: origins from 2018-07-01, expanding and rolling
  3 years. R4 uses `r_exp`. Nothing else changes.

### D-071 · 2026-10-22 · Behaviour states RESULTS (design D-070): states are well calibrated; nothing they enable beats the benchmarks
- **R1 calibration** (`data/live/regimes/behaviour_states.parquet`, 17 half-yearly refits 2018-07..2026-07, 2,141 origins):
  - Stable fits: relative-vol state means about -0.47 (chill, vol ~0.6x its one-year median), +0.05..+0.26 (normal),
    +0.53..+0.70 (hot, ~1.9x). Expected durations 6-10 sessions; "hot" sits at the 10-session clamp from 2019 on (hot spells
    want to last longer than two weeks; the clamp shortens them by construction).
  - Search period (2018-07..2023): time shares chill 38 %, normal 30 %, hot 32 %; median run 4 / 4 / 7 sessions; 48-59 % of runs
    are 3-10 sessions, 16-28 % are 1-2-session blips, 13-29 % exceed 10. Hot is defined by curve activity (median +1.08) and
    relative vol (+0.63); the shock measure barely separates hot from normal. Confirmation 2024-25: hot only 9 % of origins.
  - Label agreement between consecutive refits: median 94 % (min 75 %); median filtered confidence 0.99.
- **R2 conditional evaluation (stored v1/v3 forecasts):** 120 cells, 80 testable (hot has about 40 confirmation origins, < 60, so
  no hot cell is testable in 2024-25); 0 confirmed, all Holm p = 1.00. Best: 5-day returns in chill states, mean of all specs,
  R2 +0.013..+0.016 (p 0.22-0.30).
  - Exploratory, not pre-registered (the mean of all specs involves no selection, so its 2018-2025-09 forecasts are out of
    sample): in hot states the 1-day return combinations are positive for M1..M4 (R2 +0.015..+0.019, p 0.06-0.12, highly
    correlated targets); chill/normal mostly negative; ML vol forecasts are worst in hot states (-2 to -4 vs HAR). A lead only.
- **R3 regime-aware search** (`search/v4_regime`, 232 specs, frozen SHA-256 18aeb3ba...): 0 of 60 confirmed, all Holm p = 1.00;
  best M2-M4 1-day ridge with regime features +0.0008..+0.0014 (p 0.36-0.42). The regime features did not stop the 2024-25 spread
  collapse; it got worse (T7a h20 median -3.07 vs -1.49 without them; M2-M4 h20 -1.68 vs -0.64).
- **R4 forecasting "hot" ahead** (`search/v5_hot_ahead`, frozen SHA-256 5448d289...): the frozen classifiers (lightgbm_event,
  ALL+R) beat the base rate strongly (Brier skill +0.59 at h5, +0.47 at h10, all folds, Holm p ~0) but NOT the HMM's own Markov
  forecast from the current state probabilities (-0.077 at h5, +0.002 at h10; p 0.75 / 0.49). Hot spells are predictable from
  their own persistence; prices, curve and fundamentals add nothing to that.
- **Verdict:** the clustering works as a description (stable, interpretable, 3-10-session episodes with the stated caveats), and the
  state persistence is a real, usable forecast of the near-term market state. It does not unlock price, spread or vol forecasts that
  beat the forward curve / HAR out of sample.

### D-072 · 2026-10-23 · LNG morning brief (operational report, not a research result)
- **What:** `cli brief` writes `outputs/brief/lng_brief_<date>.html`, a self-contained daily brief for an LNG trader/originator, read
  only from the live store (no vendor calls). Code `src/ttf_forecaster/brief/` (data, analytics, charts, insights, report); every
  assumption in `configs/brief.yaml`; tests `tests/unit/brief/`.
- **Sections:** ranked headline insights; price board (fixed-contract changes, 1y percentile, z-scores) and curves; spreads
  (JKM-TTF same delivery month, TTF-HH, hub basis, M1-M2, summer-winter); US Gulf netbacks to NWE vs N Asia by delivery month
  and the US margin over 115 % HH; EU storage vs the 5y range with a five-winter replay to 31 Mar and a country table; Norway
  flows and Gassco planned work; LNG send-out, imports by region, the declared-ETA arrivals pipeline and diversions; global
  LNG (AHOY) and Baltic freight; ECMWF ensemble HDD vs the 10y normal with day-on-day revision; EFOR gas demand, wind and
  residual load; fuel switching and day-ahead power; TTF realised/implied/HAR vol, a forward-centred HAR cone and the
  chill/normal/hot state (D-070, recomputed on the store with the same refit schedule).
- **Framing:** the brief states the research result: fundamentals are context, not a directional forecast; the forward is the
  point forecast; vol and state persistence are the forecastable parts. Insight scores are ranking heuristics.
- **Read-path choices:** grades A-C admitted (situational, never a backtest); weather normals read without the as-of filter
  (climatology of past years is known ahead; the store stamps publication = event day); a spike filter drops isolated prints
  above 4x the centred 15-day median (catches the 2026-10-05 EU send-out print); partial forecast days are dropped.
- **Units policy (2026-10-23, user request):** each table and chart axis holds one unit. Gas flows, production, demand,
  send-out and LNG trade in GWh/d (mcm at 10.55 GWh/mcm, the factor Gassco's paired series use; LNG tonnes at 15.2 MWh/t,
  m3 LNG at 0.45 t/m3); stocks in GWh, 30-day imports in TWh; the price board all in EUR/MWh (day-by-day FX, Brent as
  oil-equivalent at 5.8 MMBtu/bbl) with $/MMBtu and the exchange quote alongside; spreads grouped by unit; power in EUR/MWh
  (GB from GBP); fuel switching split into thermal and electric EUR/MWh tables; counts in their own tables. Every chart axis
  carries a name and unit.
- **Presentation (2026-10-23):** charts are interactive Plotly (hover values, zoom, legend toggles); plotly.js is embedded
  once so the file works offline (~6 MB). Tables size to their content.
- **ASSUMED (to confirm):** freight model (174k m3, 3.5 m MMBtu delivered, round trips 26 / 50 days, flat voyage and regas costs),
  JKM expiry on the 15th of M-1 and Brent on the last business day of M-2, efficiencies gas 45 % / coal 38 %, storage target 90 %.
- **Refresh (user-authorised 2026-10-23):** `scripts/refresh_market_data.py` tops up curves, every stored `known` registry
  series and the TPD:DEX cargo imports from a few days before their last point (temporary authorised config copy). It keeps
  monthly contracts only, never stores a row before its publication time (an intraday settle would block the final one),
  drops post-expiry prints, and keeps stored values on re-delivery (a cargo reported late for a stored day is in the side
  table but not in that day's total). First run: curves to the 22 Oct settle, 412 series (382 advanced, 0 failed), 13,037
  cargoes. A first pass wrote quarter/season/year contracts and a 23 Oct intraday TTF row; both were stripped from the parts
  written in that pass before anything read them. Spark freight/basis are not in this store; the Gassco sheet is manual.

### D-073 · 2026-10-26 · Morning brief: Asian LNG importers and an "Inflation & fixed income" section (operational)
- **User request:** add Chinese LNG imports to "Global LNG & freight"; add a section with US / euro-area / Japan 2Y, 10Y and
  30Y yields and inflation history and forecasts.
- **Discovery (read-only reference checks, 2026-10-26):** `AHOYIMCN` (China, AHOY daily net imports; `AHOYIMCH/CI` do not
  exist), plus `AHOYIMJP/KR/TW/IN`; yields `USGG2YR/10YR/30YR`, `GDBR2/10/30` (Bunds as the euro benchmark), `GJGB2/10/30`;
  policy `FDTR`, `EUORDEPO`, `BOJDTR`; CPI `CPI YOY`, `CPI XYOY`, `ECCPEMUY`, `CPEXEMUY`, `JNCPIYOY`, `JNCPIXFF`; consensus
  `ECPIUS/ECPIEU/ECPIJP 26..28`; market-implied `USGGBE02/05/10`, `JYGGBE10`, `FWISUS55`, `FWISEU55`, `USSWIT1/2`,
  `EUSWI1/2`. Empty or absent (not registered): JPY inflation swaps, `FWISJY55`, `ECPIJN..`.
- **Registry:** five importers in `bloomberg_lng.yaml`; 37 rates/inflation series in the new `bloomberg_macro.yaml`
  (publication lags ASSUMED and labelled). Not used by any research feature.
- **Pull (user-authorised):** `refresh_market_data.py --new-prefix ...` (new option: backfills only known series under the
  given prefixes from `history_from`): 42 new series, 90,828 rows, 0 failures. Later runs top them up with the rest.
- **Brief:** China/Japan/Korea/Taiwan/India rows in the LNG flow table (GWh/d) and an Asian-importers chart; new section with
  a yields table (%, changes in bp), curve slopes (bp), policy rates, an inflation table (realised, consensus with 1-month
  revision, swaps, 5y5y, breakevens, all %), and charts for yields + policy, curves vs 1m/1y ago, CPI with consensus and the
  1Y swap, market-implied inflation, and consensus revisions over time.

### D-074 · 2026-10-26 · Morning brief: "Positioning: Commitments of Traders" section (operational)
- **User request:** a COT section for TTF, Brent and Henry Hub, pulling the data.
- **Identifiers:** reused from IntradayPrice_forecaster (`//blp/instruments` + reference check 2026-10-23): CFTC disaggregated
  NYMEX NG (`CFCDO*`, OI `NYMONOIN`), ICE Futures Europe Brent COT (`ICCBB*`), ICE Endex MiFID II TTF report (`IU60*`, MWh, no
  OI ticker). 26 series in `configs/sources/bloomberg_cot.yaml`; release lags ASSUMED from the published calendars (HH/Brent
  as-of Tue, out Fri; TTF as-of Fri, out Wed). Backfilled with `refresh_market_data.py --new-prefix cot.`: 18,958 rows, 0 failures.
- **Section:** cross-market fund positioning in % of open interest (1w/4w change, 3-year z and percentile, gross long/short,
  commercials); native tables (contracts; TTF in TWh); charts of fund net vs prompt price, net by trader role, and fund gross
  long/short. TTF OI = sum of category longs. Insight fires only at |z| >= 1.5 or a 3-year percentile <= 5 / >= 95, worded as
  crowding context: IntradayPrice_forecaster D-021..D-024 found no 1-day / 1-week predictability from positioning.
- **Freshness:** per-family age limits (COT 8/10 business days, CPI 35) replace the daily 2-day rule for weekly/monthly data.

### D-075 · 2026-10-26 · Morning brief: "Liquefaction capacity" section from S&P Global LNG Analytics (operational)
- **User request:** current and upcoming liquefaction capacity (mtpa) by country and project, from the Platts data behind the
  user's Excel add-in workbook (`PlattsGetData("Global LNG Analytics Plus","Liquefaction-Trains",...)`).
- **Data:** `data/liquefaction.py` + `scripts/pull_liquefaction.py`. `--api` uses `spgci`
  `LNGGlobalAnalytics.get_assets_contracts_liquefaction_trains` (+ projects for market/basin) with credentials from the
  environment ONLY (`SPGCI_USERNAME`, `SPGCI_PASSWORD`, optional `SPGCI_APPKEY`); they were not set on 2026-10-26, so the first
  snapshot came from the workbook's cached values (`--from-workbook`, values only, no macro): 824 trains, 812 with capacity,
  records modified up to 2026-10-22. Snapshots append to the git-ignored `data/live/side/liquefaction_trains.parquet`.
  `run_morning_brief.py` snapshots via the API when the credentials exist.
- **Definitions (in the section text):** operating = started on the chosen basis and not offline; firm = Under Construction,
  Commissioning, FID Reached; pre-FID = Proposed; Stalled/Speculative/Canceled/Construction Suspended excluded. Basis = S&P
  estimated start (default) or operator-announced; offline with no date uses the status-change date. Nameplate only (the 2026
  Qatar outage is not in capacity). Source gap: Brunei LNG has no supplyMarket; filled from the project name.
- **First read (2026-10-26):** 502 mtpa operating; firm +62 mtpa in 12 months, +117 in 24, +229 to end-2030 (731 mtpa); US 106 ->
  222 mtpa; S&P dates later than announced (2027: 30 vs 78 mtpa), North Field East T1-T4 slipped 13-27 months.
- **Security note (reported to the user):** `Data/lng_report/platts.py` carries a plaintext S&P password as an environment-variable
  fallback; not used here.

### D-076 · 2026-10-26 · Liquefaction: available capacity under the Strait of Hormuz disruption
- **User correction:** the 77.4 mtpa of Qatar that D-075 showed as operating is not reaching the market.
- **Evidence (AHOY, stored):** Qatari exports ~80 mtpa annualised to 2026-03-03, zero from 2026-03-04, 5-16 mtpa since (11.9 over
  the last 30 days). UAE (Das Island, inside Hormuz) fell from ~5 to 0.7 in March, partial since (3.7 last 30 days). Oman
  (Qalhat, outside Hormuz) unchanged at ~12. New series `lng.uae.exports_t_per_d` (AHOYEXAE), `lng.oman.exports_t_per_d`
  (AHOYEXOM), reference-checked and backfilled 2026-10-26.
- **Rule (`configs/brief.yaml liquefaction.disruptions`, `brief/liquefaction.disruption_overlay`):** for an affected country,
  available = completed months' mean exports annualised, capped at nameplate; the current month and beyond use the trailing
  30-day rate, held flat while `end` is null (stated scenario: the disruption persists; Qatar's North Field East additions add
  nothing available until it ends); nameplate again from `end`. The start month blends pre-disruption days at nameplate.
- **Brief:** "Available now" 434 mtpa vs 502 nameplate (KPIs, country table, insight); the timeline stacks available capacity
  with nameplate drawn as lines; upcoming Qatari trains flagged "Strait of Hormuz: shut"; a box states the disruption with the
  numbers. Test `test_disruption_overlay_caps_capacity_at_observed_exports`.

### D-077 · 2026-10-26 · Weather through BSRCH COMDTY:WEATHER (no Excel); daily snapshot switched
- **User request:** refresh the weather (HDD) every day through BSRCH, using the attached Bloomberg_WeatherData_EFOR workbook.
- **Finding:** BSRCH `COMDTY:WEATHER` (provider WSI) serves the same data as BQL `weather()` (D-042) from the Python API. Checked
  on the ECMWF ensemble-mean run of 2026-10-22: HDD for DE, NWE, CEE, SEE and EEE identical to the stored BQL values on every
  common day (max abs diff 0.0; EEE after using location-local days), DE observed HDD identical 2026-10-05..18. Codes: country
  ISO codes; regions NWE, CEE (= BQL CENTRAL EUROPE), EEE (EASTERN), SEE (SOUTHEAST). Archive back to at least 2025-06.
- **Code:** `data/weather_bsrch.py` (parsers; rows in the BQL convention, same series ids/models, `source=bloomberg_bsrch_weather`),
  `pipelines/bsrch_weather.py` (`pull_forecasts`, `pull_actuals`, `daily`: every run of the last 7 days not stored yet, plus
  actuals). Always request an explicit `publication_date` (00Z run): without it BSRCH returned an incomplete newest run (5 days).
  `location_time=true` so the day is the location's local date. ~39 s per run (84 requests: 12 locations x 7 model types).
- **Ops:** `run_daily_snapshot.py` now pulls weather through BSRCH by default (`--weather-source bql` keeps the old route);
  `run_morning_brief.py` runs the same step after the market refresh. Gaps filled: runs 2025-07-20..27 and 2026-10-24..25;
  every daily run from 2025-01-01 to 2026-10-26 is now stored. Tests `tests/unit/weather/test_weather_bsrch.py`.

### D-078 · 2026-10-26 · Morning brief: "Options activity" section (operational)
- **User request:** total options traded volume (calls, puts, calls + puts) over time, as `=BDH("FJSA Comdty",
  "AGGREGATE_CALL_VOL, AGGREGATE_PUT_VOL",...)`, pulled through the Python API.
- **Data (`configs/sources/bloomberg_options.yaml`):** aggregate call/put volume and open interest across all strikes and
  expiries, FJSA Comdty (TTF, ICE Endex; from 2020-12) and COA Comdty (Brent, ICE; from 2015). Fields must be lower-case for the
  adapter. NGA (Henry Hub) answers but with ~2-7k lots/day, far below the NYMEX gas options complex: not registered. A day's
  value is intraday until the exchange's end-of-day report, so it counts as published the next business morning (ASSUMED).
  Backfilled 2026-10-26 (TTF 1,433-1,525 rows per series, Brent ~3,045); `refresh_market_data.py` tops them up daily.
- **Section:** last-session table (lots; vs 20-day average; 1-year percentile of 20-day activity; put/call by volume for the
  day and 20 days, and by open interest), daily stacked call/put volume with the 20-day average (1y), and put/call ratios (3y).
  An insight fires on unusual activity (|vs 20d| >= 40 % or percentile >= 90) or skew (20-day put/call <= 0.6 or >= 1.6).

### D-079 · 2026-10-28 · Morning brief: "JKM MOC flow (Platts)" section (operational)
- **User request:** the two Platts JKM MOC charts of the desk report (`Data/lng_report/report.py`, last two plots:
  `platts.plot_net_history` cumulative and `plot_net_heatmap`) in the morning brief.
- **Data (`configs/sources/platts_moc.yaml`, `data/jkm_moc.py`):** spgci `EWindowMarketData.get_botes("Asia LNG Derivative",
  consummated, paginate=True)`: 13,488 trades, 2020-07-16 .. 2026-10-28, ~16 s. The desk report reads page 1 only (~1,000
  trades, ~47 sessions); the brief stores the full tape in `data/live/side/jkm_moc_trades.parquet` (replaced each pull) and
  filters `update_time <= as_of`. `scripts/pull_jkm_moc.py`; `run_morning_brief.py` runs it after the refresh, with the desk
  report's S&P login (`--desk-credentials`) when SPGCI_USERNAME/SPGCI_PASSWORD are not set.
- **Section (after Options activity):** cumulative net lots per counterparty over the last 45 sessions, top 10 names by gross
  lots plus OTHER (right axis in cargo equivalents, 340 lots/cargo), and a counterparty x session net-lots grid for the last 10
  sessions (top 15 by |net|, ordered by window net, window total on the right). Plotly, the brief's light style. Differences to
  the desk charts: only the two JKM outright products count (the desk's `contract=None` would also include 84 rows of
  "Platts LNG Derivatives"); the window is fixed in sessions (`configs/brief.yaml moc`) rather than set by page 1 of the API.
  Freshness row "Platts JKM MOC tape". Test `test_moc_flow_nets_outrights_and_balances_to_zero`.

### D-080 · 2026-11-20 · Morning brief: "Power Mix Generation" section (operational)
- **User request:** bring the PowerFundamentalsModels/power_stack work and data into the morning brief: reaction of the main
  power prices and its probable cause; wind and solar output and capacity, realised and forecast; the same for French
  nuclear; thermal-fleet availability in Germany and France; anything else relevant.
- **New data:**
  - EEX DE/FR base/peak futures, week/month/quarter/year, specific contracts only (`configs/sources/eex_power.yaml`,
    `data/power_forwards.py`, `scripts/pull_power_forwards.py` → `data/live/side/power_forwards.parquet`). Roots from the
    power_stack discovery (2026-11-17), every ticker reference-checked (EEX, contract size, last trade in delivery).
  - EUA December contracts (MOZyy, ICE Endex) in the same table, so the gas-plant cost uses the EUA of the delivery year
    and the same trade date. The store's `price.eua.front_eur_t` trails power by a session (registry rule).
  - SMARD hourly DE-LU/FR day-ahead and German generation by fuel (`configs/sources/smard.yaml`, `data/smard.py`,
    `scripts/pull_smard.py` → `side/smard_hourly.parquet`; public; overwrites with SMARD's latest values).
  - `power.fr.load_act_mw` (LD1CFR ACT 24AV Index, reference-checked 2026-11-20), backfilled from 2020.
  - `run_morning_brief.py` runs both pulls after the market refresh.
- **Data finding:** Bloomberg dates the EPEX day-ahead indices (LPXBHRBS, PWNXFRAV, …) by AUCTION day, so the store's day D
  holds delivery D+1. Checked day by day against SMARD hourly means, 9-20 Nov 2026, DE and FR. Generation actuals are dated
  by delivery day. Both power tables now show delivery days (`analytics.to_delivery_day`).
  - The same holds for every market in the "Power & fuel switching" table:
    - NL and BE also match SMARD exactly once shifted (correlation 1.000, vs 0.63-0.77 unshifted).
    - PL correlates 0.98: its store series is in PLN, SMARD's in EUR.
    - In all nine markets, including IT, ES, Nordpool and GB, the cheapest store day is Saturday, i.e. Sunday delivery.
  - That table now has a "Delivery day" column; GB is converted at the auction day's EURGBP.
  - The freshness row reads "Day-ahead power (auction date)".
  - A first attribution fit on the misaligned dates gave R² 0.58 for Germany; after the shift it gives 0.89.
- **Section contents:**
  - Day-ahead table by delivery day.
  - Probable cause of the latest day-ahead move: OLS of the daily base price on residual load, the gas-plant cost of the gas
    traded the day before, weekend flags and (FR) nuclear available, last 120 delivery days. Contributions = coefficient ×
    change. For days without published actuals, the EFOR run issued before the auction is used, for both days of the
    comparison. A sentence says when the fit does not explain the move.
  - EEX forward board with fixed-contract changes, and gas-plant cost for the same period. Fuel pass-through β = no-intercept
    slope of daily power changes on cost changes over the last 250 trade dates; the day's move is split into gas, CO2 and
    power-specific parts.
  - Hourly price shape and German hourly mix (SMARD).
  - Wind/solar: BNEF year-end capacity, interpolated and then extrapolated at the last year's pace; 5-year load-factor normal
    × today's capacity; EFOR next 7 days and week 2, with the revision vs the previous run.
  - French nuclear: availability = 63.0 GW (ASSUMED, as power.yaml) − REMIT unavailable. Output + outages peaked at 63.8 GW
    over the last year, which supports the constant. Shows the latest plan vs the plan a week earlier, and a monthly table
    vs last year.
  - Thermal availability: DE installed GW from the BNetzA Kraftwerksliste via power_stack `fleet_on`; REMIT covers units
    ≥ 100 MW only, so availability is an upper bound. FR non-nuclear shows outages only.
  - Daily generation mix, and German gas burn for power at the brief's 45 % efficiency.
  - power_stack fair value: Cal re-evaluated at today's TTF Cal and EUA Dec through the model's own sensitivity grid.
  - Up to 4 headline insights; 5 freshness rows.
  - The section fails soft: an error box replaces it, and the rest of the brief still builds.
- **Not a forecast:** the attribution and pass-through are linear descriptions of the recent past. The stack-model gap is
  risk premium plus model error (the model under-prices evenings).
- Tests: `tests/unit/brief/test_power_mix.py` (16, synthetic only).

### D-081 · 2026-11-20 · Morning brief: headline prices in $/MMBtu; FX carried to the latest settle day (operational)
- **User request:** every price in the Headlines in USD/MMBtu, not EUR/MWh.
- **Change:**
  - The headline tiles (TTF, JKM, Henry Hub, NBP, Brent oil-equivalent) show the prompt in $/MMBtu, with fixed-contract
    d/d and w/w changes in $/MMBtu (`price_board` adds `chg_*_usd`, `z_1w_usd`, `pct_1y_usd`).
  - The gas and oil headline lines (TTF, JKM, summer-winter spread, fuel-switching gas prices) are in $/MMBtu too.
  - Power prices and power margins (day-ahead, EEX forwards, clean spark/dark) stay in EUR/MWh: a $/MMBtu figure for
    electricity would mislead.
  - The sections below the headlines keep their units.
- **Bug fixed on the way:**
  - The store publishes EURUSD/EURGBP the next business day (registry rule), so the latest settle day had no FX print.
    `fx_series` reindexed without filling NaN, so every converted price of that day was NaN, and the board fell back to the
    day before.
  - Effects: the "Last $/MMBtu" column was a day stale, non-EUR hubs (NBP, JKM, HH, Brent) were a day stale in EUR/MWh,
    and USD changes compared a different pair of days. For example, TTF read +3.61 EUR/MWh d/d but −1.52 $/MMBtu.
  - `fx_series` now carries the last print forward for at most 3 dates (as the fuel-switching section already did).
  - Test `test_fx_is_carried_to_the_latest_settle_day_so_conversions_do_not_go_stale`.
