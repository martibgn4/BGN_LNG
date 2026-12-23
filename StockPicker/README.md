# StockPicker — weekly US equity selection

A survivorship-bias-free, walk-forward stock selection model over the S&P 500,
built on the Bloomberg Desktop API. Produces five long-only names each week,
inverse-volatility weighted, with full factor attribution.

---

## Why the plumbing matters more than the model

Most stock-picking backtests fail for one of four reasons, all of which are
addressed structurally here rather than assumed away.

**1. Survivorship bias.** Selecting from *today's* S&P 500 means a 2010
backtest only ever considers companies that survived to 2026. It silently
knows which banks would not fail and which firms would not be acquired.

We pull point-in-time membership with `INDX_MWEIGHT_HIST` and an
`END_DATE_OVERRIDE`, which returns constituents *as they stood* on a past
date — including names now delisted, which appear under Bloomberg's dead-ticker
convention (`1436513D UN Equity`) and still carry full price history.

> Measured on this terminal: **959 unique names** have been S&P 500 members
> since 2006, of which **503 are members today**. The other **456 are exactly
> the names a naive backtest deletes.**

**2. Look-ahead in the features.** Deciding a Monday trade using Monday's own
close assumes information you only have after the bell. Every feature is
lagged one trading day before it touches a rebalance bar, and reported
fundamentals carry an additional 45-day publication lag.

**3. Unobtainable execution prices.** Close-to-close backtests assume a price
you can see but not reliably get. Execution here is at **VWAP**
(`EQY_WEIGHTED_AVG_PX`), which a worked retail order can actually achieve.

**4. Delistings that quietly vanish.** If a holding stops trading and the row
is simply dropped, capital teleports into the survivors. Here the final week is
marked to the last price the security ever printed — so an acquisition premium
is earned and a bankruptcy is taken in full.

---

## Layout

```
StockPicker/
  config.py            universe, fields, strategy and model parameters
  bbg/
    session.py         hardened blpapi client: chunking, retries, field exceptions
    universe.py        point-in-time index membership + dead-ticker handling
  data/
    store.py           incremental parquet cache (one file per security)
    panel.py           joins everything into the weekly cross-sectional panel
  features/
    technical.py       momentum, risk, volume, trend  (30 signals)
    fundamental.py     revisions, value, quality, crowding, sentiment
    crosssec.py        winsorise -> sector-neutralise -> rank-normalise
    registry.py        the signal catalogue + expected signs from the literature
  model/
    combine.py         IC-weighted blend (default) and a LightGBM challenger
    portfolio.py       selection, sector caps, inverse-vol sizing, vol targeting
  backtest/
    engine.py          weekly rebalance simulator with costs
    metrics.py         performance, regimes, drawdown, t-stats
    validate.py        look-ahead, shuffle and lag-sensitivity tests
  report/
    weekly.py          dark-theme HTML report with factor attribution
  scripts/
    build_universe.py  point-in-time membership (run monthly)
    ingest_history.py  price + fundamental pull (incremental)
    run_research.py    IC study, backtest, concentration sensitivity
    run_weekly.py      live picks + report
```

---

## Usage

Requires the Bloomberg Terminal running and logged in.

```bash
# one-off setup (~5 min + ~13 min)
python -m StockPicker.scripts.build_universe
python -m StockPicker.scripts.ingest_history

# research: factor ICs, backtest, sensitivity
python -m StockPicker.scripts.run_research --rebuild

# THE WEEKLY JOB -- refresh, pick 5, rebalance the paper book, write the report
python -m StockPicker.scripts.run_friday

# plan the trades without committing them
python -m StockPicker.scripts.run_friday --dry-run
```

`run_friday` is scheduled to run automatically every **Friday at 23:05 local**
(after the US close, which lands at 22:00 CET). It is idempotent — re-running
for the same week produces "no trades" rather than duplicating the book.

### Two scheduled jobs

| | When | What it does | Trades? |
|---|---|---|---|
| `run_daily` | **17:00, Mon-Fri** | Re-prices the held names, appends a NAV mark and a per-holding snapshot, refreshes the report | No |
| `run_friday` | **23:05, Friday** | Everything above, plus scores the universe, picks 5 names and rebalances | Yes |

Both write the *same* report — `reports/weekly_picks_<rebalance date>.html`, plus
a stable `reports/weekly_picks_latest.html` that is always current. The daily job
deliberately writes into the week's file rather than creating one per day.

The daily job prices only the ~6 securities actually held, not the 960-name
universe — there is no reason to refresh the universe on a day the book cannot
change. It takes seconds.

**On the 17:00 mark.** The US session runs 15:30-22:00 CET, so a 5pm mark is
about 90 minutes in: these are *intraday* prices, not official closes. Every
mark is taken at the same point in the session, so the series is internally
consistent, but it will not tie out to an end-of-day statement. The Friday
rebalance runs at 23:05, after the close, so that mark is on closing prices.
Moving the daily job to 23:00 would make every mark an official close.

### The paper portfolio

`run_friday` maintains a $50,000 book, equally weighted ($10k per name at
inception), in `cache/portfolio/`:

* `trades.parquet` — every share that moves, with price and cost. The single
  source of truth; positions and cash are *derived* by replaying it, so the
  books cannot drift out of balance with their own history.
* `nav_history.parquet` — one row per valuation (daily, with Friday marked
  `rebalance`): NAV, cash, `change_usd`, `change_pct`, `pnl_usd`, and the
  benchmark bought with the same starting capital on day one.
* `holdings_history.parquet` — position-level snapshot at every mark. Derivable
  from the trade log, but storing it makes "what did I hold, and what was it
  worth, on any given day" a one-line lookup six months from now.
* `positions.parquet` / `pending_orders.parquet` — materialised views for the
  report and the Monday order list.

The report answers the three retrospective questions directly: **Daily
valuation history** (NAV and change in USD per day, with rebalance days
badged), **Portfolio composition by week** (which names were held each week),
and **Rebalance history** (what was bought and sold each week, and what it
cost).

Risk statistics are suppressed until there are **60 marks and 6 months** of
history. Annualisation is inferred from the observations themselves rather than
assumed weekly — the series starts weekly and becomes daily, and a hard-coded
`sqrt(52)` would understate volatility by more than a factor of two after the
switch. During testing, 44 daily marks annualised to a Sharpe of 11.1; a number
that absurd is worse than no number.

Held names are **not** re-equalised every week. Only names entering or leaving
the book are traded, plus a trim or top-up once a position drifts 30% from its
target. Turnover cost was larger than the entire selection edge in research, so
churn is suppressed deliberately.

**Timing.** The job scores on data through Friday's close — the same
information set the backtest assumed before a Monday rebalance — and marks the
book at that close, while printing a Monday order list to actually work. The
gap between Friday's close and Monday's open is unmodelled, and is the one
place the tracker flatters the strategy relative to its own backtest (which
filled at Monday VWAP).

**Dependencies.** The Bloomberg Terminal must be running and logged in. If it
is not, the job exits with code 2 and trades nothing rather than acting on
stale prices.

Both ingest scripts are incremental and interruptible — re-running only fetches
what is missing, so a weekly run costs seconds rather than minutes.

---

## The signal set

Standardisation is applied per date: winsorise → demean within sector →
rank-normalise. Sector-neutralising matters — without it a "momentum" score in
2020 is mostly a bet on being in Technology, and the sector bet belongs in
portfolio construction, not in the signal.

| Family | Signals | Rationale |
|---|---|---|
| Momentum | 12-1, 6-1, residual, Frog-in-the-Pan, 52w high | Jegadeesh-Titman; residual momentum strips the beta bet (Blitz-Huij-Martens); FIP says smooth trends persist and jumpy ones do not |
| Reversal | 1w, 1m, RSI, Bollinger | Short-horizon mean reversion, opposite sign to momentum |
| Risk | realised vol, idio vol, beta, downside dev | Low-volatility and betting-against-beta; also the main lever on the "minimise volatility" objective |
| Revisions | EPS/target/rating changes over 4-26w | Fastest-decaying and among the most reliable equity signals — analysts anchor and revise in the same direction for months |
| Value | earnings/book/EBITDA/FCF yield | Weak alone recently, but a genuine diversifier against momentum |
| Quality | ROE, gross margin, margin trend, net issuance | Novy-Marx gross profitability; buybacks vs dilution |
| Crowding | short interest, its change | High days-to-cover predicts weakness on average |
| Sentiment | Bloomberg news NLP: level, change, dispersion | The change matters more than the level |
| Volume | dollar volume, volume trend, Amihud | Confirms moves and flags fragile names |
| Sector | 13w/26w relative sector momentum | The rotation dimension |

Each signal carries an **expected sign** from the literature. The model learns
its own weights, but a signal that prices opposite to forty years of evidence is
surfaced rather than buried — it usually indicates a bug or a data alignment
error.

---

## How the five names are chosen

1. **Screen** — point-in-time index member, ≥ $20m ADV, ≥ $5 price, ≥ $2bn cap.
2. **Score** — blend standardised signals, weighted by each one's own
   exponentially-decayed historical IC, shrunk toward zero by its standard
   error so an unstable factor cannot buy a large weight with a few lucky
   quarters. Weights are lagged, so they only use returns already observed.
3. **Select** — top 5 by score, at most 2 per sector.
4. **Damp turnover** — a challenger must beat the incumbent by a score margin
   before displacing it, otherwise weekly rebalancing churns between names
   whose rank difference is noise but whose cost is real.
5. **Size** — inverse-volatility, capped at 35% and floored at 5%.
6. **Scale** — gross exposure scaled so forecast portfolio volatility meets the
   target; the residual sits in cash.

---

## Measured results

Walk-forward, survivorship-bias free, net of 8bps on turnover.
Sample 2008-2026 (18.7y, 970 weekly rebalances — the first two years are
consumed establishing IC weights before any position is taken).

| | Strategy (5 names) | SPY |
|---|---|---|
| CAGR | **10.25%** | 10.69% |
| Volatility | 19.0% | 19.4% |
| Sharpe | **0.54** (t = 2.33) | 0.55 |
| Max drawdown | −38.6% | — |
| Alpha (ann) | **+3.09%** (t = 1.01) | — |
| Beta | 0.71 | 1.00 |
| Up / down capture | 0.78 / 0.73 | — |
| Turnover | 49%/week | — |

**Read this honestly.** The strategy roughly *matches* the index return while
carrying 29% less market beta. The +3.1% alpha is directionally right but
**t = 1.01 — not statistically distinguishable from zero** over 18.7 years. What
is significant is the Sharpe (t = 2.33) and the defensive profile: down-capture
0.73, and 2008 finished −8.4% against the index's −35.1%.

### Which signals actually carry information

Per-feature IC over 1,074 weekly cross-sections:

| Signal | mean IC | t | Verdict |
|---|---|---|---|
| `short_interest` | −0.0133 | **−6.28** | strongest single signal; crowding works |
| `mom_sharpe` | +0.0145 | +2.70 | risk-adjusted momentum |
| `resid_mom` | +0.0143 | +2.65 | beats raw momentum, as Blitz-Huij-Martens predicts |
| `bollinger_z` | −0.0132 | −3.90 | short-horizon reversal |
| `eps_rev_26w` | +0.0123 | +3.40 | *stronger in the second half* (0.018 vs 0.007) |
| `mom_x_fip` | +0.0126 | +3.08 | Frog-in-the-Pan path interaction earns its place |
| `margin_trend` | +0.0069 | +3.10 | quality |

18 of 59 features clear |t| > 2 *and* hold their sign across both halves of
the sample.

**Signals that did not work, reported rather than buried:**

* **Value** — every value feature (`earnings_yield`, `book_to_price`,
  `fcf_yield`, `ebitda_yield`) came in with the *wrong* sign. 2006-2026 was a
  growth regime and the model correctly shrinks value's weight to ~0.
* **Options-implied** — all eight signals are weak (|t| < 1.3) and
  sign-unstable across halves, despite being the most "outside the box" data in
  the system. IV skew, the volatility risk premium and put/call positioning
  added nothing at this horizon. Kept in the codebase, weighted to zero by the
  model.
* **News sentiment** — t = 0.95, sign-unstable.

The blend weights the model actually learned track the ICs closely: crowding
0.0116, reversal 0.0108, revisions 0.0104, momentum 0.0098, quality 0.0045,
and everything else shrunk to roughly zero.

### Validation

| Test | Result |
|---|---|
| Point-in-time membership | **PASS** — 0 non-member rows in 513,782 |
| Survivorship | **PASS** — 419 of 921 names (45%) stop trading mid-sample |
| Leak scan | **PASS** — 0 of 59 features exceed \|corr\| 0.15 with forward return (max 0.014) |
| Shuffle test | Random selection gives Sharpe 0.20 / 0.00 / −0.09 vs 0.54 |
| Lag sensitivity | Decays monotonically: 0.54 → 0.36 → 0.28 with each week of delay |

The lag test is the one that matters most: a signal that survives delay
unchanged is usually a look-ahead artefact, and one that decays smoothly is
behaving like real, perishable information.

### How stable is that Sharpe? Not very.

Worth stating plainly, because it qualifies every number above.

The feature-to-rebalance join was later rewritten: instead of shifting features
one period and joining on the execution bar, features are joined on the
*rebalance date* taking the most recent observation strictly before it. This
was needed so a Friday-evening run can score the upcoming Monday. For the
technicals the two are equivalent, but the old version also shifted *weekly*
fundamentals by a full extra week, so the new one is a week fresher in the
revisions and crowding blocks.

Every stable statistic improved:

| | shift-and-join | strictly-prior join |
|---|---|---|
| `fam_revisions` IC t | 3.43 | **4.48** |
| `fam_crowding` IC t | 6.43 | **6.61** |
| Top-decile annualised | 16.1% | **17.1%** |
| Bottom-decile annualised | 11.2% | **10.1%** |
| Decile spread | 5.0% | **7.1%** |

And yet the **5-name** backtest Sharpe fell from 0.54 to 0.37, with calendar
years swinging wildly (2014: +34.8% → +8.4%; 2024: +10.0% → +27.2%). At n ≥ 10
the two versions agree closely (0.55 vs 0.56 at n=10, 0.63 vs 0.60 at n=30).

The divergence is confined to the most concentrated portfolios, which is
exactly where idiosyncratic noise dominates. The conclusion is not that one
alignment is better for 5 names — it is that **the 5-name Sharpe is not a
stable statistic.** A defensible implementation detail moves it by ~0.17, and
the shuffle test produced Sharpes of 0.20 / 0.00 / −0.09 across three random
seeds. Treat the headline Sharpe as carrying an uncertainty band of roughly
±0.2, which swamps the point estimate. The decile spread and the IC t-stats
are the numbers to trust.

### Concentration

| n | CAGR | Vol | Sharpe | Turnover |
|---|---|---|---|---|
| 3 | 12.2% | 20.3% | 0.60 | 55% |
| **5** | **10.3%** | **19.0%** | **0.54** | **49%** |
| 10 | 10.1% | 18.2% | 0.55 | 39% |
| 20 | 9.8% | 17.1% | 0.57 | 27% |
| 30 | 10.3% | 16.4% | **0.63** | 19% |

Return is flat across concentration; Sharpe improves modestly with more names,
almost entirely through lower volatility. Five names is defensible, but 20-30
gives a better risk-adjusted result and a third of the turnover.

## Honest limitations

- **Five names is a lot of idiosyncratic risk.** Position sizing equalises
  *risk* contribution, but single-stock event risk — an earnings miss, a failed
  acquisition, a fraud — is not diversifiable at n=5. `run_research.py` prints a
  concentration sensitivity table for 3/5/10/20/30 names precisely so this
  trade-off is visible rather than assumed.
- **Weekly rebalancing is expensive.** Costs are charged at 8bps on turnover;
  the research output reports gross and net side by side so the cost drag is
  explicit.
- **Not entitled on this terminal:** Twitter/social sentiment
  (`TWITTER_SENTIMENT_DAILY_AVG`) and news heat/publication counts. "Social
  trends" is therefore covered by Bloomberg's news NLP sentiment only.
- **Backtest ≠ forecast.** `validate.py` runs shuffle and lag-sensitivity tests
  to establish that the measured edge comes from selection rather than from
  mechanics — but a real out-of-sample track record only accumulates from the
  first live run, which `run_weekly.py` records in `cache/live_picks.parquet`.
