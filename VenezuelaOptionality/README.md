# Venezuela FOB pricing optionality

We buy a cargo FOB, indexed to Brent. The price we pay is the **minimum, over
BL+1 … BL+18 (calendar days), of the average of two consecutive Brent front-line
quotes**. This is a lookback-style option we own.

**Hedge.** Sell the cargo in equal slices on every quotation day of the same
window, so we receive the window average. The PnL per bbl for a BL date is:

```
pnl = mean(window) − min_i (p_i + p_{i+1}) / 2
```

"Consecutive" means consecutive quotation days, so Friday and Monday count as a
pair. Weekends and ICE holidays (`#N/A` in the data) are not pricing days.

```
python backtest.py                                  # BL+1..BL+18, 1 mbbl cargo
python backtest.py --cargo-bbl 500000
python backtest.py --start-offset 0 --end-offset 17 # the Excel sheet's window
python -m pytest tests -q
```

Use the `env_local` interpreter (`C:\Marti\python_tests_2\env_local\Scripts\python.exe`).

**Files**
- `data/brent_front_line.txt` is the CO1 daily series pasted from Bloomberg,
  01-Sep-2024 to 29-Sep-2026.
- `output/pnl_by_bl_<window>.csv` has one row per calendar BL date: window,
  number of quotes, hedge average, minimum 2-day average and the pair of days
  that set it, and PnL in $/bbl and $ per cargo.
- `output/pnl_by_bl_<window>.png` plots Brent (top) and PnL by BL date (bottom).

## Result (BL 01-Sep-2024 … 11-Sep-2026, 741 BL dates)

| | $/bbl | $ per 1 mbbl cargo |
|---|---|---|
| Mean | 3.41 | 3.41m |
| Median | 2.42 | 2.42m |
| Worst | 0.43 (BL 20-Nov-2025) | 0.43m |
| Best | 15.40 (Feb/Mar-2026) | 15.4m |

PnL was positive on **all 741 BL dates**. It scales with volatility. Before
Feb-2026 it averaged about $1–3.5/bbl. From the Feb-2026 rally onwards it
averaged about $5–9/bbl.

**It is not positive by construction.** The pair averages weight the first and
last quote of the window by one half. If the lows sit at both edges of the
window and the middle rallies, the minimum pair average can sit above the plain
average. For example, prices 1, 10, 1 give a PnL of −1.5. This never happened
in the sample.

**Reconciliation.** The prices match `Brent_experiment_VenezuelaCargo.xlsx` on
all 274 overlapping days. That sheet treats the row date as the first pricing
day, which is BL..BL+17 relative to its row. With
`--start-offset 0 --end-offset 17`, this script reproduces its
"BASIC AVERAGE / PNL" column exactly.

## Research: ex-ante value and alternative hedges (`research.py`)

```
python research.py            # 6,066 BL dates, Feb-2010 .. Sep-2026, ~7 min
python research.py --quick    # Sep-24 .. Sep-26 only
python -m pytest tests -q     # 13 tests, no Bloomberg
```

**Code**
- `market.py` loads the Bloomberg pulls saved in `data/`: CO1, CO2, ratio-adjusted
  CO1 and 30-day ATM implied vol, from 2010. It also finds roll days. A roll day
  is when today's CO1 continues yesterday's CO2.
- `engine.py` is a Monte Carlo of the window. Each contract is a driftless
  lognormal, and the front line jumps to the next contract on the roll day, by
  the CO2/CO1 spread. It returns E[cost], E[average] and the hedge delta from
  any state in the window.
- `strategies.py` holds the sale-fixing rules.

Parameters are read on 2010–Aug-24 and checked on Sep-24–Sep-26. Futures costs
of $0.02/bbl traded are included.

### 1. The pricing option is worth about 0.12 × implied vol × price

- **Formula.** For 12–13 quotes, the ex-ante value is about 0.117 × IV × P. At
  30% vol and $75 that is $2.6/bbl. At today's 56% and $98 (post-roll) it is
  about $6.4–7/bbl.
- **Accuracy.** Realised TWAP PnL averaged 92% of the ex-ante value
  ($2.72 vs $2.96). The gap is the vol risk premium: implied was 3 vol points
  above what the window realised. Fed the window's realised vol, the model gives
  $2.66, so the model's structure is right.
- **Negotiation.** Treat roughly 0.9 × model value as the most to give away in
  the FOB differential.

### 2. Every sale schedule has the same expected PnL; strategies change risk

- **Why.** Sale proceeds = p_N − Σ S_i Δp_{i+1}. If contracts have no drift,
  that has the same expectation for any schedule. The simulated world confirms
  it: every strategy averages $3.30–3.34.
- **Consequence.** Real edges can only come from (a) path features such as mean
  reversion, or (b) the deterministic roll gap.
- **What history shows.** No price-path rule added mean with significance.

### 3. Findings, full sample 2010–2026 ($/bbl per BL)

| Strategy | Mean | Std | 5th pct | Worst | Comment |
|---|---|---|---|---|---|
| TWAP (baseline) | 2.70 | 1.89 | 0.78 | 0.18 | Never negative in 6,066 BLs |
| Tilt vs cumulative average, k=0.5 | 2.71 | 1.84 | 0.87 | 0.23 | No edge. At k ≥ 1 it creates losing BLs (worst −3.1) |
| Tilt vs running minimum, k=0.5 | 2.71 | 1.77 | 0.92 | 0.21 | Same mean, std −6%, lower std in 15 of 17 years |
| Delta hedge (minimum variance) | 2.61 | 1.55 | 1.08 | 0.27 | Std −18%, lower in all 17 years; costs $0.09 of mean (see below) |
| Delta, sell-only | 2.63 | 1.66 | 1.00 | 0.22 | No buybacks, turnover 1.0 |
| Lock on gain (1σ above the minimum) | 2.69 | 2.26 | 0.81 | 0.18 | More risk, no edge. Reject |
| Roll-aware TWAP | 2.85 | 2.43 | 0.59 | −2.01 | +$0.60 on backwardated-roll windows (t 3.2); more risk |
| TWAP + short straddle, delta-hedged | 2.93 | 1.84 | 0.97 | −2.03 | Earns the vol premium, +$0.23 (t 5.8); positive in 12 of 17 years |
| TWAP + short straddle, naked | 2.93 | 2.42 | 0.06 | −7.72 | Same mean, much more risk. Reject |

- **Tilt vs cumulative average (the desk's rule).** The direction is right, but
  the reference is wrong. The cost is set by the running *minimum* pair
  average, not the running average. Measured against the minimum, the rule
  becomes a crude version of the delta hedge.
- **Delta hedge.** It sells S_i = 1 − ∂E[cost]/∂p. Well above the minimum the
  cost is locked, so it sells. Near the minimum the cost floats down with the
  market, so it holds back.
  - The mean give-up is all in windows containing a roll: −$0.15 there, −$0.02
    without (t −0.3). The hedge holds back sales ahead of a backwardated roll,
    then sells after the drop. The simulation with a −2% roll reproduces this.
  - In theory it halves the std. In practice it cuts it by 18%, because of
    Brent's fat tails (daily kurtosis about 15) and vol misestimation.
- **Roll-aware TWAP.** Before a backwardated roll, it fixes on pre-roll days
  (M1 level) while the cost is set post-roll (M2 level). The gain is real only
  if the sale can be fixed against CO1 on the day, for example by TAS against
  a floating onward sale.
- **Short straddle.** Sell about 0.64 ATM straddles per bbl, sized to offset the
  option's vega. They are struck at the BL price and expire at the window end.
  The sale gives up 0.5 vol points and is delta-hedged daily.
  - It harvests implied > realised: it made $0.5–0.7 in 2010–12 and 2022,
    and lost in 2015, 2016 and 2018.
  - It gives up the "never negative" property: 0.6% of BLs lose, worst −$2.0.

### 4. Combinations: delta sell-only + roll top-up, and APO overlays

- **`Delta sell-only + roll top-up f`** runs the sell-only delta hedge. On the
  last close before a backwardated roll (CO2/CO1 < −0.5%), it also fixes a
  fraction f of whatever is still unsold. This puts back the curve drift that
  the minimum-variance hedge ignores.
- **`APO`** sells a vega-matched ATM average-price straddle on the window's own
  front-line average (`apo.py`). It is priced by lognormal moment matching with
  the roll gap, sold 1 vol point under implied, and optionally delta-hedged
  daily. Overlays add to any sale schedule, so combinations are sums.

| Full 2010–2026, $/bbl per BL | Mean | Std | 5th pct | Worst | % negative |
|---|---|---|---|---|---|
| TWAP (baseline) | 2.70 | 1.89 | 0.78 | 0.18 | 0 |
| Delta sell-only | 2.63 | 1.66 | 1.00 | 0.22 | 0 |
| Delta sell-only + roll top-up 50% | 2.73 | 1.83 | 0.98 | 0.25 | 0 |
| Delta sell-only + roll top-up 100% | 2.82 | 2.24 | 0.88 | −2.01 | 0.4 |
| TWAP + short straddle, delta-hedged | 2.93 | 1.84 | 0.97 | −2.03 | 0.6 |
| TWAP + short APO, delta-hedged | 2.87 | 2.00 | 0.66 | −5.50 | 1.7 |
| **Top-up 50% + short straddle, delta-hedged** | **2.96** | **1.77** | **1.23** | **−1.33** | **0.2** |
| Top-up 50% + short APO, delta-hedged | 2.90 | 1.91 | 0.84 | −4.47 | 1.3 |

- **The top-up fixes the delta hedge's roll give-up.**
  - On backwardated-roll windows, a 50% top-up adds +$0.37 over sell-only
    delta (t 4.6), and a 100% top-up adds +$0.72.
  - The 50% version beats TWAP on every row of the table: mean, std, 5th
    percentile and worst case. The margins are small (+$0.03 mean, −3% std).
  - On Sep-24–Sep-26 it matches TWAP's mean with 9% less std, and a 5th
    percentile of 0.95 vs 0.73.
  - 100% earns more but brings back losing BLs.
- **The APO is a worse overlay than the listed straddle.**
  - It earns less (+$0.17 vs +$0.23) and has much fatter tails (worst −5.5 vs
    −2.0).
  - It lost money in 2026 (−$0.17) where the straddle made +$0.04.
  - It correlates less with the embedded option (−0.2 vs −0.3), so it offsets
    less of it. The embedded option's risk sits on the path minimum, spread
    across the whole window. The APO's gamma fades as the average fixes.
  - It needs about 1.05 APOs per bbl vs 0.64 straddles, and it is an OTC
    custom-window product with a wider spread.
- **Best combination: top-up 50% + delta-hedged short straddle.** Mean +$0.26
  over TWAP (t 4.6). Its std is lower and its 5th percentile higher than
  TWAP's in **all 17 years**.
  - It is ahead on mean in 11 of 17 years. The worst years are 2026 (−$0.37)
    and 2020 (−$0.29), which were high-vol shock years.
  - Out of sample (Sep-24–Sep-26): mean +$0.12, std 2.50 vs 2.85, 5th
    percentile 1.44 vs 0.73, and never negative.

## Back-to-back FOB: sell at avg(BL+1..BL+3), buy at the min 2-day average (`research_b2b.py`)

```
python research_b2b.py           # 2010-2026, ~7 min; outputs in output/b2b/
```

The sale is the average of the first three quote days after BL. The purchase is
unchanged.

- **After day 3, the book cannot lose on price.** PnL = S3 − C ≥ S3 − m3, where
  m3 is the lowest pair average of days 1–3. It is a floor plus a free lookback
  put: the cost can only fall.
- **The expected value is unchanged:** E[S3] = p0. The exception is a roll in the
  window: then the sale is fixed on the expiring contract and the cost is set on
  the next one. That is a long M1–M2 spread position, worth money in
  backwardation.
- **Futures overlays recreate any sale schedule.** Futures are booked on
  contract-consistent moves: held through a roll they are rolled at the spread
  and do not earn the CO1 gap. So the earlier roll top-up no longer adds value.

| Full 2010–2026, $/bbl per BL | Mean | Median | Std | 5th pct | Worst | % negative |
|---|---|---|---|---|---|---|
| Unhedged | 2.68 | 1.41 | 3.18 | 0.11 | −0.41 | 1.6 |
| Futures to TWAP schedule | 2.81 | 2.28 | 2.09 | 0.76 | −0.51 | 0.1 |
| Delta hedge 50% | 2.74 | 1.99 | 2.26 | 0.75 | 0.18 | 0 |
| **Delta hedge 100%** | **2.81** | **2.35** | **1.85** | **1.08** | **0.04** | **0** |
| Delta hedge 100% + short straddle, delta-hedged | 3.04 | 2.58 | 1.84 | 1.32 | −1.34 | 0.1 |
| Unhedged + short put (vega-matched) | 3.17 | 2.95 | 3.08 | −1.35 | −14.2 | 10.1 |

- **Delta hedge = buy futures equal to ∂E[cost]/∂price.**
  - On days 1–3 the physical sale makes you short, so you end day 3 long about
    0.7 of the cargo in futures (typical range 0.45–0.83).
  - Sell that long down as the price rises above the running minimum (the cost
    is then locked). It is flat by the window end.
  - Turnover is about 1.9 bbl of futures per bbl.
  - Its 5th percentile beats unhedged in all 17 years; its mean is higher in 11.
  - Unhedged beat it in sell-off years: 2014 (+1.26), 2020 (+0.92), 2015 and
    2018. That is the free put paying off.
- **Sep-24–Sep-26:** unhedged 3.09 mean / 1.53 median / 0.12 5th percentile.
  Delta 100%: 3.66 / 2.54 / 1.31, never negative. Delta + straddle: 3.79 mean,
  1.65 5th percentile.
- **Calendar reading of BL+1..3.** If it means calendar days, a Friday BL prices
  on Monday only. Unhedged the mean is similar (2.69), but the worst BL is −3.6
  and 7% lose. Worth pinning down in the contract.
- **Value today** (BL 28-Sep-26, IV 56%, CO1 105.28 / CO2 97.83): $8.9–11.0/bbl.
  The range depends on whether CO1 rolls on 30-Sep or 1-Oct. That compares with
  $6.9–7.1 under the old average-sale terms.
- **Next roll.** BLs of about 12–27 Oct fix the sale on Dec-26 (COZ6) and the
  cost mostly on Jan-27 (COF7). Today's Dec/Jan spread of $3.43 is in the money
  for these BLs. The front-futures delta hedge does not lock it; selling the
  Dec/Jan spread at BL would. Not backtested.

### 5. Model and data notes

- Brent over 2–3 weeks is mildly mean-reverting: the 13-day variance ratio is
  0.91, and 0.80 over the last two years.
- The roll part of realised PnL averages only +$0.06. It can be large either
  way for a single BL. For example, BL 20-Mar-26 lost −$4.0 to the −12% April
  roll, because its minimum was set before the roll.

**Caveats**
- This is the realised payoff of an option we are given. It is what the option
  is worth to us, so it is the ceiling on what we should concede in the FOB
  differential.
- The front line rolls inside some windows. Both the hedge and the contract
  price are on the same front line, so the roll is consistent, but the hedge
  in practice is on the rolling front month.
