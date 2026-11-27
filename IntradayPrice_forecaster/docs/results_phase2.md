# Phase 2: exploration results (2026-10-22)

Protocol (D-009):
- **Search folds:** p30 Feb-Jun 2026, p10 May-Jul.
- **Confirmation folds:** p30 Jul-Aug, p10 Aug. Each frozen candidate is scored there once.
- **Holdout:** from 2026-09-01, still locked.

Returns are scored on the `exec` label (one bar of latency) unless stated otherwise.

## 1. Returns (outrights and spreads, 10-60 min): no alpha found

| what was tried | trials | best result | verdict |
|---|---|---|---|
| 8 new feature families × LightGBM, per instrument and pooled (stage A) | 40 specs × 2 panels | mean R² −0.6% | worse than zero |
| ridge α 1e3-1e5, slow/L2 LightGBM, ExtraTrees, pooling, rolling 60d (B) | 64 | −0.01% (the most shrunk ridge, i.e. the zero forecast) | zero |
| stacking Timestral-209M forecasts into ridge / LightGBM (C) | 16 | −0.4% | worse than zero |
| Timestral 5M/28M/123M/209M zero-shot | 4 | median −0.13% (p10) | zero |
| Chronos-2 zero-shot, ± cross-market covariates | 2 | median −2.4% | worse than zero |
| Timestral-28M fine-tuned per fold, ± schedule covariates | 2 | median −1.1% to −4.1% | worse than zero |
| frozen candidates on confirmation folds (incl. the TTF/Brent pocket) | 3 | ≤ 0, TTF/Brent IC turns negative | rejected |

About 5,400 instrument × horizon × spec cells were searched. The cost-aware
top-decile strategy (trade only the strongest 10% of signals) loses money net of
cost in every spec.

The close→close label shows how easy it is to fool yourself. Every model "wins" on
TTF spreads there: Timestral R² up to +0.42, ridge +0.37. One bar of latency
removes all of it. That is bid-ask bounce between legs that trade asynchronously.

## 2. Event windows: effects look like chance
- 268 tests on search folds (8 events × instruments × reaction/response windows,
  rank-based and winsorized, every leg fresh at every boundary): 16 have
  p < 0.05, against 13.4 expected by chance.
- Only 50% of them keep their sign in confirmation, a coin flip.
- Low-confidence holdout candidates (the same sign in both periods):
  - **API (Tue 16:30 ET) Brent M1:** the 30-min reaction reverses. ρ −0.42 search (n 34), −0.69 confirm (n 8).
  - **NG settlement HH M1M2:** the 13:30-14:30 ET move continues. ρ +0.25 (n 76), +0.44 (n 20).
  - **EIA oil Brent M1M2:** the spread reaction reverses. ρ −0.44 (n 38), −0.33 (n 9).
- TTF calendar spreads narrow 15:00-16:00 London by about 1 c/MWh (p30 M2M3: −1.0c in both
  periods; p10 inconsistent). Below costs; an execution note, not a trade.

## 3. Volatility: forecastable, and the edge confirms

Log realized vol over the next h. Median R² gain over the benchmark across
instruments and horizons:

| model | panel | vs random-walk vol (confirm) | vs time-of-day profile (search) | vs time-of-day profile (confirm) | confirm cells > 0 |
|---|---|---|---|---|---|
| **pooled LightGBM** | p30 | +44% | +9.1% | **+8.8%** | 96% |
| **pooled LightGBM** | p10 | +44% | +5.2% | **+5.3%** | 100% |
| HAR | p30 | +42% | +6.2% | +7.6% | 87% |
| Timestral-28M fine-tuned, calibrated | p30 (h=60) | — | −0.4% | +3.0% | 61% |
| Timestral-28M fine-tuned, raw | p30 (h=60) | — | −4.5% | −12.6% | 28% |
| Timestral-28M zero-shot, raw | p30 (h=60) | — | −41% | −49% | 6% |

- Fine-tuning roughly halves the foundation models' volatility error, and the pinball loss falls 35% in 60 steps.
- They still only reach the time-of-day benchmark after calibration.
- The pooled tree model, trained on all 18 instruments at once, wins: the pooling is what gets around one year of data.

## Net of costs, the event list shrinks to one
| rule | search net / event | confirm net / event | verdict |
|---|---|---|---|
| E1 API Brent M1 reversal | +3 bp (n 34, t 1.45) | +16 bp (n 8, t 1.63) | candidate |
| E2 NG-settle HH M1M2 momentum | −0.005 $/MMBtu | −0.005 | dropped: the move (0.0005) is a tenth of the 2-leg cost |
| E3 EIA-oil Brent M1M2 reversal | +0.009 $/bbl (t 0.5) | −0.004 | dropped |

## Fine-tuning (Timestral-28M, per fold)
- Returns: worse than zero-shot (`exec` median R² p30 −1.1% vs −0.3%).
- Volatility: much better than zero-shot, and still below the time-of-day benchmark until calibrated.
- Schedule covariates add nothing and cost 15× the inference time.
- The Chronos-2 LoRA fine-tune was stopped: GPU memory was saturated, and the
  estimated runtime was over 5 h.

## Holdout candidates for sign-off (frozen in D-013, `scripts/holdout.py`)
1. **V1:** pooled LightGBM volatility model, all instruments; horizons 60/120/240 (p30) and 30/60/120 (p10).
2. **E1:** API Brent reversal, net of 2 bp. About 7 events in the holdout, so low power.
3. Nothing for directional returns.
