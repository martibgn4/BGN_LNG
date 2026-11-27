# VaR_Engine_BGN

Historical-simulation VaR for the BGN Egypt book: 24 TTF-indexed DES Egypt sales
(12 covered, 12 open) plus TTF / JKM / Henry Hub paper. Built 2026-10-28.

> **The book in `config/book.yaml` is a PLACEHOLDER** - right structure,
> illustrative terms. Every report says so until `placeholder: false`.

## Run it

From `VaR_Engine_BGN/`, with the desk's env (xbbg + pyarrow) and a logged-in Terminal:

```bash
PYTHONPATH=src /c/Marti/python_tests_2/env_local/Scripts/python.exe -m varengine.cli daily
```

`refresh` pulls the market data into `data_cache/<asof>/`. `run` computes VaR from the
cache only and writes `output/<asof>/`. `daily` does both. Add `--asof YYYY-MM-DD` to
re-run a past date on its own vintage.

```bash
/c/Marti/python_tests_2/env_local/Scripts/python.exe -m pytest -q
```

## What gets written (`output/<asof>/`)

| file | content |
|---|---|
| `summary.md` | headline VaR/ES, stressed VaR, warnings, breakdowns, exposures, backtest |
| `positions.csv` | every trade, MtM, and for cargoes the sale price, cost and margin in USD/MMBtu |
| `var_by_group.csv` | standalone VaR/ES for covered cargoes, open cargoes, paper per hub, and diversification |
| `var_by_risk_class.csv` | VaR with only one factor class shocked (TTF, JKM, HH, NWE_BASIS, FREIGHT_ATL, EURUSD) |
| `component_es_by_trade.csv` | each trade's share of ES (adds up to total ES) |
| `levels_and_deltas.csv`, `deltas.csv` | factor levels and dValue/dLevel, book and per trade |
| `pnl_vectors.csv` | the 250 scenario P&Ls per trade: the raw material of every number |
| `factor_coverage.csv` | per factor: scenario days on its own tenor, on a proxy tenor, zero-filled |
| `data_flags.csv` | outlier returns and stale runs (flagged, never removed) |
| `backtest.csv` | rolling 99% VaR vs next-day P&L |
| `payment_terms_financing.csv` | per cargo: payment dates, discount factors, financing MtM, deltas, TTF hedge, rate DV01, financing VaR |

## Model

### Positions and pricing (full revaluation)

All values in USD, MMBtu basis. TTF (EUR/MWh) is converted at spot EURUSD:
`TTF_usd = TTF * EURUSD / 3.412142`. Physical legs are discounted from their payment
dates (next section); paper is margined daily and is not.

Every cargo is **leg1** (what we buy) and **leg2** (what we sell). Each leg has a
`type` (FOB, DES or None), `volume_mmbtu`, `price` (USD/MMBtu =
`sum(slope * index[M + offset]) + constant`, indices TTF / JKM / HH / NWE_BASIS),
`payment_days` and `is_open`. A cargo is *open* when either leg is None or open,
otherwise *covered*.

Only five leg1-leg2 pairs exist; any other pair (None-FOB, DES-None, DES-FOB,
None-None, ...) is mis-defined and stops the run. A **None** leg is a position still to
close: it is always a DES, assumed at market from `cargoes.assumed` in book.yaml.

| leg1 | leg2 | cargo | voyage ours |
|---|---|---|---|
| FOB | None | bought FOB; a DES sale is assumed | yes |
| FOB | FOB | bought and sold at the load port | no |
| FOB | DES | bought FOB, sold delivered | yes |
| None | DES | sold DES; a DES purchase (the replacement cargo) is assumed | no |
| DES | DES | bought and sold delivered | no |

A leg with a type and `is_open: true` is also priced at the assumed market price for its
side and type, but keeps its own volume and payment terms.

```
proceeds = leg2.volume * leg2.price
cost     = leg1.volume * leg1.price + voyage            voyage only when leg1 FOB, leg2 DES
```

**Voyage.** Buying FOB and selling DES puts the shipping in our hands: charter hire
`FREIGHT_ATL[M] * round_trip_days` plus `fixed_voyage_cost_usd`, so the cargo is short
freight (USD -round_trip_days per +1 USD/day). Boil-off is the gap between the volume
loaded (leg1) and delivered (leg2): we pay for every MMBtu loaded. An assumed leg's
volume is inferred from the other leg with `boil_off_per_day * laden_days`, and so is
a FOB-DES cargo's leg2 volume unless the cargo sets `leg2.volume_mmbtu` itself (the
default leg2 volume applies to DES-DES only). leg1 then
delivers, and its payment terms run, from loading, `laden_days` before leg2. DES-DES and
FOB-FOB carry no voyage.

**Assumed prices** (placeholders, by side and type) can carry `adders` that turn a
market price into a delivered cost elsewhere: `+ FREIGHT[M] * freight_days / volume`,
`+ base price * boil_off_per_day * boil_off_days`, `+ fixed_cost_usd / volume`. The
assumed DES purchase is the replacement DES Egypt cargo:

```
TTF[M] + NWE_BASIS[M]                                   DES NWE value of a cargo
+ (TTF + NWE_BASIS) * 0.00085 * 7                       extra boil-off to Egypt
+ FREIGHT_ATL[M] * 13 / volume                          extra charter days to Egypt
+ 2,000,000 / volume                                    Suez Canal
```

Before financing, TTF cancels against a TTF-indexed sale, so an open DES-DES cargo is
**short the NWE basis**, **short freight**, and very slightly short TTF through the
boil-off. That is the economic risk of being short a cargo you still have to buy. A
covered DES-DES cargo bought and sold on TTF has no flat-price risk and, before
financing, zero VaR.

- **Paper:** `side * volume * (F - trade price)`; TTF in EUR converted at spot EURUSD.
  Each trade is booked with `volume` and `unit`: `MWh`, `MMBtu`, `bbl` or `lots`, on
  any hub, and converted to the hub's quote unit (TTF MWh, JKM/HH MMBtu). `bbl` uses
  the barrel-of-oil-equivalent `units.mmbtu_per_bbl` (5.8). `lots` use
  `curves.<hub>.lot` in market.yaml: ICE Endex TTF is 1 MW in every hour of the delivery
  month (744 MWh in January, 672 in February, 743/745 in the clock-change months), and
  NYMEX JKM and HH are 10,000 MMBtu. `refresh` pulls Bloomberg `FUT_CONT_SIZE` for every
  contract booked in lots, and `run` stops if it disagrees with market.yaml (checked
  2026-10-29: all match). A cache without those sizes runs with a warning.

### Payment terms and financing

leg2 delivers on `delivery_day` of the cargo month; leg1 delivers then too, or at
loading when we ship it. Each leg is paid `payment_days` after it delivers (defaults:
leg1 10, leg2 180; assumed legs take the terms in `cargoes.assumed`). Each leg is
discounted from its payment date to the as-of date at the cost of funds in
`book.yaml: financing` (simple rate, ACT/360):

```
cargo value = proceeds * DF_leg2 - cost * DF_leg1
            = (proceeds - cost) * DF_leg1                commodity margin, both legs paid on leg1's date
            + proceeds * (DF_leg2 - DF_leg1)             financing: the payment terms alone
```

Financing is the cost of carrying the invoice for the 170 days between paying and being
paid; it is exactly zero when both legs are paid on the same date. It scales with the price
that sets the invoice, so with `hedged: false` **every cargo, covered or open, is short
flat price** by `volume * (DF_buy - DF_sale)` (~2.4% of the cargo at 5.5%, ~25k MWh of
TTF per cargo). The TTF sale is converted at EURUSD, so it is also short EUR (about
-46m USD per +1 EURUSD across the book); TTF futures do not hedge that part.

`hedged: true` values financing on today's levels in every scenario, so it stays in MtM
and drops out of the P&L. That assumes a perfect hedge of TTF, EURUSD and the rate; a
TTF-only hedge leaves the EUR leg open. To see the residual, enter the hedge as paper and
keep `hedged: false`. The per-cargo table
(`payment_terms_financing.csv`) is written either way: payment dates, discount factors,
financing MtM, delta to each curve, the TTF futures that would flatten it, the rate
DV01 and the standalone financing VaR. In the VaR-by-book table financing is its own
group, `payment_terms_financing`, split out of the cargo groups.

### Risk factors

| factor | source | shock | history |
|---|---|---|---|
| TTF monthly curve | Bloomberg `TZT<M><YY> Comdty`, `px_settle` | log | 2022-01 |
| JKM monthly curve | Bloomberg `JKL<M><YY> Comdty` | log | 2022-01 |
| HH monthly curve | Bloomberg `NG<M><YY> Comdty` | log | 2022-01 |
| NWE basis (DES NWE - TTF) | Spark `sparknwe-fin-monthly`, M+1..M+14 | absolute | **2022-11-29** |
| Atlantic freight | Spark `spark30ffa-monthly` (174k 2-stroke), M+0..M+14 | log | 2021-09 |
| EURUSD | Bloomberg `EURUSD Curncy` | log | 2022-01 |

Prices take relative shocks, so a 2022 day that moved TTF 10% moves today's TTF 10%,
not by 2022's EUR amount. The basis is a spread that crosses zero, so it takes
absolute shocks.

### Scenarios: constant-tenor mapping

A factor for delivery month D is `k = D - asof month` months out. On scenario day t
it takes the return of the contract that was k months ahead of t, computed on **that
same contract** from t-1 to t. No generic-ticker roll ever enters a return. When that
contract has no return (JKM M expires mid M-1; Spark stops at M+14), the nearest
available tenor is used - up to 2 further out, then stepping in - and counted in
`factor_coverage.csv`.

### Statistics

- 1-day historical simulation, last **250** scenario days (TTF settlement calendar;
  other series carried at most 3 days over holidays).
- **VaR** at 95% and 99%: `-quantile(pnl, 1-a, method="lower")`, i.e. the 3rd worst of
  250 at 99%.
- **ES 97.5%**: mean of the worst `ceil(250 * 2.5%) = 7` days. Component ES per book and
  per trade adds up to the total.
- **10-day** = 1-day * sqrt(10). See limitations.
- **Stressed VaR**: same book on the 2022 window.
- **Delta-normal cross-check**: `z * sqrt(d' S d)` on the same window. A ratio far from 1
  means fat tails, nonlinearity or a bug, and is flagged above 30%.
- **Backtest**: rolling 250-day 99% VaR against the next day's hypothetical P&L of the
  current static book, last 250 days, Kupiec POF test and Basel traffic light. It tests
  the factor model and the window, not the desk's realised P&L.

## Known limitations (read before using a number)

1. **Placeholder book.** Months, volumes, constants, voyage days and all paper trades
   are illustrative.
2. **Stressed VaR understates basis risk.** Spark's NWE basis starts 2022-11-29, so ~92%
   of the 2022 stress days carry a zero basis shock - the 2022 discount blow-out is
   missing. A proxy from Spark netbacks (`nwe_netback_basis`, from 2021-09) would close it.
3. **Spark assessments are smoothed.** Daily AR(1) of Spark30S is ~+0.45 (see
   LNGFreightModel). Far FFA and basis tenors also sit unchanged for 2-3 weeks
   (`data_flags.csv`). 1-day VaR on these factors understates, and sqrt(10) scaling
   understates further. The open-cargo VaR is the part this hits.
4. **sqrt-time scaling** assumes i.i.d. returns and a position that can be exited in 10
   days. Cargoes cannot.
5. **Not modelled:** the financing rate as a risk factor (its DV01 is reported per
   cargo, outside VaR), EURUSD forwards (spot used), volume/cancellation risk,
   Egyptian counterparty credit risk, optionality in the cargo contracts, and tenors past
   Spark's M+14 (they take the M+14 shock).
6. **Platts** is not used yet. Egypt-specific or East Med DES assessments would let the
   open-cargo cost be checked against a published Egypt price instead of the NWE-based
   replacement formula.

## Agents

`.claude/agents/risk-officer.md` reviews and signs off every number (read-only).
`.claude/agents/senior-dev.md` owns data feeds, config, reports and tests. Both run on Haiku.
