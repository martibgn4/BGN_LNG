# BrentSpreadModel — Brent calendar-spread trading & risk workbook

Successor of `DFT_CrudeSpreadv19.xlsm` (BCG / Samuele, 2013; Italian manual *"Brent Spread: Manuale
Operativo utilizzo file"*). Same job: mark a book of ICE Brent outrights and calendar spreads,
flag rich/cheap spreads against volatility bands, say when to take profit, and measure VaR. It is
rebuilt on today's curve and Bloomberg data, with the method problems of v19 fixed.

**Deliverable:** `DFT_CrudeSpread_2026.xlsx` (no macros). The `README` sheet inside the workbook
explains how to use it. The trader guide (method, assumptions, tab by tab) is
`docs/Brent_Spread_Model_Trader_Guide.pdf`.

## Daily use

```powershell
cd C:\Marti\python_tests_2\BGN_LNG\BrentSpreadModel
C:\Marti\python_tests_2\env_local\Scripts\python.exe build_model.py
```

1. **Close the workbook first.** Then run the build after ICE settlement. It pulls Bloomberg
   settlements, rolls the curve, rebuilds the workbook, carries over the Trades sheet and every
   Settings input, recalculates in a hidden Excel, and keeps the previous file in `backups\`.
2. Open the workbook with the Bloomberg add-in logged in. Bid / Ask / Last fill through `BDP`, and
   positions are marked at the live mid (Settings › *Mark positions at* = Live). Without a feed,
   everything marks at the last settlement and the Dashboard shows `SETTLE (no feed)`.
3. Book each execution on **Trades** (yellow columns A–J only), then read the **Dashboard**.

| Flag | Effect |
|---|---|
| `--offline` | Rebuild from `data_cache\` (no Bloomberg). |
| `--fresh` | Ignore the existing workbook's trades and settings (starts again with the 4 example trades). |
| `--no-recalc` | Skip the Excel step. Excel calculates the workbook when it opens. |

## Sheets

| Sheet | What it is |
|---|---|
| Dashboard | Status, P&L (USD/EUR), VaR/ES, the outright curve with live prices, all consecutive spreads (EMA, bands, z-score, percentile, EWMA σ, signal, position, action, expiry), custom pairs, and the long-run regime. |
| Trades | Blotter: one line per execution, Flat or Spread, any front/back pair. |
| Spread Chart | Pick any pair (or an outright): spread, EMA, ±K1/±K2 bands and your trades over the last 260 days, plus forward-curve and spread-curve snapshots. |
| Risk | Net bbl per contract; historical-simulation VaR, ES, EWMA VaR, stand-alone sum and diversification; stress tests. |
| Settings | Every parameter (yellow cells), defined names used by the formulas, and the data source. |
| Prices / Changes / Spreads / History | Settlements, daily changes with EWMA weights and portfolio P&L, spread levels with their EMA, and generic CO1..CO13 since 2010. Do not edit these. |

## Conventions

- Spread = **Front − Back**. Positive means backwardation. *Buy spread* = buy the front and sell the
  back, so it profits when backwardation widens. (v19 stored Back − Front and called a long-front
  position "buying the curve".)
- 1 lot = 1,000 bbl. Close a position with the opposite trade under the **same position code**.
  When a code's net volume in an instrument reaches 0, its P&L counts as realized.
- ICE Brent expires on the last business day of the second month before delivery
  (`LAST_TRADEABLE_DT` from Bloomberg). Open lines within `Expiry_Warn` business days of expiry
  are flagged.

## Method (and what changed from v19)

| Topic | v19 | Now |
|---|---|---|
| Data | Reuters `RData`, PAW copy-paste | Bloomberg: `PX_SETTLE` history (python) + `BDP` live in the sheet |
| Spread vol | σ of `LN(S_t/S_t-1)` on the spread level, patched when the spread changes sign | EWMA (λ = 0.94, 90 days) of daily **$/bbl** changes, defined at any level |
| Bands | EMA(90) ± K × σ_yield × EMA | EMA(60) ± K × rolling st.dev. of the level (60 days); z-score + 1-year percentile |
| Take profit | $/bbl P&L vs unit-less σ_yield × 5 | open $/bbl P&L vs TP_Mult × daily $ σ (and a stop-loss review) |
| VaR | `|volume|` × σ_yield × `|price|`, correlation of spread **levels**, so longs and shorts never offset | Signed positions per contract × daily changes: historical simulation (250 days) + ES + EWMA parametric; stand-alone sum and diversification |
| Monte Carlo | VBA macro: independent lognormal per spread | Removed. Historical simulation uses the real joint moves. |
| Trade logs | 2 report sheets, fixed 30-row blocks per month; long strips split by a calculator | One blotter. Any pair is a single line. |
| Charts | 10 static `Brent Spread-MMMYY` sheets | One dynamic chart for any pair |
| Stress | — | Flat ±$10; backwardation steepens / collapses (front ±$5 fading to 0 at M12); worst historical day |

Numbers were checked against an independent pandas calculation of the same quantities: VaR, ES,
EWMA VaR, EMA, band σ, percentile, EWMA σ and realized P&L all match to the cent.

## Market context at build (settlements of 10-Dec-2026)

Brent Feb-27 settled 90.18. The curve is in steep backwardation: Feb/Mar +2.01, Feb/Dec-27
+12.48, Dec27/Dec28 +5.73. The generic M1–M2 sits at the 94th percentile since 2010. Feb27/Mar27
ranged from −0.09 to +3.55 over the last year, and the generic M1–M2 printed +14.38 on the
31-Mar-2026 expiry squeeze. That is why the v19 log-yield vol is unusable now, and why
mean-reversion signals need the regime check on the Dashboard. Feb-27 expires on 30-Dec-2026.

## Limits

- The live spread is the difference of the two legs' mids, not the exchange spread book (which is
  usually tighter).
- VaR holds today's positions over the horizon and scales from 1 day by √T.
- Fees default to a **placeholder** of 2 USD/lot/leg. Set your all-in rate in Settings.
- Formulas address contracts by column position. Never insert or delete columns in the data
  sheets: rebuild instead.

## Files

`pull_data.py` (Bloomberg pull + cache, with the xbbg timeout patch) · `build_model.py` (workbook
builder) · `recalc_excel.ps1` (recalculates in a private hidden Excel instance) · `data_cache/` ·
`backups/` · `docs/` (trader guide: `trader_guide.html` + screenshots in `img/`;
`build_guide_pdf.py` prints it to PDF with headless Chrome and fills the contents page numbers).
