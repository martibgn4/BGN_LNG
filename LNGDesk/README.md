# LNGDesk

Home of the desk's analyst team and the tools it runs: the FOB US fair-value refresh, the port
database, and sourced access to Bloomberg, Spark, Platts and the JKM settlement master.

## The team (Claude Code agents in `.claude/agents/`)

| Agent | Role |
|---|---|
| `marti` | Lead LNG analyst. Pulls data, refreshes FOBs, values deals, keeps the port database. Cites the source and date of every number and asks when something is unclear. |
| `lng-data-analyst` | Pulls and checks data (Bloomberg, Spark, Platts, JKM master) with full provenance. Never prices. |
| `lng-deal-pricer` | Values a specific deal from its terms; lists assumptions and questions first. |
| `risk-officer`, `senior-dev` | Existing: risk sign-off and data plumbing. |

Talk to Marti directly, so he can ask you questions as he works: run `claude --agent marti` from
this repo. From any other session, ask "Marti, refresh FOBs". He then runs as a subagent and
returns his questions in his reply. All three agents read `PLAYBOOK.md` (the data map and the
rules) and `questions.md` (open and answered questions) before every task.

## Refresh FOBs

```
python -m LNGDesk.refresh_fobs              # Settlements mode: TTF = Bloomberg TMR PX_SETTLE
python -m LNGDesk.refresh_fobs --ttf live   # Live mode: TTF = TZT mid/trade/settle x EUR/USD forward
```

Writes `LNGDesk/output/fobs/FOBs_2027_2029_<date>.xlsx` plus `_results.csv` and `_market.csv`
(3 decimals at most, `csv_out.write_csv`).
The workbook is a copy of the desk template (`templates/FOB_US_template.xlsx`, taken from
`FOBs_2027_2029.xlsx` on 23-Nov-26) filled with the new data, so it looks and works like the
template. One tab, "Fair Value - FOB US":

- **Ports table** (row 76, trader 03-Dec-26: one list, not split by region): every discharge port
  (Gate, Isle of Grain, Marmara Ereglisi, Aliaga, Saros, Piombino) with its distance, speed, days at
  port, boil-off, port charges, EUA and straits/canal cost; edit a value there to try another
  figure. Both port pickers (C1 and the DES TTF+x block's) read it. Ports are `discharge_ports` in
  `config/fob_us.yaml`; the refresh checks every one of them in Excel against Python, in both pickers.
- **C1, NWE Port**: the port of the NWE block (Gate by default), priced TTF + NWE discount; any port
  of the Ports table. The NWE block, its voyage table and the whole 3rd Party P&L table follow it.
- **G1, M+1 Blend**: NO (default since 01-Dec-26, trader; YES before) prices delivery month M only
  (the M+1 share in C41 goes to 0); YES blends DES NWE over delivery months M and M+1. The DES
  TTF+x block follows it too. The refresh checks both states for every port.
- **Days at Port**: 3 for every port by default (trader, 01-Dec-26; Gate was 5), round trip.
- **K1, Load Port**: Sabine Pass (default). Every distance (all ports and Tianjin) and the loading
  port charges follow it, through the **Load Ports** table under the Ports table. Load ports are
  `load_ports` in `config/fob_us.yaml`; each needs its port charges and a distance to every
  discharge port in the port DB. `--load-port X` opens the workbook on X; the refresh values and
  checks every load port in Excel either way.
- **DES TTF+x** (under the DES Interpolator, trader 01-Dec-26; was "DES Turkey"): a third destination
  with its own port picker over the Ports table (Marmara Ereglisi by default). Type x in "Sale Premium
  x over TTF": DES = TTF of the delivery month + x, blended M/M+1 like NWE (follows G1). The block
  loads in the month of D3 and shows the netback, the gap to the fair FOB (K20), BGN's P&L buying at
  its offer (K25) and both breakeven x, with a P&L ladder over x (F:J). It is NOT in the fair FOB max.
  The desk's route-cost calculator from load to destination port (trader, 01-Dec-26):
  - **Netback build-up** (F:H, under the ladder), $/MMBtu bought and M$: TTF M/M+1 vs load month,
    x, boil-off, freight (charter + fuel), port / EUA / straits, total route cost, netback.
  - **Route costs by port** (under the block): every port side by side, same month and x:
    round-trip days, DES price, sale vs TTF, boil-off, freight, port charges, EUA, straits, total
    route cost, netback, vs fair FOB.
  - P&L table columns AJ:AO, every month at the x typed: DES TTF+x netback = sale vs TTF + boil-off
    + freight + port/EUA/straits, and its gap to the fair FOB.
  Block terms in `turkey` of `config/fob_us.yaml` (key kept for the deal scripts). Python twin:
  `fob.des_vs_fob`. The refresh checks the block, the build-up, the by-port table and AJ:AO in
  Excel for every port.
- **DES Interpolator** (under the Load Ports table): type any delivery date in column B; it gives
  TTF, NWE discount and DES NWE = TTF + NWE from the Market block, each month priced on its 15th and
  linear in between (flat beyond the curve). Prefilled with the 5th and 25th of the first three
  load months; the refresh checks every row against `fob.des_interpolate`.
- **B:L**: the three blocks for the month in D3 (Third Party - NWE, Third Party - FE, Third sells
  to BGN - FOB) and the voyage tables under them. Pick another month in D3 to see its breakdown.
- **N**: the yearly 3rd-party P&L of the scheduled cargoes, and the NWE build-up cells.
- **Q:W, Market**: TTF, JKM, TTF - NWE (M) and Charter by month, with the source and release
  date of every NWE and charter value, and a Sources box under it.
- **Z:AI, 3rd Party P&L**: the template's What-If data table over D3, one row per load month, in
  the trader's column order (24-Nov-26): fair FOB, best market, TTF, NWE discount, boil-off,
  freight ($/MMBtu), freight ($/day, the NWE leg's charter), M+1 blend, P&L per cargo at our offer.
  NWE discount + M+1 blend - boil-off - freight - port & EUA (N29) = fair FOB when NWE is the best
  market.

Fixes against the template (the format is unchanged):
- JKM comes from the JKM settlement master; the template's JKM column was a copy of TTF.
- The Market block runs to the last month any leg needs (Feb-30), so the Dec-29 Tianjin freight
  average no longer counts blank months as zero.
- Fuel oil is a pulled, dated value, not a live `=BDP()`.
- Tianjin goes via the Cape by distance (the template forced 36.5 sea days); the Gate leg blends
  delivery months M and M+1 (rows 28 and 41); port charges are load + discharge port from the
  port database.
- "Third 20xx FOBS PnL" sums the 3rd-party P&L (M$) of the Jan, Mar, Jul and Dec cargoes; it
  summed fair FOB prices before.
- The table's boil-off and freight are per MMBtu bought, plus a port & EUA column, so the pieces
  add up to the fair FOB.
- Removed: unused Brent, HH and TTF - NWE (L) columns, scratch cells (C7:D8, N30:N32, column Y,
  rows past Mar-30), Sheet2, Sheet3 and 163 stale names. Nothing is frozen.

The arithmetic lives in `fob.py`. The tests reproduce the template `FOBs_2027_2029.xlsx`
month by month to 1e-9, and every refresh recalculates the workbook in Excel and checks it
against Python. Assumptions are in `config/fob_us.yaml`.

## Port database

```
python -m LNGDesk.ports list
python -m LNGDesk.ports add-distance "Sabine Pass" "Dunkirk" 4890 --source "desk, 23-Nov-26"
python -m LNGDesk.ports add-cost Dunkirk "port charges per cargo" 0.55 --source "..."
```

`database/port_distances.csv` and `database/port_costs.csv` are append-only, with a source and
date on every row. The latest row wins and history is kept.

`database/platts_gas_symbols.csv` lists the Platts European gas codes (870 rows, Dec-26):
symbol, description, bates, unit (MGW = EUR/MWh, MMB = $/MMBtu, THR = p/th, GIG = EUR/GJ), close time.
The original workbook is `database/platts_gas_symbols_2026-12.xlsx`. Look codes up there first,
then confirm them live with `get_symbols`.

## Platts

```
python -m LNGDesk.platts_access check   # log in; says where the credentials came from
python -m LNGDesk.platts_access nwe     # latest LNG Daily: the NWE forward curve table
```

**NWE discount = Platts** (trader, 01-Dec-26; was Spark NWE-B Fo). Each refresh downloads the latest
Platts LNG Daily PDF (Insights API, cached in `LNGDesk/output/platts/`) and reads its "DES Northwest
Europe LNG Forward Curve" table: NWE DES vs Dutch TTF, 16:30 UK, monthly (LNDTA01-11, NWEBP00 = Mo12),
then the shortest strip covering a month (quarters LDNFC/D00, seasons LDNFA/B00, years LDNFE/F/G00),
then the desk's -0.50. The data API serves only NWEBP00 to this account (the rest is in the DLF LNG
Forward Curves package), so the PDF is the source and NWEBP00 is checked against the API each time.
Spark NWE-B Fo stays in the market CSV as a cross-check only. Settings: `sources.nwe_discount` in
`config/fob_us.yaml`.

No Platts login on this machine (Marti, 08-Dec-26): `python -m LNGDesk.refresh_fobs --platts-pdf latest`
(or `--platts-pdf <path>`) reads the NWE table from an LNG Daily PDF already in `LNGDesk/output/platts/`
without logging in. The refresh then warns that NWEBP00 was not checked against the data API. Check
the PDF's issue date: the LNG Daily for day D comes out after D's 16:30 London close.

Credentials: `SPGCI_USERNAME` / `SPGCI_PASSWORD` from the process or Windows user environment, else
the login in `Data/lng_report/platts.py` (trader, 01-Dec-26). Moving that password out of the
git-tracked file into user environment variables is recommended.

## Marti on Teams

Ask Marti from a Teams channel: Power Automate drops each message in a OneDrive folder, the
worker on this PC runs the agent through the Claude Agent SDK (so Bloomberg works) and writes
the reply back for Power Automate to post in the thread. Settings, the allow-list and what
the agent may do from Teams are in `config/teams_bot.yaml`; the flows and the one-off steps
are in [`teams_bot/SETUP.md`](teams_bot/SETUP.md).

```
python -m LNGDesk.teams_bot status      # folders, allow-list, API key, is the worker alive
python -m LNGDesk.teams_bot run         # the worker (or double-click teams_bot/run_marti_bot.cmd)
python -m LNGDesk.teams_bot ask "..."   # one question, no Teams
```

## Tests

`python -m pytest LNGDesk/tests -q      # needs pypdf for the Platts reader`
