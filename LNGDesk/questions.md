# Desk questions

Recreated 01-Dec-26 in this checkout (C:\Marti\BGN_LNG). The desk's earlier log (Q1-Q30), PLAYBOOK.md
and the port database were not here; the Q-numbers quoted in config/fob_us.yaml refer to that log.
New items from 01-Dec-26 are numbered T1, T2, ...

## Open

- **T1 (01-Dec-26) Dardanelles transit cost, Marmara Ereglisi.** Pilotage, tugs and straits dues in and out of the Sea of Marmara. Now 0 (trader, 01-Dec-26: "0 for now, flag it"); edit the Straits / Canal (M$) column of the Turkey Ports table or `turkey.ports.Marmara Ereglisi.canal_cost_musd`. Each 0.10 M$ costs 0.027 $/MMBtu bought.
- **T2 (01-Dec-26) Turkey delivery-month basis.** The block prices TTF of the delivery month, blended M/M+1 by arrival like NWE (Jan-27 load: 44% Jan / 56% Feb). If the Turkish buyer quotes a fixed month (e.g. TTF Feb-27 + x), switch G1 to NO and read x against that month, or tell Marti to add a fixed-month option.
- **T3 (01-Dec-26) Original port DB, PLAYBOOK.md and questions.md.** Where do they live? The DB was rebuilt from figures recorded in config/README/template (rows flagged "rebuilt 01-Dec-26"). If the original turns up, merge its rows into LNGDesk/database.
- **T4 (01-Dec-26) Isle of Grain port charges 0.35 M$.** Carried over from the Senegal deal (old Q16b, still open there).
- **T5 (01-Dec-26) Soyo load port.** Taken out of `load_ports` because its distances and port charges were in the old DB only. Send them to put Soyo back in the K1 picker.

- **T13 (02-Dec-26) BOTAS MT: arrival date in the window.** Assumed window start + 7 days (8th / 23rd); sets the load date, hence the charter month. `deals/2026-12-02_botas-mt-des-turkey/inputs.yaml` `arrival_day_in_window`.
- **T14 (02-Dec-26) BOTAS MT: CPI on the 350k port-charge cap.** Assumed 2.5%/yr from 2027 (LT template inflation), applied to the cap and to all port charges.
- **T15 (02-Dec-26) Dortyol distance and port charges.** 6,730 nm from Sabine is Marti's estimate; charges taken at the cap. Used as the worst-case BOTAS port.
- **T16 (02-Dec-26) Etki / Egegaz.** Both at Aliaga, so priced on the Aliaga row (6,355 nm, 0.27 M$). Confirm.
- **T17 (02-Dec-26) Gate EUA 2027-41.** 0.35 M$ per cargo (old Q5) as the 2027 level, now escalated at the port inflation (2.5%/yr) in both BOTAS workbooks (trader, 02-Dec-26). Lowers the fair FOB, so it raises the room to discount BOTAS.
- **T18 (02-Dec-26) BOTAS MT pricing basis.** Our TTF is TMR USD/MMBtu settlements; BOTAS pays the front-month EUR/MWh average x ECB EURUSD. FX/averaging basis, financing and BOTAS open credit are not priced.

- **T20 (02-Dec-26) BOTAS LT slots.** Jan 8th + 23rd, Feb, Mar, Apr, Jun, Aug, Oct, Nov, Dec on the 15th (trader chose 6 winter + 4 summer; days are Marti's). Seller's right to drop a summer cargo not used.
- **T21 (02-Dec-26) BOTAS LT hedge cost inputs.** Fee 0.05 $/MMBtu per leg x 2 legs; IM 15% of notional per leg funded at 4% for 24 months (rolling hedge, trader). Fee, IM % and funding rate are Marti's defaults.
- **T22 (02-Dec-26) BOTAS LT HH slope 115% and US CPI 2.5%.** Slope typed (trader chose: sheet solves the constant); CPI projection is a default.
- **T23 (02-Dec-26) BOTAS LT curve junctions.** Forwards then S&P Nov-26 nominal (trader). S&P TTF rises to ~15.8 by 2041 while HH/Brent forwards stay flat to Dec-39 / Mar-40, then jump to S&P (HH 4.1 -> 7.8, Brent 60 -> 105). The by-year breakevens follow these jumps; the flat number blends them.

## Answered

- **T24 (03-Dec-26) Piombino in the DES (Turkey) block.** 5,621 nm from Sabine Pass, port charges 0.35 M$, EUA 0.35 M$ per cargo; ship figures, 3 port days, no straits cost and TTF+x as the Turkish ports (trader). Block keeps its "DES Turkey" label.
- **T25 (03-Dec-26) One port list.** All discharge ports in one Ports table and one config list (`discharge_ports`), offered by both the NWE picker (C1) and the third block's picker; that block renamed "DES TTF+x" (trader: "put all ports together").

- **T19 (02-Dec-26) BOTAS MT DES Turkey pricing.** DES Turkey = equivalent DES NWE (Gate) + extra shipping; supply bought at fair FOB Sabine (NWE netback); Marmara Ereglisi base plus a worst-case port column (trader).

- **T6 (01-Dec-26) Turkey ports and distances.** Marmara Ereglisi 6,502 nm, Aliaga 6,355 nm, Saros 6,422 nm from Sabine Pass (trader). Dortyol not included.
- **T7 (01-Dec-26) Turkey port charges.** Marmara Ereglisi 0.626, Saros 0.350, Aliaga 0.270 M$ per cargo (trader). Sabine Pass loading 0.25 M$ on top (old Q6).
- **T8 (01-Dec-26) Turkey sale index.** TTF of the delivery month + x, x typed into the workbook (trader).
- **T9 (01-Dec-26) Turkey in the workbook.** Third block, NOT in the fair FOB max; shown against the fair FOB and BGN's offer (trader).
- **T10 (01-Dec-26) Turkey ship figures.** Same as Gate: 16.5 kn, 0.085%/0.075% per day boil-off, 5 port days (changed to 3 by T12), ballast back to Sabine (trader).
- **T12 (01-Dec-26) Defaults.** M+1 blend G1 opens on NO; every "Days at Port" defaults to 3 (Gate, Isle of Grain, Tianjin, the three Turkey ports). Trader.
- **T11 (01-Dec-26) EU ETS to Turkey.** EUA = 0 for all three Turkish ports: neither end is an EU port (trader).
