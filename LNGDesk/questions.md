# Desk questions

Recreated 01-Dec-26 in this checkout (C:\Marti\BGN_LNG). The desk's earlier log (Q1-Q30), PLAYBOOK.md
and the port database were not here; the Q-numbers quoted in config/fob_us.yaml refer to that log.
New items from 01-Dec-26 are numbered T1, T2, ...

## Open

- **T1 (01-Dec-26) Dardanelles transit cost, Marmara Ereglisi.** Pilotage, tugs and straits dues in and out of the Sea of Marmara. Now 0 (trader, 01-Dec-26: "0 for now, flag it"); edit the Straits / Canal (M$) column of the Turkey Ports table or `turkey.ports.Marmara Ereglisi.canal_cost_musd`. Each 0.10 M$ costs 0.027 $/MMBtu bought.
- **T2 (01-Dec-26) Turkey delivery-month basis.** The block prices TTF of the delivery month, blended M/M+1 by arrival like NWE (Jan-27 load: 44% Jan / 56% Feb). If the Turkish buyer quotes a fixed month (e.g. TTF Feb-27 + x), switch G1 to NO and read x against that month, or tell Marti to add a fixed-month option.
- **T3 (01-Dec-26) Original port DB, PLAYBOOK.md and questions.md.** Where do they live? The DB was rebuilt from figures recorded in config/README/template (rows flagged "rebuilt 01-Dec-26"). If the original turns up, merge its rows into LNGDesk/database. *Found 08-Dec-26 (Marti):* the old `LNGDesk/PLAYBOOK.md` and `LNGDesk/questions.md` (Q1-Q39) are in git stash@{0} (57d72bd, "WIP on feature/7-5-2027/...", 07-Dec-26 09:14): `git show stash@{0}:LNGDesk/questions.md`. Not restored: the stash is the trader's work in progress. Port DB CSVs not checked there yet.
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

FOB refresh 08-Dec-26 (`output/fobs/FOBs_2027_2029_2026-12-08_v2.xlsx`, live TTF, NWE from Platts LNG Daily 07-Dec-26):
- **T27 (08-Dec-26) Platts strips beyond Dec-27.** Platts quotes NWE vs TTF monthly only to Dec-27 (LNDTA01-11, NWEBP00). Config `use_strips: true` fills Jan-Mar-28 with Winter-27 LDNFB00 (-0.547), Apr-Dec-28 with Cal-28 LDNFF00 (-0.430), 2029 with Cal-29 LDNFG00 (-0.400), and -0.50 only from Jan-30. The trader's first answer (01-Dec-26) was -0.50 from the first month without a monthly assessment; `use_strips` was set after we found the strips, and no answer is logged for it. Keep the strips, or -0.50 from Jan-28 (`use_strips: false`)? Default meanwhile: strips (config as it stands). Impact on Gate fair FOB, blend YES, 08-Dec: strips vs -0.50 = 2027 -0.002, 2028 +0.045 (Jan-Feb-28 -0.046, Apr-Nov-28 +0.068), 2029 +0.094 $/MMBtu.
- **T28 (08-Dec-26) Platts login on this PC.** `SPGCI_USERNAME` / `SPGCI_PASSWORD` are not set (process or user environment). `platts_access.credentials()` then falls back to the password in `Data/lng_report/platts.py`; Marti does not use that file. The 08-Dec refresh read the LNG Daily 07-Dec-26 PDF already in `output/platts/` (saved 08-Dec 11:17 by another session) with the new `--platts-pdf` flag, so NWEBP00 was not checked against the data API. Please `setx SPGCI_USERNAME ...` and `setx SPGCI_PASSWORD ...` so the refresh downloads and checks the issue itself; then consider removing the repo-password fallback. Impact: none on the numbers if the cached PDF is the genuine 07-Dec issue (its page-1 date and table were read; NWEBP00 -0.470 in the PDF).
- **T29 (08-Dec-26) Old Q39: hand edits in the 25-Nov FOB workbook.** Not answered in any log (old log in stash@{0}, this log). Partly overtaken: G1 default NO was adopted by T12 (01-Dec-26); the typed Mar-27 NWE -1.20 is moot as a Spark override now that NWE is Platts (Platts LNDTA03 Mar-27 -1.100 on 07-Dec vs Spark B-Fo -0.890 on 03-Dec). Still open: Jan-27 charter 16,500 $/day as a desk value (Spark30FFA Jan-27 24,000 on 07-Dec-26), and JKM = TTF in the JKM column. Default meanwhile: market as pulled. Impact (Gate, blend YES, 08-Dec): 16,500 instead of 24,000 $/day in Jan-27 adds about +0.056 to Jan-27 fair FOB (7,500 $/day x 28.1 round-trip days / 3.75 TBtu). (The old log also has a second Q39, the WM/R fix for the Jan-27 hedge, also open.)

- **T30 (14-Dec-26) Settle mode and Live mode price different TTF instruments.** Settle mode uses `TMR<m><yy> Comdty` PX_SETTLE, which Bloomberg names "TTF Gas 1st Line M" (USD line contract). Live mode uses `TZT<m><yy> Comdty` ("TTF NAT GAS F", the EUR/MWh futures) x the EUR/USD forward. On the 11-Dec-26 settles they agree to roughly FX-forward noise from Feb-27 on, but not in Jan-27: TMRF27 24.463 vs TMRG27 23.581 (Jan/Feb +0.88 $/MMBtu), while TZTF27 74.666 vs TZTG27 74.471 EUR/MWh (Jan/Feb about +0.03 $/MMBtu). Which is the desk's purchase index: the TTF futures (TZT) or the USD 1st-line (TMR)? Default meanwhile: config as it stands (Q4: TMR for settlements, TZT x FX for live). Impact: blend NO moves only through boil-off (about 0.02 on Jan-27). Blend YES moves through the M/M+1 spread: on 14-Dec, Jan-27 blend YES went -2.099 -> -1.803, and about 0.18 of that comes from the Jan/Feb spread going from 0.416 (TMR 10-Dec settle) to 0.027 (TZT live). It also makes the day-on-day "Prev/Chg" between a settle refresh and a live refresh mix instruments.

## Answered

- **T26 (decided 01-Dec-26 by the trader, logged 08-Dec-26; restated 08-Dec-26 "NWE discounts ... from latest Platts quotes") NWE discount source.** Platts, its own NWE DES vs Dutch TTF differential (16:30 London) from the "DES Northwest Europe LNG Forward Curve" table of the latest LNG Daily, not Platts outright minus our TTF. Replaces Spark NWE-B Fo (old Q1). Spark B-Fo stays as the market CSV's cross-check column. Config: `sources.nwe_discount` in `config/fob_us.yaml` (chain Platts month, Platts strip, then -0.50; see T27). No login: `python -m LNGDesk.refresh_fobs --platts-pdf latest` (T28).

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
