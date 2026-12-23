# Brief: rebuild a German power stack model on real data (Bloomberg + public fundamentals)

## 1. Context and goal

I am a gas quant (storage, spread options, CCGTs) preparing for a **European Power Fundamentals Analyst** role supporting a power futures desk. In an earlier session I built a toy German power stack model on synthetic weather and rounded fleet numbers. It produced five teaching plots and a set of rules of thumb. Your job is to **rebuild the same worked examples on real, current data** and tell me where the real numbers differ from the toy ones.

Work in this repository/folder. Use Python. The toy code is in the appendix (`stack.py`, `plots.py`): use it as the starting design, not as the answer.

**Hard rules**

- Never invent or estimate a data point. If a series is unavailable, stop that step, say which series is missing, and continue with the rest.
- Do not guess Bloomberg tickers. Find them with Bloomberg's own search (see Section 3) and record every ticker and field you use in `data/SOURCES.md`, with the date pulled.
- Cache every raw download in `data/raw/` (parquet or CSV) so runs are reproducible without re-querying.
- Label every figure with its data source and the as-of date.
- Before building anything large, show me the data inventory (Section 3 table, filled in) and wait for my OK.

## 2. Deliverables

```
power_stack/
  data/raw/            cached downloads
  data/SOURCES.md      every series: source, ticker/endpoint, field, unit, timezone, pull date
  src/data_*.py        one loader per source, returning tidy pandas frames in UTC with explicit units
  src/fleet.py         German thermal fleet table built from a real plant list
  src/stack.py         stack model (start from the appendix version)
  src/calibrate.py     backtest and calibration against real day-ahead prices
  src/figures.py       all figures
  figures/*.png
  REPORT.md            results, with real numbers replacing the toy numbers listed in Section 6
```

## 3. Data to collect

Period: **1 January 2023 to the latest available date**, hourly (quarter-hourly where the source gives it from 1 October 2025; aggregate to hourly for the stack model and keep the 15-minute data for the shape analysis). Bidding zone: **DE-LU**, plus **FR**, **NL**, **AT**, **BE**, **CH**, **PL**, **CZ**, **DK1** prices for context.

| Need | Preferred source | Notes |
| --- | --- | --- |
| Day-ahead prices DE-LU and neighbours | Bloomberg (EPEX spot indices) or ENTSO-E Transparency (A44) | 15-min MTU since 1 Oct 2025; handle DST |
| German power futures settlements: base and peak, front week, M+1..M+3, Q+1..Q+4, Cal+1..Cal+3, with history | Bloomberg (EEX German power futures) | Need daily settlement history for the fair-value comparison |
| French power futures, same set | Bloomberg (EEX French power) | For the FR-DE spread project |
| TTF: day-ahead and front month, Cal+1, with history | Bloomberg (ICE Endex TTF) | EUR/MWh |
| EUA: December benchmark futures, with history | Bloomberg (ICE EUA) | EUR/t |
| Coal API2: front month and Cal+1 | Bloomberg (ICE Rotterdam coal) | USD/t; convert with EURUSD and 6.98 MWh/t (6,000 kcal/kg) — state the conversion |
| EURUSD | Bloomberg | Daily |
| Load, actual and day-ahead forecast, DE-LU | ENTSO-E (A65) or SMARD | |
| Wind onshore, offshore and solar: actual and day-ahead forecast | ENTSO-E (A75, A69) or SMARD | |
| Generation by type, actual | ENTSO-E (A75) or SMARD | For checking dispatch |
| Installed capacity by type | ENTSO-E (A68), plus SMARD/Bundesnetzagentur for solar growth | Solar grows monthly: use a time series, not one value |
| Plant list with capacity, fuel, commissioning year | Bundesnetzagentur Kraftwerksliste, or Open Power System Data conventional plant list | Efficiency by technology and age where not given; state the assumptions |
| Unavailability of generation units (REMIT) | ENTSO-E (A80) or EEX Transparency | Use to scale available thermal capacity |
| Cross-border physical flows and net positions | ENTSO-E (A11) | For the import/export block |
| Temperature (population-weighted Germany) | Bloomberg weather if available; else ERA5/Open-Meteo | Optional, for the demand model |

**How to find Bloomberg tickers.** Use the Desktop API (Terminal running on this machine, `localhost:8194`) through `blpapi` (`pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi`) or the `xbbg` wrapper. Search with the `//blp/instruments` service (`instrumentListRequest`, and `curveListRequest` for futures curves), then confirm each candidate with `NAME`, `SECURITY_DES`, `FUT_CONT_SIZE`, `CRNCY`, `FUT_NOTICE_FIRST` or `LAST_TRADEABLE_DT`. For futures history use specific contracts (e.g. the Cal-27 contract) as well as generic rolling tickers, and record which you used; generic tickers jump at rolls.

**ENTSO-E** needs a free API token (`ENTSOE_API_KEY` env var; `entsoe-py` package). If network access to ENTSO-E or SMARD is blocked in this session, tell me and stop that branch; do not substitute other sites without asking.

Show me the filled-in table (source, ticker/endpoint, first and last date, row count, unit) before step 4.

## 4. Data checks (do these before modelling)

- All timestamps in UTC internally; convert to Europe/Berlin only for hour-of-day plots. Check the DST days have 23 and 25 hours (92/100 quarter-hours after Oct 2025).
- Units: EUR/MWh for power and gas, EUR/t for EUA, coal converted to EUR/MWh thermal. State HHV or LHV for every efficiency and gas price (TTF is HHV-based; plant efficiencies are usually LHV; convert consistently, ratio about 0.9).
- Reconcile: sum of generation by type + net imports ≈ load (report the gap); mean day-ahead price per year against published figures (SMARD reports 2025 DE-LU average about 89.3 EUR/MWh and 573 negative hours; reproduce these numbers as a sanity check and report any difference).

## 5. Tasks

### Task A: real fleet and stack
1. Build the German thermal fleet from the plant list: lignite, hard coal, CCGT, OCGT/engines, oil; capacity in the market (exclude reserve/out-of-market plants and say how).
2. Assign efficiencies by technology and commissioning year (document the mapping), emission factors (gas 0.202, hard coal ~0.34, lignite ~0.36-0.41 t/MWh thermal; cite your values), VOM.
3. Monthly availability from REMIT outages, or a technology availability factor if outages are incomplete.
4. Must-run: biomass, run-of-river, waste from actual generation; heat-led CHP as a function of temperature or month, estimated from actual gas-fired generation in low-price hours.
5. Renewables from **actual** hourly generation (backtest) and from capacity × historical load factors (forward runs).
6. Imports/exports: start with the toy price-step approach, then replace it with an empirical relation between net position and price spread to neighbours. Note the 72 EUR/MWh step artefact in the toy model and remove it.
7. Storage: energy-limited daily optimisation of pumped hydro (~9-10 GW, ~40 GWh — verify) and large batteries (use current installed figures; cite).

### Task B: calibrate and backtest (hourly, 2024 and 2025, then 2026 YTD out of sample)
- Inputs: actual load, actual wind/solar, actual fuel and EUA daily settlements, outages.
- Metrics by year, month, hour and residual-load bucket: MAE, RMSE, bias, and the share of negative and zero hours vs actual.
- Calibrate only: the scarcity mark-up, the CHP must-run function, the renewable bid split (subsidised/merchant), and the import/export relation. Keep the number of free parameters small and list them.
- Figure 0 (new): model vs actual day-ahead, a scatter and a monthly mean comparison.

### Task C: rebuild the five figures on real data
1. **Merit order in two real hours**: pick an actual sunny, windy spring weekend noon and an actual still January evening from 2025-2026; show the stack with that day's fuel prices and availability, the actual load, the model clearing price and the actual clearing price.
2. **Price vs residual load**: actual hourly prices against actual residual load for 2025, coloured by season, with the model's curve overlaid.
3. **Gas and carbon sensitivity**: Cal+1 base fair value vs TTF (20-50) for three EUA levels, using current forwards for the base case; and the fuel-switching chart with today's TTF, API2 and EUA. Report the slope dCal/dTTF and dCal/dEUA.
4. **Shape and capture**: actual 2025 average hourly profiles (winter vs summer weekday) from 15-minute data; actual monthly solar and wind capture rates 2023-2026; then the model's capture rate vs installed solar from current capacity to +60 GW.
5. **Weather-year uncertainty**: run Cal+1 with at least 10 actual historical weather years (load factors and temperature-driven demand from 2015 onward if available) on today's fleet and forwards; show monthly fair value with 10th-90th percentile bands, and **overlay the current EEX monthly/quarterly settlements**.

### Task D: fair value vs market (the desk deliverable)
For front month, front two quarters and Cal+1 (base and peak): model fair value under the weather distribution vs latest settlement, the gap, and the gap's history over the last 12 months (re-running the model on past settlement dates with information available then). Attribute today's day-on-day change in fair value to fuels, carbon, weather/renewables, demand and outages (switch one input group at a time; report a symmetric average across orderings).

### Task E (stretch): two of the desk projects
- Weekly balance and week-ahead value: residual load next week from the latest forecasts vs this week and normal, mapped to price; compare with the front-week future.
- FR-DE Q+1 spread vs French nuclear availability scenarios, using REMIT nuclear outages and a two-zone version of the stack.

## 6. Toy-model numbers to replace with real ones in REPORT.md

| Quantity | Toy value | Real value (fill in) |
| --- | --- | --- |
| Cal base at TTF 30, EUA 85 | ~81-83 EUR/MWh | |
| dCal base / dTTF at EUA 85 | ~0.97 | |
| dCal base / dEUA | ~0.5 EUR/MWh per EUR/t | |
| Coal-gas switch (55% CCGT vs 40% coal) | ~61 EUR/t at TTF 30, coal 11 EUR/MWh_th | |
| Gas-lignite switch | ~90 EUR/t | |
| Solar capture rate at ~118 GW | 0.60 | |
| Capture at +40 GW solar | ~0.41 | |
| Negative hours per year | 150-230 | |
| Summer weekday price at 12:00 vs night | ~27 vs ~93 EUR/MWh | |
| Cal p10-p90 across weather years | 80-84 EUR/MWh | |
| July monthly p10-p90 | 59-75 EUR/MWh | |

Also list every place the real data contradict the toy model's design (for example: too few spikes, the export step, storage, start costs) and what you changed.

## 7. Working style

- Start with the data inventory and wait for my OK.
- Small, testable modules; a `pytest` check for unit conversions and DST handling.
- After each task, give me a short summary: what you did, the key numbers, and anything that looks wrong.
- Keep figures clean: titles that state the finding, units on axes, source and as-of date in a footnote.

## Appendix: toy model code from the earlier session

These files ran on synthetic data. Fleet sizes were rounded from memory; replace every hard-coded number with data or a documented assumption.

### stack.py

```python
"""Toy German power stack model, for teaching.

All fleet numbers are rounded, approximate values for Germany around 2027, stated from memory.
Weather and demand are synthetic. Prices it produces are illustrative, not forecasts.
"""
import numpy as np
import pandas as pd

HOURS = pd.date_range("2027-01-01", periods=8760, freq="h")

# ---------------------------------------------------------------- fleet
# tech, capacity GW, efficiency range (LHV-ish), fuel key, emission factor tCO2/MWh_th, VOM EUR/MWh, availability
FLEET = [
    ("Lignite",   15.0, (0.33, 0.43), "lignite", 0.40,  4.0, 0.85),
    ("Hard coal", 10.0, (0.36, 0.46), "coal",    0.34,  4.0, 0.85),
    ("CCGT",      18.0, (0.46, 0.60), "gas",     0.202, 3.0, 0.90),
    ("OCGT/engines", 8.0, (0.30, 0.40), "gas",   0.202, 5.0, 0.92),
    ("Oil",        2.0, (0.30, 0.34), "oil",     0.27,  6.0, 0.90),
]
RES_CAP = {"wind_on": 66.0, "wind_off": 10.0, "solar": 118.0}
MUSTRUN_FLAT = 4.5 + 2.0 + 1.0     # biomass, run-of-river, waste (GW)
COLORS = {"Must-run": "#8c8c8c", "Wind & solar": "#3a9e5c", "Lignite": "#7a5230", "Hard coal": "#3d3d3d",
          "CCGT": "#e08a1e", "OCGT/engines": "#c6461f", "Oil": "#7b2d8b", "Imports": "#2b6cb0",
          "Demand response": "#b7b7b7", "Storage": "#5fb3c9"}


def unit_list(fuels, n_per_tech=30):
    """Split each technology into units with spread-out efficiency; return (tech, MW_avail, SRMC)."""
    units = []
    for tech, cap, (e_lo, e_hi), fuel, ef, vom, avail in FLEET:
        effs = np.linspace(e_hi, e_lo, n_per_tech)          # best units first
        for eta in effs:
            srmc = fuels[fuel] / eta + ef / eta * fuels["eua"] + vom
            units.append((tech, cap * avail / n_per_tech, srmc))
    return units


def fuels_from(ttf=30.0, eua=85.0, coal_th=11.0):
    """Plant-gate fuel prices in EUR/MWh thermal. Gas gets ~2 EUR/MWh grid and levy add-on."""
    return {"gas": ttf + 2.0, "coal": coal_th, "lignite": 3.0, "oil": 45.0, "eua": eua}


# ---------------------------------------------------------------- synthetic weather and demand
def synthetic_year(seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(8760)
    doy = h / 24.0
    hod = h % 24
    dow = (h // 24 + 4) % 7          # 2027-01-01 is a Friday
    season = np.cos(2 * np.pi * (doy - 15) / 365)          # +1 mid-January, -1 mid-July

    # demand (GW): ~470 TWh/yr, winter-peaking, day/night, weekday/weekend
    temp_anom = np.cumsum(rng.normal(0, 0.15, 8760)); temp_anom -= np.convolve(temp_anom, np.ones(24*20)/(24*20), "same")
    daily = 0.55 + 0.45 * np.clip(np.sin(np.pi * (hod - 5) / 17), 0, None)
    weekend = np.where(dow >= 5, 0.88, 1.0)
    demand = (52 + 6 * season) * (0.8 + 0.35 * daily) * weekend - 0.6 * temp_anom

    # wind: AR(1) in a latent variable, seasonal mean, mapped to load factor
    z = np.zeros(8760); eps = rng.normal(0, 1, 8760)
    for t in range(1, 8760):
        z[t] = 0.985 * z[t-1] + np.sqrt(1 - 0.985**2) * eps[t]
    lf_on = np.clip(0.21 + 0.06 * season + 0.15 * z, 0.02, 0.85)
    lf_off = np.clip(0.38 + 0.08 * season + 0.22 * z, 0.03, 0.95)

    # solar: daylight bell, seasonal day length and height, daily cloudiness
    daylen = 12 - 4 * season
    sun = np.clip(np.cos(np.pi * (hod + 0.5 - 13) / daylen), 0, None) ** 1.3
    peak = 0.50 - 0.24 * season
    cloud = np.repeat(np.clip(rng.beta(3, 2, 365) * 1.1, 0.12, 1.0), 24)
    lf_sol = np.clip(sun * peak * cloud, 0, 0.75)

    chp = 3.0 + 2.5 * np.clip(season, 0, None)      # heat-led gas CHP must-run (GW)
    return pd.DataFrame({"demand": demand, "lf_on": lf_on, "lf_off": lf_off, "lf_sol": lf_sol,
                         "chp": chp, "season": season}, index=HOURS)


# ---------------------------------------------------------------- clearing
def build_supply(units, ccgt_ref):
    """Thermal + import steps (price, qty GW). Imports priced relative to a mid-merit CCGT cost."""
    steps = [(p, q / 1.0, t) for t, q, p in units]
    for frac, q in ((0.75, 4.0), (0.95, 4.0), (1.20, 4.0)):
        steps.append((frac * ccgt_ref, q, "Imports"))
    steps.append((0.97 * ccgt_ref, 5.0, "Storage"))
    steps += [(300.0, 1.5, "Demand response"), (1000.0, 1.5, "Demand response")]
    return steps


def clear_hour(demand, ren, mustrun, thermal_steps, ccgt_ref, cap=4000.0, import_scale=1.0):
    """Return price for one hour. ren = (wind GW, solar GW)."""
    wind, solar = ren
    supply = [(-60.0, mustrun * 0.6), (-5.0, mustrun * 0.4),            # CHP/biomass, part flexible
              (-25.0, 0.7 * wind), (-15.0, 0.7 * solar),                # subsidised renewables
              (0.0, 0.3 * wind + 0.3 * solar)]                         # merchant / no support at < 0
    supply += [(p, q * (import_scale if t == "Imports" else 1.0)) for p, q, t in thermal_steps]
    supply.sort()
    prices = np.array([p for p, _ in supply]); cum = np.cumsum([q for _, q in supply])
    # exports behave like price-sensitive demand
    exp_steps = [(0.7 * ccgt_ref, 4.0), (0.3 * ccgt_ref, 4.0), (5.0, 5.0), (0.0, 4.0)]  # incl. 5 GW storage charging
    def dem_at(p):
        return demand + sum(q for pe, q in exp_steps if pe >= p)
    margin = (cum[-1] - demand) / demand          # spare capacity incl. imports and DR
    markup = 4000.0 * max(0.0, 0.20 - margin) ** 1.5   # scarcity bidding above marginal cost
    for p, s in zip(prices, cum):
        if s >= dem_at(p):
            return min(cap, p + markup if p > 0 else p)
    return cap


def run_year(df, fuels):
    units = unit_list(fuels)
    ccgt_ref = fuels["gas"] / 0.53 + 0.202 / 0.53 * fuels["eua"] + 3
    thermal = build_supply(units, ccgt_ref)
    wind = df.lf_on * RES_CAP["wind_on"] + df.lf_off * RES_CAP["wind_off"]
    solar = df.lf_sol * RES_CAP["solar"]
    mustrun = MUSTRUN_FLAT + df.chp
    imp = 1.0 - 0.45 * np.clip(df.season.values, 0, None)   # neighbours tighter in winter
    p = np.array([clear_hour(d, (w, s), m, thermal, ccgt_ref, import_scale=k)
                  for d, w, s, m, k in zip(df.demand.values, wind.values, solar.values, mustrun.values, imp)])
    out = df.copy()
    out["wind"], out["solar"], out["price"] = wind, solar, p
    out["resid"] = out.demand - wind - solar - mustrun
    return out
```

### plots.py

```python
"""Make the five teaching plots from the toy stack model."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import stack

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
OUT = "/home/claude/stack/"
INK, MUTED = "#1c1b19", "#6b6964"
summary = {}

# ------------------------------------------------------------- 1. merit order, two hours
fuels = stack.fuels_from(30, 85)
ccgt_ref = fuels["gas"] / 0.53 + 0.202 / 0.53 * fuels["eua"] + 3
units = stack.unit_list(fuels)
thermal = stack.build_supply(units, ccgt_ref)

def stack_steps(wind, solar, mustrun, import_scale):
    steps = [(-60, mustrun * 0.6, "Must-run"), (-5, mustrun * 0.4, "Must-run"),
             (-25, 0.7 * wind, "Wind & solar"), (-15, 0.7 * solar, "Wind & solar"),
             (0, 0.3 * (wind + solar), "Wind & solar")]
    steps += [(p, q * (import_scale if t == "Imports" else 1), t) for p, q, t in thermal]
    return sorted(steps)

cases = [("Sunny, windy Sunday noon (May)", 30, 62, 9.5, 1.0, 50),
         ("Still, dark January evening", 4, 0, 13.0, 0.55, 70)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (title, w, s, m, imp, dem) in zip(axes, cases):
    x = 0
    seen = set()
    for p, q, t in stack_steps(w, s, m, imp):
        ax.bar(x, max(p, -60), width=q, align="edge", color=stack.COLORS[t], edgecolor="none",
               label=t if t not in seen else None)
        seen.add(t); x += q
    exports = {50: 5 + 4, 70: 0}[dem]
    p_clear = stack.clear_hour(dem, (w, s), m, thermal, ccgt_ref, import_scale=imp)
    ax.axvline(dem, color=INK, lw=1.4)
    ax.text(dem + 2, 200, f"demand\n{dem} GW", color=INK, fontsize=9)
    ax.axhline(p_clear, color=INK, lw=0.8, ls="--")
    lab = (f"clears at {p_clear:.0f} EUR/MWh:\nsubsidised renewables at the margin" if p_clear < 0 else
           f"clears at ~{p_clear:.0f} EUR/MWh:\nlast OCGT + scarcity mark-up")
    ax.text(95 if p_clear < 0 else 95, (-48 if p_clear < 0 else 185), lab, fontsize=9, color=INK)
    ax.set_title(title, fontsize=11, loc="left", color=INK)
    ax.set_xlabel("Cumulative available supply (GW)")
    ax.set_ylim(-70, 260); ax.set_xlim(0, 185)
    summary[f"clear_{dem}"] = p_clear
axes[0].set_ylabel("Offer price (EUR/MWh)")
handles, labels = axes[1].get_legend_handles_labels()
h0, l0 = axes[0].get_legend_handles_labels()
merged = dict(zip(l0 + labels, h0 + handles))
fig.legend(merged.values(), merged.keys(), loc="lower center", ncol=5, frameon=False, fontsize=8.5)
fig.suptitle("Same fleet, two hours: residual load decides which plant sets the price  (TTF 30, EUA 85)",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(OUT + "1_merit_order.png"); plt.close(fig)

# ------------------------------------------------------------- 2. price vs residual load
df = stack.synthetic_year(1)
r = stack.run_year(df, fuels)
r["month"] = r.index.month
fig, ax = plt.subplots(figsize=(9, 4.8))
for months, col, lab in (((12, 1, 2), "#2b6cb0", "Winter (Dec-Feb)"), ((6, 7, 8), "#e08a1e", "Summer (Jun-Aug)"),
                         ((3, 4, 5, 9, 10, 11), "#9a9a9a", "Spring and autumn")):
    sel = r[r.month.isin(months)]
    ax.scatter(sel.resid, sel.price, s=3, alpha=0.35, color=col, label=lab, edgecolors="none")
bins = np.arange(-40, 70, 4)
mid = r.groupby(pd.cut(r.resid, bins), observed=True).price.median()
ax.plot([b.mid for b in mid.index], mid.values, color=INK, lw=2, label="Median by residual load")
ax.set_xlabel("Residual load = demand - wind - solar - must-run (GW)")
ax.set_ylabel("Model price (EUR/MWh)")
ax.set_title("Price against residual load: the hockey stick every stack model produces",
             loc="left", fontsize=12, color=INK)
ax.annotate("zero and negative prices:\nsurplus renewables, exports and\nstorage charging absorb it", xy=(-30, 0),
            xytext=(-60, 40), fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.annotate("gas plateau: CCGT efficiency\nspread and imports set price", xy=(30, 92), xytext=(5, 135),
            fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.annotate("scarcity: peakers and\nmark-ups (under-modelled)", xy=(52, 140), xytext=(35, 165),
            fontsize=8.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED))
ax.legend(frameon=False, fontsize=8.5, markerscale=4, loc="upper left")
ax.set_ylim(-35, 180)
fig.tight_layout(); fig.savefig(OUT + "2_price_vs_residual_load.png"); plt.close(fig)
summary["base_y1"] = r.price.mean()

# ------------------------------------------------------------- 3. gas and carbon sensitivity
ttfs = np.arange(20, 51, 5)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
sens = {}
for eua, col in ((60, "#9ac1e6"), (85, "#2b6cb0"), (110, "#123a63")):
    vals = [stack.run_year(df, stack.fuels_from(t, eua)).price.mean() for t in ttfs]
    sens[eua] = vals
    a1.plot(ttfs, vals, marker="o", ms=4, color=col, label=f"EUA {eua} EUR/t")
a1.set_xlabel("TTF (EUR/MWh)"); a1.set_ylabel("Model Cal baseload (EUR/MWh)")
a1.set_title("Cal baseload fair value vs gas and carbon", loc="left", fontsize=11, color=INK)
a1.legend(frameon=False, fontsize=8.5)
slope = (sens[85][-1] - sens[85][0]) / (ttfs[-1] - ttfs[0])
a1.text(21, max(sens[110]) - 5, f"slope at EUA 85: ~{slope:.2f} EUR/MWh\nper 1 EUR/MWh of TTF",
        fontsize=8.5, color=MUTED)
summary["slope_gas"] = slope
summary["eua_slope"] = (sens[110][2] - sens[60][2]) / 50

euas = np.linspace(0, 150, 151)
gas_pg, coal, lig = 32.0, 11.0, 3.0
srmc = {"CCGT 55%": gas_pg / 0.55 + 0.202 / 0.55 * euas + 3,
        "Old CCGT 48%": gas_pg / 0.48 + 0.202 / 0.48 * euas + 3,
        "Hard coal 40%": coal / 0.40 + 0.34 / 0.40 * euas + 4,
        "Lignite 38%": lig / 0.38 + 0.40 / 0.38 * euas + 4}
for (k, v), col in zip(srmc.items(), ("#e08a1e", "#f2b766", "#3d3d3d", "#7a5230")):
    a2.plot(euas, v, color=col, lw=2, label=k)
sw = (gas_pg / 0.55 - coal / 0.40 + 3 - 4) / (0.34 / 0.40 - 0.202 / 0.55)
a2.axvline(sw, color=MUTED, ls="--", lw=1)
a2.text(sw + 2, 25, f"coal-to-gas switch\n~{sw:.0f} EUR/t", fontsize=8.5, color=MUTED)
a2.set_xlabel("EUA (EUR/t)"); a2.set_ylabel("Short-run marginal cost (EUR/MWh)")
a2.set_title("Fuel switching at TTF 30 (plant-gate 32), coal 11", loc="left", fontsize=11, color=INK)
a2.legend(frameon=False, fontsize=8.5)
summary["switch"] = sw
fig.tight_layout(); fig.savefig(OUT + "3_gas_carbon_sensitivity.png"); plt.close(fig)

# ------------------------------------------------------------- 4. shape and capture
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
wk = r.index.dayofweek < 5
for months, col, lab in (((12, 1, 2), "#2b6cb0", "Winter weekday"), ((5, 6, 7), "#e08a1e", "Summer weekday")):
    sel = r[wk & r.month.isin(months)]
    prof = sel.groupby(sel.index.hour).price.mean()
    a1.plot(prof.index, prof.values, color=col, lw=2, marker="o", ms=3, label=lab)
a1.axvspan(8, 20, color="#eeeeee", zorder=0); a1.text(8.3, 32, "peak block 08-20", fontsize=8.5, color=MUTED)
a1.set_xlabel("Hour of day"); a1.set_ylabel("Mean model price (EUR/MWh)")
a1.set_title("Hourly shape: the solar 'duck' in summer", loc="left", fontsize=11, color=INK)
a1.legend(frameon=False, fontsize=8.5)

caps, solar_gw = [], [80, 100, 118, 140, 160, 180]
for gw in solar_gw:
    stack.RES_CAP["solar"] = float(gw)
    rr = stack.run_year(df, fuels)
    caps.append(((rr.price * rr.solar).sum() / rr.solar.sum()) / rr.price.mean())
stack.RES_CAP["solar"] = 118.0
a2.plot(solar_gw, caps, color="#3a9e5c", lw=2, marker="o")
for g, c in zip(solar_gw, caps):
    a2.text(g, c + 0.02, f"{c:.2f}", ha="center", fontsize=8.5, color=INK)
a2.set_ylim(0, 1); a2.set_xlabel("Installed solar (GW), other inputs fixed")
a2.set_ylabel("Solar capture rate (capture price / baseload)")
a2.set_title("Cannibalisation: capture rate falls as solar grows", loc="left", fontsize=11, color=INK)
summary["caps"] = dict(zip(solar_gw, [round(c, 2) for c in caps]))
fig.tight_layout(); fig.savefig(OUT + "4_shape_and_capture.png"); plt.close(fig)

# ------------------------------------------------------------- 5. weather-year distribution
N = 30
monthly = []
cal = []
for seed in range(100, 100 + N):
    rr = stack.run_year(stack.synthetic_year(seed), fuels)
    monthly.append(rr.price.groupby(rr.index.month).mean().values)
    cal.append(rr.price.mean())
monthly = np.array(monthly)
med = np.median(monthly, 0); lo = np.percentile(monthly, 10, 0); hi = np.percentile(monthly, 90, 0)
fig, ax = plt.subplots(figsize=(9, 4.4))
m = np.arange(1, 13)
ax.errorbar(m, med, yerr=[med - lo, hi - med], fmt="o", color="#2b6cb0", ecolor="#9ac1e6",
            elinewidth=6, capsize=0, ms=6, label="Median, with 10th-90th percentile across 30 weather years")
ax.set_xticks(m, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel("Monthly baseload (EUR/MWh)")
ax.set_title(f"Weather alone moves fair value: Cal baseload {np.percentile(cal,10):.0f} to "
             f"{np.percentile(cal,90):.0f} EUR/MWh (p10-p90), fuels held fixed", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
fig.tight_layout(); fig.savefig(OUT + "5_weather_years.png"); plt.close(fig)
summary["cal_p10"], summary["cal_p50"], summary["cal_p90"] = np.percentile(cal, [10, 50, 90])
summary["month_range"] = {mm: (round(l), round(h)) for mm, l, h in zip(m, lo, hi)}

print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summary.items()})
```
