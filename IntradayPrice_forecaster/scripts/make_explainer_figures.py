"""Regenerate the explainer figures and numbers, then render the HTML.

Run from the project folder (PYTHONPATH=src):

    $env:PYTHONPATH="src"; ./.venv/Scripts/python.exe scripts/make_explainer_figures.py

Writes output/explainer/figures/*.png and output/explainer/numbers.json. If
output/explainer/explainer.md exists, renders output/explainer/explainer.html
from it (figures embedded as base64, MathJax from cdnjs).

Holdout: the panel caches on disk contain rows from holdout_start onward. They
are dropped on load (see _dev_load), so no holdout row enters a panel or a plot.
The holdout is read only through its saved output (output/holdout/*.csv).
Options data (2025-10 to 2026-10) overlaps the holdout window; those tests were
not holdout tests, and the explainer says so.
"""
from __future__ import annotations

import base64
import html as html_lib
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.simplefilter("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ipf import config, instruments as I, targets
from ipf.data import loader
from ipf.data.panel import build_panel
from ipf.evaluation import splits
from ipf.features import build
from ipf.models import foundation as F

OUT = ROOT / "output" / "explainer"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUTPUT = config.output_dir()

HOLD = splits.holdout_start()
_orig_load = loader.load_panel


def _dev_load(panel: str, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Raw panel frames, rows before the holdout only."""
    return {k: v[v.index < HOLD] for k, v in _orig_load(panel, use_cache=use_cache).items()}


loader.load_panel = _dev_load          # build_panel() now sees dev rows only

P30 = build_panel("p30")
P10 = build_panel("p10")
RAW30 = _dev_load("p30")

# Colours: first four slots of the reference categorical palette
# (references/palette.md, light mode). Validator not run: no node on this machine.
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8a8a86"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e4", "grid.linewidth": 0.6,
    "axes.edgecolor": "#888", "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.dpi": 130, "savefig.dpi": 130,
})

N: dict = {}   # every number quoted in the explainer


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  wrote", name, flush=True)


def _roll_bars(P, comm="TTF") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(P.comms[comm].roll_bars, utc=True)).sort_values()


# ---------------------------------------------------------------- 1. context
def fig01_roll():
    raw = RAW30["TTF"]
    rb = _roll_bars(P30)
    R = rb[rb > pd.Timestamp("2025-11-01", tz="UTC")][1]
    r0 = P30.index.get_loc(R)
    rows = np.arange(r0 - 24, r0 + 25)
    t = P30.index[rows]
    g1 = raw["close"][1].reindex(P30.index).ffill().to_numpy()[rows]   # last traded close
    g2 = raw["close"][2].reindex(P30.index).ffill().to_numpy()[rows]
    f2 = P30.fixed("TTF", 2, rows, origin=np.full(len(rows), r0 - 1))   # M2 as held just before the roll
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    ax = axes[0]
    ax.plot(t, g1, color=PAL[0], label="slot 1 (generic M1)")
    ax.plot(t, g2, color=PAL[1], label="slot 2 (generic M2)")
    ax.axvline(R, color=GREY, ls=":", lw=1)
    ax.set_title("a) Generic slots: the roll is a jump")
    ax.set_ylabel("EUR/MWh")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    ax.plot(t, g1, color=PAL[0], label="generic slot 1")
    ax.plot(t, f2, color=PAL[1], ls="--", label="fixed contract: M2 at origin")
    ax.axvline(R, color=GREY, ls=":", lw=1)
    ax.set_title("b) Fixed contract: the same contract, followed")
    ax.legend(loc="upper left", fontsize=8)
    for a in axes:
        a.tick_params(axis="x", labelsize=7, rotation=30)
    save(fig, "fig01_roll_generic_vs_fixed.png")
    N["roll_example"] = {"bar": str(R), "generic_slot1_jump_EURMWh": float(g1[24] - g1[23]),
                         "slot1_minus_slot2_before": float(g1[23] - g2[23])}


def fig02_paths():
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    names = {"TTF": "TTF_M1", "HH": "HH_M1", "Brent": "Brent_M1"}
    for k, (c, nm) in enumerate(names.items()):
        rows, ser = F.continuous(P30, I.get(nm))
        s = pd.Series(ser * 100, index=P30.index[rows]).resample("1D").last().dropna()
        ax.plot(s.index, s.to_numpy(), color=PAL[k], label=nm)
        N[f"cum_logret_pct_{nm}"] = float(s.iloc[-1])
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("cumulative log return, %")
    ax.set_title("Front outrights on fixed contracts, daily (dev period)")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    save(fig, "fig02_front_paths.png")


def fig03_spread_roll():
    raw = RAW30["TTF"]
    sp = (raw["close"][1] - raw["close"][2]).dropna().resample("1D").last().dropna()
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.plot(sp.index, sp.to_numpy(), color=PAL[0], label="generic slot 1 minus slot 2 (daily last)")
    for b in _roll_bars(P30):
        ax.axvline(b, color=GREY, ls=":", lw=0.8)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylabel("EUR/MWh")
    ax.set_title("TTF M1-M2 on generic slots: each dotted line is a roll")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig03_spread_generic_rolls.png")
    N["n_rolls_TTF_dev"] = int(len(_roll_bars(P30)))


def fig04_volume():
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    shares = {}
    for k, c in enumerate(["TTF", "HH", "Brent"]):
        cm = P30.comms[c]
        hour = P30.index.tz_convert(cm.tz).hour
        s = pd.Series(cm.volume[:, 1]).groupby(np.asarray(hour)).sum()
        sh = (s / s.sum() * 100).reindex(range(24), fill_value=0.0)
        shares[c] = sh
        ax.plot(sh.index, sh.to_numpy(), marker="o", ms=3, color=PAL[k], label=c)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("local hour (own exchange time zone)")
    ax.set_ylabel("% of front volume")
    ax.set_title("Where the volume is: front-month volume by local hour")
    ax.legend(fontsize=8)
    save(fig, "fig04_volume_by_hour.png")
    N["ttf_share_16h_pct"] = float(shares["TTF"][16])
    N["ttf_share_07_1730_pct"] = float(shares["TTF"][[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]].sum())


def fig05_tod_vol():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    for k, nm in enumerate(["TTF_M1", "HH_M1", "Brent_M1"]):
        ins = I.get(nm)
        d = build.change(P10, ins, P10.bar_min)
        ok = ins.fresh(P10) & ins.in_core(P10) & np.isfinite(d)
        hour = np.asarray(P10.index.tz_convert(P10.comms[ins.legs[0][0]].tz).hour)
        s = pd.Series(d[ok] ** 2).groupby(hour[ok]).mean()
        prof = np.sqrt(s) / np.sqrt((d[ok] ** 2).mean())
        ax.plot(prof.index, prof.to_numpy(), marker="o", ms=3, color=PAL[k], label=nm)
        N[f"tod_vol_peak_hour_{nm}"] = int(prof.idxmax())
        N[f"tod_vol_peak_ratio_{nm}"] = float(prof.max())
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel("local hour")
    ax.set_ylabel("RMS 10-min change / daily RMS")
    ax.set_title("Intraday volatility profile (p10, dev period)")
    ax.legend(fontsize=8, ncol=3)
    save(fig, "fig05_intraday_vol_profile.png")


def acf_consec(P, ins, lags=(1, 2, 3, 4)):
    d = build.change(P, ins, P.bar_min)
    d = np.where(ins.fresh(P) & ins.in_core(P), d, np.nan)
    t = P.index
    out = {}
    for k in lags:
        x, y = d[:-k], d[k:]
        gap = (t[k:] - t[:-k]) == pd.Timedelta(minutes=k * P.bar_min)
        m = np.isfinite(x) & np.isfinite(y) & np.asarray(gap)
        out[k] = float(np.corrcoef(x[m], y[m])[0, 1])
    return out, d


def fig06_bounce():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1), gridspec_kw={"width_ratios": [1.1, 1]})
    names = ["TTF_M1M2", "TTF_M2M3", "HH_M1M2", "Brent_M1M2"]
    ax = axes[0]
    acf_tab = {}
    for k, nm in enumerate(names):
        a, _ = acf_consec(P10, I.get(nm))
        acf_tab[nm] = a
        ax.plot([1, 2, 3, 4], [a[l] for l in (1, 2, 3, 4)], marker="o", ms=4, color=PAL[k], label=nm)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvspan(0.6, 1.4, color=PAL[1], alpha=0.08)
    ax.axvspan(1.6, 2.4, color=PAL[0], alpha=0.08)
    ax.text(1, 0.07, "close label\n(lag 1)", ha="center", fontsize=7)
    ax.text(2, 0.07, "exec label\n(lag 2)", ha="center", fontsize=7)
    ax.set_ylim(-0.55, 0.12)
    ax.set_xlabel("lag in bars (10 min)")
    ax.set_ylabel("autocorrelation of 1-bar change")
    ax.set_title("a) Spread changes, p10")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    N["acf_p10"] = acf_tab
    # zoom: 80 consecutive valid bars of TTF M1-M2
    ins = I.get("TTF_M1M2")
    _, d = acf_consec(P10, ins, lags=(1,))
    t = P10.index
    start = np.flatnonzero((t >= pd.Timestamp("2026-06-01", tz="UTC")) & np.isfinite(d))[0]
    seg = slice(start, start + 80)
    ax = axes[1]
    ax.bar(np.arange(80), d[seg], color=PAL[0], width=0.8)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_title("b) TTF M1-M2 one-bar changes, 80 bars")
    ax.set_xlabel("bar")
    ax.set_ylabel("EUR/MWh")
    save(fig, "fig06_bounce_acf.png")
    # the same numbers on the 30-min panel
    N["acf_p30"] = {nm: acf_consec(P30, I.get(nm))[0] for nm in names}
    N["acf_p30_n_TTF_M1M2_bars"] = int(np.isfinite(acf_consec(P30, I.get("TTF_M1M2"))[1]).sum())


def fig07_features():
    ins = I.get("TTF_M1M2")
    X = build.build(P30, ins)
    m = targets.origin_mask(P30, ins)
    Xm = X[m]
    Xm = Xm.loc[:, Xm.notna().mean() > 0.5]
    C = Xm.corr(method="spearman")
    fam = lambda c: ("cross" if c.startswith("x_") else
                     "calendar" if c.startswith(("tod", "dow", "min_to", "since_", "to_", "days_")) else "own")
    N["features_TTF_M1M2"] = {"total_cols": int(X.shape[1]), "used_cols": int(Xm.shape[1]),
                              "families": pd.Series([fam(c) for c in Xm.columns]).value_counts().to_dict(),
                              "names": list(Xm.columns)}
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bo", [PAL[0], "#ffffff", PAL[1]])
    im = ax.imshow(C.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels(C.columns, rotation=90, fontsize=5)
    ax.set_yticks(range(len(C)))
    ax.set_yticklabels(C.index, fontsize=5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Spearman rank correlation")
    ax.set_title("Feature correlations, TTF M1-M2, p30 (dev origins)")
    save(fig, "fig07_feature_correlation.png")


def _models_box(ax, df, title):
    df = df[(df.label == "exec") & (df.model != "zero")]
    order = df.groupby("model").oos_r2.median().sort_values().index.tolist()
    data = [df[df.model == m].oos_r2.to_numpy() for m in order]
    ax.boxplot(data, vert=False, tick_labels=order, showfliers=False, widths=0.6,
               medianprops=dict(color=PAL[1]), boxprops=dict(color=PAL[0]),
               whiskerprops=dict(color=PAL[0]), capprops=dict(color=PAL[0]))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("OOS R² vs zero (exec label)")
    ax.tick_params(axis="y", labelsize=7)
    return {m: float(np.median(v)) for m, v in zip(order, data)}


def fig08_r2_models():
    s30 = pd.read_csv(OUTPUT / "summary_p30.csv")
    s10 = pd.read_csv(OUTPUT / "summary_p10.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharex=True)
    N["median_exec_r2_p30"] = _models_box(axes[0], s30, "a) p30 (18 instruments × 2 horizons)")
    N["median_exec_r2_p10"] = _models_box(axes[1], s10, "b) p10 (18 instruments × 3 horizons)")
    axes[0].set_xlim(-0.06, 0.03)
    save(fig, "fig08_r2_by_model.png")
    N["cells_p30_p10"] = [int(len(s30)), int(len(s10))]


def fig09_trials():
    T = pd.concat([pd.read_csv(f) for f in sorted((OUTPUT / "search" / "trials").glob("*.csv"))],
                  ignore_index=True)
    S = T[T.stage == "search"].copy()
    r2 = S.oos_r2.dropna()
    p = S.dm_p.dropna()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    ax = axes[0]
    ax.hist(r2.clip(-0.03, 0.03), bins=60, color=PAL[0])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"a) OOS R² of {len(r2):,} search cells (exec)")
    ax.set_xlabel("OOS R² vs zero (clipped to ±3%)")
    ax.set_ylabel("cells")
    ax = axes[1]
    ax.hist(p, bins=20, range=(0, 1), color=PAL[1])
    ax.axhline(len(p) / 20, color="black", ls="--", lw=0.8)
    ax.set_title("b) DM p-values (dashed: uniform)")
    ax.set_xlabel("DM p-value")
    ax.set_ylabel("cells")
    save(fig, "fig09_search_trials.png")
    N["trials"] = {
        "trial_files": int(len(list((OUTPUT / "search" / "trials").glob("*.csv")))),
        "search_rows": int(len(S)), "confirm_rows": int((T.stage == "confirm").sum()),
        "unique_specs": int(T.spec.nunique()), "exec_search_rows": int((S.label == "exec").sum()),
        "frac_r2_positive": float((r2 > 0).mean()), "median_r2": float(r2.median()),
        "dm_p_below_005": int((p < 0.05).sum()), "dm_p_n": int(len(p)),
        "dm_p_below_005_expected_at_5pct": float(0.05 * len(p)),
        "max_r2": float(r2.max()),
    }


def fig10_close_vs_exec():
    s30 = pd.read_csv(OUTPUT / "summary_p30.csv")
    s10 = pd.read_csv(OUTPUT / "summary_p10.csv")
    models = ["ar_own", "ou", "ridge", "lgbm", "ens", "timestral_209M", "chronos2"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.0), sharey="row")
    tab = {}
    for i, (s, pn) in enumerate([(s30, "p30"), (s10, "p10")]):
        for j, inst in enumerate(["TTF_M1M2", "TTF_M2M3"]):
            ax = axes[i, j]
            sub = s[(s.instrument == inst) & (s.h == 30)]
            x = np.arange(len(models))
            for k, lab in enumerate(["close", "exec"]):
                v = [float(sub[(sub.model == m) & (sub.label == lab)].oos_r2.iloc[0]) for m in models]
                tab[f"{pn}_{inst}_{lab}"] = dict(zip(models, v))
                ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=[PAL[1], PAL[0]][k], label=lab)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45, ha="right", fontsize=7)
            ax.set_title(f"{pn}, {inst}, 30 min")
            if i == 0 and j == 0:
                ax.set_ylabel("OOS R² vs zero")
            if i == 0 and j == 1:
                ax.legend(fontsize=8)
    save(fig, "fig10_close_vs_exec.png")
    N["close_vs_exec_p30_h30_TTF_M1M2"] = tab["p30_TTF_M1M2_close"]
    N["close_exec_table"] = tab


def fig11_events():
    E = pd.read_csv(OUTPUT / "events_study.csv")
    key = ["panel", "event", "instrument", "signal", "react", "w"]
    se = E[E.part == "search"].set_index(key)
    co = E[E.part == "confirm"].set_index(key)
    j = se.join(co, lsuffix="_s", rsuffix="_c", how="inner")
    sig = j.p_spearman_s < 0.05
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.1))
    ax = axes[0]
    ax.scatter(j.spearman_s[~sig], j.spearman_c[~sig], s=12, color=GREY, label="p ≥ 0.05 in search")
    ax.scatter(j.spearman_s[sig], j.spearman_c[sig], s=22, color=PAL[1], label="p < 0.05 in search")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Spearman, search folds")
    ax.set_ylabel("Spearman, confirmation folds")
    ax.set_title("a) 268 event tests")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    ax.hist(j.p_spearman_s, bins=20, range=(0, 1), color=PAL[0])
    ax.axhline(len(j) / 20, color="black", ls="--", lw=0.8)
    ax.set_title("b) search p-values (dashed: uniform)")
    ax.set_xlabel("p-value")
    ax.set_ylabel("tests")
    save(fig, "fig11_event_windows.png")
    agree = int((np.sign(j.spearman_s[sig]) == np.sign(j.spearman_c[sig])).sum())
    N["events"] = {"tests": int(len(j)), "p_lt_005_search": int(sig.sum()),
                   "p_lt_005_sign_agree_confirm": agree,
                   "expected_by_chance": float(0.05 * len(j))}


def fig12_vol_fit():
    V = pd.read_parquet(OUTPUT / "vol" / "vol_preds_p30_confirm.parquet")
    V = V[(V.h == 60)]
    one = V[V.instrument == "TTF_M1"].sort_index()
    daily = one[["y", "lgbm_pool", "tod"]].resample("1D").mean().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.plot(daily.index, daily.y, color="black", lw=1.2, label="realised log RV (daily mean)")
    ax.plot(daily.index, daily.lgbm_pool, color=PAL[0], label="pooled LightGBM")
    ax.plot(daily.index, daily.tod, color=PAL[1], label="time-of-day benchmark")
    ax.set_title("a) TTF M1, 60-min horizon (confirmation folds)")
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax = axes[1]
    samp = V.sample(min(6000, len(V)), random_state=7)
    ax.scatter(samp.lgbm_pool, samp.y, s=3, alpha=0.25, color=PAL[0], edgecolor="none")
    lo, hi = np.nanpercentile(V.y, [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
    r2 = 1 - np.sum((V.y - V.lgbm_pool) ** 2) / np.sum((V.y - V.y.mean()) ** 2)
    ax.set_title(f"b) all instruments, R² on log RV = {r2:.2f}")
    ax.set_xlabel("predicted log RV")
    ax.set_ylabel("realised log RV")
    save(fig, "fig12_vol_forecast_vs_realised.png")
    N["vol_example_daily_rows"] = int(len(daily))


def _vol_gain(path_list):
    out = {}
    for pn, path in path_list:
        v = pd.read_csv(path)
        t = v[v.bench == "tod"]
        out[pn] = t.groupby("model").r2_vs_bench.agg(
            median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
            pos=lambda x: (x > 0).mean(), n="size")
    return out


def fig13_vol_gain_models():
    files = [("p30", OUTPUT / "vol" / "vol_p30_confirm.csv"), ("p10", OUTPUT / "vol" / "vol_p10_confirm.csv")]
    g = _vol_gain(files)
    models = ["har", "lgbm", "lgbm_pool", "fm_timestral_28M", "fm_timestral_28M_cal",
              "fm_timestral_209M", "fm_timestral_209M_cal"]
    labels = ["HAR", "LightGBM (own)", "LightGBM (pooled)", "Timestral-28M zero-shot",
              "Timestral-28M calibrated", "Timestral-209M zero-shot", "Timestral-209M calibrated"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, (pn, _) in zip(axes, files):
        d = g[pn].loc[models]
        y = np.arange(len(models))[::-1]
        ax.errorbar(d["median"], y, xerr=[d["median"] - d.q25, d.q75 - d["median"]], fmt="o",
                    color=PAL[0], ms=4, lw=1)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{pn} (median; bar = interquartile range)")
        ax.set_xlabel("R² gain on log RV vs time-of-day benchmark")
    axes[0].set_yticks(np.arange(len(models))[::-1])
    axes[0].set_yticklabels(labels, fontsize=8)
    save(fig, "fig13_vol_gain_by_model.png")
    N["vol_confirm_gain_vs_tod"] = {pn: g[pn].loc[models].round(4).reset_index().to_dict("records") for pn, _ in files}


def fig14_holdout():
    v = pd.read_csv(OUTPUT / "holdout" / "V1_vol.csv")
    t = v[(v.bench == "tod") & (v.model == "lgbm_pool")]
    piv = t.groupby(["instrument", "panel"]).r2_vs_bench.median().unstack()
    piv = piv.sort_values("p10")
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    y = np.arange(len(piv))
    ax.scatter(piv["p30"], y, color=PAL[1], s=22, label="p30 (h = 60, 120, 240)", zorder=3)
    ax.scatter(piv["p10"], y, color=PAL[0], s=22, label="p10 (h = 30, 60, 120)", zorder=3)
    for yi, (a, b) in enumerate(zip(piv["p30"], piv["p10"])):
        ax.plot([a, b], [yi, yi], color=GREY, lw=0.6, zorder=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, fontsize=7)
    ax.set_xlabel("median R² gain vs time-of-day benchmark (holdout)")
    ax.set_title("Holdout (saved output): pooled LightGBM by instrument")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig14_holdout_by_instrument.png")
    N["holdout_pooled_lgbm_by_panel"] = (
        t.groupby("panel").r2_vs_bench.agg(median="median", n="size",
                                            pos=lambda x: (x > 0).mean()).round(4).reset_index().to_dict("records"))


def fig15_iv_vs_rv():
    f = pd.read_parquet(OUTPUT / "options" / "forecasts.parquet")
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.6), sharex=True)
    N["iv_minus_rv_volpts"] = {}
    for ax, (mk, col) in zip(axes, [("Brent", PAL[0]), ("HH", PAL[2]), ("TTF", PAL[1])]):
        g = f[f.market == mk].dropna(subset=["liv", "y"]).sort_values("date")
        iv, rv = np.exp(g.liv) * 100, np.exp(g.y) * 100
        ax.plot(g.date, iv, color=col, lw=1.2, label="implied vol (ATM straddle)")
        ax.plot(g.date, rv, color="black", lw=0.8, alpha=0.7, label="realised vol, next 5 days")
        ax.set_ylabel(f"{mk}, vol pts")
        N["iv_minus_rv_volpts"][mk] = float((iv - rv).mean())
    axes[0].legend(fontsize=7, loc="upper right", ncol=2)
    axes[-1].tick_params(axis="x", labelsize=7, rotation=30)
    axes[0].set_title("Implied vs subsequent realised vol (dates overlap the holdout window)")
    save(fig, "fig15_iv_vs_rv.png")


def fig16_straddle():
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.8), sharex=False)
    units = {"TTF": "EUR/MWh", "HH": "USD/MMBtu", "Brent": "USD/bbl"}
    N["straddle_check"] = {}
    for k, mk in enumerate(["TTF", "HH", "Brent"]):
        s = pd.read_parquet(OUTPUT / "options" / f"sim_{mk}_har_short_always.parquet")
        cum = s.set_index("date").net.cumsum()
        axes[k].plot(cum.index, cum.to_numpy(), color=PAL[k], lw=1.2)
        axes[k].axhline(0, color=GREY, lw=0.8)
        axes[k].set_title(f"{mk}: short straddle")
        axes[k].set_ylabel(f"cum. net P&L, {units[mk]}", fontsize=7)
        axes[k].tick_params(axis="x", labelsize=6, rotation=30)
        N["straddle_check"][mk] = {"sum_net": float(s.net.sum()),
                                   "sum_pnl_minus_cost": float((s.pnl - s.cost).sum())}
    w = pd.read_parquet(OUTPUT / "options" / "weekly_sim_har_short_always.parquet")
    cum = w.set_index("date").net.cumsum()
    axes[3].plot(cum.index, cum.to_numpy(), color=PAL[3], lw=1.2)
    axes[3].axhline(0, color=GREY, lw=0.8)
    axes[3].set_title("HH weekly straddle")
    axes[3].set_ylabel("cum. net P&L, USD/MMBtu", fontsize=7)
    axes[3].tick_params(axis="x", labelsize=6, rotation=30)
    N["straddle_check"]["weekly_sum_net"] = float(w.net.sum())
    save(fig, "fig16_straddle_cum_pnl.png")


def fig17_weekday():
    w = pd.read_parquet(OUTPUT / "options" / "weekly_sim_har_short_always.parquet")
    g = w.groupby("dow").pnl.agg(["mean", "std", "size"])
    g["se"] = g["std"] / np.sqrt(g["size"])
    g["t"] = g["mean"] / g["se"]
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    colors = [PAL[1] if i in (2, 3) else GREY for i in range(5)]
    ax.bar(days, g["mean"].to_numpy() * 1000, yerr=g["se"].to_numpy() * 1000, color=colors, capsize=3)
    for i, (m, t) in enumerate(zip(g["mean"], g["t"])):
        ax.text(i, m * 1000 + (g["se"].iloc[i] * 1000 + 0.5), f"t={t:.1f}", ha="center", fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("mean gross P&L of the short straddle, 1/1000 USD/MMBtu")
    ax.set_xlabel("entry weekday (position opened that day, closed next day)")
    ax.set_title("Weekly HH straddle by entry weekday (descriptive; five tests)")
    save(fig, "fig17_weekday_weekly.png")
    N["weekday"] = {d: {"mean": float(g.loc[i, "mean"]), "t": float(g.loc[i, "t"]), "n": int(g.loc[i, "size"])}
                    for i, d in enumerate(days)}


def fig18_folds():
    fs = splits.folds(P30.index, "p30", 60, 30)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for f in fs:
        tr = P30.index[f.train]
        te = P30.index[f.test]
        k = f.k
        ax.barh(k, (tr.max() - tr.min()) / pd.Timedelta(days=1), left=mdates(tr.min()), color=PAL[0], alpha=0.35, height=0.6)
        ax.barh(k, (te.max() - te.min()) / pd.Timedelta(days=1), left=mdates(te.min()), color=PAL[1], height=0.6)
    hold0 = mdates(HOLD)
    ax.axvspan(hold0, mdates(P30.index.max() + pd.Timedelta(days=1)), color=GREY, alpha=0.15)
    ax.text(hold0 + 2, len(fs) - 0.4, "holdout (locked)", fontsize=7)
    ax.set_yticks(range(len(fs)))
    ax.set_yticklabels([f"fold {f.k}" for f in fs], fontsize=7)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.set_title("p30 walk-forward (h = 60 min): blue = training window, orange = test month")
    save(fig, "fig18_walk_forward.png")
    N["p30_folds"] = [{"k": f.k, "test_start": str(f.test_start.date()), "n_train": int(f.train.sum()),
                       "n_test": int(f.test.sum())} for f in fs]


def mdates(t):
    import matplotlib.dates as md
    return md.date2num(pd.Timestamp(t).tz_convert("UTC").tz_localize(None))


def fig19_fm_calibration():
    models = ["chronos2", "timestral_209M"]
    rows = []
    for m in models:
        c90, c50, n = [], [], 0
        for ins in I.all_instruments():
            if not F.cache_path("p30", m, ins.name).exists():
                continue
            t, q = F.load_cache("p30", m, ins.name)
            y = targets.target(P30, ins, 60, "close")
            idx = P30.index.get_indexer(t)
            ok = idx >= 0
            yy = y[idx[ok]]
            qq = q[ok][:, 1, :]                       # h = 60 min is step index 1 (bar 30 min)
            m90 = np.isfinite(yy)
            inside90 = (yy >= qq[:, F.QL.index(0.05)]) & (yy <= qq[:, F.QL.index(0.95)])
            inside50 = (yy >= qq[:, F.QL.index(0.25)]) & (yy <= qq[:, F.QL.index(0.75)])
            c90.append(inside90[m90].mean())
            c50.append(inside50[m90].mean())
            n += 1
        rows.append({"model": m, "instruments": n, "cov90": float(np.mean(c90)), "cov50": float(np.mean(c50))})
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    x = np.arange(len(rows))
    ax.bar(x - 0.18, [r["cov90"] for r in rows], width=0.34, color=PAL[0], label="nominal 90% band")
    ax.bar(x + 0.18, [r["cov50"] for r in rows], width=0.34, color=PAL[1], label="nominal 50% band")
    ax.axhline(0.9, color=PAL[0], ls="--", lw=0.8)
    ax.axhline(0.5, color=PAL[1], ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r["model"] for r in rows])
    ax.set_ylim(0, 1)
    ax.set_ylabel("realised coverage (mean over instruments)")
    ax.set_title("Zero-shot quantile bands, p30, 60-min close label")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig19_fm_calibration.png")
    N["fm_coverage"] = rows


def write_numbers():
    with open(OUT / "numbers.json", "w", encoding="utf-8") as fh:
        json.dump(N, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("  wrote numbers.json", flush=True)


# ---------------------------------------------------------------- HTML
def build_html():
    md_path = OUT / "explainer.md"
    if not md_path.exists():
        print("  no explainer.md yet; skipping HTML", flush=True)
        return
    from markdown_it import MarkdownIt

    text = md_path.read_text(encoding="utf-8")
    maths: list[str] = []

    def stash(m):
        maths.append(m.group(0))
        return f"MATHTOKEN{len(maths) - 1}X"

    text = re.sub(r"\$\$(.+?)\$\$", stash, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$([^\n$]+?)\$", stash, text)
    body = MarkdownIt("commonmark").enable("table").render(text)
    body = re.sub(r"MATHTOKEN(\d+)X", lambda m: html_lib.escape(maths[int(m.group(1))], quote=False), body)

    def embed(m):
        p = OUT / m.group(1)
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="(figures/[^"]+)"', embed, body)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IntradayPrice forecaster: explainer</title>
<script>window.MathJax = {{tex: {{inlineMath: [['$', '$'], ['\\\\(', '\\\\)']]}}}};</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-mml-chtml.js"></script>
<style>
:root {{ color-scheme: light; --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark; --surface-1:#1a1a19; --text-primary:#f0efec; --text-secondary:#c3c2b7; }} }}
body {{ background: var(--surface-1); color: var(--text-primary); font: 15px/1.55 system-ui, sans-serif; max-width: 880px; margin: 0 auto; padding: 16px; }}
h1, h2, h3 {{ line-height: 1.25; }}
img {{ max-width: 100%; height: auto; display: block; margin: 12px auto; }}
table {{ border-collapse: collapse; margin: 12px 0; font-size: 13px; width: 100%; }}
th, td {{ border-bottom: 1px solid #ccc; padding: 4px 6px; text-align: left; vertical-align: top; }}
code {{ font-size: 13px; }}
pre {{ background: rgba(127,127,127,.12); padding: 10px; overflow-x: auto; font-size: 12px; }}
blockquote {{ color: var(--text-secondary); border-left: 3px solid #bbb; margin: 8px 0; padding-left: 10px; }}
@page {{ size: A4; margin: 18mm 16mm; }}
@media print {{ body {{ max-width: none; padding: 0; font-size: 11pt; }} img, pre {{ page-break-inside: avoid; }} tr {{ page-break-inside: avoid; }} h2, h3 {{ page-break-after: avoid; }} }}
</style></head>
<body>
{body}
</body></html>
"""
    (OUT / "explainer.html").write_text(page, encoding="utf-8")
    print("  wrote explainer.html", flush=True)


def main():
    steps = [fig01_roll, fig02_paths, fig03_spread_roll, fig04_volume, fig05_tod_vol, fig06_bounce,
             fig07_features, fig08_r2_models, fig09_trials, fig10_close_vs_exec, fig11_events,
             fig12_vol_fit, fig13_vol_gain_models, fig14_holdout, fig15_iv_vs_rv, fig16_straddle,
             fig17_weekday, fig18_folds, fig19_fm_calibration]
    for fn in steps:
        print(fn.__name__, flush=True)
        fn()
    write_numbers()
    build_html()


if __name__ == "__main__":
    main()
