"""Technical-indicator rules x cold/normal/hot regimes (D-019). Dev data only; the holdout is not read.

    .\\.venv\\Scripts\\python.exe scripts\\rules_run.py          # simulate all rules, then score
    .\\.venv\\Scripts\\python.exe scripts\\rules_run.py score    # rescore saved trades

Writes output/rules/: trades.parquet, regimes.parquet, cells.csv (every cell, search
and confirm), survivors.csv, and prints the summary.
"""
import sys, time, warnings
warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy import stats

from ipf import config, instruments as I, rules as R
from ipf.evaluation import splits

OUT = config.output_dir() / "rules"
KEY = ["panel", "instrument", "rule", "prm", "exit"]
GATE_S = dict(n=30, t=2.0, days=20)      # search
GATE_C = dict(n=10, t=1.645, days=10)    # confirmation (days: D-020, after one-day cells gave t of 77)


def periods(pn: str):
    from ipf.search import panel
    P = panel(pn)
    s0 = splits.folds(P.index, pn, 60, P.bar_min)[0].test_start
    se = pd.Timestamp(config.experiment_cfg()["search_end"][pn], tz="UTC")
    return s0, se, splits.holdout_start()


def job(args):
    pn, name = args
    from ipf.search import panel
    P = panel(pn)
    ins = I.get(name)
    s0, se, h0 = periods(pn)
    ob = R.observations(P, ins)
    ob = ob[P.index[ob.row.to_numpy()] < h0].reset_index(drop=True)     # nothing from the holdout
    lc, cost = R.session_last_core(P, ins), R.cost_per_trade(P, ins)
    parts = []
    for rule, grid in R.GRID.items():
        if rule == "vwap" and ins.kind != "outright":
            continue
        for prm in grid:
            ev = R.events(P, ins, ob, rule, prm)
            for ex in R.EXITS:
                t = R.simulate(P, ins, ob, ev, ex, lc, cost)
                t["rule"], t["prm"], t["exit"] = rule, str(prm), ex
                parts.append(t)
    bh = R.buy_hold(P, ins, ob, lc, cost)
    bh["rule"], bh["prm"], bh["exit"] = "buy_hold", "()", "session"
    parts.append(bh)
    tr = pd.concat(parts, ignore_index=True)
    tr["panel"], tr["instrument"] = pn, name
    tr["t_fill"] = P.index[tr.fill.to_numpy().astype(int)]
    tr = tr[tr.t_fill < h0]
    tr["period"] = np.where(tr.t_fill < s0, "warmup", np.where(tr.t_fill < se, "search", "confirm"))
    days = pd.DataFrame({"td": ob.td.unique()})
    tdt = pd.to_datetime(pd.Series(days.td.astype(str)), utc=True)
    days["period"] = np.where(tdt < s0.normalize(), "warmup", np.where(tdt < se, "search", "confirm"))
    days["panel"], days["instrument"] = pn, name
    return tr.drop(columns=["fill", "exit_"], errors="ignore"), days


def regime_table() -> pd.DataFrame:
    from ipf.search import panel
    P = panel("p30")
    rows = []
    for ins in I.all_instruments():
        g = R.regimes(R.daily_stats(P, ins))
        g["instrument"] = ins.name
        rows.append(g.rename_axis("td").reset_index())
    return pd.concat(rows, ignore_index=True)


def score(tr: pd.DataFrame, days: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    tr = tr[tr.period.isin(["search", "confirm"])]
    days = days[days.period.isin(["search", "confirm"])]
    days = days.merge(reg[["td", "instrument", "vol_regime", "trend_regime"]], on=["td", "instrument"], how="left")
    daily = tr.groupby(KEY + ["td"]).agg(net=("net", "sum"), n=("net", "size"), gross=("gross", "sum"),
                                         wins=("net", lambda x: (x > 0).sum())).reset_index()
    keys = tr[KEY].drop_duplicates()
    full = keys.merge(days, on=["panel", "instrument"]).merge(daily, on=KEY + ["td"], how="left")
    full[["net", "n", "gross", "wins"]] = full[["net", "n", "gross", "wins"]].fillna(0.0)
    out = []
    for rtype, col in (("all", None), ("vol", "vol_regime"), ("trend", "trend_regime")):
        f = full.assign(regime="all") if col is None else full[full[col].notna()].assign(regime=full[col])
        g = f.groupby(KEY + ["period", "regime"])
        a = g.agg(days=("net", "size"), n=("n", "sum"), net_sum=("net", "sum"), gross_sum=("gross", "sum"),
                  wins=("wins", "sum"), d_mean=("net", "mean"), d_sd=("net", "std"),
                  g_mean=("gross", "mean"), g_sd=("gross", "std")).reset_index()
        a["regime_type"] = rtype
        out.append(a)
    c = pd.concat(out, ignore_index=True)
    c["net_per_trade"] = c.net_sum / c.n.replace(0, np.nan)
    c["gross_per_trade"] = c.gross_sum / c.n.replace(0, np.nan)
    c["hit"] = c.wins / c.n.replace(0, np.nan)
    c["t"] = c.d_mean / c.d_sd.replace(0, np.nan) * np.sqrt(c.days)
    c["t_gross"] = c.g_mean / c.g_sd.replace(0, np.nan) * np.sqrt(c.days)
    c["sharpe"] = c.d_mean / c.d_sd.replace(0, np.nan) * np.sqrt(252)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) < 2 or sys.argv[1] != "score":
        t0 = time.time()
        jobs = [(pn, i.name) for pn in ("p30", "p10") for i in I.all_instruments()]
        with ProcessPoolExecutor(6) as ex:
            res = list(ex.map(job, jobs))
        pd.concat([r[0] for r in res], ignore_index=True).to_parquet(OUT / "trades.parquet")
        pd.concat([r[1] for r in res], ignore_index=True).to_parquet(OUT / "days.parquet")
        regime_table().to_parquet(OUT / "regimes.parquet")
        print(f"simulated in {time.time() - t0:.0f}s")
    tr = pd.read_parquet(OUT / "trades.parquet")
    days = pd.read_parquet(OUT / "days.parquet")
    reg = pd.read_parquet(OUT / "regimes.parquet")
    c = score(tr, days, reg)
    c.to_csv(OUT / "cells.csv", index=False)
    report(c)


def report(c: pd.DataFrame):
    pd.set_option("display.width", 250)
    rc = c[c.rule != "buy_hold"]
    s = rc[rc.period == "search"]
    k = s.set_index(KEY + ["regime_type", "regime"])
    conf = rc[rc.period == "confirm"].set_index(KEY + ["regime_type", "regime"])
    print("\n== Cells scored (search):", len(s), " by regime type:", s.regime_type.value_counts().to_dict())
    pc = 1 - stats.norm.cdf(GATE_S["t"])
    for rt in ("all", "vol", "trend"):
        ss = s[s.regime_type == rt]
        elig = ss[(ss.n >= GATE_S["n"]) & (ss.days >= GATE_S["days"])]
        p = elig[(elig.net_per_trade > 0) & (elig.t >= GATE_S["t"])]
        print(f"  {rt:5s}: eligible (n>=30) {len(elig)}, pass {len(p)}, expected by chance {pc * len(elig):.0f};"
              f" mean net/trade < 0 in {np.mean(elig.net_per_trade < 0):.0%} of cells;"
              f" t<=-2 in {(elig.t <= -GATE_S['t']).sum()};"
              f" GROSS t>=2 in {(elig.t_gross >= 2).sum()} ({np.mean(elig.t_gross >= 2):.1%}), t<=-2 in {(elig.t_gross <= -2).sum()} ({np.mean(elig.t_gross <= -2):.1%})")
    surv = s[(s.n >= GATE_S["n"]) & (s.days >= GATE_S["days"]) & (s.net_per_trade > 0) & (s.t >= GATE_S["t"])].set_index(KEY + ["regime_type", "regime"])
    cf = conf.reindex(surv.index)
    surv = surv.join(cf[["days", "n", "net_per_trade", "hit", "t", "sharpe"]], rsuffix="_conf")
    surv["pass_conf"] = (surv.n_conf >= GATE_C["n"]) & (surv.days_conf >= GATE_C["days"]) & (surv.net_per_trade_conf > 0) & (surv.t_conf >= GATE_C["t"])
    surv.reset_index().to_csv(OUT / "survivors.csv", index=False)
    print(f"\n== Search survivors {len(surv)}; confirmed {int(surv.pass_conf.sum())}, expected by chance "
          f"{0.05 * len(surv):.1f}; same sign in confirm {np.mean(surv.net_per_trade_conf > 0):.0%} (of those with trades)")
    cols = ["days", "n", "net_per_trade", "hit", "t", "sharpe", "n_conf", "net_per_trade_conf", "days_conf", "t_conf", "pass_conf"]
    print(surv.sort_values("t", ascending=False)[cols].head(40).round(5).to_string())
    print("\n== Survivors by rule and regime type")
    print(surv.reset_index().groupby(["regime_type", "rule"]).agg(n=("t", "size"), conf=("pass_conf", "sum")).unstack(0).fillna(0).astype(int).to_string())
    # Overall picture per rule: median net per trade across instruments (search, all regimes, exit opp/h30/h60)
    a = s[(s.regime_type == "all")]
    print("\n== Per rule (search, all days): share of cells with net>0, median net t, median gross t, total trades")
    print(a.groupby("rule").agg(cells=("t", "size"), frac_pos=("net_per_trade", lambda x: (x > 0).mean()),
                                med_t=("t", "median"), med_t_gross=("t_gross", "median"),
                                trades=("n", "sum")).round(3).to_string())
    print("\n== Per rule x vol regime (search): mean net t and mean GROSS t across cells (days >= 20)")
    v = s[(s.regime_type == "vol") & (s.days >= GATE_S["days"])]
    print(v.pivot_table(index="rule", columns="regime", values=["t", "t_gross"], aggfunc="mean").round(2).to_string())
    w = s[(s.regime_type == "trend") & (s.days >= GATE_S["days"])]
    print("\n== Per rule x trend regime (search): mean net t and mean GROSS t")
    print(w.pivot_table(index="rule", columns="regime", values=["t", "t_gross"], aggfunc="mean").round(2).to_string())
    bh = c[(c.rule == "buy_hold") & (c.regime_type == "all")]
    print("\n== Buy-and-hold intraday baseline (all days): t by period")
    print(bh.pivot_table(index=["panel", "instrument"], columns="period", values="t").round(2).to_string())


if __name__ == "__main__":
    main()
