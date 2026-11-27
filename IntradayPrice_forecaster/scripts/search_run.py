"""Run a stage of the search: python scripts/search_run.py <stage> [panels]

Stages are defined below. Every spec is scored on the `exec` label on search folds only;
results append to output/search/trials.csv.
"""
import sys, time, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipf import search

ALL = ["base", "curve", "xresid", "flow", "back", "levels", "dist", "closed", "event"]
FAMS = ["curve", "xresid", "flow", "back", "levels", "dist", "closed", "event"]


def stage_a():
    specs = []
    for pool in (None, "kind"):
        tag = "pool" if pool else "solo"
        specs.append(dict(name=f"A_{tag}_base", features=["base"], model="lgbm", pool=pool))
        for f in FAMS:
            specs.append(dict(name=f"A_{tag}_base+{f}", features=["base", f], model="lgbm", pool=pool))
        specs.append(dict(name=f"A_{tag}_all", features=ALL, model="lgbm", pool=pool))
    return specs


def stage_b():
    """Heavier regularisation, other learners, rolling windows, pooling scope."""
    specs = []
    feats = {"base": ["base"], "all": ALL}
    for fn, fs in feats.items():
        for a in (1e3, 1e4, 1e5):
            for pool in (None, "kind", "all"):
                specs.append(dict(name=f"B_ridge{int(a)}_{fn}_{pool or 'solo'}", features=fs,
                                  model="ridge_a", params={"alpha": a}, pool=pool))
        for pool in ("kind", "all"):
            specs.append(dict(name=f"B_lgbm_slow_{fn}_{pool}", features=fs, model="lgbm", pool=pool,
                              params=dict(num_leaves=4, min_data_in_leaf=1000, learning_rate=0.01,
                                          feature_fraction=0.5, lambda_l2=100.0, max_rounds=400)))
            specs.append(dict(name=f"B_lgbm_l2_{fn}_{pool}", features=fs, model="lgbm", pool=pool,
                              params=dict(objective="l2", num_leaves=7, min_data_in_leaf=500,
                                          learning_rate=0.02, lambda_l2=50.0)))
            specs.append(dict(name=f"B_xtrees_{fn}_{pool}", features=fs, model="xtrees", pool=pool,
                              params=dict(n_estimators=200, min_samples_leaf=1000, max_features=0.3)))
        specs.append(dict(name=f"B_lgbm_slow_{fn}_kind_roll60", features=fs, model="lgbm", pool="kind",
                          window=60, params=dict(num_leaves=4, min_data_in_leaf=1000, learning_rate=0.01,
                                                 feature_fraction=0.5, lambda_l2=100.0, max_rounds=400)))
    return specs


def stage_c():
    """Foundation-model stacking: base/all features plus fm forecasts (needs the fm cache)."""
    specs = []
    for fm in ("fm",):
        for fn, fs in {"base+fm": ["base", fm], "all+fm": ALL + [fm]}.items():
            for pool in ("kind", "all"):
                specs.append(dict(name=f"C_ridge1e4_{fn}_{pool}", features=fs, model="ridge_a",
                                  params={"alpha": 1e4}, pool=pool))
                specs.append(dict(name=f"C_lgbm_slow_{fn}_{pool}", features=fs, model="lgbm", pool=pool,
                                  params=dict(num_leaves=4, min_data_in_leaf=1000, learning_rate=0.01,
                                              feature_fraction=0.5, lambda_l2=100.0, max_rounds=400)))
    return specs


STAGES = {"A": stage_a, "B": stage_b, "C": stage_c}

if __name__ == "__main__":
    stage = sys.argv[1]
    panels = sys.argv[2].split(",") if len(sys.argv) > 2 else ["p30", "p10"]
    specs = STAGES[stage]()
    for pn in panels:
        for spec in specs:
            t0 = time.time()
            r = search.run_spec(pn, spec, workers=6)
            print(f"{pn} {spec['name']}: cells {len(r)} mean_r2 {r.oos_r2.mean():.4f} "
                  f"frac_pos {(r.oos_r2 > 0).mean():.2f} n_sig {(r.dm_p < 0.05).sum()} "
                  f"({time.time() - t0:.0f}s)", flush=True)
