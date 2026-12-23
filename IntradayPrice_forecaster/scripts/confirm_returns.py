"""Score the frozen return candidates (D-010) once on the confirmation folds."""
import sys, json, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from ipf import search

if __name__ == "__main__":
    t = search.trials()
    frozen = ["B_ridge10000_base_kind", "B_lgbm_slow_base_kind_roll60", "B_ridge100000_base_solo"]
    rows = []
    for name in frozen:
        spec = json.loads(t[t.spec == name].spec_json.iloc[0])
        for pn in ("p30", "p10"):
            r = search.run_spec(pn, spec, labels=("close", "exec"), stage="confirm", save_preds=True)
            rows.append(r)
    out = pd.concat(rows)
    out.to_csv("output/search/confirm_returns.csv", index=False)
    pd.set_option("display.width", 250)
    ex = out[out.label == "exec"]
    print(ex.groupby(["panel", "spec"]).agg(mean_r2=("oos_r2", "mean"), frac_pos=("oos_r2", lambda x: (x > 0).mean()),
                                            top_net=("top_net_sd", "mean")).round(4).to_string())
    tb = ex[ex.instrument == "TTF_Brent_M1"][["panel", "spec", "h", "n_days", "oos_r2", "dm_p", "ic", "top_n", "top_gross_sd", "top_net_sd", "top_hit", "top_t"]]
    print(tb.round(3).to_string(index=False))
