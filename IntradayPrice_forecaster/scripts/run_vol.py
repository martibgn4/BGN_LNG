"""Volatility study on all instruments, both panels; development folds (search + confirm separately)."""
import sys, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from ipf import config, vol

fm = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("timestral_209M", "timestral_28M", "chronos2")
out = config.output_dir() / "vol"
out.mkdir(exist_ok=True)
for pn in ("p30", "p10"):
    for stage in ("search", "confirm"):
        s, p = vol.run(pn, stage=stage, fm_models=fm)
        s["stage"] = stage
        s.to_csv(out / f"vol_{pn}_{stage}.csv", index=False)
        p.to_parquet(out / f"vol_preds_{pn}_{stage}.parquet")
        print(pn, stage, len(s), flush=True)
