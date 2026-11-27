"""Cache zero-shot forecasts of every foundation model on both panels (dev origins only)."""
import sys, time, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipf import config, instruments as I
from ipf.data.panel import build_panel
from ipf.models import foundation as F

MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else [
    "timestral_209M", "timestral_123M", "timestral_28M", "timestral_5M", "timestral_209M_cov",
    "chronos2", "chronos2_cov"]
CONTEXT = int(sys.argv[2]) if len(sys.argv) > 2 else 512
names = [i.name for i in I.all_instruments()]
for model in MODELS:
    mdl = F.load_model(model, CONTEXT)
    for panel in ("p30", "p10"):
        P = build_panel(panel)
        H = (P.bar_min + max(config.experiment_cfg()["panels"][panel]["horizons_min"])) // P.bar_min
        t0 = time.time()
        F.run_cache(P, model, mdl, names, CONTEXT, H)
        print(f"{model} {panel} done in {time.time()-t0:.0f}s", flush=True)
    del mdl
