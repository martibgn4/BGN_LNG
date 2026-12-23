"""Fine-tune foundation models per fold on both panels; caches go to output/fm_cache/<panel>/<model>."""
import sys, time, warnings
warnings.simplefilter("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ipf.data.panel import build_panel
from ipf.models import finetune as FT

JOBS = [  # (model, steps, batch)
    ("timestral_28M_ft", 600, 128),
    ("timestral_28M_ftk", 600, 128),
    ("chronos2_ft", 600, 128),
    ("timestral_209M_ftk", 400, 64),
]
only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
for model, steps, batch in JOBS:
    if only and model not in only:
        continue
    for pn in ("p30", "p10"):
        t0 = time.time()
        print(f"== {model} {pn}", flush=True)
        FT.run(pn, model, build_panel(pn), steps=steps, batch=batch)
        print(f"{model} {pn} done in {time.time() - t0:.0f}s", flush=True)
