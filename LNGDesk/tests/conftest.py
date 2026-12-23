import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../BGN_LNG
for path in (REPO_ROOT, REPO_ROOT.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
