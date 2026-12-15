"""Probe freight candidate tickers: name, first/last date and count from 2010 (one request at a time)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import pandas as pd
from scout_lib import summary_row, history
import scout_lib

CANDIDATES = [
    ("fr_tce_td3c", "BTCETD3C Index", "role=target"),
    ("fr_tce_td22", "BTCETD22 Index", ""),
    ("fr_tce_td20", "BTCETD20 Index", ""),
    ("fr_tce_td25", "BTCETD25 Index", ""),
    ("fr_tce_td7", "BTCETD7 Index", ""),
    ("fr_tce_vlcc", "BTCEVLCC Index", ""),
    ("fr_tce_suez", "BTCESUEZ Index", ""),
    ("fr_tce_afra", "BTCEAFRA Index", ""),
    ("fr_ws_td3c", "BAIXTD3C Index", ""),
    ("fr_ws_td20", "BAIXTD20 Index", ""),
    ("fr_ws_td25", "BAIXTD25 Index", ""),
    ("fr_ws_td22", "BAIXTD22 Index", ""),
    ("fr_ws_td7", "BAIXTD7 Index", ""),
    ("fr_bdti", "BIDY Index", ""),
    ("fr_bcti", "BITY Index", ""),
    ("fr_td3c_usd_spot_bbg", "DD3CM1 Index", ""),
]
if __name__ == "__main__":
    rows = []
    for key, tkr, note in CANDIDATES:
        r, s = summary_row(key, tkr, "PX_LAST", "driver", "freight", "varies", "daily", note)
        rows.append({k: r[k] for k in ("key", "ticker", "description", "first_date", "last_date", "n_obs", "entitled", "last_px_bdp")})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))
