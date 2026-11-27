"""Copy a calibration and replace its forwards with a long-term annual view from a given year.

    python apply_lt_curves.py --market config/market_india.yaml --calib 2026-10-14 \
        --curves config/platts_lt_curves.csv --from-year 2031 --shape-year 2028
    python price.py --market config/market_india.yaml --trades config/trades_india_2028_2037.yaml \
        --calib 2026-10-14_platts

Writes <calib>_platts next to the source. Vols, correlations and the vol profile
are kept as they are; only `fwd` changes, and every changed row is flagged
`FWD LT ...` in `note`.

* Gas hubs (anything but Brent): month m = annual(year m) x seasonal ratio, the
  ratio being the shape year's forward for that calendar month over the shape
  year's average. Converted to native units with the row's FX and `mult`.
* Brent: flat at the annual level, entered through the termsheet average. With
  `contract_month_offset: 0` the Brent row for delivery m stands for the mean
  of BRICE over m-3..m-1 (BRICE(k) = front month in k = contract k+2), so
      Brent_m = mean over k in m-3..m-1 of (annual(year k) if k >= from-year
                                             else the calibrated contract k+2).
  The view therefore phases in over the first quarter of from-year.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from DeliveryOptionModel.src.deliveryoption import snapshot  # noqa: E402


def read_curves(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#").set_index("year")


def gas_forward(annual: float, shape: pd.Series, month: pd.Period) -> float:
    """annual x (shape year's month / shape year's average), USD/MMBtu."""
    return float(annual * shape[month.month] / shape.mean())


def brent_forward(m: pd.Period, annual: pd.Series, calibrated: dict[str, float], from_year: int) -> float:
    """Termsheet ICE Brent for delivery m: mean of BRICE over m-3..m-1."""
    px = []
    for k in (m - 3, m - 2, m - 1):
        if k.year >= from_year:
            px.append(float(annual[k.year]))
        else:
            px.append(calibrated[str(k + 2)])           # BRICE(k) = contract k+2
    return float(np.mean(px))


def apply(contracts: pd.DataFrame, hub_specs: dict, curves: pd.DataFrame,
          from_year: int, shape_year: int, label: str) -> pd.DataFrame:
    out = contracts.copy()
    out["month_p"] = out["month"].map(lambda s: pd.Period(s, "M"))
    for hub, spec in hub_specs.items():
        if hub not in curves.columns:
            continue
        rows = out[out["hub"] == hub]
        if hub == "Brent":
            if int(spec.get("contract_month_offset", 0)) != 0:
                raise ValueError("Brent LT override assumes contract_month_offset 0 (termsheet average)")
            calibrated = dict(zip(rows["month"], rows["fwd"].astype(float)))
        else:
            usd = rows["fwd"].astype(float) * rows["fx"].fillna(1.0).astype(float) * spec["mult"]
            in_shape = rows["month_p"].map(lambda p: p.year == shape_year)
            shape = pd.Series(usd[in_shape].to_numpy(), index=rows.loc[in_shape, "month_p"].map(lambda p: p.month))
            if len(shape) != 12:
                raise ValueError(f"{hub}: need all 12 months of {shape_year} for the shape, got {len(shape)}")
        for i, r in rows.iterrows():
            m = r["month_p"]
            if hub == "Brent":
                if all(k.year < from_year for k in (m - 3, m - 2, m - 1)):
                    continue                                    # no LT month in m-3..m-1
                new = brent_forward(m, curves["Brent"], calibrated, from_year)
                out.at[i, "note"] = f"FWD {label} flat (mean BRICE m-3..m-1); " + str(r["note"] or "")
            else:
                if m.year < from_year:
                    continue
                usd_fwd = gas_forward(float(curves.at[m.year, hub]), shape, m)
                fx = float(r["fx"]) if pd.notna(r.get("fx")) else 1.0
                new = usd_fwd / (fx * spec["mult"])
                out.at[i, "note"] = f"FWD {label} x {shape_year} shape; " + str(r["note"] or "")
            out.at[i, "fwd"] = new
    return out.drop(columns="month_p")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", default=str(ROOT / "config" / "market_india.yaml"))
    ap.add_argument("--calib", default="latest")
    ap.add_argument("--curves", default=str(ROOT / "config" / "platts_lt_curves.csv"))
    ap.add_argument("--from-year", type=int, default=2031)
    ap.add_argument("--shape-year", type=int, default=2028)
    ap.add_argument("--label", default="Platts LT")
    ap.add_argument("--suffix", default="_platts")
    args = ap.parse_args(argv)

    market = yaml.safe_load(Path(args.market).read_text())
    out_dir = Path(market["calibration"]["output_dir"])
    root = out_dir if out_dir.is_absolute() else ROOT / out_dir
    src = snapshot.resolve(root, args.calib)
    dst = src.with_name(src.name + args.suffix)
    if dst.exists():
        raise FileExistsError(f"{dst} exists - delete it or pass another --suffix")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("history", "diagnostics"))
    contracts = pd.read_csv(src / "contracts.csv")
    new = apply(contracts, market["hubs"], read_curves(Path(args.curves)),
                args.from_year, args.shape_year, args.label)
    new.to_csv(dst / "contracts.csv", index=False)
    changed = (new["fwd"] != contracts["fwd"])
    print(f"{changed.sum()} forwards replaced from {args.from_year} ({args.label}) -> {dst}")
    print(new.loc[changed].groupby("hub")["month"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
