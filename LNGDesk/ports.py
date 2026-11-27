"""The desk's port database: sailing distances and port costs, kept as they are provided.

Two append-only CSV files under ``LNGDesk/database/``:

* ``port_distances.csv`` -- one row per (from, to, via) distance as given to us
* ``port_costs.csv``     -- one row per (port, cost item) as given to us

Nothing is ever overwritten. A new figure for the same route or port is a new row with
a later ``valid_from``; lookups return the most recent row, and the older rows stay as
history (who said what, when). Git history covers the rest.

Distances are symmetric: Sabine Pass -> Gate answers Gate -> Sabine Pass unless a
reverse row exists. Port names match case- and whitespace-insensitively.

Command line (run from the BGN_LNG folder):

    python -m LNGDesk.ports list
    python -m LNGDesk.ports distance "Sabine Pass" Gate
    python -m LNGDesk.ports cost Gate
    python -m LNGDesk.ports add-distance "Sabine Pass" "Dunkirk" 4890 --source "Marti (desk), 23-Nov-26"
    python -m LNGDesk.ports add-cost Dunkirk "port charges per cargo" 0.55 --unit MUSD --source "..."
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

import pandas as pd

DATABASE_DIR = Path(__file__).resolve().parent / "database"
DISTANCES_PATH = DATABASE_DIR / "port_distances.csv"
COSTS_PATH = DATABASE_DIR / "port_costs.csv"

DISTANCE_COLUMNS = ["from_port", "to_port", "via", "distance_nm", "valid_from", "source", "notes"]
COST_COLUMNS = ["port", "cost_item", "amount", "unit", "valid_from", "source", "notes"]

DEFAULT_COST_ITEM = "port charges per cargo"


def _norm(name: object) -> str:
    return " ".join(str(name).split()).casefold()


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return frame[columns]


def load_distances(path: Path = DISTANCES_PATH) -> pd.DataFrame:
    frame = _read(path, DISTANCE_COLUMNS)
    frame["distance_nm"] = pd.to_numeric(frame["distance_nm"])
    return frame


def load_costs(path: Path = COSTS_PATH) -> pd.DataFrame:
    frame = _read(path, COST_COLUMNS)
    frame["amount"] = pd.to_numeric(frame["amount"])
    return frame


def _latest(rows: pd.DataFrame) -> dict:
    """Most recent row by valid_from; ties go to the row added last."""
    ordered = rows.assign(_order=range(len(rows))).sort_values(["valid_from", "_order"])
    row = ordered.iloc[-1].drop(labels="_order")
    out = row.to_dict()
    out["row_number"] = int(ordered.index[-1]) + 2  # header is line 1 of the CSV
    return out


def distance(from_port: str, to_port: str, via: str | None = None,
             path: Path = DISTANCES_PATH) -> dict:
    """Latest distance row for a route, either direction. Raises LookupError if unknown."""
    table = load_distances(path)
    a, b = _norm(from_port), _norm(to_port)
    fwd = table["from_port"].map(_norm).eq(a) & table["to_port"].map(_norm).eq(b)
    rev = table["from_port"].map(_norm).eq(b) & table["to_port"].map(_norm).eq(a)
    match = fwd if fwd.any() else rev
    if via is not None:
        match &= table["via"].map(_norm).eq(_norm(via))
    if not match.any():
        known = sorted({f"{r.from_port} -> {r.to_port} ({r.via})" for r in table.itertuples()})
        raise LookupError(
            f"No distance for {from_port} -> {to_port}"
            + (f" via {via}" if via else "")
            + f" in {path.name}. Known routes: {known}. Ask the desk and add it with "
              "`python -m LNGDesk.ports add-distance`."
        )
    return _latest(table[match])


def port_cost(port: str, cost_item: str = DEFAULT_COST_ITEM, path: Path = COSTS_PATH) -> dict:
    """Latest cost row for a port and cost item. Raises LookupError if unknown."""
    table = load_costs(path)
    match = table["port"].map(_norm).eq(_norm(port)) & table["cost_item"].map(_norm).eq(_norm(cost_item))
    if not match.any():
        known = sorted({f"{r.port}: {r.cost_item}" for r in table.itertuples()})
        raise LookupError(
            f"No '{cost_item}' for {port} in {path.name}. Known: {known}. Ask the desk and add it "
            "with `python -m LNGDesk.ports add-cost`."
        )
    return _latest(table[match])


def _append(path: Path, columns: list[str], row: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in columns})
    return row


def add_distance(from_port: str, to_port: str, distance_nm: float, source: str, via: str = "direct",
                 notes: str = "", valid_from: str | None = None, path: Path = DISTANCES_PATH) -> dict:
    if not source.strip():
        raise ValueError("Every distance needs a source: who gave it, and when.")
    if float(distance_nm) <= 0:
        raise ValueError(f"Distance must be positive, got {distance_nm}")
    row = {
        "from_port": from_port.strip(), "to_port": to_port.strip(), "via": via.strip(),
        "distance_nm": f"{float(distance_nm):g}", "valid_from": valid_from or date.today().isoformat(),
        "source": source.strip(), "notes": notes.strip(),
    }
    return _append(path, DISTANCE_COLUMNS, row)


def add_port_cost(port: str, cost_item: str, amount: float, source: str, unit: str = "MUSD",
                  notes: str = "", valid_from: str | None = None, path: Path = COSTS_PATH) -> dict:
    """Costs are stored as positive numbers (a cost), whatever sign the source used."""
    if not source.strip():
        raise ValueError("Every port cost needs a source: who gave it, and when.")
    if float(amount) < 0:
        raise ValueError("Store costs as positive amounts; the valuation subtracts them.")
    row = {
        "port": port.strip(), "cost_item": cost_item.strip(), "amount": f"{float(amount):g}",
        "unit": unit.strip(), "valid_from": valid_from or date.today().isoformat(),
        "source": source.strip(), "notes": notes.strip(),
    }
    return _append(path, COST_COLUMNS, row)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LNG desk port database (distances and port costs)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="print both tables")

    p = sub.add_parser("distance", help="latest distance between two ports")
    p.add_argument("from_port"); p.add_argument("to_port"); p.add_argument("--via")

    p = sub.add_parser("cost", help="latest cost for a port")
    p.add_argument("port"); p.add_argument("cost_item", nargs="?", default=DEFAULT_COST_ITEM)

    p = sub.add_parser("add-distance", help="append a distance (nautical miles)")
    p.add_argument("from_port"); p.add_argument("to_port"); p.add_argument("distance_nm", type=float)
    p.add_argument("--via", default="direct"); p.add_argument("--source", required=True)
    p.add_argument("--notes", default=""); p.add_argument("--valid-from")

    p = sub.add_parser("add-cost", help="append a port cost (positive = cost)")
    p.add_argument("port"); p.add_argument("cost_item"); p.add_argument("amount", type=float)
    p.add_argument("--unit", default="MUSD"); p.add_argument("--source", required=True)
    p.add_argument("--notes", default=""); p.add_argument("--valid-from")

    args = parser.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    if args.command == "list":
        print(f"Distances ({DISTANCES_PATH}):\n{load_distances().to_string(index=False)}\n")
        print(f"Port costs ({COSTS_PATH}):\n{load_costs().to_string(index=False)}")
    elif args.command == "distance":
        print(distance(args.from_port, args.to_port, args.via))
    elif args.command == "cost":
        print(port_cost(args.port, args.cost_item))
    elif args.command == "add-distance":
        print("Added:", add_distance(args.from_port, args.to_port, args.distance_nm, args.source,
                                     via=args.via, notes=args.notes, valid_from=args.valid_from))
    elif args.command == "add-cost":
        print("Added:", add_port_cost(args.port, args.cost_item, args.amount, args.source,
                                      unit=args.unit, notes=args.notes, valid_from=args.valid_from))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
