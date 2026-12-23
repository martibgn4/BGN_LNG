"""Tests for the HTML report: cell formatting, and a full build from stored data when it exists."""

import re

import numpy as np
import pandas as pd
import pytest

from OilTankerTracker import config as C
from OilTankerTracker import report as R


def test_ordinal():
    assert [R.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 41, 92, 100)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "41st", "92nd", "100th"]


def test_delta_html_sign_arrow_and_minus():
    up, down, flat = R.delta_html(1.234), R.delta_html(-0.5), R.delta_html(0.001)
    assert 'class="up"' in up and "+1.23" in up and "▲" in up
    assert 'class="down"' in down and "−0.50" in down and "▼" in down
    assert 'class="flat"' in flat
    assert "n/a" in R.delta_html(np.nan)


def test_table_formats_and_escapes():
    df = pd.DataFrame({"Region": ["A <b>", "Total"], "Last 7 d": [3, 5], "vs avg": [1.5, -2.0],
                       "Ships per cargo": [0.5, 2.0], "1y range": [10.0, 90.0],
                       "When": pd.to_datetime(["2026-12-01", "2026-12-02"])})
    h = R.table(df, dp=1, signed=("vs avg",), pct=("1y range",), highlight={"Ships per cargo": ("<", 1.0)})
    assert "A &lt;b&gt;" in h  # escaped
    assert '<tr class="total">' in h
    assert h.count('class="up"') == 1 and h.count('class="down"') == 1
    assert len(re.findall(r'class="[^"]*hl', h)) == 1  # only the 0.5 cell
    assert "01-Dec" in h and 'class="pbar"' in h
    assert R.table(pd.DataFrame()) == '<p class="muted">None.</p>'


def test_hbars_range_leaves_room_for_labels():
    h = R._hbars(["x", "y"], [-10.0, 4.0], signed=True)
    rng = re.search(r'"range":\[(-?[\d.]+),(-?[\d.]+)\]', h)
    assert rng and float(rng.group(1)) < -10 and float(rng.group(2)) > 4


STORED = C.SNAPSHOT_DIR.exists() and any(C.SNAPSHOT_DIR.glob("*.parquet")) and C.VOYAGES_FILE.exists()


@pytest.mark.skipif(not STORED, reason="no stored snapshots on this machine")
def test_build_from_stored_data():
    from OilTankerTracker import fixtures, prices, snapshot

    files = snapshot.list_snapshots()
    snap = pd.read_parquet(files[-1])
    calls = pd.read_parquet(C.PORT_CALLS_FILE)
    voy = pd.read_parquet(C.VOYAGES_FILE)
    changes = pd.DataFrame(columns=["imo", "snapshot_time", "field", "old", "new"])
    html = R.build(snap, calls, voy, changes, None, {"n_snapshots": len(files)},
                   fix=fixtures.load(), px=prices.load())
    for anchor in ("today", "prices", "arbs", "flows", "fixtures", "fleet", "map", "notes"):
        assert f'id="{anchor}"' in html
    assert html.count('class="tile"') >= 3
    assert "<li>" in html.split('class="read"')[1][:400]
    # without prices or fixtures the report still builds
    bare = R.build(snap, calls, voy, changes, None, {"n_snapshots": 1})
    assert "No prices stored" in bare
