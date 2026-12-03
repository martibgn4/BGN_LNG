"""Platts LNG Daily NWE forward-curve parsing (synthetic lines, no licensed content)."""

import pandas as pd

from LNGDesk import platts_access as pa


def test_period_labels_map_to_months():
    assert pa._periods("Jan 27") == ("month", [pd.Timestamp("2027-01-01")])
    kind, months = pa._periods("Q2 2027")
    assert kind == "quarter" and months[0] == pd.Timestamp("2027-04-01") and len(months) == 3
    kind, months = pa._periods("Winter 2027")
    assert kind == "season" and months[0] == pd.Timestamp("2027-10-01") and months[-1] == pd.Timestamp("2028-03-01")
    kind, months = pa._periods("Summer 2027")
    assert months[0] == pd.Timestamp("2027-04-01") and months[-1] == pd.Timestamp("2027-09-01")
    assert pa._periods("2028")[1][-1] == pd.Timestamp("2028-12-01")
    assert pa._periods("Balmo-ND") is None


def test_row_regex_reads_outright_and_vs_ttf():
    m = pa.ROW.match("Jan 27 LNGDA02 26.530 LNDTA02 -0.710 LFDFA02 0.090")
    assert (m.group("label"), m.group("sym2"), m.group("v2")) == ("Jan 27", "LNDTA02", "-0.710")
    m = pa.ROW.match("Dec 26 LNGDA01 NA LNDTA01 NA LFDFA01 0.721")
    assert m.group("v1") == "NA" and m.group("v2") == "NA"
    m = pa.ROW.match("2028    NWEBC00 11.785 LDNFF00 -0.450 NWEBL00 1.242")
    assert (m.group("label").strip(), m.group("v2")) == ("2028", "-0.450")
