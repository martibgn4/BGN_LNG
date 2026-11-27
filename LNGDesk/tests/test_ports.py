"""Port database: append-only history, latest row wins, symmetric distances."""

import pytest

from LNGDesk import ports


@pytest.fixture
def db(tmp_path):
    return tmp_path / "d.csv", tmp_path / "c.csv"


def test_latest_row_wins_and_history_is_kept(db):
    dist, _ = db
    ports.add_distance("Sabine Pass", "Gate", 4975, "template", valid_from="2026-11-23", path=dist)
    ports.add_distance("Sabine Pass", "Gate", 4990, "broker X", valid_from="2026-12-01", path=dist)
    row = ports.distance("sabine  pass", "GATE", path=dist)
    assert row["distance_nm"] == 4990 and row["source"] == "broker X"
    assert len(ports.load_distances(dist)) == 2


def test_distance_is_symmetric(db):
    dist, _ = db
    ports.add_distance("Sabine Pass", "Gate", 4975, "template", path=dist)
    assert ports.distance("Gate", "Sabine Pass", path=dist)["distance_nm"] == 4975


def test_unknown_route_raises_with_known_routes(db):
    dist, _ = db
    ports.add_distance("Sabine Pass", "Gate", 4975, "template", path=dist)
    with pytest.raises(LookupError, match="Sabine Pass -> Gate"):
        ports.distance("Sabine Pass", "Dunkirk", path=dist)


def test_costs_are_positive_and_sourced(db):
    _, cost = db
    with pytest.raises(ValueError):
        ports.add_port_cost("Gate", "port charges per cargo", -0.6, "template", path=cost)
    with pytest.raises(ValueError):
        ports.add_port_cost("Gate", "port charges per cargo", 0.6, "  ", path=cost)
    ports.add_port_cost("Gate", "port charges per cargo", 0.6, "template", path=cost)
    assert ports.port_cost("gate", path=cost)["amount"] == 0.6


def test_shipped_database_has_the_desk_routes():
    assert ports.distance("Sabine Pass", "Gate", via="direct")["distance_nm"] == 4975
    assert ports.distance("Sabine Pass", "Tianjin", via="Cape of Good Hope")["distance_nm"] == 15813
    # Desk answer 23-Nov-26: all-in = Sabine Pass loading 0.25 + discharge port.
    assert ports.port_cost("Sabine Pass")["amount"] == 0.25
    assert ports.port_cost("Gate")["amount"] == 0.35
    assert ports.port_cost("Tianjin")["amount"] == 0.30
