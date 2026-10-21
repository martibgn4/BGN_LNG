"""Bloomberg EFOR forecast runs (BSRCH COMDTY:MODEL, D-057): registry, request options, init grid, row mapping
(units, subtype labels, publication time), idempotent batches, retry of young incomplete runs, live refusal."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ttf_forecaster.data import efor
from ttf_forecaster.data.base import FORECAST_SCHEMA, BackendUnavailable, validate_frame
from ttf_forecaster.data.bloomberg import BloombergConfig
from ttf_forecaster.data.storage import ParquetStore
from ttf_forecaster.pipelines.efor import batch_name, pull_window

CFG = efor.load_efor_config()
INIT = pd.Timestamp("2026-10-20T00:00:00Z")
NOW = pd.Timestamp("2026-10-21T08:00:00Z")


def _variant(sid: str = "efor.de.wind_gen_bbg_mw", sub: str = "Deterministic", wm: str = "ECMWF") -> efor.Variant:
    return next(v for v in efor.variants(CFG) if v.series_id == sid and v.subtype == sub and v.weather_model == wm)


def _raw(v: efor.Variant, init: pd.Timestamp, n: int = 3, value: float = 1000.0) -> pd.DataFrame:
    m = CFG["efor"]["models"][v.model]
    label = {"Wind_Generation": "Wind Generation", "Solar_Generation": "Solar Generation",
             "Gross_Power_Demand": "Gross Power Demand", "Gas_Consumption_ResCom": "Gas Consumption Rescom",
             "HydroBalance": "Hydrobalance", "Embedded_Wind_Generation": "Embedded Wind Generation"}[v.model]
    header = f"{label} ({m['vendor_unit']})" + (" (Mean Ensemble)" if v.subtype == "Ensemble" else "")
    times = pd.date_range(init + pd.Timedelta(hours=7), periods=n, freq="h").strftime("%Y-%m-%d %H:%M")
    return pd.DataFrame({efor.TIME_COLUMN: times, header: [value + k for k in range(n)]})


def test_registry_is_known_ticker_free_and_matches_the_measured_coverage() -> None:
    cfg = BloombergConfig.load()
    specs = [s for s in cfg.series.values() if s.source_file == "bloomberg_efor.yaml"]
    assert len(specs) == 52 and all(s.ticker is None and not s.is_known for s in specs)
    # NO wind and NO hydro answer LATEST only (no dated init): not known, never requested (D-057).
    unknown = {s.series_id for s in specs if s.status != "known"}
    assert unknown == {"efor.no.wind_gen_dige_mw", "efor.no.hydro_balance_wattsight_gwh"}
    assert len(efor.variants(CFG)) == 173 - 5 and not unknown & {v.series_id for v in efor.variants(CFG)}
    load = {v.location for v in efor.variants(CFG) if v.model == "Gross_Power_Demand"}
    assert load == {"DE", "FR", "GB"}  # measured: no other country has a load forecast


def test_request_options_follow_the_workbook_and_add_ensemble_type_only_for_the_ensemble() -> None:
    det = efor.request_options(_variant(), INIT, CFG)
    assert det == {"model": "Wind_Generation", "location": "DE", "weather_model": "ECMWF", "subtype": "Deterministic",
                   "provider": "Bloomberg", "weather_publication_date": "2026-10-20T00:00:00", "tz_name": "UTC"}
    ens = efor.request_options(_variant(sub="Ensemble"), INIT, CFG)
    assert ens["ensemble_type"] == "Mean" and ens["subtype"] == "Ensemble"


def test_init_grid_uses_the_model_hours_the_lookback_and_the_publication_lag() -> None:
    ec = efor.init_times(NOW, CFG, "ECMWF")
    assert {t.hour for t in ec} == {0, 12}
    assert ec[-1] == pd.Timestamp("2026-10-20T12:00:00Z")  # 21T00 + 9h lag > 08:00 -> not yet published
    assert ec[0] >= NOW - pd.Timedelta(days=CFG["efor"]["lookback_days"] + 1)
    gfs = efor.init_times(NOW, CFG, "GFS")
    assert {t.hour for t in gfs} == {0, 6, 12, 18} and gfs[-1] == pd.Timestamp("2026-10-21T00:00:00Z")


def test_rows_convert_kw_to_mw_and_carry_init_issue_and_estimated_publication() -> None:
    v = _variant()
    rows = efor.to_forecast_rows(_raw(v, INIT), v, INIT, CFG, NOW)
    validate_frame(rows, FORECAST_SCHEMA)
    assert rows["value"].tolist() == pytest.approx([1.0, 1.001, 1.002])  # KW -> MW
    assert (rows["unit"] == "MW").all() and (rows["issue_time"] == INIT).all()
    assert (rows["publication_time"] == INIT + pd.Timedelta(hours=9)).all()
    assert rows["publication_time_estimated"].all() and (rows["pit_grade"] == "A").all()
    assert rows["lead_hours"].tolist() == [7.0, 8.0, 9.0]
    assert (rows["model"] == "EFOR_ECMWF").all() and (rows["member"] == "deterministic").all()


def test_a_header_whose_subtype_or_unit_disagrees_is_refused() -> None:
    v = _variant()
    ens_raw = _raw(_variant(sub="Ensemble"), INIT)
    with pytest.raises(ValueError, match="does not match subtype"):
        efor.to_forecast_rows(ens_raw, v, INIT, CFG, NOW)
    bad = _raw(v, INIT).rename(columns={"Wind Generation (KW)": "Wind Generation (MW)"})
    with pytest.raises(ValueError, match="vendor unit"):
        efor.to_forecast_rows(bad, v, INIT, CFG, NOW)


def test_live_adapter_refuses_when_live_calls_are_not_authorised() -> None:
    cfg = BloombergConfig.load()
    assert not cfg.live_calls_authorised
    with pytest.raises(BackendUnavailable):
        efor.LiveEforAdapter(cfg, CFG)


# Two registered series only, so the pull tests stay fast (the full registry is 173 variants).
SMALL = {**CFG, "series": {k: CFG["series"][k] for k in ("efor.de.wind_gen_bbg_mw", "efor.nl.gas_rescom_bbg_mcmd")}}


class _FakeAdapter:
    """Stands in for LiveEforAdapter: BSRCH-shaped results, optionally empty for some series, counts calls."""

    def __init__(self, empty_for: frozenset[str] = frozenset()) -> None:
        self.efor_cfg = SMALL
        self.empty_for = empty_for
        self.calls = 0

    def fetch(self, v: efor.Variant, init: pd.Timestamp) -> pd.DataFrame:
        self.calls += 1
        return pd.DataFrame() if v.series_id in self.empty_for else _raw(v, init)


def test_pull_window_is_idempotent_per_batch(tmp_path: Path) -> None:
    store = ParquetStore(tmp_path)
    a = _FakeAdapter()
    first = pull_window(store, a, now=NOW, weather_models=("ECMWF",))
    n_inits = len(efor.init_times(NOW, CFG, "ECMWF"))
    assert first["written"] == 2 * n_inits and not first["retry_later"] and not first["partial"]
    calls = a.calls
    second = pull_window(store, a, now=NOW, weather_models=("ECMWF",))
    assert second["written"] == 0 and second["skipped_stored"] == 2 * n_inits and a.calls == calls
    fc = store.read_normalised("forecast")
    assert fc["issue_time"].nunique() == n_inits
    assert not fc.duplicated(["series_id", "issue_time", "valid_time", "model", "member"]).any()


def test_a_young_incomplete_run_is_retried_and_an_old_one_is_written_partial(tmp_path: Path) -> None:
    store = ParquetStore(tmp_path)
    a = _FakeAdapter(empty_for=frozenset({"efor.de.wind_gen_bbg_mw"}))
    rep = pull_window(store, a, now=NOW, weather_models=("ECMWF",))
    young = [i for i in efor.init_times(NOW, CFG, "ECMWF") if NOW - i < pd.Timedelta(hours=24)]
    assert len(rep["retry_later"]) == 2 * len(young)  # det + ensemble per young init
    assert any("efor.de.wind_gen_bbg_mw" in p for p in rep["partial"])
    for init in young:
        assert not list((tmp_path / "raw" / efor.SOURCE).glob(f"ingest_date=*/{batch_name('ECMWF', 'Deterministic', init)}-*"))
