"""LNG region import features (D-054 Amendment 1): truncation NaN, all-member EU sum, prior-gas-year
normal, one-day publication lag, grade B, surprise definition and the leakage canary.
SYNTHETIC data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.data.base import (
    MARKET_TZ,
    OBSERVATION_SCHEMA,
    SYNTHETIC_SOURCE,
    DataBundle,
    validate_frame,
)
from ttf_forecaster.features.lng import IMPORT_COLUMNS, build_lng_features
from ttf_forecaster.pipelines.build_features import perturb_after

REGIONS = ["nwe", "iberia", "med", "nordic_baltic", "turkey"]
NWE_START = pd.Timestamp("2020-03-01")  # NWE is missing before the FR truncation (here: synthetic)
DAYS = pd.date_range("2020-01-01", "2021-12-31", freq="D")
IMP = [f"lng__{c}" for c in IMPORT_COLUMNS]


def _rows(series_id: str, values: pd.Series, geography: str, unit: str) -> pd.DataFrame:
    event = pd.DatetimeIndex(values.index).tz_localize("UTC")
    pub = event + pd.Timedelta(days=1, hours=12)  # lng_imports.PUBLICATION_HOUR_UTC rule
    n = len(values)
    return pd.DataFrame({
        "series_id": series_id, "event_time": event, "value": values.to_numpy(dtype=float),
        "geography": geography, "publication_time": pub, "ingestion_time": pub,
        "revision": np.zeros(n, dtype="int64"), "unit": unit, "source": SYNTHETIC_SOURCE,
        "quality_flag": "synthetic", "entitlement": "synthetic", "pit_grade": "B",
        "publication_time_estimated": np.ones(n, dtype=bool), "source_timezone": "UTC"})


@pytest.fixture(scope="module")
def raw() -> dict[str, pd.Series]:
    rng = np.random.default_rng(11)
    out: dict[str, pd.Series] = {}
    for r in REGIONS:
        start = NWE_START if r == "nwe" else DAYS[0]
        d = DAYS[DAYS >= start]
        out[r] = pd.Series(rng.uniform(5.0, 15.0, len(d)), index=d)
    d = DAYS[DAYS >= NWE_START]
    out["cargo_nwe"] = pd.Series(rng.poisson(3, len(d)).astype(float), index=d)
    return out


def _bundle(raw: dict[str, pd.Series], *, drop: dict[str, list] | None = None,
            cargo_spike: pd.Timestamp | None = None) -> DataBundle:
    frames = []
    for r in REGIONS:
        s = raw[r].copy()
        if drop and r in drop:
            s = s.drop(drop[r], errors="ignore")
        frames.append(_rows(f"lng.region.{r}.imports_mcm", s, r.upper(), "mcm"))
    cargo = raw["cargo_nwe"].copy()
    if cargo_spike is not None:
        cargo.loc[cargo_spike] = 1000.0
    frames.append(_rows("lng.region.nwe.imports_cargoes_count", cargo, "NWE", "count"))
    obs = validate_frame(pd.concat(frames, ignore_index=True), OBSERVATION_SCHEMA)
    empty = DataBundle.empty()
    return DataBundle(obs, empty.forecasts, empty.curves, empty.contracts)


def _origin(day: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(day + " 19:00", tz=MARKET_TZ).tz_convert("UTC")])


def test_nan_before_region_truncation(raw: dict) -> None:
    f = build_lng_features(_bundle(raw), _origin("2020-02-10"), {})
    for c in IMP:
        assert f[c].isna().all(), c  # the NWE region has no rows yet: NaN, never 0


def test_eu_is_nan_while_any_member_region_is_missing(raw: dict) -> None:
    b = _bundle(raw, drop={"iberia": [pd.Timestamp("2021-06-10")]})
    gap = build_lng_features(b, _origin("2021-06-20"), {})  # 28-day window holds 10 June
    assert np.isnan(gap["lng__imports_eu_mcm_28d_vs_normal"].iloc[0])
    assert np.isfinite(gap["lng__imports_nwe_mcm_7d_vs_normal"].iloc[0])  # NWE unaffected
    after = build_lng_features(b, _origin("2021-07-20"), {})  # window now clear of 10 June
    assert np.isfinite(after["lng__imports_eu_mcm_28d_vs_normal"].iloc[0])


def test_vs_normal_uses_only_strictly_earlier_gas_years(raw: dict) -> None:
    """Origin 20 June 2021 sees events to 19 June 2021 (one-day lag). The normal is the mean of the
    7-day NWE sums of the same calendar month (June) in gas year 2019 (June 2020); June 2021 sits in
    the current gas year and must not enter."""
    nwe = raw["nwe"].reindex(DAYS)
    sum7 = nwe.rolling(7, min_periods=7).sum()
    ev = pd.Timestamp("2021-06-19")
    june_prior = sum7[(sum7.index >= "2020-06-01") & (sum7.index <= "2020-06-30")]
    expected = sum7[ev] - june_prior.mean()
    f = build_lng_features(_bundle(raw), _origin("2021-06-20"), {})
    assert f["lng__imports_nwe_mcm_7d_vs_normal"].iloc[0] == pytest.approx(expected, rel=1e-9)


def test_surprise_is_last_seven_days_minus_seven_times_prior_28_day_mean(raw: dict) -> None:
    nwe = raw["nwe"].reindex(DAYS)
    ev = pd.Timestamp("2021-06-19")
    last7 = nwe.loc[ev - pd.Timedelta(days=6): ev].sum()
    prior28 = nwe.loc[ev - pd.Timedelta(days=34): ev - pd.Timedelta(days=7)].mean()
    f = build_lng_features(_bundle(raw), _origin("2021-06-20"), {})
    assert f["lng__imports_nwe_mcm_7d_surprise"].iloc[0] == pytest.approx(
        last7 - 7.0 * prior28, rel=1e-9)


def test_publication_lag_one_day(raw: dict) -> None:
    """A cargo count spike on day D enters the features only from the origin of D+1 (published
    D+1 12:00 UTC); the 19:00 origin of D still sees D-1."""
    spike = pd.Timestamp("2021-06-15")
    base = build_lng_features(_bundle(raw), _origin("2021-06-15"), {})
    spiked = build_lng_features(_bundle(raw, cargo_spike=spike), _origin("2021-06-15"), {})
    col = "lng__imports_nwe_cargoes_7d"
    assert base[col].iloc[0] == pytest.approx(spiked[col].iloc[0])
    nxt = build_lng_features(_bundle(raw, cargo_spike=spike), _origin("2021-06-16"), {})
    nxt0 = build_lng_features(_bundle(raw), _origin("2021-06-16"), {})
    assert nxt[col].iloc[0] - nxt0[col].iloc[0] == pytest.approx(1000.0 - raw["cargo_nwe"][spike])


def test_grade_is_b_and_missing_nwe_gives_nan_not_zero(raw: dict) -> None:
    f = build_lng_features(_bundle(raw), _origin("2021-06-20"), {})
    for c in IMP:
        assert f.attrs["pit_grade"][c] == "B"
    empty_nwe = dict(raw)
    empty_nwe["nwe"] = raw["nwe"].iloc[0:0]
    empty_nwe["cargo_nwe"] = raw["cargo_nwe"].iloc[0:0]
    g = build_lng_features(_bundle(empty_nwe), _origin("2021-06-20"), {})
    assert g[IMP].isna().all().all()  # no row is zero-filled
    only_cargo = build_lng_features(_bundle(dict(raw, nwe=raw["nwe"].iloc[0:0])),
                                    _origin("2021-06-20"), {})
    assert only_cargo["lng__imports_nwe_cargoes_7d"].notna().all()  # cargo series still usable
    assert only_cargo["lng__imports_nwe_mcm_7d_vs_normal"].isna().all()


@pytest.mark.parametrize("mode", ["perturb", "drop"])
def test_leakage_canary_imports(raw: dict, mode: str) -> None:
    rng = np.random.default_rng(3)
    b = _bundle(raw)
    for day in ("2021-03-15", "2021-06-20", "2021-09-30"):
        o = _origin(day)
        base = build_lng_features(b, o, {})
        pert = build_lng_features(perturb_after(b, o[0], mode, rng), o, {})
        pd.testing.assert_frame_equal(base[IMP], pert[IMP])


def test_revised_import_row_is_invisible_before_its_publication(raw: dict) -> None:
    """A revision of the NWE daily tonnage for 19 June 2021, published 25 June 2021, must not move
    the features at the 20 June origin (per-origin resolution), but must move them at 30 June."""
    base = _bundle(raw)
    rev = pd.DataFrame([{
        "series_id": "lng.region.nwe.imports_mcm", "event_time": pd.Timestamp("2021-06-19", tz="UTC"),
        "value": 500.0, "geography": "NWE", "publication_time": pd.Timestamp("2021-06-25", tz="UTC"),
        "ingestion_time": pd.Timestamp("2021-06-25", tz="UTC"), "revision": 1, "unit": "mcm",
        "source": SYNTHETIC_SOURCE, "quality_flag": "synthetic", "entitlement": "synthetic",
        "pit_grade": "B", "publication_time_estimated": True, "source_timezone": "UTC"}])
    rev = validate_frame(rev, OBSERVATION_SCHEMA)
    revised = DataBundle(pd.concat([base.observations, rev], ignore_index=True),
                         base.forecasts, base.curves, base.contracts)
    early_base = build_lng_features(base, _origin("2021-06-20"), {})
    early_rev = build_lng_features(revised, _origin("2021-06-20"), {})
    pd.testing.assert_frame_equal(early_base[IMP], early_rev[IMP])
    late_base = build_lng_features(base, _origin("2021-06-30"), {})
    late_rev = build_lng_features(revised, _origin("2021-06-30"), {})
    assert not np.allclose(late_base[IMP].to_numpy(), late_rev[IMP].to_numpy(), equal_nan=True)
