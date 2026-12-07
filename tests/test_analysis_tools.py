"""Tests for src/analysis_tools.py using small synthetic datasets."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import analysis_tools as at


def make_species_dataset(shape=(2, 3, 4), value=1e-9):
    """Synthetic MERRA-2 species fields (kg m-3), all equal to ``value``."""
    dims = ("time", "lat", "lon")
    data = np.full(shape, value)
    return xr.Dataset({v: (dims, data.copy()) for v in at.PM25_VARIABLES})


def make_daily_series(years, value_by_year):
    """Daily DataArray (time, lat, lon) with a constant value per year."""
    time = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    lat = [41.0, 45.0]
    lon = [-90.0, -80.0]
    values = np.array([value_by_year[t.year] for t in time], dtype=float)
    data = values[:, None, None] * np.ones((len(time), len(lat), len(lon)))
    return xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": lat, "lon": lon},
    )


# --- compute_pm25 -----------------------------------------------------------

def test_compute_pm25_normal_case():
    """1 ng m-3 of each species -> (1+1+1+1.4+1.375) = 5.775 ug m-3 x 1e-3."""
    ds = make_species_dataset(value=1e-9)  # 1e-9 kg m-3 = 1 ug m-3
    pm25 = at.compute_pm25(ds)
    assert pm25.attrs["units"] == "ug m-3"
    np.testing.assert_allclose(pm25.values, 5.775)


def test_compute_pm25_missing_variable_raises():
    ds = make_species_dataset().drop_vars("OCSMASS")
    with pytest.raises(KeyError):
        at.compute_pm25(ds)


def test_compute_pm25_vectorized_keeps_shape():
    """Works on every grid cell and time step at once and keeps dimensions."""
    ds = make_species_dataset(shape=(5, 6, 7))
    pm25 = at.compute_pm25(ds)
    assert pm25.shape == (5, 6, 7)
    assert pm25.dims == ("time", "lat", "lon")


# --- subset_region ----------------------------------------------------------

def test_subset_region_normal_case():
    da = make_daily_series([2023], {2023: 1.0})
    sub = at.subset_region(da, bbox=(-95, -85, 40, 43), start="2023-06-01", end="2023-06-30")
    assert list(sub["lat"].values) == [41.0]
    assert list(sub["lon"].values) == [-90.0]
    assert sub.sizes["time"] == 30


def test_subset_region_invalid_box_raises():
    da = make_daily_series([2023], {2023: 1.0})
    with pytest.raises(ValueError):
        at.subset_region(da, bbox=(-85, -95, 40, 50))  # lon_min > lon_max


def test_subset_region_empty_raises():
    da = make_daily_series([2023], {2023: 1.0})
    with pytest.raises(ValueError):
        at.subset_region(da, bbox=(100, 110, 0, 10))  # nowhere near the data


# --- daily means, climatology, anomalies -----------------------------------

def test_to_daily_mean_known_answer():
    time = pd.date_range("2023-06-01", periods=48, freq="h")
    da = xr.DataArray(np.arange(48.0), dims="time", coords={"time": time})
    daily = at.to_daily_mean(da)
    np.testing.assert_allclose(daily.values, [11.5, 35.5])


def test_daily_climatology_known_answer():
    years = list(range(2010, 2023))
    values = {y: float(y - 2009) for y in years}  # 1, 2, ..., 13
    da = make_daily_series(years, values)
    clim = at.daily_climatology(da, base_years=years)
    np.testing.assert_allclose(clim["mean"].sel(monthday="06-15").values, 7.0)
    np.testing.assert_allclose(clim["std"].sel(monthday="06-15").values, np.std(range(1, 14)))


def test_daily_climatology_no_base_years_raises():
    da = make_daily_series([2023], {2023: 1.0})
    with pytest.raises(ValueError):
        at.daily_climatology(da, base_years=range(2010, 2023))


def test_compute_anomaly_vectorized_known_answer():
    """2023 value of 20 vs a baseline of 1..13 gives anomaly 13 on every cell/day."""
    years = list(range(2010, 2024))
    values = {y: float(y - 2009) for y in range(2010, 2023)}
    values[2023] = 20.0
    da = make_daily_series(years, values)

    clim = at.daily_climatology(da, base_years=range(2010, 2023))
    result = at.compute_anomaly(da.sel(time=slice("2023-06-01", "2023-06-30")), clim)

    np.testing.assert_allclose(result["anomaly"].values, 13.0)
    expected_z = 13.0 / np.std(range(1, 14))
    np.testing.assert_allclose(result["zscore"].values, expected_z)
    assert result["anomaly"].dims == ("time", "lat", "lon")


# --- percentile_rank --------------------------------------------------------

def test_percentile_rank_normal_case():
    sample = np.arange(1, 14)  # 13 baseline values
    assert at.percentile_rank(20, sample) == 100.0
    assert at.percentile_rank(0, sample) == 0.0
    assert at.percentile_rank(7, sample) == pytest.approx(100 * 7 / 13)


def test_percentile_rank_empty_sample_raises():
    with pytest.raises(ValueError):
        at.percentile_rank(1.0, [])
