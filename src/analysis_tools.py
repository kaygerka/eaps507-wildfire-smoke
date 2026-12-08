"""Reusable functions for the 2023 Canadian wildfire smoke analysis.

The functions work on MERRA-2 aerosol data (collection M2T1NXAER) stored as
xarray objects with ``time``, ``lat`` and ``lon`` dimensions.
"""

import numpy as np
import xarray as xr
from scipy import stats

# Variables needed to derive surface PM2.5 from MERRA-2 aerosol species.
PM25_VARIABLES = ["DUSMASS25", "SSSMASS25", "BCSMASS", "OCSMASS", "SO4SMASS"]

# Great Lakes working bounding box: (lon_min, lon_max, lat_min, lat_max).
GREAT_LAKES_BBOX = (-93.0, -75.0, 40.0, 50.0)


def open_merra2(paths):
    """Open one or more local MERRA-2 NetCDF files as a single Dataset.

    Parameters
    ----------
    paths : str or list of str
        File path, glob pattern (e.g. ``"data/merra2_*.nc4"``), or a list of
        paths. Use paths relative to the repository, not your own computer.

    Returns
    -------
    xarray.Dataset
        Lazily loaded dataset combined along ``time``.
    """
    return xr.open_mfdataset(paths, combine="by_coords")


def compute_pm25(ds):
    """Derive surface PM2.5 (ug m-3) from MERRA-2 aerosol species.

    Uses the MERRA-2 FAQ formula:
    PM2.5 = DUSMASS25 + SSSMASS25 + BCSMASS + 1.4 * OCSMASS + 1.375 * SO4SMASS
    where the inputs are in kg m-3. The result is converted to ug m-3.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing the variables in ``PM25_VARIABLES``.

    Returns
    -------
    xarray.DataArray
        Surface PM2.5 in ug m-3, named ``PM25``.

    Raises
    ------
    KeyError
        If any required variable is missing from ``ds``.
    """
    missing = [v for v in PM25_VARIABLES if v not in ds]
    if missing:
        raise KeyError(f"Missing variables for PM2.5: {missing}")

    pm25_kg = (
        ds["DUSMASS25"]
        + ds["SSSMASS25"]
        + ds["BCSMASS"]
        + 1.4 * ds["OCSMASS"]
        + 1.375 * ds["SO4SMASS"]
    )
    pm25 = pm25_kg * 1e9  # kg m-3 -> ug m-3
    pm25.name = "PM25"
    pm25.attrs["units"] = "ug m-3"
    pm25.attrs["long_name"] = "Surface PM2.5 derived from MERRA-2 species"
    return pm25


def subset_region(obj, bbox=GREAT_LAKES_BBOX, start=None, end=None):
    """Select a lon/lat box and (optionally) a time range.

    Parameters
    ----------
    obj : xarray.Dataset or xarray.DataArray
        Data with ``lat`` and ``lon`` coordinates (and ``time`` if a time
        range is given). Latitude is assumed to increase with index.
    bbox : tuple of float
        ``(lon_min, lon_max, lat_min, lat_max)`` in degrees.
    start, end : str, optional
        Time range limits, e.g. ``"2023-05-01"``.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The subset of ``obj``.

    Raises
    ------
    ValueError
        If the bounding box is invalid or the subset is empty.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError(f"Invalid bounding box: {bbox}")

    out = obj.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
    if start is not None or end is not None:
        out = out.sel(time=slice(start, end))

    if out.sizes.get("lon", 0) == 0 or out.sizes.get("lat", 0) == 0:
        raise ValueError(f"Subset is empty for bounding box {bbox}")
    if "time" in out.dims and out.sizes["time"] == 0:
        raise ValueError(f"Subset is empty for time range {start} to {end}")
    return out


def to_daily_mean(da):
    """Average hourly data to daily means.

    Parameters
    ----------
    da : xarray.DataArray
        Data with a ``time`` dimension.

    Returns
    -------
    xarray.DataArray
        Daily mean values, with days that have no data dropped.
    """
    return da.resample(time="1D").mean().dropna("time", how="all")


def _month_day(da):
    """Return a 'MM-DD' label for each time step (handles leap years)."""
    return da["time"].dt.strftime("%m-%d")


def daily_climatology(da, base_years):
    """Compute the day-of-year mean and standard deviation over base years.

    Days are matched by calendar date ('MM-DD'), so leap years do not shift
    dates after February. 29 February is built from leap years only.

    Parameters
    ----------
    da : xarray.DataArray
        Daily data with a ``time`` dimension.
    base_years : sequence of int
        Years to include, e.g. ``range(2010, 2023)``.

    Returns
    -------
    xarray.Dataset
        Variables ``mean`` and ``std`` with a ``monthday`` dimension.

    Raises
    ------
    ValueError
        If none of ``base_years`` are present in ``da``.
    """
    base = da.sel(time=da["time"].dt.year.isin(list(base_years)))
    if base.sizes["time"] == 0:
        raise ValueError(f"No data found for base years {list(base_years)}")

    grouped = base.groupby(_month_day(base).rename("monthday"))
    return xr.Dataset({"mean": grouped.mean("time"), "std": grouped.std("time")})


def climatology_for(da, clim):
    """Look up the climatological mean and standard deviation for each date of ``da``.

    Parameters
    ----------
    da : xarray.DataArray
        Daily data whose dates select the climatology entries.
    clim : xarray.Dataset
        Output of :func:`daily_climatology`.

    Returns
    -------
    xarray.Dataset
        Variables ``mean`` and ``std`` on the same ``time`` axis as ``da``.

    Raises
    ------
    KeyError
        If ``da`` contains a calendar date that is not in ``clim``.
    """
    key = _month_day(da)
    mean = clim["mean"].sel(monthday=key).drop_vars("monthday")
    std = clim["std"].sel(monthday=key).drop_vars("monthday")
    return xr.Dataset({"mean": mean, "std": std})


def compute_anomaly(da, clim):
    """Compute anomalies and z-scores relative to a daily climatology.

    Parameters
    ----------
    da : xarray.DataArray
        Daily data to compare with the climatology.
    clim : xarray.Dataset
        Output of :func:`daily_climatology`.

    Returns
    -------
    xarray.Dataset
        Variables ``anomaly`` (same units as ``da``) and ``zscore``
        (unitless; NaN where the baseline standard deviation is zero).
    """
    ref = climatology_for(da, clim)
    anomaly = da - ref["mean"]
    zscore = anomaly / ref["std"].where(ref["std"] > 0)
    return xr.Dataset({"anomaly": anomaly, "zscore": zscore})


def regional_mean(da, bbox=None):
    """Area-weighted (cos latitude) mean over lat and lon.

    Parameters
    ----------
    da : xarray.DataArray
        Data with ``lat`` and ``lon`` dimensions.
    bbox : tuple of float, optional
        ``(lon_min, lon_max, lat_min, lat_max)``. If given, the data are
        subset to this box first; otherwise the whole grid is used.

    Returns
    -------
    xarray.DataArray
        The weighted mean, with ``lat`` and ``lon`` removed.

    Raises
    ------
    ValueError
        If ``da`` has no ``lat`` or ``lon`` dimension.
    """
    if "lat" not in da.dims or "lon" not in da.dims:
        raise ValueError("da must have 'lat' and 'lon' dimensions")
    if bbox is not None:
        da = subset_region(da, bbox)
    weights = np.cos(np.deg2rad(da["lat"]))
    return da.weighted(weights).mean(("lat", "lon"))


def month_mean_by_year(da, month):
    """Mean of one calendar month for each year.

    Parameters
    ----------
    da : xarray.DataArray
        Daily data with a ``time`` dimension.
    month : int
        Calendar month, 1-12 (6 = June).

    Returns
    -------
    xarray.DataArray
        Monthly means with a ``year`` dimension.

    Raises
    ------
    ValueError
        If ``month`` is not 1-12 or ``da`` has no data in that month.
    """
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1-12, got {month}")
    selected = da.sel(time=da["time"].dt.month == month)
    if selected.sizes["time"] == 0:
        raise ValueError(f"No data found for month {month}")
    return selected.groupby("time.year").mean("time")


def percentile_rank(value, sample):
    """Return the percentile rank (0-100) of ``value`` within ``sample``.

    The rank is the percentage of sample values less than or equal to
    ``value``. A value above every baseline year returns 100.

    Parameters
    ----------
    value : float
        Value to rank, e.g. the June 2023 mean.
    sample : array-like of float
        Baseline values, e.g. June means for 2010-2022.

    Returns
    -------
    float
        Percentile rank between 0 and 100.

    Raises
    ------
    ValueError
        If ``sample`` is empty.
    """
    sample = np.asarray(sample, dtype=float)
    if sample.size == 0:
        raise ValueError("sample must contain at least one value")
    return float(100.0 * np.mean(sample <= value))


def single_obs_t_test(value, sample, alternative="greater"):
    """Test whether one new observation is unusual compared with a sample.

    This is the prediction-interval t-test:
    ``t = (value - mean) / (s * sqrt(1 + 1/n))`` with ``n - 1`` degrees of
    freedom, where ``mean`` and ``s`` are the sample mean and standard
    deviation (ddof=1). It assumes the sample values are roughly normal and
    independent (here: one value per baseline year).

    Parameters
    ----------
    value : float or array-like
        The observation(s) to test, e.g. the June 2023 mean.
    sample : array-like of float
        The baseline values, e.g. June means for 2010-2022.
    alternative : {"greater", "two-sided"}
        ``"greater"`` tests whether ``value`` is larger than the baseline.

    Returns
    -------
    t_stat, p_value : numpy.ndarray
        Same shape as ``value``.

    Raises
    ------
    ValueError
        If ``sample`` has fewer than 2 values or no variation, or if
        ``alternative`` is not recognized.
    """
    if alternative not in ("greater", "two-sided"):
        raise ValueError(f"Unknown alternative: {alternative!r}")
    sample = np.asarray(sample, dtype=float)
    if sample.size < 2:
        raise ValueError("sample must contain at least 2 values")
    sd = sample.std(ddof=1)
    if sd == 0:
        raise ValueError("sample has no variation")

    n = sample.size
    t_stat = (np.asarray(value, dtype=float) - sample.mean()) / (sd * np.sqrt(1 + 1 / n))
    if alternative == "greater":
        p_value = stats.t.sf(t_stat, df=n - 1)
    else:
        p_value = 2 * stats.t.sf(np.abs(t_stat), df=n - 1)
    return t_stat, p_value
