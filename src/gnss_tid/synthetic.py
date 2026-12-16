"""Legacy SNR-based grid experiments using the analytical wave model.

New experiments should use gnss_tid.simulate for seeded absolute TECU noise,
independent sampling geometry and canonical (trial, time, y, x) images.
"""

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike

from .simulate import CircularWave, PlanarWave, Scenario, Source


def spherical_model(
    time: pd.DatetimeIndex | None = None,
    center: ArrayLike = (100, 100),
    snr_lim=(-6, 6),
    lam_lim=(150, 400),
    tau_lim=(10, 50),
    n_trials=10,
    xlim: ArrayLike = (-1000, 1000),
    ylim: ArrayLike = (-1000, 1000),
    hres: float = 20,
    batch_size: int = 20,
) -> xr.Dataset:
    """Generate historical circular wave images with SNR-scaled noise.

    Args:
        time: Datetime index, defaulting to one hour at one-minute cadence.
        center: Source x and y in km.
        snr_lim: Uniform SNR bounds in dB.
        lam_lim: Uniform wavelength bounds in km.
        tau_lim: Uniform period bounds in minutes.
        n_trials: Number of trials.
        xlim: East-west extent in km.
        ylim: North-south extent in km.
        hres: Grid spacing in km.
        batch_size: Maximum trial chunk size.

    Returns:
        Dataset with smoothed image and constant density on (x, y, trial, time),
        Cartesian x/y, datetime time, integer trial and snr, lam, tau coordinates
        on trial. The center is stored in dataset attributes.
    """
    return _legacy_grid(
        time, center, snr_lim, lam_lim, tau_lim, n_trials, xlim, ylim, hres, batch_size
    )


def planar_model(
    time: pd.DatetimeIndex | None = None,
    snr_lim=(-6, 6),
    lam_lim=(150, 400),
    tau_lim=(10, 50),
    n_trials=10,
    xlim: ArrayLike = (-1000, 1000),
    ylim: ArrayLike = (-1000, 1000),
    hres: float = 20,
    batch_size: int = 20,
) -> xr.Dataset:
    """Generate historical planar wave images with SNR-scaled noise.

    Args:
        time: Datetime index, defaulting to one hour at one-minute cadence.
        snr_lim: Uniform SNR bounds in dB.
        lam_lim: Uniform wavelength bounds in km.
        tau_lim: Uniform period bounds in minutes.
        n_trials: Number of trials.
        xlim: East-west extent in km.
        ylim: North-south extent in km.
        hres: Grid spacing in km.
        batch_size: Maximum trial chunk size.

    Returns:
        Dataset with smoothed image and constant density on (trial, x, y, time),
        Cartesian x/y, datetime time, integer trial and snr, lam, tau, dir
        coordinates on trial. Directions are in radians.
    """
    return _legacy_grid(
        time, None, snr_lim, lam_lim, tau_lim, n_trials, xlim, ylim, hres, batch_size
    )


def _legacy_grid(
    time, center, snr_lim, lam_lim, tau_lim, n_trials, xlim, ylim, hres, batch_size
):
    """Preserve the original random streams, units, and smoothing for both wrappers.

    Args:
        time: Requested DatetimeIndex or None for the historical schedule.
        center: Circular source location in km, or None for a planar wave.
        snr_lim: Signal-to-noise bounds in dB.
        lam_lim: Wavelength bounds in km.
        tau_lim: Period bounds in minutes.
        n_trials: Number of wave realizations.
        xlim: Cartesian x limits in km.
        ylim: Cartesian y limits in km.
        hres: Grid resolution in km.
        batch_size: Requested trial chunk size.

    Returns:
        Dataset with image and density indexed by x, y, time and trial in the
        legacy order. Trial coordinates include snr, lam, tau and planar dir.
    """
    if time is None:
        time = pd.date_range("2025-01-01", periods=61, freq="60s")
    batch_size = min(batch_size, n_trials)

    def draw(bounds):
        """Return a uniform DataArray on trial labels 0..n_trials-1 for numeric bounds."""
        values = np.random.uniform(*bounds, size=n_trials)
        return xr.DataArray(values, coords=[("trial", np.arange(n_trials))]).chunk(
            trial=batch_size
        )

    snr, lam, tau = draw(snr_lim), draw(lam_lim), draw(tau_lim)
    coordinates = {"snr": snr, "lam": lam, "tau": tau}
    if center is None:
        coordinates["dir"] = draw((0, 2 * np.pi))
        wave = PlanarWave(lam, tau * 60, direction_rad=coordinates["dir"])
    else:
        wave = CircularWave(lam, tau * 60, center_km=tuple(center))
    x = np.arange(xlim[0], xlim[1] + hres, hres)
    y = np.arange(ylim[0], ylim[1] + hres, hres)
    seconds = (time - time[0]).total_seconds().values
    scenario = Scenario((Source(wave, None, 1.0),), time[0].to_datetime64())
    signal = scenario.evaluate(
        xr.DataArray(da.from_array(x, chunks=-1), coords=[("x", x)]),
        xr.DataArray(da.from_array(y, chunks=-1), coords=[("y", y)]),
        xr.DataArray(da.from_array(seconds, chunks=-1), coords=[("time", time)]),
    )
    if center is not None:
        signal = signal.transpose("x", "y", "trial", "time")
    noise = xr.DataArray(
        da.random.normal(size=signal.shape, chunks=signal.data.chunksize),
        dims=signal.dims,
        coords=signal.coords,
    )
    field = signal + noise * np.sqrt(10 ** (-snr / 10) / 2)
    image = field.rolling(x=3, y=3, center=True, min_periods=1).mean()
    return xr.Dataset(
        {
            "image": image.chunk(x=-1, y=-1, time=-1, trial=batch_size),
            "density": xr.full_like(field, 20),
        },
        coords=coordinates,
        attrs={} if center is None else {"center": center},
    )
