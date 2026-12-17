"""Reconstruct analytical truth at image pixels from compact source coordinates."""

import dask.array as da
import numpy as np
import xarray as xr

from .geometry import _DEFAULT_CHUNKS, ChunkPolicy
from .physics import (
    CircularWave,
    GaussianEnvelope,
    PlanarWave,
    RandomFieldEnvelope,
    Source,
)


def _restore_source(params: xr.Dataset) -> Source:
    """Reconstruct one source using the same physical classes as generation.

    Args:
        params: One source's compact fields from _attach_truth on (trial,)
            with global trial labels. Wave/envelope kinds, optional-field
            presence, random seed and motion are fixed across a scenario.

    Returns:
        Source with labeled trial-varying physical parameters.
    """
    # Structural choices are shared by all trials of a source. Read only the
    # first row to dispatch, leaving trial-varying numeric parameters lazy.
    metadata = (
        params[
            [
                "wave_type",
                "envelope_type",
                "sigma_v_km",
                "spreading_time_s",
                "random_field_motion",
                "random_field_seed",
            ]
        ]
        .isel(trial=0)
        .compute()
    )

    def optional(name: str) -> xr.DataArray | None:
        """Restore a Gaussian parameter from its NaN sentinel.

        Args:
            name: Optional width or spreading time coordinate name.

        Returns:
            Values on (trial,) indexed by global trial IDs, or None if absent.
        """
        return None if np.isnan(metadata[name].item()) else params[name]

    common = {
        "wavelength_km": params.wavelength_km,
        "period_s": params.period_s,
        "center_km": (params.center_x_km, params.center_y_km),
        "phase_rad": params.phase_rad,
    }
    kind = metadata.wave_type.item()
    if kind == "PlanarWave":
        wave = PlanarWave(**common, direction_rad=params.direction_rad)
    elif kind == "CircularWave":
        wave = CircularWave(**common)
    else:
        raise ValueError(f"Unsupported wave_type {kind!r}")

    kind = metadata.envelope_type.item()
    if kind == "GaussianEnvelope":
        envelope = GaussianEnvelope(
            params.sigma_u_km,
            optional("sigma_v_km"),
            params.speed_ratio,
            params.center_u_km,
            optional("spreading_time_s"),
        )
    elif kind == "RandomFieldEnvelope":
        envelope = RandomFieldEnvelope(
            params.correlation_length_km,
            params.correlation_time_s,
            params.coverage,
            metadata.random_field_motion.item(),
            int(metadata.random_field_seed.item()),
        )
    elif kind == "None":
        envelope = None
    else:
        raise ValueError(f"Unsupported envelope_type {kind!r}")
    return Source(wave, envelope, params.amplitude_tecu)


def _source_grid(
    source: Source, grid: xr.DataArray, seconds: xr.DataArray, noise: float
) -> xr.Dataset:
    """Compute local source truth before noise, interpolation or filtering.

    Args:
        source: Source with compact trial parameters.
        grid: Zero template on (trial, time, y, x) with labeled trial IDs,
            timestamps and local Cartesian x/y in km.
        seconds: Elapsed seconds on (time,) with the same datetime coordinate.
        noise: Measurement standard deviation in TECU.

    Returns:
        Dataset on the grid's four labeled dimensions with wavelength_km,
        period_s, speed_m_s, direction_rad, phase_rad, envelope,
        local_amplitude_tecu, source_dtec and snr_db.
    """
    x = grid.x.chunk(x=grid.chunksizes["x"])
    y = grid.y.chunk(y=grid.chunksizes["y"])
    wave = source.wave
    phase, envelope = source.phase_and_envelope(x, y, seconds)
    if isinstance(wave, CircularWave):
        dx = x - wave.center_km[0]
        dy = y - wave.center_km[1]
        direction = np.arctan2(dy, dx).where((dx != 0) | (dy != 0))
    else:
        direction = wave.direction_rad
    amplitude = source.amplitude_tecu * envelope
    power = amplitude**2 / 2
    if noise:
        # Avoid evaluating log(0) in a Dask worker. Zero power has -inf dB.
        snr = xr.where(
            power == 0, -np.inf, 10 * np.log10(power.where(power > 0) / noise**2)
        )
    else:
        snr = xr.where(power == 0, np.nan, np.inf)
    fields = {
        "wavelength_km": (wave.wavelength_km, "km"),
        "period_s": (wave.period_s, "s"),
        "speed_m_s": (1000 * wave.wavelength_km / wave.period_s, "m/s"),
        "direction_rad": (direction, "rad"),
        "phase_rad": (phase, "rad"),
        "envelope": (envelope, "1"),
        "local_amplitude_tecu": (amplitude, "TECU"),
        "source_dtec": (amplitude * np.cos(phase), "TECU"),
        "snr_db": (snr, "dB"),
    }
    return xr.Dataset(
        {
            name: (grid + value).assign_attrs(units=unit)
            for name, (value, unit) in fields.items()
        }
    )


def grid_truth(
    images: xr.Dataset, *, chunks: ChunkPolicy = _DEFAULT_CHUNKS
) -> xr.Dataset:
    """Evaluate physical truth lazily at every image pixel and window start.

    Args:
        images: Synthetic dataset (e.g. xr.open_zarr of images.zarr) with
            image and density on (trial, time, y, x), integer trial IDs,
            datetime time, km y/x, source parameters on (trial, source),
            scenario_reference_time and noise_std_tecu attributes. Preserve
            dimensions when subsetting. Point runs can have measurement_count
            on the image grid with a radius_km attribute.
        chunks: Block sizes for the calculated truth fields.

    Returns:
        Dataset with the same grid coordinates. wavelength_km, period_s,
        speed_m_s (phase speed), direction_rad (undefined at a circular
        origin), phase_rad, envelope, local_amplitude_tecu, source_dtec and
        snr_db have dimensions (trial, source, time, y, x). SNR uses each
        carrier's local cycle-mean power divided by measurement noise variance.
        clean_dtec is the coherent sum, and density is the detector support,
        both on (trial, time, y, x). New stores also provide measurement_count
        and measurement_density (observations/km² per window) on that grid.
        A noise control has zero clean_dtec and no per-source variables.
        Only compact metadata is read eagerly. No image values are needed.
    """
    dims = ("trial", "time", "y", "x")
    if images.image.dims != dims or not images.sizes["trial"]:
        raise ValueError(
            "Keep nonempty trial and all time/y/x dimensions when selecting images"
        )
    if "wave_type" in images.coords and "source" not in images.dims:
        raise ValueError("Preserve the source dimension, e.g. sel(source=[0])")
    reference = np.datetime64(images.attrs["scenario_reference_time"])
    noise = float(images.attrs["noise_std_tecu"])
    grid = xr.DataArray(
        da.zeros(images.image.shape, chunks=tuple(getattr(chunks, dim) for dim in dims)),
        dims=dims,
        coords={dim: images[dim].variable for dim in dims},
    )
    result = xr.Dataset(
        {"density": images.density.reset_coords(drop=True)},
        attrs={"scenario_reference_time": str(reference), "noise_std_tecu": noise},
    )
    if "measurement_count" in images:
        count = images.measurement_count.reset_coords(drop=True)
        area = np.pi * count.attrs["radius_km"] ** 2
    elif images.attrs.get("sampler_type") == "grid":
        count = xr.ones_like(grid, dtype=np.int32)
        area = images.attrs.get("grid_cell_area_km2")
        if area is None and min(grid.sizes["x"], grid.sizes["y"]) > 1:
            area = abs(
                float(np.diff(grid.x.values[:2])[0] * np.diff(grid.y.values[:2])[0])
            )
    else:
        # Older scattered stores only retain smoothed detector support.
        count = None
    if count is not None:
        result["measurement_count"] = count
        if area is not None:
            result["measurement_density"] = (count / area).assign_attrs(
                units="observations/km²",
                area_km2=area,
                long_name="Measurement density per image window",
            )
    if not images.sizes.get("source", 0):
        result["clean_dtec"] = grid.assign_attrs(units="TECU")
        return result

    params = xr.Dataset(
        {
            name: value.variable
            for name, value in images.coords.items()
            if value.dims == ("trial", "source")
        },
        coords={"trial": images.trial.variable, "source": images.source.variable},
    ).chunk(trial=chunks.trial)
    seconds = ((grid.time - reference) / np.timedelta64(1, "s")).chunk(time=chunks.time)
    layers = [
        _source_grid(
            _restore_source(params.isel(source=i, drop=True)), grid, seconds, noise
        )
        for i in range(params.sizes["source"])
    ]
    truth = xr.concat(layers, dim=params.source).transpose(
        "trial", "source", "time", "y", "x"
    )
    result.update(truth)
    result.snr_db.attrs["long_name"] = (
        "Local cycle-mean signal power relative to measurement noise"
    )
    result["clean_dtec"] = truth.source_dtec.sum("source", skipna=False).assign_attrs(
        units="TECU"
    )
    return result
