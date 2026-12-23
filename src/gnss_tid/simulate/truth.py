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
    packet_axes,
)


def _evaluate_source(params: xr.Dataset, x, y, seconds):
    """Reconstruct one source using the saved envelope convention.

    Args:
        params: One source's compact fields from _attach_truth on (trial,)
            with global trial labels, including each realization seed.
        x: Pixel positions in km on x.
        y: Pixel positions in km on y.
        seconds: Relative seconds on the datetime time coordinate.

    Returns:
        Wave, phase and gain broadcastable to (trial, time, y, x) with input labels.
    """
    # Structural choices are shared by all trials of a source. Read only the
    # first row to dispatch, leaving trial-varying numeric parameters lazy.
    legacy = "random_field_motion" in params
    fields = ["wave_type", "envelope_type", "spreading_time_s"]
    if legacy:
        fields.extend(["sigma_v_km", "random_field_motion", "random_field_seed"])
    metadata = params[fields].isel(trial=0).compute()
    kind_env = metadata.envelope_type.item()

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
        bearing = (
            params.packet_direction_rad
            if kind_env == "GaussianEnvelope" and not legacy
            else 0.0
        )
        wave = CircularWave(**common, direction_rad=bearing)
    else:
        raise ValueError(f"Unsupported wave_type {kind!r}")

    kind = kind_env
    if kind == "GaussianEnvelope":
        ts = (
            None
            if np.isnan(metadata.spreading_time_s.item())
            else params.spreading_time_s
        )
        # Read-only compatibility for saved annuli and longitudinal bands.
        if legacy and (
            isinstance(wave, CircularWave) or np.isnan(metadata.sigma_v_km.item())
        ):
            u, _ = _legacy_axes(wave, x, y)
            factor = 1 if ts is None else np.sqrt(1 + (seconds / ts) ** 2)
            center = (
                params.center_u_km
                + params.speed_ratio * (wave.wavelength_km / wave.period_s) * seconds
            )
            gain = np.exp(
                -0.5 * ((u - center) / (params.sigma_u_km * factor)) ** 2
            ) / np.sqrt(factor)
            return wave, wave.phase(x, y, seconds), gain
        envelope = GaussianEnvelope(
            params.sigma_u_km,
            params.sigma_v_km,
            params.speed_ratio,
            params.center_u_km,
            ts,
        )
    elif kind == "RandomFieldEnvelope":
        seed = params.random_field_seed
        if legacy and seed.dtype.kind == "f":
            # Early stores used a single seed per source and NaN for other
            # envelope types, promoting the whole coordinate to float.
            value = metadata.random_field_seed.item()
            if not value.is_integer() or not 0 <= value < 2**53:
                raise ValueError("Cannot recover an exact legacy random field seed")
            seed = int(value)
        envelope = RandomFieldEnvelope(
            params.correlation_length_km,
            params.correlation_time_s,
            params.coverage,
            seed=seed,
        )
        if legacy:
            u, v = _legacy_axes(wave, x, y)
            if metadata.random_field_motion.item() == "propagating":
                u = u - (wave.wavelength_km / wave.period_s) * seconds
            return wave, wave.phase(x, y, seconds), envelope.amplitude(u, v, seconds)
    elif kind == "None":
        envelope = None
    else:
        raise ValueError(f"Unsupported envelope_type {kind!r}")
    source = Source(wave, envelope, params.amplitude_tecu)
    return wave, *source.phase_and_envelope(x, y, seconds)


def _legacy_axes(wave, x, y):
    """Recover pre-Cartesian envelope coordinates for historical stores only.

    Args:
        wave: Restored carrier with origin and optional trial coordinates.
        x: Pixel km on x.
        y: Pixel km on y.

    Returns:
        Old along and transverse km on broadcast trial and pixel coordinates.
    """
    if isinstance(wave, CircularWave):
        radius = np.hypot(x - wave.center_km[0], y - wave.center_km[1])
        return radius, 0.0 * radius
    return packet_axes(wave, x, y)


def _source_grid(
    params: xr.Dataset, grid: xr.DataArray, seconds: xr.DataArray, noise: xr.DataArray
) -> xr.Dataset:
    """Compute local source truth before noise, interpolation or filtering.

    Args:
        params: One source's saved wave and envelope fields on global trial IDs.
        grid: Zero template on (trial, time, y, x) with labeled trial IDs,
            timestamps and local Cartesian x/y in km.
        seconds: Elapsed seconds on (time,) with the same datetime coordinate.
        noise: Scalar or trial-indexed measurement SD in TECU with grid trial IDs.

    Returns:
        Dataset on the grid's four labeled dimensions with wavelength_km,
        period_s, speed_m_s, direction_rad, phase_rad, envelope,
        local_amplitude_tecu, source_dtec and snr_db.
    """
    x = grid.x.chunk(x=grid.chunksizes["x"])
    y = grid.y.chunk(y=grid.chunksizes["y"])
    wave, phase, envelope = _evaluate_source(params, x, y, seconds)
    if isinstance(wave, CircularWave):
        dx = x - wave.center_km[0]
        dy = y - wave.center_km[1]
        direction = np.arctan2(dy, dx).where((dx != 0) | (dy != 0))
    else:
        direction = wave.direction_rad
    amplitude = params.amplitude_tecu * envelope
    # Subtract in dB: squaring a small, nonzero Gaussian tail can underflow.
    # Mask zero before taking logs so Dask blocks never evaluate log10(0).
    signal_db = 20 * np.log10(abs(amplitude).where(amplitude != 0)) - 10 * np.log10(2)
    noise_db = 20 * np.log10(noise.where(noise > 0))
    snr = xr.where(
        noise > 0,
        xr.where(amplitude == 0, -np.inf, signal_db - noise_db),
        xr.where(amplitude == 0, np.nan, np.inf),
    )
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
            scenario_reference_time attribute and noise_std_tecu as either a
            scalar attribute or a coordinate on trial. Preserve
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
    grid = xr.DataArray(
        da.zeros(images.image.shape, chunks=tuple(getattr(chunks, dim) for dim in dims)),
        dims=dims,
        coords={dim: images[dim].variable for dim in dims},
    )
    result = xr.Dataset(
        {"density": images.density.reset_coords(drop=True)},
        attrs={"scenario_reference_time": str(reference)},
    )
    if "noise_std_tecu" in images.coords:
        noise = images.noise_std_tecu.reset_coords(drop=True)
        result = result.assign_coords(noise_std_tecu=noise)
    else:
        result.attrs["noise_std_tecu"] = float(images.attrs["noise_std_tecu"])
        noise = xr.DataArray(result.attrs["noise_std_tecu"])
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
        _source_grid(params.isel(source=i, drop=True), grid, seconds, noise)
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
