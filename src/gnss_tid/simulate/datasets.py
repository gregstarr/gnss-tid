"""Reconstruction, generating parameters, and gap masks for synthetic images."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

from .geometry import GNSSSamples, GridSamples, PreparedGeometry, assign_master_slots
from .physics import (
    GaussianEnvelope,
    PlanarWave,
    RandomFieldEnvelope,
    Scenario,
    _trial_index,
    select_scenario_trials,
)


def _record_noise(data: xr.Dataset, field: xr.DataArray) -> None:
    """Keep the measurement noise level through grid and point reconstruction.

    Args:
        data: Output image and density on (trial, time, y, x) with global trial IDs.
        field: Input dTEC on the same grid or (trial, obs) with matching trial IDs.

    Returns:
        None. Sets noise_std_tecu on data as a trial coordinate or scalar attribute.
    """
    if "noise_std_tecu" in field.coords:
        data.coords["noise_std_tecu"] = field.noise_std_tecu.variable
    else:
        data.attrs["noise_std_tecu"] = field.attrs.get("noise_std_tecu", 0.0)


def build_grid_dataset(
    samples: GridSamples,
    field: xr.DataArray,
    scenario: Scenario,
    *,
    density_constant: int = 20,
    smooth_pixels: int = 0,
    output_dtype: str = "float32",
) -> xr.Dataset:
    """Build the canonical grid dataset directly from evaluated values.

    Converts the evaluated dTEC to ``image(trial, time, y, x)`` without
    interpolation. ``density`` is a constant compatibility field (a
    placeholder, not a real GNSS sample count). An optional rolling-mean
    spatial smoothing (the legacy 3x3 behavior at ``smooth_pixels=3``) is
    applied when requested; new physical-control experiments should leave
    it off.

    Args:
        samples: Grid sample geometry providing the coordinate arrays.
        field: Evaluated (noisy) dTEC with dims ``(trial, time, y, x)``.
        scenario: Scenario owning the generating parameters; its per-source
            truth fields are attached as coordinates indexed by
            ``(trial, source)``.
        density_constant: Constant density value (placeholder).
        smooth_pixels: Rolling-mean window side in pixels for optional
            spatial smoothing; 0 disables it.
        output_dtype: dtype for the persisted ``image`` variable.

    Returns:
        Dataset with ``image(trial, time, y, x)`` (dTEC in TECU, cast to
        ``output_dtype``), ``density(trial, time, y, x)`` (constant), and
        per-source truth coordinates and aliases (trial only for one source) on ``(trial, source)``.
        Attributes record the TEC convention and grid provenance.
    """
    image = field.drop_vars(
        [name for name in field.coords if name.startswith("_sample_position_")]
    ).astype(output_dtype)
    density = xr.ones_like(image) * density_constant
    data = xr.Dataset(
        {"image": image, "density": density},
        coords={
            "x": samples.x.coords["x"],
            "y": samples.y.coords["y"],
            "time": samples.time,
        },
    )
    data = _attach_truth(data, scenario)
    _record_noise(data, field)
    data.attrs.update(
        sampler_type="grid",
        scenario_reference_time=str(scenario.reference_time),
    )
    if samples.cell_area_km2 is not None:
        data.attrs["grid_cell_area_km2"] = samples.cell_area_km2
    data["image"].attrs.update(
        {
            "units": "TECU",
            "long_name": "shell-equivalent dTEC, no slant mapping",
            "smoothing": f"rolling mean {smooth_pixels}x{smooth_pixels}"
            if smooth_pixels
            else "none",
        }
    )
    data["density"].attrs["comment"] = (
        "constant compatibility placeholder, not a real GNSS sample count"
    )
    if smooth_pixels:
        image_smooth = (
            data["image"]
            .rolling(x=smooth_pixels, y=smooth_pixels, center=True, min_periods=1)
            .mean()
        )
        data["image"] = image_smooth.astype(output_dtype)
    return data


def _attach_truth(data: xr.Dataset, scenario: Scenario) -> xr.Dataset:
    """Attach generating-parameter truth fields to a dataset.

    Args:
        data: Dataset with an explicit small ``trial`` index and arbitrary
            lazy data variables (normally image/density on trial,time,y,x).
        scenario: Scenario owning compact scalar or labeled trial parameters.

    Returns:
        Dataset with per-source truth coordinates on ``(trial, source)``:
        wave type, wavelength (km), period (seconds), phase (rad),
        direction (rad, planar), packet bearing (rad), center (km), amplitude (TECU), envelope
        parameters, and random-field correlation scales. The unsigned
        random_field_seed is meaningful only for RandomFieldEnvelope sources.
        Aliases lam (km),
        tau (minutes) and dir (rad, NaN for circular waves) keep the source
        axis for multiple sources and use only trial for a single source. Numerical
        payloads remain lazy and are selected by global trial labels; only
        eager dimension indexes and small string metadata are read eagerly.
    """
    if not scenario.sources:
        return data
    trials = _trial_index(data["trial"])
    scenario = select_scenario_trials(scenario, trials)
    trial_axis = xr.DataArray(trials.to_numpy(), dims="trial", coords={"trial": trials})
    n_sources = len(scenario.sources)

    def to_trial_indexed(values):
        """Broadcast scalar values along trial, or select to trial labels.

        Args:
            values: Scalar or trial-indexed xarray/NumPy values.

        Returns:
            Lazy-capable DataArray on ``trial`` aligned to the dataset labels.
        """
        if isinstance(values, xr.DataArray):
            if any(dim != "trial" for dim in values.dims):
                raise ValueError("truth parameters require scalar or trial dimensions")
        elif np.ndim(values) != 0:
            raise ValueError("non-scalar truth parameters require explicit trial labels")
        else:
            values = xr.DataArray(values)
        if values.dtype.kind in "biufc":
            values = values.astype(float)
        return xr.broadcast(values, trial_axis)[0].transpose("trial")

    fields: dict[str, list] = {}
    for _i, source in enumerate(scenario.sources):
        wave = source.wave
        fields.setdefault("wave_type", []).append(type(wave).__name__)
        fields.setdefault("wavelength_km", []).append(
            to_trial_indexed(wave.wavelength_km)
        )
        fields.setdefault("period_s", []).append(to_trial_indexed(wave.period_s))
        fields.setdefault("phase_rad", []).append(to_trial_indexed(wave.phase_rad))
        fields.setdefault("center_x_km", []).append(to_trial_indexed(wave.center_km[0]))
        fields.setdefault("center_y_km", []).append(to_trial_indexed(wave.center_km[1]))
        if isinstance(wave, PlanarWave):
            fields.setdefault("direction_rad", []).append(
                to_trial_indexed(wave.direction_rad)
            )
        else:
            fields.setdefault("direction_rad", []).append([np.nan] * len(trials))
        env = source.envelope
        fields.setdefault("envelope_type", []).append(
            type(env).__name__ if env is not None else "None"
        )
        if isinstance(env, GaussianEnvelope):
            fields.setdefault("packet_direction_rad", []).append(
                to_trial_indexed(wave.direction_rad)
            )
            fields.setdefault("sigma_u_km", []).append(to_trial_indexed(env.sigma_u_km))
            fields.setdefault("sigma_v_km", []).append(to_trial_indexed(env.sigma_v_km))
            fields.setdefault("speed_ratio", []).append(to_trial_indexed(env.speed_ratio))
            fields.setdefault("center_u_km", []).append(to_trial_indexed(env.center_u_km))
            fields.setdefault("spreading_time_s", []).append(
                to_trial_indexed(env.spreading_time_s)
                if env.spreading_time_s is not None
                else [np.nan] * len(trials)
            )
        else:
            for name in (
                "packet_direction_rad",
                "sigma_u_km",
                "sigma_v_km",
                "speed_ratio",
                "center_u_km",
                "spreading_time_s",
            ):
                fields.setdefault(name, []).append([np.nan] * len(trials))
        if isinstance(env, RandomFieldEnvelope):
            fields.setdefault("correlation_length_km", []).append(
                to_trial_indexed(env.correlation_length_km)
            )
            fields.setdefault("correlation_time_s", []).append(
                to_trial_indexed(env.correlation_time_s)
            )
            fields.setdefault("coverage", []).append(to_trial_indexed(env.coverage))
        else:
            fields.setdefault("correlation_length_km", []).append([np.nan] * len(trials))
            fields.setdefault("correlation_time_s", []).append([np.nan] * len(trials))
            fields.setdefault("coverage", []).append([np.nan] * len(trials))
        # A NaN sentinel promotes mixed scenarios to float and rounds seeds
        # above 2**53. Envelope type already identifies absent seeds.
        seed = env.seed if isinstance(env, RandomFieldEnvelope) else 0
        fields.setdefault("random_field_seed", []).append(
            xr.broadcast(xr.DataArray(seed).astype(np.uint64), trial_axis)[0]
        )
        fields.setdefault("amplitude_tecu", []).append(
            to_trial_indexed(source.amplitude_tecu)
        )

    units = {
        "wavelength_km": "km",
        "period_s": "s",
        "phase_rad": "rad",
        "direction_rad": "rad",
        "packet_direction_rad": "rad",
        "center_x_km": "km",
        "center_y_km": "km",
        "sigma_u_km": "km",
        "sigma_v_km": "km",
        "center_u_km": "km",
        "spreading_time_s": "s",
        "correlation_length_km": "km",
        "correlation_time_s": "s",
        "amplitude_tecu": "TECU",
        "speed_ratio": "1",
    }
    coordinates = {}
    for name, values in fields.items():
        pieces = []
        for value in values:
            if not isinstance(value, xr.DataArray):
                value = (
                    xr.DataArray(value, dims="trial", coords={"trial": trials})
                    if np.ndim(value)
                    else to_trial_indexed(value)
                )
            pieces.append(value)
        coord = (
            xr.concat(
                pieces,
                dim=xr.IndexVariable("source", np.arange(n_sources)),
                coords="minimal",
                compat="override",
                join="exact",
            )
            .transpose("trial", "source")
            .rename(name)
        )
        if name in units:
            coord.attrs["units"] = units[name]
        coordinates[name] = coord

    for alias, name in (
        ("lam", "wavelength_km"),
        ("tau", "period_s"),
        ("dir", "direction_rad"),
    ):
        values = coordinates[name]
        coordinates[alias] = (
            values.isel(source=0, drop=True) if n_sources == 1 else values
        )
    coordinates["tau"] = coordinates["tau"] / 60
    coordinates["tau"].attrs["units"] = "minutes"
    return data.assign_coords(coordinates)


# ---------------------------------------------------------------------------
# GNSS image builder and gap masking
# ---------------------------------------------------------------------------


def build_gnss_dataset(
    samples: GNSSSamples | PreparedGeometry,
    field: xr.DataArray,
    scenario: Scenario,
    image_maker,
    *,
    window: int = 1,
    step: int = 1,
    schedule: np.ndarray | None = None,
    output_dtype: str = "float32",
    memory_budget_bytes: int = 512 * 1024**2,
) -> xr.Dataset:
    """Build a lazy complete-frame interpolation graph without evaluating TEC.

    Prepared geometry supplies canonical observation ordering and compact slot
    offsets. Each window consolidates only its own observation core; independent
    windows/trial chunks remain independently schedulable. Built-in makers share
    one geometry-only density task per window. No field or interpolation task is
    executed here. The eager GNSSSamples adapter inspects only its pandas table.

    Args:
        samples: PreparedGeometry with aligned lazy x/y arrays, master schedule,
            and slot offsets, or eager :class:`GNSSSamples` compatibility input.
        field: Noisy dTEC with dims ``(trial, obs)``, aligned to
            ``samples.obs`` rows.
        scenario: Scenario owning the generating parameters; truth fields
            are attached to the output.
        image_maker: Initialized :class:`gnss_tid.image.ImageMakerBase`
            (constructed with the same ``Local2D`` projection; use
            ``hp_freq=None`` for controlled experiments). Custom callables must
            expose fixed ``shape``, ``xp``, and ``yp`` metadata and return
            concrete Dataset frames; only separate-kernel makers reuse density.
        window: Positive count of master raw-epoch slots per window
            (single-epoch windows are the default).
        step: Positive count of slots between window starts.
        schedule: Optional master requested raw-epoch axis; when supplied,
            windows keep empty slots and logical labels from this schedule
            instead of surviving unique timestamps.
        output_dtype: dtype for the persisted ``image`` variable.
        memory_budget_bytes: Positive input/output block warning threshold;
            interpolation workspace must also fit on a worker. No global
            observation-axis rechunk or eager interpolation probe is used.

    Returns:
        Dataset with ``image(trial, time, y, x)`` and
        ``density(trial, time, y, x)`` on the full requested image-time
        axis (window start times), plus per-source truth coordinates. A
        wholly missing window has lazy NaN image and zero density. Spatial
        coordinates are eager maker metadata; only complete master-slot windows
        are retained. Built-in makers also return measurement_count on the
        same grid, before smoothing. Physical shell altitude is omitted for
        Cartesian samples.

    Raises:
        ValueError: If the window or step is not a positive count.
        RuntimeError: If every window is missing.
    """
    import logging

    if (
        isinstance(window, (bool, np.bool_))
        or isinstance(step, (bool, np.bool_))
        or not isinstance(window, (int, np.integer))
        or not isinstance(step, (int, np.integer))
        or window <= 0
        or step <= 0
    ):
        raise ValueError("window and step must be positive counts of master slots")
    if set(field.dims) != {"trial", "obs"}:
        raise ValueError("field must have dimensions (trial, obs)")
    shape = getattr(image_maker, "shape", None)
    xp, yp = getattr(image_maker, "xp", None), getattr(image_maker, "yp", None)
    if shape is None or xp is None or yp is None or tuple(shape) != (len(yp), len(xp)):
        raise ValueError(
            "initialized image maker must expose matching shape, xp, and yp metadata"
        )
    shape = tuple(shape)
    dtype = np.dtype(output_dtype)
    if dtype.kind != "f":
        raise ValueError("output_dtype must be floating point for missing images")
    if memory_budget_bytes <= 0:
        raise ValueError("memory_budget_bytes must be positive")

    if hasattr(samples, "slot_offsets"):
        epochs = np.asarray(samples.schedule)
        if schedule is not None and not np.array_equal(epochs, np.asarray(schedule)):
            raise ValueError("schedule must match prepared geometry schedule")
        offsets = np.asarray(samples.slot_offsets)
        x, y = samples.x, samples.y
        values = da.asarray(field.transpose("trial", "obs").data)
        trial_chunk = getattr(getattr(samples, "chunks", None), "trial", 1)
    else:
        # Explicitly eager public compatibility boundary: only table metadata,
        # never forward-model or interpolation payloads, is inspected here.
        obs = samples.obs
        times = pd.to_datetime(obs["time"]).to_numpy()
        if schedule is None:
            schedule = getattr(samples, "schedule", None)
        epochs = np.unique(times) if schedule is None else np.asarray(schedule)
        if not len(epochs):
            raise RuntimeError("GNSS image generation produced no valid windows")
        if "master_slot" in obs and schedule is not None:
            slots = obs["master_slot"].to_numpy(dtype=int)
        else:
            slots, _ = assign_master_slots(times, epochs)
        order = np.flatnonzero((slots >= 0) & (slots < len(epochs)))
        order = order[np.argsort(slots[order], kind="stable")]
        offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(slots[order], minlength=len(epochs))))
        )
        x = da.from_array(obs["x"].to_numpy()[order], chunks=65536)
        y = da.from_array(obs["y"].to_numpy()[order], chunks=65536)
        values = da.asarray(field.transpose("trial", "obs").data)[:, order]
        trial_chunk = 1
    if field.sizes["obs"] != (
        sum(samples.partition_lengths)
        if hasattr(samples, "slot_offsets")
        else len(samples.obs)
    ):
        raise ValueError("field observation length does not match geometry")
    if len(epochs) and (
        pd.Index(epochs).has_duplicates or not pd.Index(epochs).is_monotonic_increasing
    ):
        raise ValueError("schedule must be unique and increasing")
    starts = list(range(0, len(epochs) - window + 1, step))
    if not starts or not any(offsets[s + window] > offsets[s] for s in starts):
        raise RuntimeError("GNSS image generation produced no valid windows")
    values = values.rechunk({0: trial_chunk})
    trial_values = field.get_index("trial").to_numpy()
    images, densities, counts = [], [], []
    reuse_density = callable(getattr(image_maker, "image_only", None)) and callable(
        getattr(image_maker, "get_data_density", None)
    )
    keep_counts = reuse_density and callable(
        getattr(image_maker, "density_and_counts", None)
    )
    frame_shape = (field.sizes["trial"], *shape)
    frame_chunks = (values.chunks[0], (shape[0],), (shape[1],))
    labels = xr.DataArray(trial_values, dims="trial").chunk({"trial": values.chunks[0]})
    options = {
        "input_core_dims": [["obs"], ["obs"], ["obs"], []],
        "output_core_dims": [["y", "x"]] * (1 if reuse_density else 2),
        "dask": "parallelized",
        "vectorize": False,
        "output_dtypes": [dtype] if reuse_density else [dtype, float],
        "dask_gufunc_kwargs": {
            "output_sizes": {"y": shape[0], "x": shape[1]},
            "allow_rechunk": False,
        },
    }
    for start in starts:
        lo, hi = int(offsets[start]), int(offsets[start + window])
        if hi == lo:
            images.append(da.full(frame_shape, np.nan, chunks=frame_chunks, dtype=dtype))
            densities.append(da.zeros(frame_shape, chunks=frame_chunks, dtype=float))
            if keep_counts:
                counts.append(da.zeros(frame_shape, chunks=frame_chunks, dtype=np.int32))
            continue
        estimated_bytes = (hi - lo) * (16 + 8 * max(values.chunks[0])) + np.prod(
            shape
        ) * 16 * max(values.chunks[0])
        if estimated_bytes > memory_budget_bytes:
            logging.getLogger(__name__).warning(
                "Image window %s requires at least %s bytes excluding interpolation workspace; reduce trial chunks/concurrency or window size (budget %s bytes)",
                epochs[start],
                estimated_bytes,
                memory_budget_bytes,
            )
        xx = xr.DataArray(x[lo:hi].rechunk(-1), dims="obs")
        yy = xr.DataArray(y[lo:hi].rechunk(-1), dims="obs")
        block = xr.DataArray(values[:, lo:hi].rechunk({1: -1}), dims=("trial", "obs"))
        result = xr.apply_ufunc(
            _image_trial_block,
            block,
            xx,
            yy,
            labels,
            kwargs={
                "maker": image_maker,
                "time": epochs[start],
                "dtype": dtype,
                "image_only": reuse_density,
            },
            **options,
        )
        if reuse_density:
            image = result.data
            support = xr.apply_ufunc(
                _image_density_block,
                xx,
                yy,
                input_core_dims=[["obs"], ["obs"]],
                output_core_dims=[["y", "x"]] * (2 if keep_counts else 1),
                kwargs={"maker": image_maker, "time": epochs[start]},
                dask="parallelized",
                output_dtypes=[float, np.int32] if keep_counts else [float],
                dask_gufunc_kwargs=options["dask_gufunc_kwargs"],
            )
            if keep_counts:
                support, count = support
                counts.append(
                    da.broadcast_to(count.data, frame_shape).rechunk(frame_chunks)
                )
            density = da.broadcast_to(support.data, frame_shape).rechunk(frame_chunks)
        else:
            image, density = (a.data for a in result)
        images.append(image)
        densities.append(density)
    data = xr.Dataset(
        {
            "image": (("trial", "time", "y", "x"), da.stack(images, axis=1)),
            "density": (("trial", "time", "y", "x"), da.stack(densities, axis=1)),
        },
        coords={
            "trial": trial_values,
            "time": epochs[starts],
            "y": yp,
            "x": xp,
        },
    )
    data.attrs.update(
        {name: value for name, value in field.attrs.items() if name.startswith("rng_")}
    )
    _record_noise(data, field)
    data.attrs.update(
        scenario_reference_time=str(scenario.reference_time),
        image_window=window,
        image_step=step,
    )
    if keep_counts:
        data["measurement_count"] = (data.image.dims, da.stack(counts, axis=1))
        data["measurement_count"].attrs.update(
            radius_km=float(image_maker.neighbor_radius),
            long_name="Observations inside the pixel neighborhood per image window",
        )
    data["image"].attrs.update(
        {
            "units": "TECU",
            "long_name": "shell-equivalent dTEC reconstructed at IPPs, no slant mapping",
        }
    )
    if np.isfinite(samples.true_height_km):
        data["image"].attrs["reconstruction_height_km"] = samples.true_height_km
        data.attrs["geometry"] = "thin_shell"
    else:
        data.attrs["geometry"] = "cartesian"
        data["image"].attrs["long_name"] = (
            "Cartesian dTEC interpolation, no physical shell"
        )
    data = _attach_truth(data, scenario)
    return data


def _image_trial_block(tec, x, y, trials, *, maker, time, dtype, image_only):
    """Execute concrete trial frames for one window without nested Dask work.

    Args:
        tec: NumPy values with shape ``(trial, obs)``.
        x, y: Complete NumPy observation coordinates for this window.
        trials: Global labels of the concrete trial block.
        maker: Immutable initialized image maker with fixed grid metadata.
        time: Window label for execution error context.
        dtype: Floating output image dtype.
        image_only: Whether to use the separate interpolation kernel.

    Returns:
        Image block ``(trial, y, x)``, or image/density blocks for custom makers.
    """
    images, densities = [], []
    for values, trial in zip(tec, np.atleast_1d(trials), strict=True):
        try:
            if image_only:
                image = maker.image_only(x, y, values)
            else:
                result = maker(x, y, values)
                image = result["image"].data
                density = result["density"].data
                if isinstance(density, da.Array) or density.shape != tuple(maker.shape):
                    raise ValueError(
                        "image maker must return concrete density with declared shape"
                    )
                densities.append(np.asarray(density, dtype=float))
            if isinstance(image, da.Array) or image.shape != tuple(maker.shape):
                raise ValueError(
                    "image maker must return concrete image with declared shape"
                )
            images.append(np.asarray(image, dtype=dtype))
        except Exception as exc:
            raise RuntimeError(
                f"Image interpolation failed for window {time}, trial {trial}: {exc}"
            ) from exc
    image = np.stack(images)
    return image if image_only else (image, np.stack(densities))


def _image_density_block(x, y, *, maker, time):
    """Compute geometry-only density once for a concrete window.

    Args:
        x, y: Complete NumPy window observation coordinates.
        maker: Initialized immutable maker with neighbor-radius settings.
        time: Window label for execution error context.

    Returns:
        NumPy smoothed density on the complete ``(y, x)`` grid. Built-in
        makers also return raw counts in a second array of the same shape.
    """
    try:
        if callable(getattr(maker, "density_and_counts", None)):
            return maker.density_and_counts(x, y, maker.neighbor_radius)
        density = maker.get_data_density(x, y, maker.neighbor_radius).data
        if isinstance(density, da.Array) or density.shape != tuple(maker.shape):
            raise ValueError(
                "density kernel must return concrete density with declared shape"
            )
        return np.asarray(density, dtype=float)
    except Exception as exc:
        raise RuntimeError(f"Image density failed for window {time}: {exc}") from exc


def apply_gap_mask(
    params: xr.Dataset,
    data: xr.Dataset,
    smooth_win: int = 9,
) -> xr.Dataset:
    """Mark estimates affected by missing frames as NaN.

    A wholly missing frame is identifiable from all-zero density or an
    entirely nonfinite image; an otherwise supported zero signal is never
    classified as missing. The detector turns zero-density frames into zero
    FFTs, so phase products crossing them have angle zero and bias
    neighboring smoothed estimates. The mask derives from the exact
    forward-difference and ``_rolling_freq_stats()`` support for
    ``smooth_win``; affected ``period``, ``wavelength``, and
    ``phase_velocity`` values are marked NaN after estimation.

    Args:
        params: Estimator output with dims ``(trial, time, py, px)`` and unique
            trial/time indexes; reordered or subset image labels are supported.
        data: Image dataset with ``image``, ``density`` and optional
            ``measurement_count`` on (trial, time, y, x)
            and unique trial/time indexes. Auxiliary truth coords are discarded
            from the mask. Payloads may be Dask-backed; none execute here.
        smooth_win: Odd rolling-window length used by the estimator's
            frequency smoothing.

    Returns:
        Dataset with gap-affected ``period``, ``wavelength``, and
        ``phase_velocity`` values set to NaN lazily; other variables, coordinates,
        floating/complex dtypes and attributes are preserved. Uses exactly the
        union of shifted missingness and rolling missingness, not its dilation.

    Raises:
        ValueError: If smoothing is not positive odd or estimator trial/time
            labels are duplicated or absent from the image indexes.
    """
    if (
        isinstance(smooth_win, (bool, np.bool_))
        or not isinstance(smooth_win, (int, np.integer))
        or smooth_win <= 0
        or smooth_win % 2 != 1
    ):
        raise ValueError("smooth_win must be a positive odd integer")
    if "density" not in data:
        return params
    density = data.get("measurement_count", data["density"])
    # a wholly missing frame has zero density everywhere (no available
    # simulated measurements); sparse images legitimately contain zero
    # pixels at poorly supported grid points, so "any pixel is zero" must
    # not classify a frame as missing
    missing = ~(density > 0).any(dim=("y", "x"))
    missing = missing | ~np.isfinite(data["image"]).any(dim=("y", "x"))
    # Discard auxiliary truth coordinates before alignment with estimator labels.
    missing = xr.DataArray(
        missing.data,
        dims=("trial", "time"),
        coords={dim: data[dim] for dim in ("trial", "time")},
    )
    for dim in ("trial", "time"):
        source, target = missing.get_index(dim), params.get_index(dim)
        if (
            source.has_duplicates
            or target.has_duplicates
            or not target.isin(source).all()
        ):
            raise ValueError(f"gap mask {dim} labels are missing or incompatible")

    # forward-difference support: freq[t] uses frames t and t-1
    diff_affected = missing | missing.shift(time=1, fill_value=False)
    # centered rolling mean/std support for smooth_win
    roll_affected = missing.rolling(time=smooth_win, center=True, min_periods=1).max()
    affected = (diff_affected | (roll_affected > 0)).sel(
        trial=params["trial"], time=params["time"]
    )
    out = params.copy()
    for name in ("period", "wavelength", "phase_velocity"):
        if name in out:
            out[name] = out[name].where(~affected)
    return out
