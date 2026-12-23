"""Reproducible measurement noise indexed by trial and sample position."""

from __future__ import annotations

import dask
import dask.array as da
import numpy as np
import xarray as xr

NOISE_TILE_SIZE = 4096
_TILES_PER_BLOCK = 16
RNG_VERSION = "pcg64-logical-tiles-v1"


def _noise_scale(value) -> float:
    """Validate a small eager measurement-noise standard deviation.

    Args:
        value: Eager numeric scalar, in TECU. Lazy or array settings are invalid.

    Returns:
        Finite nonnegative floating-point standard deviation.
    """
    data = value.data if isinstance(value, xr.DataArray) else value
    if isinstance(data, da.Array) or np.ndim(data) != 0:
        raise ValueError("noise_std_tecu must be an eager finite nonnegative scalar")
    scale = float(data)
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("noise_std_tecu must be an eager finite nonnegative scalar")
    return scale


def _noise_positions(block, *, size: int, dimension: str):
    """Validate explicit original positions without executing lazy coordinates.

    Args:
        block: Concrete integer positions in a full original sample dimension.
        size: Full logical dimension length, not the local subset length.
        dimension: Sample dimension used in validation errors.

    Returns:
        The same position block, or ValueError for out-of-range identities.
    """
    if block.dtype.kind not in "iu" or np.any(block < 0) or np.any(block >= size):
        raise ValueError(f"invalid original sample positions for {dimension}")
    return block


def _noise_block(block, *, seed, trials, scale, block_info=None):
    """Draw multiple independent logical tiles in one Dask block.

    Args:
        block: Shape-only NumPy block with dimensions (trial, sample).
        seed: Root measurement seed.
        trials: Eager one-dimensional global integer trial identities.
        scale: Finite nonnegative standard deviation in TECU.
        block_info: Dask block location supplied at execution.

    Returns:
        NumPy float64 noise block; partial final tiles retain full-tile draws.
    """
    trial_bounds, sample_bounds = block_info[None]["array-location"]
    first_tile = sample_bounds[0] // NOISE_TILE_SIZE
    result = np.empty(block.shape, dtype=float)
    for row, label in zip(result, trials[slice(*trial_bounds)], strict=True):
        for offset in range(0, row.size, NOISE_TILE_SIZE):
            tile = first_tile + offset // NOISE_TILE_SIZE
            stream = np.random.SeedSequence([int(seed), 4, 1, int(label), tile])
            rng = np.random.default_rng(stream)
            target = row[offset : offset + NOISE_TILE_SIZE]
            target[:] = rng.normal(0.0, scale, NOISE_TILE_SIZE)[: target.size]
    return result


def noise_stream(
    shape: tuple,
    noise_std_tecu: float,
    seed: int,
    trial_chunks: int = 1,
    dims: tuple[str, ...] = ("trial", "time", "y", "x"),
    *,
    trials=None,
    chunks=None,
) -> xr.DataArray:
    """Draw a lazily evaluated Gaussian noise array with a fixed RNG layout.

    Version 1 keys PCG64 streams by seed, measurement namespace, global trial
    identity, and fixed 4096-sample logical tile. Grid samples flatten in
    ``time,y,x`` order; GNSS samples use the prepared canonical observation
    order. Each final partial tile draws the complete canonical tile before
    truncation. Execution chunks and the number of requested trials never
    change an existing draw. This intentionally replaces historical draws.

    Args:
        shape: Full logical noise shape, e.g.
            ``(n_trials, n_time, n_y, n_x)`` or ``(n_trials, n_obs)``.
        noise_std_tecu: Absolute Gaussian standard deviation in TECU.
        seed: Seed for the measurement-noise random stream (separate from
            parameter-sampling and geometry streams).
        trial_chunks: Requested execution trial chunks, not RNG stream identity.
        dims: Dimension names corresponding to ``shape``. The default is the
            regular grid layout ``(trial, time, y, x)``.
        trials: Global nonnegative integer trial labels; defaults to a range.
        chunks: Optional execution chunks accepted by ``DataArray.chunk``.

    Returns:
        Lazily evaluated noise DataArray with ``dims`` and shape ``shape``,
        labeled by global trial IDs with positional sample axes.
    """
    if len(shape) != len(dims) or not dims or dims[0] != "trial":
        raise ValueError("shape and dims must have the same length")
    if (
        any(
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, (int, np.integer))
            or n <= 0
            for n in shape
        )
        or isinstance(trial_chunks, (bool, np.bool_))
        or not isinstance(trial_chunks, (int, np.integer))
        or trial_chunks <= 0
    ):
        raise ValueError("noise shape and trial_chunks must be positive integers")
    scale = _noise_scale(noise_std_tecu)
    if isinstance(trials, xr.DataArray):
        trials = trials.data
    if isinstance(trials, da.Array):
        raise ValueError("noise trial labels must be a small eager index")
    labels = np.arange(shape[0]) if trials is None else np.asarray(trials)
    if (
        labels.shape != (shape[0],)
        or labels.dtype.kind not in "iu"
        or np.any(labels < 0)
        or len(np.unique(labels)) != len(labels)
    ):
        raise ValueError("noise trials must be unique nonnegative integer labels")
    flat = da.empty(
        (shape[0], int(np.prod(shape[1:]))),
        chunks=(1, NOISE_TILE_SIZE * _TILES_PER_BLOCK),
    )
    noise = flat.map_blocks(
        _noise_block,
        seed=int(seed),
        trials=labels,
        scale=scale,
        dtype=float,
        meta=np.empty((0, 0), dtype=float),
    ).reshape(shape)
    result = xr.DataArray(
        noise,
        dims=dims,
        coords={"trial": labels},
        attrs={"rng_algorithm": RNG_VERSION, "rng_namespace": "measurement:4"},
    )
    return result.chunk(chunks or {"trial": trial_chunks})


def add_noise(
    field: xr.DataArray,
    noise_std_tecu: float | xr.DataArray | None,
    seed: int,
    *,
    layout_shape: tuple[int, ...] | None = None,
    sample_positions: dict[str, np.ndarray] | None = None,
) -> xr.DataArray:
    """Add Gaussian measurement noise once after source summation.

    Uses :func:`noise_stream` with global labels from ``field.trial``, then
    rechunks to the field. Calling on full sample axes for separate trial
    batches gives the same draws as one full trial population. Sliced sample
    axes must supply original sample positions and their full logical shape.

    Args:
        field: Noise-free dTEC in TECU with either grid dims
            ``(trial, time, y, x)`` or GNSS dims ``(trial, obs)`` from
            :class:`AnalyticalTECForwardModel`.
        noise_std_tecu: Gaussian standard deviation in TECU, as a scalar or
            an eager DataArray on (trial,) with the field's global trial labels.
            ``None`` or scalar zero returns the field unchanged.
        seed: Seed for the measurement-noise random stream (separate from
            parameter-sampling and geometry streams).
        layout_shape: Full unsliced sample shape in field dimension order,
            excluding trial. Required with explicit subset positions.
        sample_positions: Original positions per sample dimension for sliced,
            reordered, or noncontiguous fields. For GNSS, use canonical ranks
            from prepared geometry, not observation IDs. Without these,
            noise must be added before slicing sample dimensions. Forward-model
            outputs retain this identity explicitly in lazy auxiliary coordinates,
            so xarray slices of those fields do not need to supply it again.

    Returns:
        Noisy dTEC DataArray with the same dims, coords, and chunk layout
        as ``field``. The SD is recorded as a scalar attribute or as a
        ``noise_std_tecu(trial)`` coordinate for trial-dependent noise.
    """
    if noise_std_tecu is None:
        return field
    trial_scale = None
    if isinstance(noise_std_tecu, xr.DataArray) and noise_std_tecu.ndim:
        if (
            noise_std_tecu.dims != ("trial",)
            or noise_std_tecu.chunks is not None
            or "trial" not in noise_std_tecu.indexes
            or "trial" not in field.indexes
            or not noise_std_tecu.indexes["trial"].equals(field.indexes["trial"])
        ):
            raise ValueError("noise_std_tecu requires eager, matching trial labels")
        trial_scale = noise_std_tecu.reset_coords(drop=True).astype(float)
        if not np.all(np.isfinite(trial_scale.values) & (trial_scale.values >= 0)):
            raise ValueError("noise_std_tecu must be finite and nonnegative")
        scale = 1.0
    else:
        scale = _noise_scale(noise_std_tecu)
        if scale == 0:
            return field
    if not field.dims or field.dims[0] != "trial":
        raise ValueError("field must have a leading trial dimension")
    sample_dims = field.dims[1:]
    declared_dims = tuple(field.attrs.get("noise_layout_dims", sample_dims))
    if declared_dims != sample_dims:
        raise ValueError(
            "field sample dimensions must match the canonical noise layout order"
        )
    full_shape = tuple(
        layout_shape
        or field.attrs.get("noise_layout_shape", ())
        or tuple(field.sizes[d] for d in sample_dims)
    )
    if len(full_shape) != len(sample_dims):
        raise ValueError("layout_shape must describe every sample dimension")
    retained_shape = tuple(field.attrs.get("noise_layout_shape", full_shape))
    if retained_shape != full_shape:
        raise ValueError("layout_shape differs from the field's original noise layout")
    retained = all(f"_sample_position_{dim}" in field.coords for dim in sample_dims)
    unchanged = (
        retained
        and full_shape == tuple(field.sizes[d] for d in sample_dims)
        and all(
            dask.base.tokenize(field.coords[f"_sample_position_{dim}"].data)
            == field.attrs.get("_noise_position_tokens", {}).get(dim)
            for dim in sample_dims
        )
    )
    if sample_positions is None and retained and not unchanged:
        sample_positions = {
            dim: field.coords[f"_sample_position_{dim}"].data for dim in sample_dims
        }
        layout_shape = full_shape
    if sample_positions is None:
        if full_shape != tuple(field.sizes[d] for d in sample_dims):
            raise ValueError("sliced fields require explicit sample_positions")
        if (
            "obs_id" in field.coords
            and "noise_layout_shape" in field.attrs
            and not unchanged
        ):
            raise ValueError("identified observations require canonical sample_positions")
    else:
        if layout_shape is None or set(sample_positions) != set(sample_dims):
            raise ValueError(
                "subsets require layout_shape and positions for every sample dimension"
            )
        checked_positions = {}
        for dim, size in zip(sample_dims, full_shape, strict=True):
            positions = sample_positions[dim]
            if isinstance(positions, xr.DataArray):
                positions = positions.data
            if not isinstance(positions, da.Array):
                positions = np.asarray(positions)
            if positions.shape != (field.sizes[dim],) or positions.dtype.kind not in "iu":
                raise ValueError(f"invalid original sample positions for {dim}")
            if isinstance(positions, da.Array):
                positions = positions.map_blocks(
                    _noise_positions,
                    size=size,
                    dimension=dim,
                    dtype=positions.dtype,
                    meta=np.array([], dtype=positions.dtype),
                )
            else:
                positions = _noise_positions(positions, size=size, dimension=dim)
            checked_positions[dim] = positions
        sample_positions = checked_positions
    labels = field.get_index("trial").to_numpy()
    shape = (field.sizes["trial"], *full_shape)
    noise = noise_stream(shape, scale, seed, dims=field.dims, trials=labels)
    if sample_positions is not None:
        noise = noise.isel(sample_positions)
    noise = noise.assign_coords(field.coords)
    if field.chunks:
        chunks = dict(zip(field.dims, field.chunks, strict=True))
        noise = noise.chunk(chunks)
    result = field + (noise if trial_scale is None else noise * trial_scale)
    result.attrs = {**field.attrs, **noise.attrs}
    if trial_scale is None:
        result.attrs["noise_std_tecu"] = scale
    else:
        result.coords["noise_std_tecu"] = trial_scale
    return result
