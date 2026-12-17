"""Regular grids and clustered Cartesian observation sampling."""

from __future__ import annotations

import dataclasses

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import xarray as xr

from .geometry import (
    _DEFAULT_CHUNKS,
    ChunkedGNSSSamples,
    ChunkPolicy,
    GNSSSamples,
    GridSamples,
    _eager_geometry,
    master_epochs,
)
from .physics import (
    _smooth_random_field,
    _validate_limits,
    _validate_nonnegative,
    _validate_positive,
)


def _grid_axis(limits, spacing: float) -> np.ndarray:
    """Build a regular grid within inclusive Cartesian bounds.

    Args:
        limits: Finite (minimum, maximum) in km. Equal endpoints select one pixel.
        spacing: Positive step in km.

    Returns:
        Increasing positions from the minimum, including the maximum only
        when it is aligned to the requested spacing.
    """
    bounds = np.asarray(limits, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError("grid limits must be two finite nondecreasing values")
    steps = (bounds[1] - bounds[0]) / spacing
    if np.isclose(steps, round(steps), rtol=1e-14, atol=0):
        return np.linspace(*bounds, round(steps) + 1)
    return bounds[0] + spacing * np.arange(int(steps) + 1)


class GridSampler:
    """Regular ``(time, y, x)`` grid sampler (primary fast path).

    Attributes:
        start_time: Requested start timestamp (UTC, timezone-naive).
        end_time: Requested end timestamp, aligned to the cadence.
        cadence_s: Positive raw sampling cadence in seconds.
        xlim: ``(min, max)`` x extent in km.
        ylim: ``(min, max)`` y extent in km.
        hres: Positive grid spacing in km.
    """

    def __init__(
        self,
        start_time,
        end_time,
        cadence_s: float,
        xlim: tuple[float, float] = (-1500.0, 1500.0),
        ylim: tuple[float, float] = (-1500.0, 1500.0),
        hres: float = 20.0,
    ) -> None:
        """Configure the master time axis and grid extents.

        Args:
            start_time: Requested start timestamp; both endpoints are
                included in the raw epochs.
            end_time: Requested end timestamp; must be aligned to the
                cadence from ``start_time``.
            cadence_s: Positive finite sampling cadence in seconds.
            xlim: ``(min, max)`` x extent in km.
            ylim: ``(min, max)`` y extent in km.
            hres: Positive grid spacing in km.

        Raises:
            ValueError: If the cadence or resolution is not positive/finite
                or the end time is not cadence-aligned.
        """
        _validate_positive(hres, "hres")
        self._epochs = master_epochs(start_time, end_time, cadence_s)
        self.start_time = self._epochs[0]
        self.end_time = self._epochs[-1]
        self.cadence_s = float(cadence_s)
        self.xlim = tuple(xlim)
        self.ylim = tuple(ylim)
        self.hres = float(hres)

    def sample(self, reference_time: np.datetime64) -> GridSamples:
        """Build the labeled grid coordinate arrays.

        Args:
            reference_time: Scenario epoch; ``t_seconds`` are computed
                relative to it.

        Returns:
            :class:`GridSamples` with 1-D ``x`` (dim ``x``, km), ``y``
            (dim ``y``, km), ``t_seconds`` (dim ``time``, seconds from
            ``reference_time``), and ``time`` (dim ``time``, actual
            datetime timestamps). Dask-backed for broadcasting.
        """
        reference_time = np.datetime64(reference_time)
        time = self._epochs
        t_seconds = (time - reference_time) / np.timedelta64(1, "s")
        x = _grid_axis(self.xlim, self.hres)
        y = _grid_axis(self.ylim, self.hres)
        return GridSamples(
            x=xr.DataArray(da.from_array(x, chunks=-1), coords=[("x", x)]),
            y=xr.DataArray(da.from_array(y, chunks=-1), coords=[("y", y)]),
            t_seconds=xr.DataArray(
                da.from_array(t_seconds, chunks=-1), coords=[("time", time)]
            ),
            time=xr.DataArray(time, coords=[("time", time)]),
            cell_area_km2=self.hres**2,
        )

    def sample_chunked(
        self, reference_time: np.datetime64, chunks: ChunkPolicy = _DEFAULT_CHUNKS
    ) -> GridSamples:
        """Return lazy coordinate payloads with independent time/y/x chunks.

        Args:
            reference_time: Scenario epoch for seconds offsets.
            chunks: Positive chunk sizes; small dimension indexes stay eager.

        Returns:
            GridSamples with x(x), y(y), t_seconds(time) Dask payloads and
            eager datetime time(time). Graph construction executes no tasks.
        """
        samples = self.sample(reference_time)
        return dataclasses.replace(
            samples,
            x=samples.x.chunk({"x": chunks.x}),
            y=samples.y.chunk({"y": chunks.y}),
            t_seconds=samples.t_seconds.chunk({"time": chunks.time}),
        )


RANDOM_SPATIAL_RNG_VERSION = "pcg64-spatiotemporal-epoch-ns-v2"
RANDOM_SPATIAL_RNG_NAMESPACE = "density:2,points:3"


class RandomSpatialSampler:
    """Sample local Cartesian observations from a log-Gaussian Cox process.

    A seeded density field evolves smoothly in space and time. At every epoch,
    a fresh inhomogeneous Poisson draw produces point locations from that
    epoch's density. This isolates clustered sampling coverage from the
    simulated wave field. The generation app seeds a new sampler for each trial.

    Attributes:
        mean_density: Target mean observations per km squared (positive).
        correlation_length_km: Typical dense/sparse patch scale in km
            (positive).
        correlation_time_s: Temporal density correlation scale in seconds
            (positive, defaults to 1800).
        contrast: Log-density standard-deviation multiplier (nonnegative).
        seed: Integer seed for the density field and point draws.
        start_time: First requested epoch (included).
        end_time: Last requested epoch, cadence-aligned and included.
        cadence_s: Positive time cadence in seconds.
        xlim: Local Cartesian x bounds in km.
        ylim: Local Cartesian y bounds in km.
    """

    def __init__(
        self,
        mean_density: float,
        correlation_length_km: float,
        contrast: float = 1.0,
        seed: int = 0,
        start_time=None,
        end_time=None,
        cadence_s: float = 60.0,
        xlim: tuple[float, float] = (-1500.0, 1500.0),
        ylim: tuple[float, float] = (-1500.0, 1500.0),
        correlation_time_s: float = 1800.0,
    ) -> None:
        """Configure an independently sampled spatial observation process.

        Args:
            mean_density: Mean observations per km squared.
            correlation_length_km: Spatial random-field correlation scale in
                km.
            contrast: Nonnegative log-density contrast; zero gives uniform
                density with still-random Poisson point locations.
            seed: Integer seed for reproducibility.
            start_time: First requested timestamp; defaults to the scenario
                reference time when no schedule is supplied.
            end_time: Last requested timestamp; must accompany ``start_time``.
            cadence_s: Positive schedule cadence in seconds.
            xlim: Increasing ``(min, max)`` local x limits in km.
            ylim: Increasing ``(min, max)`` local y limits in km.
            correlation_time_s: Positive temporal random-field correlation
                scale in seconds; density evolves rather than redrawing
                independently at each epoch.

        Returns:
            None. Initializes the sampler without generating observations.

        Raises:
            ValueError: If density settings, bounds, schedule, or seed are
                invalid.
        """
        _validate_positive(mean_density, "mean_density")
        _validate_positive(correlation_length_km, "correlation_length_km")
        _validate_positive(correlation_time_s, "correlation_time_s")
        _validate_nonnegative(contrast, "contrast")
        _validate_positive(cadence_s, "cadence_s")
        if not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if (start_time is None) != (end_time is None):
            raise ValueError("start_time and end_time must be supplied together")
        self.mean_density = float(mean_density)
        self.correlation_length_km = float(correlation_length_km)
        self.correlation_time_s = float(correlation_time_s)
        self.contrast = float(contrast)
        self.seed = int(seed)
        self.start_time = start_time
        self.end_time = end_time
        self.cadence_s = float(cadence_s)
        self.xlim = _validate_limits(xlim, "xlim")
        self.ylim = _validate_limits(ylim, "ylim")
        if start_time is not None:
            master_epochs(start_time, end_time, self.cadence_s)

    def sample(self, reference_time: np.datetime64, proj=None) -> GNSSSamples:
        """Draw independent point locations at each scheduled epoch.

        The density is represented on cells no wider than one eighth of its
        correlation length (up to 256 cells per axis). Each cell receives an
        exact Poisson count from its locally normalized log-Gaussian density;
        points are uniform within cells.

        Args:
            reference_time: Scenario epoch; output ``t_seconds`` are measured
                relative to it.
            proj: Optional local projection retained in :class:`GNSSSamples`
                for downstream image reconstruction.

        Returns:
            :class:`GNSSSamples` whose ``obs`` has one row per random point
            and columns ``obs_id``, ``time``, ``x`` (km), ``y`` (km), and
            ``t_seconds``. Density evolves smoothly across epochs; point
            locations are independently redrawn conditional on that density.
        """
        return _eager_geometry(self.sample_chunked(reference_time, proj))

    def sample_chunked(
        self,
        reference_time: np.datetime64,
        proj=None,
        chunks: ChunkPolicy = _DEFAULT_CHUNKS,
    ) -> ChunkedGNSSSamples:
        """Build an epoch-keyed random-spatial graph without executing tasks.

        Args:
            reference_time: Scenario epoch used only for output t_seconds
                offsets, not for the evolving density realization.
            proj: Optional projection metadata; points remain Cartesian km.
            chunks: Execution chunks; these never affect density or draws.

        Returns:
            Lazy ChunkedGNSSSamples. RNG version 2 evaluates density at Unix
            epoch seconds and keys Poisson draws by UTC nanosecond epochs,
            using C-order cells, then x draws followed by y draws. Each epoch
            group has a bounded NumPy density task; groups remain independent.
        """
        reference_time = np.datetime64(reference_time)
        epochs = (
            np.array([reference_time])
            if self.start_time is None
            else master_epochs(self.start_time, self.end_time, self.cadence_s)
        )
        frames = []
        for start in range(0, len(epochs), chunks.geometry_epochs):
            group_epochs = epochs[start : start + chunks.geometry_epochs]
            # Absolute time keeps overlapping epochs invariant to schedule bounds.
            unix_seconds = group_epochs.astype("datetime64[ns]").astype(np.int64) / 1e9
            density = dask.delayed(self._density_cells)(unix_seconds[:, None, None])
            frames.append(
                dask.delayed(_random_spatial_group)(
                    self.seed, group_epochs, start, reference_time, density
                )
            )
        return ChunkedGNSSSamples(
            dd.from_delayed(frames, meta=_point_geometry_meta()),
            epochs,
            pd.DataFrame(),
            proj,
            np.nan,
            generated_ids=True,
            ordered=True,
            chunks=chunks,
            xlim=self.xlim,
            ylim=self.ylim,
        )

    def _density_cells(self, t_seconds=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate normalized log-Gaussian density on spatial cells over time.

        Args:
            t_seconds: Seconds since the Unix epoch, either scalar or an array
                with shape ``(epoch, 1, 1)`` for a bounded epoch group.

        Returns:
            Tuple ``(density, x_edges, y_edges)`` where ``density`` has dims
            ``(y_cell, x_cell)`` or ``(epoch, y_cell, x_cell)`` in observations
            per km squared. At every epoch its area-weighted mean equals
            :attr:`mean_density`. Edges are one-dimensional spatial arrays.
        """
        width = self.xlim[1] - self.xlim[0]
        height = self.ylim[1] - self.ylim[0]
        nx = min(256, max(16, int(np.ceil(8.0 * width / self.correlation_length_km))))
        ny = min(256, max(16, int(np.ceil(8.0 * height / self.correlation_length_km))))
        x_edges = np.linspace(*self.xlim, nx + 1)
        y_edges = np.linspace(*self.ylim, ny + 1)
        if self.contrast == 0:
            shape = np.broadcast_shapes(np.shape(t_seconds), (ny, nx))
            return np.full(shape, self.mean_density), x_edges, y_edges
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2.0
        y_centers = (y_edges[:-1] + y_edges[1:]) / 2.0
        x, y = np.meshgrid(x_centers, y_centers)
        field = _smooth_random_field(
            x,
            y,
            t_seconds,
            self.correlation_length_km,
            self.correlation_time_s,
            self.seed,
            stream=2,
        )
        weights = np.exp(
            self.contrast * (field - np.max(field, axis=(-2, -1), keepdims=True))
        )
        density = self.mean_density * weights / weights.mean(axis=(-2, -1), keepdims=True)
        return density, x_edges, y_edges


def _point_geometry_meta() -> pd.DataFrame:
    """Return explicit empty metadata for Cartesian point partitions."""
    return pd.DataFrame(
        {
            name: pd.Series(dtype=dtype)
            for name, dtype in {
                "obs_id": "int64",
                "time": "datetime64[ns]",
                "x": "float64",
                "y": "float64",
                "t_seconds": "float64",
                "master_slot": "int64",
            }.items()
        }
    )


def _random_spatial_group(seed, epochs, start, reference_time, density_cells):
    """Draw concrete epoch partitions from deterministic evolving densities.

    Args:
        seed: Root seed, namespaced separately from density and measurement.
        epochs: Eager group of absolute master epochs.
        start: First global slot ordinal.
        reference_time: Epoch for relative seconds, not RNG identity.
        density_cells: Tuple of concrete density on ``(epoch, y_cell, x_cell)``
            and one-dimensional x/y cell edges.

    Returns:
        Pandas geometry partition, including correctly typed empty groups.
    """
    density, x_edges, y_edges = density_cells
    expected = density * np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
    frames = []
    for slot, (epoch, epoch_expected) in enumerate(
        zip(epochs, expected, strict=True), start
    ):
        epoch_ns = int(np.datetime64(epoch, "ns").astype("int64")) & ((1 << 64) - 1)
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    seed,
                    3,
                    1,
                    epoch_ns & 0xFFFFFFFF,
                    epoch_ns >> 32,
                ]
            )
        )
        counts = rng.poisson(epoch_expected)
        iy, ix = np.nonzero(counts)
        repetitions = counts[iy, ix]
        ix, iy = np.repeat(ix, repetitions), np.repeat(iy, repetitions)
        n = len(ix)
        frames.append(
            pd.DataFrame(
                {
                    "obs_id": np.arange(n, dtype="int64"),
                    "time": np.full(n, np.datetime64(epoch, "ns")),
                    "x": x_edges[ix] + rng.random(n) * np.diff(x_edges)[ix],
                    "y": y_edges[iy] + rng.random(n) * np.diff(y_edges)[iy],
                    "t_seconds": np.full(
                        n, float((epoch - reference_time) / np.timedelta64(1, "s"))
                    ),
                    "master_slot": np.full(n, slot, dtype="int64"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else _point_geometry_meta()
