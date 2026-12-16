"""Evaluate analytical TEC on grids and point observations."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import dask
import dask.array as da
import numpy as np
import xarray as xr

from .geometry import ChunkPolicy, GNSSSamples, GridSamples, PreparedGeometry
from .physics import Scenario, select_scenario_trials


@runtime_checkable
class ForwardModel(Protocol):
    """Forward model evaluating a physical scene at sample geometry."""

    def measure(self, samples) -> xr.DataArray:
        """Return noise-free dTEC in TECU at the given samples."""
        ...


class AnalyticalTECForwardModel:
    """Analytical dTEC forward model (shell-equivalent, no slant mapping).

    Initialized with a :class:`Scenario` and the experiment's global labeled
    trial coordinate. ``measure`` evaluates the scenario at the sampler's
    coordinates and returns noise-free dTEC in TECU:

    - grid samples give ``(trial, time, y, x)``;
    - GNSS samples give ``(trial, obs)`` exactly aligned to
      :attr:`GNSSSamples.obs` rows.

    Constant source parameters are broadcast explicitly along ``trial`` so
    no source silently loses the dimension; an empty source list produces a
    zero field with the complete requested sample and trial dimensions.
    """

    def __init__(self, scenario: Scenario, trials, chunks=None) -> None:
        """Store the scenario and global trial coordinate.

        Args:
            scenario: Analytical-wave scenario to evaluate.
            trials: Global labeled trial coordinate (values or xarray
                coordinate array); the experiment owns it, initially
                ``0..n_trials-1``.
            chunks: Optional :class:`ChunkPolicy` controlling numerical blocks.
        """
        self.chunks = chunks or ChunkPolicy()
        if isinstance(trials, xr.DataArray):
            trials = trials.data
        if isinstance(trials, da.Array):
            raise ValueError("requested trial labels must be a small eager index")
        self.trials = np.asarray(trials)
        if self.trials.ndim != 1 or not len(self.trials):
            raise ValueError("trials must be a nonempty one-dimensional coordinate")
        self.scenario = select_scenario_trials(scenario, self.trials, self.chunks.trial)

    def measure(self, samples) -> xr.DataArray:
        """Evaluate the scenario at the sampler's coordinates.

        Args:
            samples: :class:`GridSamples` or :class:`GNSSSamples` produced by
                a sampler.

        Returns:
            Noise-free dTEC in TECU as an xarray DataArray with dims
            ``(trial, time, y, x)`` for grid samples or ``(trial, obs)`` for
            GNSS samples, aligned to ``self.trials`` and the sample rows.

        Raises:
            TypeError: If the sample type is not supported.
        """
        if isinstance(samples, GridSamples):
            return self._measure_grid(samples)
        if isinstance(samples, (GNSSSamples, PreparedGeometry)):
            return self._measure_gnss(samples)
        raise TypeError(f"unsupported sample type: {type(samples).__name__}")

    def _trial_coord(self) -> xr.DataArray:
        """Return the global trial coordinate as an xarray DataArray.

        Returns:
            1-D DataArray with dim ``trial`` holding ``self.trials``.
        """
        return xr.DataArray(self.trials, coords=[("trial", self.trials)])

    def _measure_grid(self, samples: GridSamples) -> xr.DataArray:
        """Evaluate the scenario on the uniform grid.

        Args:
            samples: Grid sample geometry.

        Returns:
            dTEC DataArray with dims ``(trial, time, y, x)``, lazily
            evaluated via Dask broadcasting (no Python loops over trials,
            pixels, or timestamps).
        """
        trial = self._trial_coord()
        field = self.scenario.evaluate(
            samples.x.chunk(x=self.chunks.x),
            samples.y.chunk(y=self.chunks.y),
            samples.t_seconds.chunk(time=self.chunks.time),
        )
        if not isinstance(field, xr.DataArray):
            field = xr.DataArray(field, dims=("trial", "time", "y", "x"))
        if "trial" not in field.dims:
            field = field.expand_dims(trial=self.trials)
        field = field.transpose("trial", "time", "y", "x").assign_coords(
            trial=trial,
            x=samples.x.coords["x"],
            y=samples.y.coords["y"],
            time=samples.time,
            t_seconds=samples.t_seconds,
        )
        field = field.chunk(
            trial=self.chunks.trial,
            time=self.chunks.time,
            y=self.chunks.y,
            x=self.chunks.x,
        )
        field.attrs.update(
            noise_layout_shape=[field.sizes[d] for d in ("time", "y", "x")],
            noise_layout_dims=["time", "y", "x"],
        )
        field = field.assign_coords(
            {
                f"_sample_position_{dim}": (
                    dim,
                    da.arange(field.sizes[dim], chunks=getattr(self.chunks, dim)),
                )
                for dim in ("time", "y", "x")
            }
        )
        field.attrs["_noise_position_tokens"] = {
            dim: dask.base.tokenize(field.coords[f"_sample_position_{dim}"].data)
            for dim in ("time", "y", "x")
        }
        return field

    def _measure_gnss(self, samples: GNSSSamples) -> xr.DataArray:
        """Evaluate the scenario at epoch-level IPP positions.

        Args:
            samples: GNSS sample geometry with one row per observation.

        Returns:
            dTEC DataArray with dims ``(trial, obs)``, exactly aligned to
            ``samples.obs`` rows. Coordinates ``x``, ``y``, and
            ``t_seconds`` share the ``obs`` dimension (no square
            broadcast).
        """
        trial = self._trial_coord()
        if isinstance(samples, PreparedGeometry):
            arrays = {
                name: getattr(samples, name) for name in ("x", "y", "t_seconds", "obs_id")
            }
        else:
            arrays = {
                name: da.from_array(samples.obs[name].to_numpy(), chunks=self.chunks.obs)
                for name in ("x", "y", "t_seconds")
            }
            if "obs_id" in samples.obs:
                arrays["obs_id"] = da.from_array(
                    samples.obs["obs_id"].to_numpy(), chunks=self.chunks.obs
                )
        x, y, t = (
            xr.DataArray(arrays[name], dims="obs") for name in ("x", "y", "t_seconds")
        )
        field = self.scenario.evaluate(x, y, t)
        if not isinstance(field, xr.DataArray):
            field = xr.DataArray(field, dims=("trial", "obs"))
        if "trial" not in field.dims:
            field = field.expand_dims(trial=self.trials)
        field = field.transpose("trial", "obs").assign_coords(
            trial=trial,
            x=x,
            y=y,
            t_seconds=t,
        )
        if "obs_id" in arrays:
            field = field.assign_coords(obs_id=("obs", arrays["obs_id"]))
        field = field.chunk(trial=self.chunks.trial, obs=self.chunks.obs)
        field.attrs.update(
            noise_layout_shape=[field.sizes["obs"]], noise_layout_dims=["obs"]
        )
        field = field.assign_coords(
            _sample_position_obs=(
                "obs",
                da.arange(field.sizes["obs"], chunks=self.chunks.obs),
            )
        )
        field.attrs["_noise_position_tokens"] = {
            "obs": dask.base.tokenize(field.coords["_sample_position_obs"].data)
        }
        return field
