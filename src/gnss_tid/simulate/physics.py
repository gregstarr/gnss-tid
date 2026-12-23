"""Analytical waves, source envelopes, and trial parameter sampling."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Protocol, runtime_checkable

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import ndtri


@runtime_checkable
class Wave(Protocol):
    """Carrier parameters and phase at Cartesian sample positions."""

    wavelength_km: float
    period_s: float
    center_km: tuple[float, float]
    direction_rad: float

    def phase(self, x, y, t_seconds):
        """Return radians for km x/y and seconds on aligned sample or grid axes."""
        ...


def packet_axes(wave: Wave, x, y):
    """Rotate local positions into the packet frame for either carrier.

    Args:
        wave: Carrier with origin in km and packet bearing in radians.
        x: Eastward km, scalar, array or DataArray on x or obs.
        y: Northward km on y or the matching obs coordinates.

    Returns:
        Along and transverse km, preserving broadcast sample and trial labels.
    """
    dx, dy = x - wave.center_km[0], y - wave.center_km[1]
    c, s = np.cos(wave.direction_rad), np.sin(wave.direction_rad)
    return dx * c + dy * s, -dx * s + dy * c


@dataclass(frozen=True)
class PlanarWave:
    """Unbounded planar carrier wave.

    Attributes:
        wavelength_km: Carrier wavelength in km (must be positive).
        period_s: Carrier period in seconds (must be positive).
        direction_rad: Propagation direction counterclockwise from +x.
        center_km: ``(x0, y0)`` wave center in km.
        phase_rad: Carrier phase at the center at ``t_seconds = 0``.
    """

    wavelength_km: float
    period_s: float
    direction_rad: float = 0.0
    center_km: tuple[float, float] = (0.0, 0.0)
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """Validate configured compact wave parameters without executing Dask.

        Returns:
            None. Numeric attributes retain their original scalar/array shape
            and xarray dimensions/coordinates, with lazy block checks attached.
        """
        for name in ("wavelength_km", "period_s"):
            object.__setattr__(self, name, _validate_positive(getattr(self, name), name))
        object.__setattr__(
            self, "direction_rad", _validate_finite(self.direction_rad, "direction_rad")
        )
        _validate_wave_origin(self)

    def phase(self, x, y, t_seconds):
        """Return planar phase in radians for Cartesian km and elapsed seconds.

        Inputs may share obs labels or span x, y and time axes. Output retains
        their broadcast coordinates and any parameter trial labels.
        """
        u, _ = packet_axes(self, x, y)
        return (
            2 * np.pi / self.wavelength_km * u
            - 2 * np.pi / self.period_s * t_seconds
            + self.phase_rad
        )


@dataclass(frozen=True)
class CircularWave:
    """Concentric (circular) carrier wave expanding outward from a center.

    Attributes:
        wavelength_km: Carrier wavelength in km (must be positive).
        period_s: Carrier period in seconds (must be positive).
        center_km: ``(x0, y0)`` center of the circular source in km.
        direction_rad: Gaussian packet bearing only; carrier direction is radial.
        phase_rad: Carrier phase at zero radius at ``t_seconds = 0``.
    """

    wavelength_km: float
    period_s: float
    center_km: tuple[float, float] = (0.0, 0.0)
    phase_rad: float = 0.0
    direction_rad: float = 0.0

    def __post_init__(self) -> None:
        """Validate configured compact wave parameters without executing Dask.

        Returns:
            None. Numeric attributes retain their original scalar/array shape
            and xarray dimensions/coordinates, with lazy block checks attached.
        """
        for name in ("wavelength_km", "period_s"):
            object.__setattr__(self, name, _validate_positive(getattr(self, name), name))
        object.__setattr__(
            self, "direction_rad", _validate_finite(self.direction_rad, "direction_rad")
        )
        _validate_wave_origin(self)

    def phase(self, x, y, t_seconds):
        """Return radial phase in radians for Cartesian km and elapsed seconds.

        Inputs may share obs labels or span x, y and time axes. Output retains
        their broadcast coordinates and any parameter trial labels.
        """
        u = np.hypot(x - self.center_km[0], y - self.center_km[1])
        return (
            2 * np.pi / self.wavelength_km * u
            - 2 * np.pi / self.period_s * t_seconds
            + self.phase_rad
        )


@dataclass(frozen=True)
class GaussianEnvelope:
    """Localized Cartesian packet for either carrier geometry.

    Both positive widths are initial standard deviations in km. The center
    starts at center_u_km along the packet bearing and moves at speed_ratio
    times the phase speed. Optional spreading_time_s sets the time for both
    widths to grow by sqrt(2), conserving the integral of squared gain.
    """

    sigma_u_km: float
    sigma_v_km: float
    speed_ratio: float = 0.9
    center_u_km: float = 0.0
    spreading_time_s: float | None = None

    def __post_init__(self) -> None:
        """Validate configured compact widths, motion, and center parameters.

        Returns:
            None. Numeric fields retain their scalar/array shape and labeled
            dimensions/coordinates. Dask block checks execute only on use.
        """
        object.__setattr__(
            self, "sigma_u_km", _validate_positive(self.sigma_u_km, "sigma_u_km")
        )
        object.__setattr__(
            self, "sigma_v_km", _validate_positive(self.sigma_v_km, "sigma_v_km")
        )
        object.__setattr__(
            self, "speed_ratio", _validate_nonnegative(self.speed_ratio, "speed_ratio")
        )
        object.__setattr__(
            self, "center_u_km", _validate_finite(self.center_u_km, "center_u_km")
        )
        if self.spreading_time_s is not None:
            object.__setattr__(
                self,
                "spreading_time_s",
                _validate_positive(self.spreading_time_s, "spreading_time_s"),
            )

    def amplitude(self, u, v, t_seconds, phase_speed):
        """Return Gaussian gain on broadcast sample and trial coordinates.

        Args:
            u: Along-packet km, scalar, array or DataArray on obs or x/y.
            v: Transverse km on the same sample axes.
            t_seconds: Elapsed seconds on obs or time.
            phase_speed: Carrier speed in km/s, scalar or indexed by trial.

        Returns:
            Dimensionless gain with aligned spatial, time and trial labels.
        """
        ts = self.spreading_time_s
        factor = 1.0 if ts is None else np.sqrt(1 + (t_seconds / ts) ** 2)
        center = self.center_u_km + self.speed_ratio * phase_speed * t_seconds
        distance2 = ((u - center) / self.sigma_u_km) ** 2 + (v / self.sigma_v_km) ** 2
        return np.exp(-0.5 * distance2 / factor**2) / factor


@dataclass(frozen=True)
class RandomFieldEnvelope:
    """Smooth Cartesian gain with spatial and temporal correlation scales.

    Coverage approximates the fraction above half gain. The experiment derives
    the realization seed for each source and trial before selecting batches.
    """

    correlation_length_km: float
    correlation_time_s: float
    coverage: float = 0.5
    seed: int | xr.DataArray = 0

    def __post_init__(self) -> None:
        """Validate random-field envelope parameters.

        Returns:
            None. Scales and coverage retain compact scalar/array shapes and
            xarray dimensions/coordinates, with lazy Dask checks retained.
        """
        for name in ("correlation_length_km", "correlation_time_s"):
            object.__setattr__(self, name, _validate_positive(getattr(self, name), name))
        object.__setattr__(
            self, "coverage", _checked_parameter(self.coverage, "coverage", "coverage")
        )
        if isinstance(self.seed, xr.DataArray):
            if self.seed.dtype.kind not in "iu" or self.seed.dims not in ((), ("trial",)):
                raise ValueError("seed must contain integers indexed by trial")
        elif not isinstance(self.seed, (int, np.integer)):
            raise ValueError("seed must be an integer")

    def amplitude(self, x, y, t_seconds):
        """Evaluate smooth gain at global Cartesian km and elapsed seconds.

        Inputs may share obs labels or span x, y and time axes. Output is
        dimensionless and preserves broadcast sample and trial coordinates.
        """
        field = _smooth_random_field(
            x,
            y,
            t_seconds,
            self.correlation_length_km,
            self.correlation_time_s,
            self.seed,
            stream=1,
        )
        return _expit((field - ndtri(1.0 - self.coverage)) / 0.5)


Envelope = GaussianEnvelope | RandomFieldEnvelope


def random_field_seeds(seed: int, source: int, n_trials: int) -> xr.DataArray:
    """Derive independent field realizations without consuming parameter draws.

    Args:
        seed: Root experiment seed.
        source: Zero-based index in the source list.
        n_trials: Total number of trials before batching.

    Returns:
        Unsigned 64-bit seeds on trial with global labels 0..n_trials-1.
    """
    root = np.random.SeedSequence(seed, spawn_key=(1, source))
    seeds = [
        child.generate_state(1, dtype=np.uint64)[0] for child in root.spawn(n_trials)
    ]
    return xr.DataArray(seeds, coords=[("trial", np.arange(n_trials))])


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """One independent TID source: carrier wave, optional envelope, amplitude.

    Attributes:
        wave: Carrier wave (:class:`PlanarWave` or :class:`CircularWave`).
        envelope: Optional amplitude envelope (for example,
            :class:`GaussianEnvelope` or :class:`RandomFieldEnvelope`);
            ``None`` gives the unbounded-cosine case with a unit multiplier.
        amplitude_tecu: Signed dTEC amplitude in TECU (scalar or trial-indexed
            array-like).
    """

    wave: Wave
    envelope: Envelope | None
    amplitude_tecu: float | xr.DataArray

    def __post_init__(self) -> None:
        """Validate the configured signed amplitude without executing Dask.

        Returns:
            None. The amplitude retains scalar/array shape and xarray
            dimensions/coordinates, with finite block checks attached on use.
        """
        object.__setattr__(
            self,
            "amplitude_tecu",
            _validate_finite(self.amplitude_tecu, "amplitude_tecu"),
        )

    def phase_and_envelope(self, x, y, t_seconds):
        """Evaluate the carrier and envelope used by measurements and grid truth.

        Args:
            x, y: Local km, as scalars, broadcast arrays or aligned DataArrays
                sharing obs or carrying independent x and y coordinates.
            t_seconds: Seconds from the scenario reference epoch, scalar or
                array on obs or time, aligned with the requested positions.

        Returns:
            Phase (rad) and dimensionless envelope. DataArrays retain the
            participating sample and trial coordinates. No envelope gives 1.
        """
        phase = self.wave.phase(x, y, t_seconds)
        if isinstance(self.envelope, GaussianEnvelope):
            u, v = packet_axes(self.wave, x, y)
            envelope = self.envelope.amplitude(
                u, v, t_seconds, self.wave.wavelength_km / self.wave.period_s
            )
        elif self.envelope is not None:
            envelope = self.envelope.amplitude(x, y, t_seconds)
        else:
            envelope = 1.0
        return phase, envelope


@dataclass(frozen=True)
class Scenario:
    """Analytical-wave scenario: one or more sources, or zero for noise-only.

    Attributes:
        sources: Tuple of :class:`Source` (may be empty for a noise-only
            control).
        reference_time: UTC scenario epoch; ``t_seconds`` are relative to it.
    """

    sources: tuple[Source, ...]
    reference_time: np.datetime64

    def evaluate(self, x, y, t_seconds) -> xr.DataArray | np.ndarray:
        """Evaluate the summed dTEC field at the given coordinates.

        Args:
            x: Along-x positions in km (scalars, NumPy arrays, or
                xarray/Dask DataArrays). Labeled inputs and parameters use
                named dimensions and outer coordinate alignment. Non-scalar
                raw arrays cannot be mixed with DataArrays: wrap them with
                explicit dimensions instead. All-raw inputs use positional
                NumPy/Dask broadcasting, including raw parameter arrays.
            y: Along-y positions in km.
            t_seconds: Times relative to ``reference_time`` in seconds.

        Returns:
            dTEC in TECU (sum of all source contributions) with the broadcast
            shape of ``x``, ``y``, ``t_seconds``, and trial-indexed source
            parameters. Works on NumPy, xarray, and Dask-backed inputs. An
            empty source list returns zeros with the requested broadcast
            dimensions.
        """
        parameters = _TrialParameterCollector(self.sources)
        inputs = (x, y, t_seconds, *parameters.arrays)
        labeled = any(isinstance(value, xr.DataArray) for value in inputs)
        sources = self.sources
        if labeled:
            for value in inputs:
                if not isinstance(value, xr.DataArray) and np.ndim(value) != 0:
                    raise ValueError(
                        "Non-scalar unlabeled arrays mixed with DataArrays require "
                        "explicit DataArray dimensions"
                    )
            trial_inputs = [
                value
                for value in inputs
                if isinstance(value, xr.DataArray) and "trial" in value.dims
            ]
            if trial_inputs:
                trials = _trial_index(trial_inputs[0])
                # The forward model already selected and chunked these parameters.
                # Only subset or reorder when coordinates actually request it.
                if any(
                    not _trial_index(value).equals(trials)
                    for value in parameters.arrays
                    if isinstance(value, xr.DataArray) and "trial" in value.dims
                ):
                    sources = select_scenario_trials(self, trials).sources
                    parameters = _TrialParameterCollector(sources)
                for value in (x, y, t_seconds):
                    if not isinstance(value, xr.DataArray) or "trial" not in value.dims:
                        continue
                    index = _trial_index(value)
                    if len(index) != len(trials) or not trials.isin(index).all():
                        raise ValueError(
                            "coordinate trial labels must match requested trial identities"
                        )
            coordinates = tuple(
                value if isinstance(value, xr.DataArray) else xr.DataArray(value)
                for value in (x, y, t_seconds)
            )
            if trial_inputs:
                coordinates = tuple(
                    value.sel(trial=trials) if "trial" in value.dims else value
                    for value in coordinates
                )
            values = [
                value if isinstance(value, xr.DataArray) else xr.DataArray(value)
                for value in parameters.arrays
            ]
            aligned = xr.align(*coordinates, *values, join="outer", copy=False)
            sources = parameters.rebind(sources, aligned[3:])
            # Leave spatial transforms independent of the time axis until phase
            # or envelope arithmetic actually combines space and time.
            x, y, t_seconds = aligned[:3]
        else:
            backend = da if any(isinstance(value, da.Array) for value in inputs) else np
            x, y, t_seconds = backend.broadcast_arrays(
                *(backend.asarray(value, dtype=float) for value in (x, y, t_seconds))
            )
        if not sources:
            return 0.0 * (x + y + t_seconds)
        total = self._evaluate_sources(sources, x, y, t_seconds)
        if isinstance(total, xr.DataArray) and "trial" in total.dims:
            total = total.transpose("trial", ...)
        return total

    def _evaluate_sources(self, sources, x, y, t_seconds):
        """Sum contributions using aligned coordinates or broadcast raw arrays.

        Labeled coordinates retain their independent axes. Compact
        parameters broadcast through native NumPy/Dask or xarray arithmetic,
        without recreating validated objects from expanded field arrays.

        Args:
            sources: Source instances with broadcast-ready parameters.
            x: Along-x positions in km (NumPy/Dask arrays, scalars, or
                DataArrays with named sample dimensions and aligned labels).
            y: Along-y positions in km, broadcast compatible with ``x``.
            t_seconds: Times in seconds relative to the epoch, sharing named
                sample dimensions/coordinates or positional raw array axes.

        Returns:
            Summed dTEC in TECU with the broadcast array shape or union of
            named sample/trial dimensions and coordinates. Dask remains lazy.
        """
        total = None
        for source in sources:
            phase, envelope = source.phase_and_envelope(x, y, t_seconds)
            contribution = source.amplitude_tecu * envelope * np.cos(phase)
            total = contribution if total is None else total + contribution
        return total


class _TrialParameterCollector:
    """Collect compact numeric source parameters, including center components."""

    def __init__(self, sources: tuple[Source, ...]) -> None:
        """Collect values from source amplitudes, waves, and envelopes.

        Args:
            sources: Sources whose compact numeric fields should be collected.

        Returns:
            None. The collector retains values without reading their payloads.
        """
        self._entries = []
        for index, source in enumerate(sources):
            self._entries.append(
                (index, "source", "amplitude_tecu", None, source.amplitude_tecu)
            )
            for owner, instance in (("wave", source.wave), ("envelope", source.envelope)):
                if instance is None:
                    continue
                for name, value in vars(instance).items():
                    if value is None:
                        continue
                    if name == "center_km":
                        for component, coordinate in enumerate(value):
                            self._entries.append(
                                (index, owner, name, component, coordinate)
                            )
                    else:
                        self._entries.append((index, owner, name, None, value))

    @property
    def arrays(self) -> list:
        """Return compact parameter values in registration order.

        Returns:
            Numeric scalars, raw arrays, or DataArrays with explicit dimensions.
        """
        return [entry[4] for entry in self._entries]

    def rebind(self, sources: tuple[Source, ...], pieces) -> list[Source]:
        """Rebind already checked compact parameters without dataclass validation.

        Args:
            sources: Original sources in registration order.
            pieces: Selected compact arrays (NumPy/Dask/xarray) matching
                :attr:`arrays` in registration order.

        Returns:
            New source list retaining the compact values and validation graphs.
            No field-sized arrays or fresh validation tasks are constructed.
        """
        by_source = {}
        for (index, owner, name, component, _), piece in zip(
            self._entries, pieces, strict=True
        ):
            updates = by_source.setdefault(index, {}).setdefault(owner, {})
            if component is None:
                updates[name] = piece
            else:
                center = updates.setdefault(name, list(sources[index].wave.center_km))
                center[component] = piece
        rebound = []
        for i, source in enumerate(sources):
            updates = by_source.get(i, {})
            wave_updates = updates.get("wave", {})
            if "center_km" in wave_updates:
                wave_updates["center_km"] = tuple(wave_updates["center_km"])
            wave = _copy_parameters(source.wave, wave_updates)
            envelope = _copy_parameters(source.envelope, updates.get("envelope", {}))
            rebound.append(
                _copy_parameters(
                    source,
                    {**updates.get("source", {}), "wave": wave, "envelope": envelope},
                )
            )
        return rebound


def _copy_parameters(instance, updates):
    """Copy a validated instance with selected, not expanded, parameter values.

    Args:
        instance: Source, wave, envelope, or None to copy.
        updates: Checked parameter values replacing existing attributes.

    Returns:
        A shallow copy without running dataclass initialization or validation.
        Existing compact validation dependencies remain attached to values.
    """
    if instance is None or not updates:
        return instance
    result = object.__new__(type(instance))
    for name, value in {**vars(instance), **updates}.items():
        object.__setattr__(result, name, value)
    return result


def _trial_index(value: xr.DataArray) -> pd.Index:
    """Read only the small authoritative trial index, never parameter data.

    Args:
        value: DataArray with a ``trial`` dimension and explicit trial labels.

    Returns:
        Unique non-null pandas trial index.
    """
    if "trial" not in value.indexes:
        raise ValueError("trial parameters require explicit trial labels")
    index = value.indexes["trial"]
    if not index.is_unique or index.hasnans:
        raise ValueError(
            "trial labels must be unique and non-null; duplicates are invalid"
        )
    return index


def select_scenario_trials(scenario: Scenario, trials, trial_chunk: int = 1) -> Scenario:
    """Select and chunk compact parameters by authoritative global trial labels.

    Args:
        scenario: Validated sources with scalar, raw, or labeled parameters.
            Trial-indexed DataArrays must have an explicit unique trial index.
        trials: Small eager one-dimensional sequence of requested trial labels,
            in output order. Duplicate, null, and missing labels are rejected.
        trial_chunk: Positive integer chunk size applied before field expansion.

    Returns:
        Scenario with selected compact ``trial`` DataArrays backed by Dask.
        Scalars and raw positional arrays are unchanged. No payload executes;
        validation runs only for compact upstream blocks used by the selection.
    """
    if (
        not isinstance(trial_chunk, (int, np.integer))
        or isinstance(trial_chunk, (bool, np.bool_))
        or trial_chunk <= 0
    ):
        raise ValueError("trial_chunk must be a positive integer")
    if isinstance(trials, xr.DataArray):
        trials = trials.data
    if isinstance(trials, da.Array):
        raise ValueError("requested trial labels must be a small eager index")
    requested = pd.Index(trials, name="trial")
    if not requested.is_unique or requested.hasnans:
        raise ValueError(
            "requested trial labels must be unique and non-null; duplicates are invalid"
        )
    collector = _TrialParameterCollector(scenario.sources)
    selected = []
    for value in collector.arrays:
        if isinstance(value, xr.DataArray) and "trial" in value.dims:
            index = _trial_index(value)
            if not requested.isin(index).all():
                raise ValueError(
                    "requested trial labels are missing from a scenario parameter"
                )
            value = value.sel(trial=requested).chunk({"trial": trial_chunk})
        selected.append(value)
    return _copy_parameters(
        scenario, {"sources": tuple(collector.rebind(scenario.sources, selected))}
    )


def _validate_wave_origin(wave) -> None:
    """Check the wave center and initial phase without reading lazy payloads.

    Args:
        wave: Planar or circular wave with a two-coordinate center and phase
            in radians, either scalar or indexed by labeled trial.

    Returns:
        None. Numeric fields are replaced in place on the frozen dataclass.
    """
    if len(wave.center_km) != 2:
        raise ValueError("center_km must be two finite values")
    object.__setattr__(wave, "phase_rad", _validate_finite(wave.phase_rad, "phase_rad"))
    object.__setattr__(
        wave,
        "center_km",
        tuple(_validate_finite(value, "center_km") for value in wave.center_km),
    )


def _check_parameter_block(block, *, parameter_name: str, constraint: str):
    """Validate one concrete compact block and return it unchanged.

    Args:
        block: NumPy numeric parameter block, before spatial expansion.
        parameter_name: Parameter name for actionable validation errors.
        constraint: One of ``positive``, ``nonnegative``, ``finite``, ``coverage``.

    Returns:
        The same block, or raises ValueError for a violated constraint.
    """
    values = np.asarray(block, dtype=float)
    valid = np.isfinite(values)
    description = "finite"
    if constraint == "positive":
        valid &= values > 0
        description += " and > 0"
    elif constraint == "nonnegative":
        valid &= values >= 0
        description += " and >= 0"
    elif constraint == "coverage":
        valid &= (values > 0) & (values < 1)
        description += " and strictly between 0 and 1"
    if not np.all(valid):
        raise ValueError(f"{parameter_name} values must be {description}")
    return block


def _checked_parameter(value, name: str, constraint: str):
    """Return a parameter carrying its compact eager or lazy validation.

    Args:
        value: Scalar, NumPy/Dask array, or DataArray with explicit dimensions
            and coordinates (normally the compact ``trial`` axis).
        name: Parameter name included in validation errors.
        constraint: Numeric constraint passed to the concrete block validator.

    Returns:
        The original eager value after validation, or a lazy checked array
        preserving xarray labels. Only dependent Dask blocks are certified.
    """
    array = value.data if isinstance(value, xr.DataArray) else value
    if isinstance(array, da.Array):
        checked = array.map_blocks(
            _check_parameter_block,
            parameter_name=name,
            constraint=constraint,
            dtype=array.dtype,
            meta=np.empty((0,) * array.ndim, dtype=array.dtype),
        )
        return value.copy(data=checked) if isinstance(value, xr.DataArray) else checked
    _check_parameter_block(array, parameter_name=name, constraint=constraint)
    return value


def _validate_positive(value, name: str):
    """Return ``value`` checked finite and positive, lazily for Dask blocks.

    Args:
        value: Numeric scalar, raw array, or labeled compact DataArray.
        name: Parameter name used in validation errors.

    Returns:
        Checked value retaining its dimensions, coordinates, and lazy backend.
    """
    return _checked_parameter(value, name, "positive")


def _validate_nonnegative(value, name: str):
    """Return ``value`` checked finite and nonnegative, lazily for Dask blocks.

    Args:
        value: Numeric scalar, raw array, or labeled compact DataArray.
        name: Parameter name used in validation errors.

    Returns:
        Checked value retaining its dimensions, coordinates, and lazy backend.
    """
    return _checked_parameter(value, name, "nonnegative")


def _validate_finite(value, name: str):
    """Return ``value`` checked finite, lazily for Dask blocks.

    Args:
        value: Numeric scalar, raw array, or labeled compact DataArray.
        name: Parameter name used in validation errors.

    Returns:
        Checked value retaining its dimensions, coordinates, and lazy backend.
    """
    return _checked_parameter(value, name, "finite")


def _validate_limits(limits, name: str) -> tuple[float, float]:
    """Validate and normalize increasing two-element coordinate limits.

    Args:
        limits: Two finite coordinate limits.
        name: Parameter name for errors.

    Returns:
        Normalized ``(minimum, maximum)`` tuple as floats.

    Raises:
        ValueError: If limits are not two finite, strictly increasing values.
    """
    values = np.asarray(limits, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or values[0] >= values[1]:
        raise ValueError(f"{name} must contain two finite increasing values")
    return float(values[0]), float(values[1])


def _expit(value):
    """Return a numerically stable logistic transform.

    Args:
        value: Scalar or NumPy/Dask array to transform.

    Returns:
        Logistic transform of ``value`` with matching shape and lazy Dask
        execution when applicable.
    """
    return 0.5 * (1.0 + np.tanh(0.5 * value))


def _smooth_random_field(
    x,
    y,
    t_seconds,
    correlation_length_km,
    correlation_time_s,
    seed: int | xr.DataArray,
    *,
    stream: int,
):
    """Evaluate a seeded smooth Gaussian random field with Fourier features.

    Args:
        x: First spatial coordinate in km.
        y: Second spatial coordinate in km.
        t_seconds: Time coordinate in seconds.
        correlation_length_km: Spatial squared-exponential correlation scale
            in km; scalar or broadcast-compatible array.
        correlation_time_s: Temporal squared-exponential correlation scale in
            seconds; scalar or broadcast-compatible array.
        seed: Integer or compact seeds indexed by global trial labels.
        stream: Integer namespace separating independent uses of the same
            root seed (for example, envelope and sampling-density fields).

    Returns:
        Zero-mean, approximately unit-variance field with the broadcast shape
        of the supplied coordinates and scales. DataArrays retain shared obs
        or independent x/y/time dimensions and optional trial labels. NumPy
        and Dask inputs retain their respective eager or lazy behavior.
    """
    args = (x, y, t_seconds, correlation_length_km, correlation_time_s, seed)
    if any(isinstance(arg, xr.DataArray) for arg in args):
        return xr.apply_ufunc(
            _smooth_random_field,
            *args,
            kwargs={"stream": stream},
            dask="allowed",
        )
    if any(isinstance(arg, da.Array) for arg in args):
        # Keep the 96-feature sum inside each numerical block. A graph of
        # individual Fourier terms creates hundreds of tasks per output block.
        kernel = partial(_smooth_random_field, stream=stream)
        return da.core.elemwise(kernel, *args, dtype=np.float64)
    # Draw coefficients only for compact seeds (one per trial in this block).
    # Preserve the scalar draw order used by sampling density and saved fields.
    n_features = 96
    features = []
    for value in np.asarray(seed).flat:
        rng = np.random.default_rng(np.random.SeedSequence([int(value), stream]))
        features.append(
            np.column_stack(
                (
                    rng.normal(size=(n_features, 2)),
                    rng.normal(size=n_features),
                    rng.uniform(0, 2 * np.pi, size=n_features),
                )
            )
        )
    coefficients = np.asarray(features).reshape((*np.shape(seed), n_features, 4))
    field = 0.0 * (x + y + t_seconds)
    for kx, ky, omega, offset in np.moveaxis(coefficients, (-2, -1), (0, 1)):
        field = field + np.cos(
            kx * x / correlation_length_km
            + ky * y / correlation_length_km
            + omega * t_seconds / correlation_time_s
            + offset
        )
    return np.sqrt(2.0 / n_features) * field


def sample_parameters(
    scenario: Scenario,
    n_trials: int,
    seed: int,
    ranges: dict | None = None,
) -> Scenario:
    """Sample per-trial source parameters from [min, max] ranges.

    Builds a new :class:`Scenario` whose scalar source parameters are
    replaced with trial-indexed xarray DataArrays drawn from uniform
    distributions over the requested ranges. Parameters not listed in
    ``ranges`` keep their constant values.

    Args:
        scenario: Template scenario with constant parameters.
        n_trials: Number of trials to sample.
        seed: Seed for the parameter-sampling random stream (separate from
            geometry and noise streams).
        ranges: Mapping of ``"{source_index}.{field}"`` keys to
            ``[min, max]`` pairs, e.g. ``{"0.wavelength_km": [150, 400]}``.
            Random field seeds are always derived by source and trial.

    Returns:
        A new :class:`Scenario` with trial-indexed parameters where
        requested; the ``reference_time`` is unchanged.

    Raises:
        ValueError: If a range is not a two-element finite pair with
            ``min <= max`` or names an unknown source.
    """
    if ranges is None:
        ranges = {}
    rng = np.random.default_rng(seed)
    new_sources = []
    for i, source in enumerate(scenario.sources):
        source_ranges = {
            key.split(".", 1)[1]: value
            for key, value in ranges.items()
            if key.split(".", 1)[0] == str(i)
        }
        if isinstance(source.envelope, RandomFieldEnvelope):
            source = dataclasses.replace(
                source,
                envelope=dataclasses.replace(
                    source.envelope, seed=random_field_seeds(seed, i, n_trials)
                ),
            )
        new_sources.append(_sample_source(source, source_ranges, n_trials, rng))
    unknown = [
        k for k in ranges if not 0 <= int(k.split(".", 1)[0]) < len(scenario.sources)
    ]
    if unknown:
        raise ValueError(f"ranges reference unknown sources: {unknown}")
    return Scenario(tuple(new_sources), scenario.reference_time)


def _sample_source(
    source: Source,
    ranges: dict,
    n_trials: int,
    rng: np.random.Generator,
) -> Source:
    """Sample one source's parameters from ranges.

    Args:
        source: Template source with constant parameters.
        ranges: Mapping of parameter name to ``[min, max]`` pairs for this
            source.
        n_trials: Number of trials.
        rng: Parameter-sampling random generator.

    Returns:
        A new :class:`Source` with requested parameters replaced by
        trial-indexed DataArrays.
    """
    wave = source.wave
    envelope = source.envelope
    if not ranges:
        return source
    wave_fields = {}
    env_fields = {}
    amp_range = ranges.get("amplitude_tecu")
    for name, value in ranges.items():
        if name == "amplitude_tecu":
            continue
        if hasattr(wave, name):
            wave_fields[name] = value
        elif name != "seed" and envelope is not None and hasattr(envelope, name):
            env_fields[name] = value
        else:
            raise ValueError(f"unknown parameter '{name}' for source wave/envelope")

    new_wave = dataclasses.replace(
        wave,
        **{
            name: draw_parameter(pair, n_trials, rng)
            for name, pair in wave_fields.items()
        },
    )
    new_envelope = (
        dataclasses.replace(
            envelope,
            **{
                name: draw_parameter(pair, n_trials, rng)
                for name, pair in env_fields.items()
            },
        )
        if envelope is not None
        else None
    )
    new_amplitude = (
        draw_parameter(amp_range, n_trials, rng)
        if amp_range is not None
        else source.amplitude_tecu
    )
    return Source(new_wave, new_envelope, new_amplitude)


def draw_parameter(pair, n_trials: int, rng: np.random.Generator) -> xr.DataArray:
    """Draw uniform parameter values in global trial order.

    Args:
        pair: Finite lower and upper bounds in the parameter's physical units.
        n_trials: Number of values to draw.
        rng: Parameter generator shared by all sources in their configured order.

    Returns:
        One numeric DataArray on (trial,) with trial coordinates 0..n_trials-1.
    """
    if len(pair) != 2 or not all(np.isfinite(pair)) or pair[0] > pair[1]:
        raise ValueError(f"invalid [min, max] range: {pair}")
    return xr.DataArray(
        rng.uniform(*pair, size=n_trials), coords=[("trial", np.arange(n_trials))]
    )
