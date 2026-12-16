from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import numpy as np
import pandas as pd
import xarray
from omegaconf import ListConfig
from zarr.codecs import BloscCodec

import gnss_tid.parameter
import gnss_tid.simulate
from gnss_tid.simulate.physics import draw_parameter, with_spreading

if TYPE_CHECKING:
    from dask.distributed import Client
    from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)


def _resolve_scenario(cfg: DictConfig, reference_time: np.datetime64):
    """Resolve the analytical scenario from config.

    Builds the scenario from explicit ``scenario.sources`` when supplied;
    otherwise falls back to the legacy flat ``wave_type`` grid preset
    (``planar`` or ``spherical``) with the historical parameter ranges.
    Per-trial [min, max] ranges are sampled from the parameter seed stream.

    Args:
        cfg: Hydra config with ``scenario`` (or legacy ``wave_type``),
            ``n_trials``, and ``seed``.
        reference_time: Scenario epoch (UTC, timezone-naive).

    Returns:
        Tuple ``(scenario, ranges)`` where ``scenario`` is the resolved
        :class:`gnss_tid.simulate.Scenario` and ``ranges`` maps
        ``"{source}.{field}"`` keys to [min, max] pairs.

    Raises:
        ValueError: If neither explicit sources nor a known legacy
            ``wave_type`` is configured.
    """
    sources_cfg = (cfg.get("scenario") or {}).get("sources")
    if sources_cfg is not None:
        rng = np.random.default_rng(int(cfg.seed))
        ranges = {}
        sources = tuple(
            _resolve_source(src, index, int(cfg.n_trials), rng, ranges)
            for index, src in enumerate(sources_cfg)
        )
        scenario = gnss_tid.simulate.Scenario(sources, reference_time)
        _warn_excessive_spreading(scenario)
        return scenario, ranges

    wave_type = str(cfg.wave_type)
    if wave_type == "spherical":
        wave = gnss_tid.simulate.CircularWave(300.0, 1800.0, center_km=(0.0, 0.0))
    elif wave_type == "planar":
        wave = gnss_tid.simulate.PlanarWave(300.0, 1800.0)
    else:
        raise ValueError(f"unknown legacy wave_type: {wave_type}")
    scenario = gnss_tid.simulate.Scenario(
        (gnss_tid.simulate.Source(wave, None, 1.0),), reference_time
    )
    return scenario, {}


def _resolve_source(src: DictConfig, index: int, n_trials: int, rng, ranges: dict):
    """Construct one wave packet, drawing parameters in reproducible order.

    Args:
        src: Wave and optional envelope settings in user-facing units.
        index: Source position used to qualify recorded parameter names.
        n_trials: Number of global trial labels.
        rng: Experiment parameter generator.
        ranges: Mapping updated with the source's sampled bounds in model units.

    Returns:
        A Source containing scalars or DataArrays on (trial,) with labels
        0..n_trials-1. The draw order is wave, envelope, spreading, amplitude.
    """

    def parameter(name, value, convert=float):
        """Convert a fixed value or sample a pair of bounds after conversion.

        Args:
            name: Field name in model units.
            value: Optional scalar or pair of uniform sampling bounds.
            convert: Conversion from a configuration scalar to model units.

        Returns:
            None, a scalar, or a DataArray on (trial,) indexed by global trial ID.
        """
        if value is None:
            return None
        if not isinstance(value, (list, tuple, ListConfig)):
            return convert(value)
        bounds = [convert(v) for v in value]
        ranges[f"{index}.{name}"] = bounds
        return draw_parameter(bounds, n_trials, rng)

    w = src.wave
    common = {
        "wavelength_km": parameter("wavelength_km", w.wavelength_km),
        "period_s": parameter("period_s", w.period_min, lambda v: float(v) * 60),
        "phase_rad": float(w.get("phase_rad", 0)),
        "center_km": (float(w.get("center_x_km", 0)), float(w.get("center_y_km", 0))),
    }
    if w.type == "planar":
        direction = parameter(
            "direction_rad", w.get("direction_deg", 0), lambda v: float(v) * np.pi / 180
        )
        wave = gnss_tid.simulate.PlanarWave(**common, direction_rad=direction)
    elif w.type in ("spherical", "circular"):
        wave = gnss_tid.simulate.CircularWave(**common)
    else:
        raise ValueError(f"unknown wave type: {w.type}")

    env = src.get("envelope")
    envelope = None
    if env and env.type == "gaussian":
        envelope = gnss_tid.simulate.GaussianEnvelope(
            sigma_u_km=parameter("sigma_u_km", env.sigma_u_km),
            sigma_v_km=parameter("sigma_v_km", env.get("sigma_v_km")),
            speed_ratio=parameter("speed_ratio", env.get("speed_ratio", 0.9)),
            center_u_km=parameter("center_u_km", env.get("center_u_km", 0)),
            spreading_time_s=parameter("spreading_time_s", env.get("spreading_time_s")),
        )
    elif env and env.type == "random_field":
        envelope = gnss_tid.simulate.RandomFieldEnvelope(
            correlation_length_km=parameter(
                "correlation_length_km", env.correlation_length_km
            ),
            correlation_time_s=parameter("correlation_time_s", env.correlation_time_s),
            coverage=parameter("coverage", env.get("coverage", 0.5)),
            motion=str(env.get("motion", "stationary")),
            seed=int(env.get("seed", 0)),
        )
    elif env:
        raise ValueError(f"unknown envelope type: {env.type}")
    if env and env.get("spreading_epsilon") is not None:
        epsilon = parameter("spreading_epsilon", env.spreading_epsilon)
        envelope = with_spreading(wave, envelope, epsilon)
    amplitude = parameter("amplitude_tecu", w.get("amplitude_tecu"))
    return gnss_tid.simulate.Source(
        wave, envelope, 1.0 if amplitude is None else amplitude
    )


def _warn_excessive_spreading(scenario: gnss_tid.simulate.Scenario) -> None:
    """Warn when longitudinal spreading can overtake a moving packet's rear.

    Args:
        scenario: Resolved scenario whose source parameters may be scalar or
            indexed by ``trial``.

    Returns:
        None. Emits a warning when a moving source has
        ``sigma_u_km / (speed_ratio * wavelength_km / period_s * spreading_time_s)``
        greater than 0.5.
    """
    for index, source in enumerate(scenario.sources):
        envelope = source.envelope
        if not isinstance(envelope, gnss_tid.simulate.GaussianEnvelope):
            continue
        if envelope.spreading_time_s is None:
            continue
        sigma_u, speed_ratio, wavelength, period, spreading_time = np.broadcast_arrays(
            np.asarray(envelope.sigma_u_km, dtype=float),
            np.asarray(envelope.speed_ratio, dtype=float),
            np.asarray(source.wave.wavelength_km, dtype=float),
            np.asarray(source.wave.period_s, dtype=float),
            np.asarray(envelope.spreading_time_s, dtype=float),
        )
        moving = speed_ratio > 0
        if not np.any(moving):
            continue
        epsilon = sigma_u[moving] / (
            speed_ratio[moving]
            * wavelength[moving]
            / period[moving]
            * spreading_time[moving]
        )
        maximum = float(np.max(epsilon))
        if maximum > 0.5:
            LOGGER.warning(
                "source %d has longitudinal spreading ratio epsilon up to %.2f; "
                "values above 0.5 can cause its rear envelope boundary to move backward",
                index,
                maximum,
            )


def _resolve_sampler(cfg: DictConfig, *, geometry_seed: int | None = None):
    """Resolve the sampler from config.

    Args:
        cfg: Hydra config with a ``sampler`` group (``grid``, ``real_gnss``,
            ``orbit_gnss``, or ``random_spatial`` type).
        geometry_seed: Derived seed for one simulated network, if supplied.

    Returns:
        A :class:`gnss_tid.simulate.GridSampler`,
        :class:`gnss_tid.simulate.RealGNSSSampler`, or
        :class:`gnss_tid.simulate.OrbitGNSSSampler`, or
        :class:`gnss_tid.simulate.RandomSpatialSampler` configured from the
        sampler group.

    Raises:
        ValueError: If the sampler type is unknown.
    """
    sampler_type = str(cfg.sampler.type)
    if geometry_seed is None:
        geometry_seed = int(cfg.sampler.get("seed", cfg.get("seed", 0)))
    if sampler_type == "grid":
        return gnss_tid.simulate.GridSampler(
            start_time=cfg.sampler.start_time,
            end_time=cfg.sampler.end_time,
            cadence_s=float(cfg.sampler.cadence_s),
            xlim=tuple(cfg.sampler.xlim),
            ylim=tuple(cfg.sampler.ylim),
            hres=float(cfg.sampler.hres),
        )
    if sampler_type == "real_gnss":
        from gnss_tid.coords import Local2D
        from gnss_tid.pointdata import load_observations

        obs, rx = load_observations(
            files=list(cfg.sampler.files),
            lat_limits=list(cfg.sampler.latitude_limits),
            lon_limits=list(cfg.sampler.longitude_limits),
            time_limits=list(cfg.sampler.time_limits),
            el_min=float(cfg.sampler.get("el_min", 0.0)),
            q_thresh=float(cfg.sampler.get("q_thresh", 0.99)),
            n_jobs=int(cfg.sampler.get("n_jobs", 1)),
            pbar=False,
        )
        proj = Local2D.from_geodetic(
            float(cfg.sampler.projection.lat),
            float(cfg.sampler.projection.lon),
            float(cfg.sampler.projection.height_km),
        )
        return gnss_tid.simulate.RealGNSSSampler(
            obs=obs,
            rx=rx,
            proj=proj,
            true_height_km=float(cfg.sampler.true_height_km),
            start_time=cfg.sampler.start_time,
            end_time=cfg.sampler.end_time,
            cadence_s=float(cfg.sampler.cadence_s),
            el_min=float(cfg.sampler.get("el_min", 0.0)),
            availability=str(cfg.sampler.get("availability", "geometry")),
            tec_column=cfg.sampler.get("tec_column"),
            timestamp_tolerance_s=float(cfg.sampler.get("timestamp_tolerance_s", 0.0)),
        )
    if sampler_type == "orbit_gnss":
        receivers = cfg.sampler.get("receivers")
        satellites = cfg.sampler.get("satellites")
        return gnss_tid.simulate.OrbitGNSSSampler(
            n_rx=int(cfg.sampler.get("n_rx", 20)),
            n_sat=int(cfg.sampler.get("n_sat", 8)),
            lat_range=tuple(cfg.sampler.get("lat_range", (35.0, 45.0))),
            lon_range=tuple(cfg.sampler.get("lon_range", (-110.0, -100.0))),
            el_min=float(cfg.sampler.get("el_min", 15.0)),
            seed=geometry_seed,
            receivers=np.asarray(receivers, dtype=float) if receivers else None,
            satellites=np.asarray(satellites, dtype=float) if satellites else None,
            start_time=cfg.sampler.get("start_time"),
            end_time=cfg.sampler.get("end_time"),
            cadence_s=float(cfg.sampler.get("cadence_s", 60.0)),
        )
    if sampler_type == "random_spatial":
        return gnss_tid.simulate.RandomSpatialSampler(
            mean_density=float(cfg.sampler.mean_density),
            correlation_length_km=float(cfg.sampler.correlation_length_km),
            correlation_time_s=float(cfg.sampler.get("correlation_time_s", 1800.0)),
            contrast=float(cfg.sampler.get("contrast", 1.0)),
            seed=geometry_seed,
            start_time=cfg.sampler.get("start_time"),
            end_time=cfg.sampler.get("end_time"),
            cadence_s=float(cfg.sampler.get("cadence_s", 60.0)),
            xlim=tuple(cfg.sampler.get("xlim", (-1500.0, 1500.0))),
            ylim=tuple(cfg.sampler.get("ylim", (-1500.0, 1500.0))),
        )
    raise ValueError(f"unknown sampler type: {sampler_type}")


def _reserve_output_dir(root: Path, experiment_id: str) -> Path:
    """Reserve a unique experiment output directory exclusively.

    Args:
        root: Configurable output root directory.
        experiment_id: Collision-resistant experiment ID.

    Returns:
        The reserved experiment directory path (created).

    Raises:
        FileExistsError: If the destination already exists, including
            concurrent same-time launches.
    """
    exp_dir = root / experiment_id
    if exp_dir.exists():
        raise FileExistsError(
            f"experiment directory {exp_dir} already exists; reserve a new "
            "unique experiment_id"
        )
    exp_dir.mkdir(parents=True)
    return exp_dir


def _validate_detector_settings(cfg: DictConfig) -> None:
    """Reject unsupported detector scalars before geometry preparation.

    Args:
        cfg: Config with patch/FFT/stride sizes and smoothing/threshold settings.

    Returns:
        None. Does not build or execute numerical graphs.

    Raises:
        ValueError: If a setting is incompatible with the existing estimator.
    """
    smooth_win = int(cfg.get("smooth_win", 9))
    if smooth_win <= 0 or smooth_win % 2 == 0:
        raise ValueError("smooth_win must be positive and odd")
    if not 0 < float(cfg.get("q_threshold", 0.95)) < 1:
        raise ValueError("q_threshold must be in (0, 1)")
    if int(cfg.get("density_threshold", 5)) <= 0:
        raise ValueError("density_threshold must be positive")
    block = int(cfg.block_size)
    if block < 3:
        raise ValueError("block_size must be >= 3")
    if int(cfg.step_size) <= 0:
        raise ValueError("step_size must be positive")
    if int(cfg.nfft) < block:
        raise ValueError("nfft must be >= block_size")


def _validate_detector_view(data: xarray.Dataset, cfg: DictConfig) -> None:
    """Preflight-validate the grid dataset for the estimator.

    Args:
        data: Dataset with ``image(trial, time, y, x)`` and ``density``.
        cfg: Hydra config with detector settings (``block_size``,
            ``step_size``, ``nfft``, ``smooth_win``, ``q_threshold``,
            ``density_threshold``).

    Returns:
        None. Reads only compact dimension indexes, never image/density payloads.

    Raises:
        ValueError: If the time axis is not regularly spaced/increasing,
            spatial axes are not uniform, spatial axes are smaller than
            ``block_size``, ``smooth_win`` is even, or ``nfft``/``step_size``
            settings are incompatible.
    """
    _validate_detector_settings(cfg)
    time = data["time"].values
    if time.size < 2:
        raise ValueError("image time axis needs at least two epochs")
    dt = np.diff(time) / np.timedelta64(1, "s")
    if np.any(dt <= 0):
        raise ValueError("image time axis must be strictly increasing")
    if not np.allclose(dt, dt[0]):
        raise ValueError("image time axis must be regularly spaced for the estimator")

    for axis in ("x", "y"):
        values = data[axis].values
        if values.size < int(cfg.block_size):
            raise ValueError(
                f"{axis} axis has {values.size} pixels; needs >= block_size "
                f"{cfg.block_size}"
            )
        spacing = np.diff(values)
        if np.any(spacing <= 0) or not np.allclose(spacing, spacing[0]):
            raise ValueError(f"{axis} axis must be uniformly increasing in km")

    if not np.isclose(np.diff(data.x.values)[0], np.diff(data.y.values)[0]):
        LOGGER.warning(
            "unequal x/y spacing: estimator uses x spacing for both spectral axes"
        )


def _resolve_execution(cfg: DictConfig):
    """Resolve execution sizes and the shared chunk policy without computing.

    Args:
        cfg: Experiment configuration; omitted chunk keys use ChunkPolicy defaults.

    Returns:
        Tuple of chunk policy, positive generation size, and estimation size.

    Raises:
        ValueError: If operational sizes or image window settings are invalid.
    """
    policy = gnss_tid.simulate.ChunkPolicy(**dict(cfg.get("chunks") or {}))
    estimation = int(cfg.get("batch_size", 1))
    generation = int(cfg.get("generation_batch_size", estimation))
    for name, value in (
        ("n_trials", int(cfg.n_trials)),
        ("batch_size", estimation),
        ("generation_batch_size", generation),
        ("image.window", int((cfg.get("image") or {}).get("window", 1))),
        ("image.step", int((cfg.get("image") or {}).get("step", 1))),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if cfg.get("estimate", True):
        _validate_detector_settings(cfg)
    return policy, generation, estimation


def _log_graph(stage: str, data: xarray.Dataset) -> None:
    """Log lazy graph metadata without evaluating dataset payloads.

    Args:
        stage: Stage label.
        data: Lazy dataset, including all variable dimensions and coordinates.

    Returns:
        None. Logs shapes, chunks, graph size, and largest block bytes.
    """
    graph = data.__dask_graph__()
    blocks = [
        int(np.prod([max(c) for c in var.chunks])) * var.dtype.itemsize
        for var in data.variables.values()
        if var.chunks and all(var.shape)
    ]
    LOGGER.info(
        "%s: sizes=%s chunks=%s tasks=%d max_block_bytes=%d",
        stage,
        dict(data.sizes),
        {name: var.chunks for name, var in data.variables.items() if var.chunks},
        len(graph) if graph is not None else 0,
        max(blocks, default=0),
    )


def _write_batch(data: xarray.Dataset, path: Path, *, first: bool) -> None:
    """Execute one sequential Zarr sink with safe, batch-independent storage.

    Args:
        data: Lazy image/truth or estimator dataset. Every variable or coordinate
            carrying ``trial`` is rechunked and stored with trial chunks of one.
        path: Owned output Zarr store.
        first: Whether to create the store rather than append trials.

    Returns:
        None. Returns only after the batch sink succeeds.
    """
    data = data.copy(deep=False).chunk({"trial": 1})
    encoding = {}
    for name, variable in data.variables.items():
        # Discard inherited source-store encodings before choosing this sink's layout.
        variable.encoding = {}
        if first and "trial" in variable.dims:
            encoding[name] = {
                "chunks": tuple(
                    1 if dim == "trial" else max(chunks)
                    for dim, chunks in zip(
                        variable.dims,
                        variable.chunks or tuple((s,) for s in variable.shape),
                        strict=True,
                    )
                )
            }
    _log_graph("sink " + path.name, data)
    if first:
        compressor = BloscCodec(cname="lz4", clevel=5, shuffle="shuffle")
        for name in ("image", "density"):
            if name in data:
                encoding.setdefault(name, {})["compressors"] = compressor
        data.to_zarr(
            path,
            mode="w",
            encoding=encoding,
            zarr_format=3,
            safe_chunks=True,
            align_chunks=True,
        )
    else:
        # Trial chunks of one make every absolute append offset a safe boundary.
        data.to_zarr(
            path, mode="a-", append_dim="trial", safe_chunks=True, align_chunks=True
        )


def _validate_axes(product: xarray.Dataset, name: str, trials, schedule) -> None:
    """Check exact trial and time coverage after reopening a product.

    Args:
        product: Image and density on (trial, time, y, x), or estimates on
            (trial, time, py, px), with explicit trial and time coordinates.
        name: Product label for error reporting.
        trials: Ordered global trial labels.
        schedule: Expected image window start timestamps.

    Returns:
        None. Raises RuntimeError for missing, duplicate or reordered labels.
    """
    if "trial" not in product.coords or not np.array_equal(product.trial, trials):
        raise RuntimeError(f"incomplete run: {name} trial labels differ from config")
    if "time" not in product.coords or not np.array_equal(product.time, schedule):
        raise RuntimeError(f"incomplete run: {name} schedule differs from config")


def _validate_coverage(
    images: xarray.Dataset,
    results: xarray.Dataset | None,
    trials: np.ndarray,
    schedule: np.ndarray,
    truth: xarray.Dataset,
) -> None:
    """Check reopened products against independent configured coverage and truth.

    Args:
        images: Reopened image/density dataset with trial/time coordinates.
        results: Reopened estimator dataset, or None for generation-only runs.
        trials: Configured ordered global trial labels, never derived from storage.
        schedule: Expected image epochs derived from the sampler's master schedule.
        truth: Expected compact truth coordinates, built from the original scenario
            and configured trial labels, not from a batch or stored payload.

    Returns:
        None. Computes only compact truth/coordinate checks.

    Raises:
        RuntimeError: If any product has missing, duplicate, or reordered coverage
            or its stored source/trial truth differs from the configured scenario.
    """
    _validate_axes(images, "images", trials, schedule)
    if results is not None:
        _validate_axes(results, "results", trials, schedule)
    missing = set(truth.coords) - set(images.coords)
    if missing:
        raise RuntimeError(f"incomplete run: missing truth coordinate {min(missing)}")
    # Submit one read for the small trial/source coordinates, never the images.
    actual = images.coords.to_dataset()[list(truth.coords)].load()
    expected = truth.compute()
    for name in expected.coords:
        if not actual[name].variable.equals(expected[name].variable):
            raise RuntimeError(f"incomplete run: misaligned truth coordinate {name}")


def _prepare_samples(
    cfg, reference_time, policy, client, stack, *, trial=None, seed=None
):
    """Build a grid or prepare one point network and register its cleanup.

    Args:
        cfg: Experiment configuration including sampler and image settings.
        reference_time: UTC scenario epoch.
        policy: Dask chunk sizes.
        client: Optional caller-owned distributed client.
        stack: ExitStack keeping prepared arrays alive through their Zarr write.
        trial: Global trial label for simulated diagnostic filenames.
        seed: Geometry seed for this trial, absent for recorded data and grids.

    Returns:
        Samples, initialized image maker (None for grids), and image epochs.
        Grid samples include time, x and y coordinates and t_seconds(time).
    """
    from gnss_tid.coords import Local2D

    sampler = (
        _resolve_sampler(cfg)
        if seed is None
        else _resolve_sampler(cfg, geometry_seed=int(seed))
    )
    if cfg.sampler.type == "grid":
        samples = sampler.sample_chunked(reference_time, chunks=policy)
        return samples, None, np.asarray(samples.time)

    image_cfg = cfg.image
    if cfg.sampler.type == "orbit_gnss":
        proj = Local2D.from_geodetic(
            float(np.mean(sampler.lat_range)),
            float(np.mean(sampler.lon_range)),
            float(image_cfg.get("reconstruction_height_km", 350.0)),
        )
        chunked = sampler.sample_chunked(reference_time, proj, chunks=policy)
    else:
        chunked = sampler.sample_chunked(reference_time, chunks=policy)
    samples = gnss_tid.simulate.prepare_geometry(chunked, client=client)
    stack.callback(samples.release)
    LOGGER.info(
        "prepared geometry: trial=%s observations=%d",
        trial,
        sum(samples.partition_lengths),
    )
    diagnostics = cfg.sampler.get("diagnostics_path")
    if diagnostics:
        stem = str(diagnostics) if trial is None else f"{diagnostics}_trial_{trial}"
        samples.export_diagnostics(stem)
    maker = hydra.utils.instantiate(image_cfg.image_maker)
    if cfg.sampler.type == "random_spatial":
        maker.initialize_from_cartesian_bounds(
            xlim=tuple(image_cfg.get("xlim", samples.xlim)),
            ylim=tuple(image_cfg.get("ylim", samples.ylim)),
        )
    else:
        maker.initialize_from_bounds(
            proj=samples.proj,
            lat_limits=tuple(image_cfg.get("latitude_limits", (30.0, 50.0))),
            lon_limits=tuple(image_cfg.get("longitude_limits", (-115.0, -95.0))),
        )
        height = float(image_cfg.get("reconstruction_height_km", samples.true_height_km))
        if not np.isclose(height, samples.true_height_km):
            LOGGER.warning(
                "No ray reprojection to %s km; using sampled coordinates at %s km",
                height,
                samples.true_height_km,
            )
    window = int(image_cfg.get("window", 1))
    step = int(image_cfg.get("step", 1))
    epochs = np.asarray(samples.schedule)
    return samples, maker, epochs[: max(0, len(epochs) - window + 1) : step]


def _generate_images(cfg, scenario, policy, labels, samples, image_maker):
    """Simulate the trials associated with one set of coordinates.

    Args:
        cfg: Experiment settings for measurement noise and reconstruction.
        scenario: Wave sources with parameters indexed by global trial label.
        policy: Dask chunk sizes for the forward model.
        labels: Global trial labels, one per independently generated network.
        samples: Prepared points or grid with time, x, y and t_seconds(time).
        image_maker: Initialized interpolator, or None for grid data.

    Returns:
        Lazy dataset with image and density on (trial, time, y, x), corresponding
        dimension coordinates, and source truth indexed by trial and source.
    """
    image_cfg = cfg.get("image") or {}
    sampler_type = cfg.sampler.type
    noise_std = (cfg.get("noise") or {}).get("std_tecu")
    forward = gnss_tid.simulate.AnalyticalTECForwardModel(scenario, labels, chunks=policy)
    field = forward.measure(samples)
    if noise_std is not None:
        # Preserve the full original sample layout until noise is attached.
        field = gnss_tid.simulate.add_noise(field, float(noise_std), int(cfg.seed) + 2)
    if sampler_type == "grid":
        data = gnss_tid.simulate.build_grid_dataset(
            samples,
            field,
            scenario,
            smooth_pixels=int(image_cfg.get("grid_smoothing_pixels", 0) or 0),
            output_dtype=str(cfg.get("output_dtype", "float32")),
        )
    else:
        data = gnss_tid.simulate.build_gnss_dataset(
            samples,
            field,
            scenario,
            image_maker,
            window=int(image_cfg.get("window", 1)),
            step=int(image_cfg.get("step", 1)),
            schedule=samples.schedule,
            output_dtype=str(cfg.get("output_dtype", "float32")),
            memory_budget_bytes=int(image_cfg.get("memory_budget_bytes", 512 * 1024**2)),
        )
    data.attrs.update(
        rng_algorithm=gnss_tid.simulate.RNG_VERSION,
        rng_namespace="measurement:4",
        noise_seed=int(cfg.seed) + 2,
        noise_std_tecu=0.0 if noise_std is None else float(noise_std),
        parameter_seed=int(cfg.seed),
        scenario_reference_time=str(scenario.reference_time),
        sampler_type=sampler_type,
    )
    if image_maker is not None:
        data.attrs["image_maker"] = str(image_cfg.image_maker._target_)
        if image_cfg.image_maker.get("neighbors") is not None:
            data.attrs["image_neighbors"] = int(image_cfg.image_maker.neighbors)
    if sampler_type == "random_spatial":
        data.attrs.update(
            geometry_rng_algorithm=gnss_tid.simulate.RANDOM_SPATIAL_RNG_VERSION,
            geometry_rng_namespace=gnss_tid.simulate.RANDOM_SPATIAL_RNG_NAMESPACE,
            geometry_correlation_time_s=float(
                cfg.sampler.get("correlation_time_s", 1800.0)
            ),
        )
    return data


def _run_experiment(
    cfg: DictConfig,
    data_fn: Path,
    output_fn: Path,
    client: Client | None,
) -> None:
    """Generate bounded lazy trial batches and execute sequential product sinks.

    Args:
        cfg: Hydra config for any supported sampler.
        data_fn: Output Zarr path for the image dataset.
        output_fn: Output Zarr path for the estimator results.
        client: Optional initialized Dask client (closed by the caller).

    Returns:
        None. Publishes completion only after independent reopened coverage checks.

    Raises:
        Exception: Preparation, graph, sink, or validation failure. Partial products
            and explicit diagnostics are preserved; prepared geometry is released.
    """
    status_path = Path(str(data_fn) + "_status.zarr")
    if status_path.exists():
        raise FileExistsError(f"completed experiment already exists: {status_path}")
    policy, generation_batch, estimation_batch = _resolve_execution(cfg)
    reference_time = pd.Timestamp(cfg.reference_time).to_datetime64()
    scenario, _ranges = _resolve_scenario(cfg, reference_time)
    sampler_type = str(cfg.sampler.type)
    trials = np.arange(int(cfg.n_trials))
    started = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    noise_std = (cfg.get("noise") or {}).get("std_tecu")
    if noise_std is not None and (
        not np.isfinite(float(noise_std)) or float(noise_std) < 0
    ):
        raise ValueError("noise.std_tecu must be finite and nonnegative")
    if client is not None:
        workers = client.scheduler_info()["workers"]
        LOGGER.info(
            "worker topology: %s",
            {
                key: {k: worker.get(k) for k in ("nthreads", "memory_limit")}
                for key, worker in workers.items()
            },
        )
    LOGGER.info(
        "execution chunks=%s generation_batch=%d estimation_batch=%d",
        policy,
        generation_batch,
        estimation_batch,
    )
    truth = gnss_tid.simulate._attach_truth(
        xarray.Dataset(coords={"trial": trials}), scenario
    )
    simulated = sampler_type in ("random_spatial", "orbit_gnss")
    if simulated:
        root = int(cfg.sampler.get("seed", cfg.seed))
        seeds = np.array(
            [
                np.random.SeedSequence(root, spawn_key=(int(label),)).generate_state(
                    1, dtype=np.uint64
                )[0]
                for label in trials
            ]
        )
        truth = truth.assign_coords(geometry_seed=("trial", seeds))

    with ExitStack() as fixed:
        if not simulated:
            samples, maker, schedule = _prepare_samples(
                cfg, reference_time, policy, client, fixed
            )
        for start in range(0, len(trials), generation_batch):
            labels = trials[start : start + generation_batch]
            LOGGER.info("generating trials %s", labels)
            with ExitStack() as batch:
                if simulated:
                    parts = []
                    for label in labels:
                        samples, maker, schedule = _prepare_samples(
                            cfg,
                            reference_time,
                            policy,
                            client,
                            batch,
                            trial=label,
                            seed=seeds[label],
                        )
                        parts.append(
                            _generate_images(
                                cfg, scenario, policy, np.array([label]), samples, maker
                            )
                        )
                    data = xarray.concat(
                        parts, dim="trial", coords="minimal", join="exact"
                    )
                    del parts
                    data = data.assign_coords(geometry_seed=("trial", seeds[labels]))
                else:
                    data = _generate_images(cfg, scenario, policy, labels, samples, maker)
                if start == 0 and cfg.get("estimate", True):
                    _validate_detector_view(data, cfg)
                _write_batch(data, data_fn, first=start == 0)
                del data
    with xarray.open_zarr(data_fn) as images:
        _validate_coverage(images, None, trials, schedule, truth)
        if cfg.get("estimate", True):
            for start in range(0, len(trials), estimation_batch):
                batch = images.isel(trial=slice(start, start + estimation_batch))
                LOGGER.info(
                    "estimating trials %s", trials[start : start + estimation_batch]
                )
                params = gnss_tid.parameter.estimate_parameters_dask(
                    batch,
                    Nfft=int(cfg.nfft),
                    block_size=int(cfg.block_size),
                    step_size=int(cfg.step_size),
                    normalize=cfg.get("norm"),
                    smooth_win=int(cfg.get("smooth_win", 9)),
                    q_threshold=float(cfg.get("q_threshold", 0.95)),
                    density_threshold=int(cfg.get("density_threshold", 5)),
                )
                params = gnss_tid.simulate.apply_gap_mask(
                    params, batch, smooth_win=int(cfg.get("smooth_win", 9))
                )
                _write_batch(params, output_fn, first=start == 0)
            with xarray.open_zarr(output_fn) as results:
                _validate_axes(results, "results", trials, schedule)
    status = {
        "experiment_id": str((cfg.get("output") or {}).get("experiment_id") or ""),
        "started": started,
        "completed": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "trials": len(trials),
    }
    pending_status = status_path.with_name(
        status_path.name + ".pending-" + uuid.uuid4().hex
    )
    xarray.Dataset({key: ((), value) for key, value in status.items()}).assign_attrs(
        status="complete",
        estimated=bool(cfg.get("estimate", True)),
    ).to_zarr(pending_status, mode="w", zarr_format=3)
    # Publish only a fully written marker, including when the marker sink fails.
    pending_status.rename(status_path)
    LOGGER.info("completed %d configured trials", len(trials))


def run_gnss_experiment(
    cfg: DictConfig, data_fn: Path, output_fn: Path, client: Client | None
) -> None:
    """Generate GNSS images with independent simulated networks per trial.

    Args:
        cfg: Real, orbit, or random-spatial experiment configuration.
        data_fn: Owned image/density/truth Zarr destination.
        output_fn: Owned estimator Zarr destination.
        client: Optional caller-owned client, never closed here.

    Returns:
        None. Writes sequential batches and a verified completion product.
    """
    _run_experiment(cfg, data_fn, output_fn, client)


def run_grid_experiment(
    cfg: DictConfig, data_fn: Path, output_fn: Path, client: Client | None
) -> None:
    """Run shared execution with lazily chunked regular-grid coordinates.

    Args:
        cfg: Grid experiment configuration.
        data_fn: Owned image/density/truth Zarr destination.
        output_fn: Owned estimator Zarr destination.
        client: Optional caller-owned client, never closed here.

    Returns:
        None. Writes sequential batches and a verified completion product.
    """
    _run_experiment(cfg, data_fn, output_fn, client)


@hydra.main(config_path="conf", config_name="exp_config", version_base=None)
def main(cfg: DictConfig):
    """Run the synthetic simulation experiment.

    Grid mode (``sampler.type == grid``) uses the new pipeline with explicit
    trials, batch-invariant seeded noise, and safe aligned Zarr writes. The
    legacy flat ``wave_type`` fallback (no ``scenario.sources``) is retained.

    Args:
        cfg: Composed Hydra experiment/client/output settings.

    Returns:
        None. Owns and always closes its client; successful save=false runs remove
        only reserved images/results/status stores, retaining explicit diagnostics.
    """
    client = None
    try:
        client = hydra.utils.instantiate(cfg.client)
        LOGGER.info(client.dashboard_link)

        output_cfg = cfg.get("output", {})
        root = Path(str(output_cfg.get("root", "./results")))
        experiment_id = output_cfg.get("experiment_id") or uuid.uuid4().hex[:12]
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        exp_dir = _reserve_output_dir(root, f"{stamp}_{experiment_id}")
        data_fn = exp_dir / "images.zarr"
        output_fn = exp_dir / "results.zarr"

        if cfg.sampler.type == "grid":
            run_grid_experiment(cfg, data_fn, output_fn, client)
        else:
            run_gnss_experiment(cfg, data_fn, output_fn, client)

        LOGGER.info("FINISHED; output %s", exp_dir)

        if cfg.get("save", True):
            return

        LOGGER.info("CLEANUP")
        # A completion marker must never advertise products already deleted.
        for owned in (Path(str(data_fn) + "_status.zarr"), data_fn, output_fn):
            if owned.exists():
                shutil.rmtree(owned)
                if owned.exists():
                    raise OSError(f"could not remove owned product {owned}")
    except Exception:
        LOGGER.exception("error occurred", exc_info=True, stack_info=True)
        raise
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
