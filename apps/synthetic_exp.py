from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import ExitStack
from dataclasses import MISSING, fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import numpy as np
import pandas as pd
import xarray
from omegaconf import ListConfig

import gnss_tid.simulate
from gnss_tid.simulate.physics import draw_parameter, random_field_seeds
from gnss_tid.simulate.storage import publish_completion, validate_axes, write_batch

if TYPE_CHECKING:
    from dask.distributed import Client
    from omegaconf import DictConfig

LOGGER = logging.getLogger(__name__)


def _resolve_scenario(cfg: DictConfig, reference_time: np.datetime64):
    """Resolve the analytical scenario from config.

    Per-trial [min, max] ranges are sampled from the parameter seed stream.

    Args:
        cfg: Hydra config with ``scenario.sources``,
            ``n_trials``, and ``seed``.
        reference_time: Scenario epoch (UTC, timezone-naive).

    Returns:
        Tuple ``(scenario, ranges)`` where ``scenario`` is the resolved
        :class:`gnss_tid.simulate.Scenario` and ``ranges`` maps
        ``"{source}.{field}"`` keys to [min, max] pairs.

    Raises:
        ValueError: If the source list is missing or obsolete options are used.
    """
    sources_cfg = (cfg.get("scenario") or {}).get("sources")
    if sources_cfg is None or "wave_type" in cfg:
        raise ValueError("Set scenario.sources explicitly; use [] for noise only")
    seed = int(cfg.seed)
    rng = np.random.default_rng(seed)
    ranges = {}
    sources = tuple(
        _resolve_source(src, index, int(cfg.n_trials), rng, ranges, seed)
        for index, src in enumerate(sources_cfg)
    )
    return gnss_tid.simulate.Scenario(sources, reference_time), ranges


def _resolve_source(
    src: DictConfig, index: int, n_trials: int, rng, ranges: dict, seed: int
):
    """Construct one wave packet, drawing parameters in reproducible order.

    Args:
        src: Wave and optional envelope settings in user-facing units.
        index: Source position used to qualify recorded parameter names.
        n_trials: Number of global trial labels.
        rng: Experiment parameter generator.
        ranges: Mapping updated with the source's sampled bounds in model units.
        seed: Root seed for independent per-source, per-trial random fields.

    Returns:
        A Source containing scalars or DataArrays on (trial,) with labels
        0..n_trials-1. The draw order is wave, envelope, amplitude.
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
        "phase_rad": parameter("phase_rad", w.get("phase_rad", 0)),
        "center_km": (
            parameter("center_x_km", w.get("center_x_km", 0)),
            parameter("center_y_km", w.get("center_y_km", 0)),
        ),
    }
    env = src.get("envelope")
    if (
        w.type == "circular"
        and "direction_deg" in w
        and (not env or env.type != "gaussian")
    ):
        raise ValueError(
            "Circular direction_deg specifies a Gaussian packet bearing only"
        )
    common["direction_rad"] = parameter(
        "direction_rad", w.get("direction_deg", 0), lambda v: float(v) * np.pi / 180
    )
    if w.type == "planar":
        wave = gnss_tid.simulate.PlanarWave(**common)
    elif w.type == "circular":
        wave = gnss_tid.simulate.CircularWave(**common)
    else:
        raise ValueError(f"unknown wave type: {w.type}")

    envelope = None
    if env:
        envelope_class = {
            "gaussian": gnss_tid.simulate.GaussianEnvelope,
            "random_field": gnss_tid.simulate.RandomFieldEnvelope,
        }.get(env.type)
        if envelope_class is None:
            raise ValueError(f"unknown envelope type: {env.type}")
        # Draw numeric settings in model declaration order, independent of YAML order.
        options = [f for f in fields(envelope_class) if f.name != "seed"]
        extra = set(env) - {f.name for f in options} - {"type"}
        if extra:
            raise ValueError(f"Unsupported {env.type} envelope options: {sorted(extra)}")
        settings = {}
        for field in options:
            if field.default is MISSING and env.get(field.name) is None:
                raise ValueError(f"{env.type} requires {field.name}")
            if field.name in env:
                settings[field.name] = parameter(field.name, env[field.name])
        if env.type == "random_field":
            settings["seed"] = random_field_seeds(seed, index, n_trials)
        envelope = envelope_class(**settings)
    amplitude = parameter("amplitude_tecu", w.get("amplitude_tecu"))
    return gnss_tid.simulate.Source(
        wave, envelope, 1.0 if amplitude is None else amplitude
    )


def _resolve_sampler(cfg: DictConfig, *, geometry_seed: int | None = None):
    """Resolve the sampler from config.

    Args:
        cfg: Hydra config with a ``sampler`` group (``grid``, ``real_gnss``,
            or ``random_spatial`` type).
        geometry_seed: Derived seed for one simulated network, if supplied.

    Returns:
        A :class:`gnss_tid.simulate.GridSampler`,
        :class:`gnss_tid.simulate.RealGNSSSampler`, or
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


def _resolve_execution(cfg: DictConfig):
    """Resolve execution sizes and the shared chunk policy without computing.

    Args:
        cfg: Experiment configuration; omitted chunk keys use ChunkPolicy defaults.

    Returns:
        Tuple of chunk policy and positive generation batch size.

    Raises:
        ValueError: If operational sizes or image window settings are invalid.
    """
    policy = gnss_tid.simulate.ChunkPolicy(**dict(cfg.get("chunks") or {}))
    generation = cfg.get("generation_batch_size", 1)
    for name, value in (
        ("n_trials", cfg.n_trials),
        ("generation_batch_size", generation),
        ("image.window", (cfg.get("image") or {}).get("window", 1)),
        ("image.step", (cfg.get("image") or {}).get("step", 1)),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if np.dtype(cfg.get("output_dtype", "float32")).kind != "f":
        raise ValueError("output_dtype must be floating point to preserve dTEC")
    return policy, generation


def _validate_coverage(
    images: xarray.Dataset,
    trials: np.ndarray,
    schedule: np.ndarray,
    truth: xarray.Dataset,
) -> None:
    """Check reopened products against independent configured coverage and truth.

    Args:
        images: Reopened image/density dataset with trial/time coordinates.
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
    validate_axes(images, "images", trials, schedule)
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
    sampler = (
        _resolve_sampler(cfg)
        if seed is None
        else _resolve_sampler(cfg, geometry_seed=int(seed))
    )
    if cfg.sampler.type == "grid":
        samples = sampler.sample_chunked(reference_time, chunks=policy)
        return samples, None, np.asarray(samples.time)

    image_cfg = cfg.image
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


def _sample_noise(cfg, truth: xarray.Dataset) -> xarray.Dataset | None:
    """Draw a uniform source-0 SNR in dB for each global trial ID.

    Args:
        cfg: Seeded experiment with noise.snr_db bounds or fixed noise.std_tecu.
        truth: Labeled trial and source coordinates with amplitude_tecu(trial, source).

    Returns:
        Dataset with target_snr_db and noise_std_tecu coordinates on trial,
        or None for fixed or disabled measurement noise.
    """
    noise = cfg.get("noise") or {}
    bounds = noise.get("snr_db")
    if bounds is None:
        return None
    if noise.get("std_tecu") is not None:
        raise ValueError("Specify only one of noise.snr_db and noise.std_tecu")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError("noise.snr_db requires finite ordered [min, max] bounds")
    if not truth.sizes.get("source", 0):
        raise ValueError("noise.snr_db requires a reference source")
    # A dedicated SNR stream keeps paired runs aligned without reusing the
    # wavelength, geometry or measurement noise draws.
    targets = np.array(
        [
            np.random.default_rng(
                np.random.SeedSequence(int(cfg.seed), spawn_key=(0x534E52, int(label)))
            ).uniform(*bounds)
            for label in truth.trial.values
        ]
    )
    amplitude = abs(truth.amplitude_tecu.isel(source=0).values)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = amplitude / np.sqrt(2) * 10 ** (-targets / 20)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError(
            "noise.snr_db requires finite positive noise and nonzero amplitude"
        )
    return xarray.Dataset(
        coords={
            "trial": truth.trial.variable,
            "target_snr_db": ("trial", targets, {"units": "dB", "reference_source": 0}),
            "noise_std_tecu": ("trial", scales, {"units": "TECU"}),
        }
    )


def _generate_images(cfg, scenario, policy, labels, samples, image_maker, noise_plan):
    """Simulate the trials associated with one set of coordinates.

    Args:
        cfg: Experiment settings for measurement noise and reconstruction.
        scenario: Wave sources with parameters indexed by global trial label.
        policy: Dask chunk sizes for the forward model.
        labels: Global trial labels, one per independently generated network.
        samples: Prepared points or grid with time, x, y and t_seconds(time).
        image_maker: Initialized interpolator, or None for grid data.
        noise_plan: Optional dataset with target_snr_db and noise_std_tecu on global trial IDs.

    Returns:
        Lazy dataset with image and density on (trial, time, y, x), corresponding
        dimension coordinates, and source truth indexed by trial and source.
    """
    image_cfg = cfg.get("image") or {}
    sampler_type = cfg.sampler.type
    forward = gnss_tid.simulate.AnalyticalTECForwardModel(scenario, labels, chunks=policy)
    field = forward.measure(samples)
    if noise_plan is not None:
        batch = noise_plan.sel(trial=labels)
        noise_std = batch.noise_std_tecu
    else:
        noise_std = (cfg.get("noise") or {}).get("std_tecu")
    field = gnss_tid.simulate.add_noise(field, noise_std, int(cfg.seed) + 2)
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
        parameter_seed=int(cfg.seed),
        scenario_reference_time=str(scenario.reference_time),
        sampler_type=sampler_type,
    )
    if noise_plan is not None:
        data.coords["target_snr_db"] = batch.target_snr_db.variable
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


def run_generation(
    cfg: DictConfig,
    data_fn: Path,
    client: Client | None,
) -> None:
    """Generate bounded lazy trial batches and execute sequential product sinks.

    Args:
        cfg: Hydra config for any supported sampler.
        data_fn: Output Zarr path for the image dataset.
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
    policy, generation_batch = _resolve_execution(cfg)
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
        "execution chunks=%s generation_batch=%d",
        policy,
        generation_batch,
    )
    truth = gnss_tid.simulate._attach_truth(
        xarray.Dataset(coords={"trial": trials}), scenario
    )
    noise_plan = _sample_noise(cfg, truth)
    if noise_plan is not None:
        truth = truth.assign_coords(noise_plan.coords)
    simulated = sampler_type == "random_spatial"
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
                                cfg,
                                scenario,
                                policy,
                                np.array([label]),
                                samples,
                                maker,
                                noise_plan,
                            )
                        )
                    data = xarray.concat(
                        parts, dim="trial", coords="minimal", join="exact"
                    )
                    del parts
                    data = data.assign_coords(geometry_seed=("trial", seeds[labels]))
                else:
                    data = _generate_images(
                        cfg, scenario, policy, labels, samples, maker, noise_plan
                    )
                data.attrs["requires_completion_marker"] = True
                write_batch(data, data_fn, first=start == 0)
                del data
    with xarray.open_zarr(data_fn) as images:
        _validate_coverage(images, trials, schedule, truth)
        if cfg.get("debug_plot", False):
            from gnss_tid.simulate.preview import save_preview

            save_preview(images, data_fn.with_name("debug.png"))
    publish_completion(
        data_fn,
        started,
        len(trials),
        str((cfg.get("output") or {}).get("experiment_id") or ""),
        estimated=False,
    )
    LOGGER.info("Completed %d trials", len(trials))


@hydra.main(config_path="conf", config_name="exp_config", version_base=None)
def main(cfg: DictConfig):
    """Run the synthetic simulation experiment.

    All samplers write images and truth. Use estimate_synthetic.py separately
    to run the detector on a saved store.

    Args:
        cfg: Composed Hydra experiment/client/output settings.

    Returns:
        None. Owns and always closes its client; successful save=false runs remove
        only reserved image and status stores, retaining explicit diagnostics.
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
        run_generation(cfg, data_fn, client)
        LOGGER.info("Generated images at %s", data_fn)

        if cfg.get("save", True):
            return

        LOGGER.info("CLEANUP")
        # A completion marker must never advertise products already deleted.
        for owned in (Path(str(data_fn) + "_status.zarr"), data_fn):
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
