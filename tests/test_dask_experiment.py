"""Execution-boundary, storage, and lifecycle tests for synthetic experiments."""

import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from dask.callbacks import Callback
from omegaconf import OmegaConf

from apps import estimate_synthetic as detector, synthetic_exp as app
from gnss_tid import simulate as sim
from gnss_tid.coords import Local2D
from gnss_tid.simulate import storage


@pytest.fixture
def config():
    """Return a tiny sampled grid config with independent batch/chunk settings."""
    return OmegaConf.create(
        {
            "n_trials": 5,
            "batch_size": 3,
            "generation_batch_size": 2,
            "seed": 13,
            "reference_time": "2025-01-01T00:00:00",
            "output_dtype": "float32",
            "nfft": 4,
            "block_size": 4,
            "step_size": 1,
            "smooth_win": 3,
            "density_threshold": 1,
            "chunks": {"trial": 2, "time": 2, "x": 2, "y": 2, "obs": 16},
            "scenario": {
                "sources": [
                    {
                        "wave": {
                            "type": "planar",
                            "wavelength_km": [30, 50],
                            "period_min": [5, 10],
                            "direction_deg": [10, 80],
                            "amplitude_tecu": [-0.3, 0.7],
                        }
                    }
                ]
            },
            "sampler": {
                "type": "grid",
                "start_time": "2025-01-01T00:00:00",
                "end_time": "2025-01-01T00:06:00",
                "cadence_s": 60,
                "xlim": [-10, 10],
                "ylim": [-10, 10],
                "hres": 5,
            },
            "noise": {"std_tecu": 0.02},
            "image": {
                "reconstruction_height_km": 350,
                "window": 1,
                "step": 1,
                "image_maker": {
                    "_target_": "gnss_tid.image.ScipyRbfImageMaker",
                    "hres": 5,
                    "hp_freq": None,
                    "neighbor_radius": 20,
                    "kernel": "linear",
                    "degree": -1,
                    "smoothing": 0.1,
                },
            },
        }
    )


def _check_trial_chunks(path):
    """Assert every stored array with a trial dimension uses trial chunks of one.

    Args:
        path: Zarr image or estimator store.

    Returns:
        None. Includes string/numeric truth coordinates and dimension indexes.
    """
    group = zarr.open_group(path, mode="r")
    for name in group.array_keys():
        array = group[name]
        dims = array.metadata.dimension_names
        if "trial" in dims:
            assert array.chunks[dims.index("trial")] == 1, name


@pytest.mark.parametrize("estimate", [False, True])
def test_grid_roundtrip_batches_truth_and_completion(config, tmp_path, estimate):
    """Reopen sampled truth/aliases and results across a short final batch."""
    images, results = tmp_path / "images.zarr", tmp_path / "results.zarr"
    app.run_generation(config, images, None)
    assert not results.exists()
    if estimate:
        detector.run_estimation(config, images, results)
    with xr.open_zarr(images) as back:
        np.testing.assert_array_equal(back.trial, np.arange(config.n_trials))
        scenario, _ = app._resolve_scenario(config, np.datetime64(config.reference_time))
        expected_truth = sim._attach_truth(
            xr.Dataset(coords={"trial": np.arange(config.n_trials)}), scenario
        )
        app._validate_coverage(
            back, np.arange(config.n_trials), back.time.values, expected_truth
        )
        samples = app._resolve_sampler(config).sample_chunked(
            np.datetime64(config.reference_time)
        )
        expected = sim.add_noise(
            sim.AnalyticalTECForwardModel(scenario, np.arange(config.n_trials)).measure(
                samples
            ),
            0.02,
            config.seed + 2,
        )
        np.testing.assert_allclose(back.image, expected, atol=1e-6)
        assert back.attrs["rng_algorithm"] == sim.RNG_VERSION
    _check_trial_chunks(images)
    if estimate:
        _check_trial_chunks(results)
        with xr.open_zarr(results) as back:
            np.testing.assert_array_equal(back.trial, np.arange(config.n_trials))
    else:
        assert not results.exists()
    with xr.open_zarr(str(images) + "_status.zarr") as status:
        assert status.attrs["status"] == "complete"
        assert not status.attrs["estimated"]
        assert status.trials.item() == config.n_trials
    if estimate:
        with xr.open_zarr(str(results) + "_status.zarr") as status:
            assert status.attrs["estimated"] and status.trials.item() == config.n_trials


def test_estimation_requires_completed_images_and_preserves_existing_results(
    config, tmp_path
):
    """Run a second estimator configuration against a single completed input.

    Args:
        config: Small grid generation and estimator settings.
        tmp_path: Isolated directory for the products.

    Returns:
        None. Checks marker requirements, output ownership and replay.
    """
    config.n_trials = 1
    images, results = tmp_path / "images.zarr", tmp_path / "results.zarr"
    app.run_generation(config, images, None)
    marker = tmp_path / "images.zarr_status.zarr"
    pending = marker.rename(tmp_path / "pending")
    with pytest.raises(ValueError, match="incomplete"):
        detector.run_estimation(config, images, results)
    assert not results.exists()
    pending.rename(marker)
    with pytest.raises(ValueError, match="outside"):
        detector.run_estimation(config, images, images / "results.zarr")
    detector.run_estimation(config, images, results)
    config.nfft = 8
    with pytest.raises(FileExistsError):
        detector.run_estimation(config, images, results)
    detector.run_estimation(config, images, tmp_path / "alternate.zarr")
    assert marker.exists() and (tmp_path / "alternate.zarr_status.zarr").exists()
    with (
        xr.open_zarr(results) as original,
        xr.open_zarr(tmp_path / "alternate.zarr") as alternate,
    ):
        assert original.attrs["detector_settings"]["Nfft"] == 4
        assert alternate.attrs["detector_settings"]["Nfft"] == 8
        assert original.attrs["input_store"] == alternate.attrs["input_store"]


def test_generation_batch_and_compute_chunks_preserve_output(config, tmp_path):
    """Operational batches and compute chunks do not alter physics or noise."""
    first = tmp_path / "first.zarr"
    second = tmp_path / "second.zarr"
    app.run_generation(config, first, None)
    config.generation_batch_size = 3
    config.chunks = {"trial": 1, "time": 3, "x": 3, "y": 3}
    app.run_generation(config, second, None)
    with xr.open_zarr(first) as a, xr.open_zarr(second) as b:
        xr.testing.assert_equal(a, b)


def test_preview_and_trial_origins(config, tmp_path):
    """Check the saved debug image and source replay after a batch boundary.

    Args:
        config: Small synthetic generation configuration.
        tmp_path: Empty destination for the generated store and preview.

    Returns:
        None. Verifies PNG contents and truth at every trial and time.
    """
    from matplotlib.image import imread

    config.debug_plot = True
    config.n_trials = 3
    config.noise.std_tecu = None
    config.scenario.sources[0].wave.update(
        center_x_km=[-5, 5], center_y_km=[2, 4], phase_rad=[0, 1]
    )
    path = tmp_path / "images.zarr"
    app.run_generation(config, path, None)
    pixels = imread(tmp_path / "debug.png")
    assert pixels.shape[1] > pixels.shape[0] and np.ptp(pixels[:, :, :3]) > 0.5
    with xr.open_zarr(path) as images:
        for name in ("center_x_km", "center_y_km", "phase_rad"):
            assert np.unique(images[name]).size == 3
        np.testing.assert_allclose(
            images.image, sim.grid_truth(images).clean_dtec, atol=1e-7
        )


@pytest.mark.parametrize(
    "key,value",
    [("n_trials", 1.5), ("generation_batch_size", True), ("output_dtype", "int16")],
)
def test_no_lossy_execution_settings(config, key, value):
    """Reject configurations that would silently discard trials or sub-TECU data.

    Args:
        config: Small valid generation configuration.
        key: Execution option to change.
        value: Invalid value for that option.

    Returns:
        None. Checks that preflight names the invalid setting.
    """
    config[key] = value
    with pytest.raises(ValueError, match=key):
        app._resolve_execution(config)


def test_estimator_batch_above_internal_chunk(config, tmp_path, monkeypatch):
    """Rechunk estimator outputs at the sink without changing its algorithm."""
    config.n_trials = 13
    config.generation_batch_size = 5
    config.batch_size = 11
    calls = []
    original = detector.estimate_parameters_dask

    def observe(data, **kwargs):
        """Record estimator batch size and delegate the unchanged algorithm."""
        calls.append(data.sizes["trial"])
        params = original(data, **kwargs)
        assert max(params.period.chunksizes["trial"]) == 1
        return params

    monkeypatch.setattr(detector, "estimate_parameters_dask", observe)
    app.run_generation(config, tmp_path / "images", None)
    detector.run_estimation(config, tmp_path / "images", tmp_path / "results")
    assert calls == [11, 2]
    _check_trial_chunks(tmp_path / "results")


@pytest.mark.parametrize("sampler_type", ["random_spatial", "real_gnss"])
@pytest.mark.parametrize("estimate", [False, True])
def test_gnss_network_lifetime(config, tmp_path, monkeypatch, sampler_type, estimate):
    """Check independent simulated networks and fixed recorded observations.

    Args:
        config: Tiny experiment settings.
        tmp_path: Isolated output directory.
        monkeypatch: Fixture for tracking network preparation and cleanup.
        sampler_type: Random spatial or recorded sampling.
        estimate: Whether to also run the estimator.

    Returns:
        None. Checks saved trial seeds, image dimensions, and resource lifetimes.
    """
    config.sampler.type = sampler_type
    config.n_trials = 3
    config.sampler.mean_density = 0.1
    config.sampler.correlation_length_km = 10
    config.sampler.contrast = 0
    config.sampler.el_min = 5
    config.sampler.seed = 7
    if sampler_type != "random_spatial":
        config.image.image_maker.hres = 500
    if sampler_type == "real_gnss":
        rng = np.random.default_rng(0)
        times = pd.date_range(config.sampler.start_time, periods=7, freq="60s")
        obs = pd.DataFrame(
            {
                "time": np.repeat(times, 8),
                "rx": "rx0",
                "sv": "G01",
                "az": rng.uniform(0, 360, 56),
                "el": rng.uniform(40, 80, 56),
            }
        )
        rx = pd.DataFrame({"rx": ["rx0"], "lat": [40.0], "lon": [-105.0], "alt": [0.0]})
        sampler = sim.RealGNSSSampler(
            obs,
            rx,
            Local2D.from_geodetic(40, -105, 350),
            350,
            start_time=config.sampler.start_time,
            end_time=config.sampler.end_time,
            cadence_s=60,
        )
        monkeypatch.setattr(app, "_resolve_sampler", lambda _cfg: sampler)
    prepare = Mock(wraps=sim.prepare_geometry)
    release = Mock()
    original_release = sim.PreparedGeometry.release

    def observe_release(geometry):
        """Record explicit release and delegate cleanup of persisted geometry."""
        release()
        original_release(geometry)

    monkeypatch.setattr(sim, "prepare_geometry", prepare)
    monkeypatch.setattr(sim.PreparedGeometry, "release", observe_release)
    app.run_generation(config, tmp_path / "images", None)
    if estimate:
        detector.run_estimation(config, tmp_path / "images", tmp_path / "results")
    count = 1 if sampler_type == "real_gnss" else config.n_trials
    assert prepare.call_count == release.call_count == count
    _check_trial_chunks(tmp_path / "images")
    with xr.open_zarr(tmp_path / "images") as images:
        np.testing.assert_array_equal(images.trial, [0, 1, 2])
        if sampler_type == "real_gnss":
            assert "geometry_seed" not in images.coords
        else:
            assert images.geometry_seed.dims == ("trial",)
            assert len(np.unique(images.geometry_seed)) == config.n_trials
            assert "geometry_seed" not in images.attrs
        if sampler_type == "random_spatial":
            assert images.attrs["geometry"] == "cartesian"
            assert "reconstruction_height_km" not in images.attrs
            assert "reconstruction_height_km" not in images.image.attrs
            assert (
                images.attrs["geometry_rng_algorithm"] == sim.RANDOM_SPATIAL_RNG_VERSION
            )
            assert (
                images.attrs["geometry_rng_namespace"] == sim.RANDOM_SPATIAL_RNG_NAMESPACE
            )
            assert images.attrs["geometry_correlation_time_s"] == 1800.0
    assert Path(str(tmp_path / "images") + "_status.zarr").exists()


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "truth", "schedule"])
def test_coverage_rejects_corrupt_store_without_completion(
    config, tmp_path, monkeypatch, corruption
):
    """Store-derived counts cannot certify missing labels, schedule, or truth."""
    original = app.write_batch

    def corrupt(data, path, *, first):
        """Inject a storage bug before the real sequential sink."""
        if corruption == "missing":
            data = data.isel(trial=slice(0, 1))
        elif corruption == "duplicate":
            data = data.assign_coords(trial=np.zeros(data.sizes["trial"], dtype=int))
        elif corruption == "truth":
            data = data.assign_coords(lam=data.lam + 1)
        else:
            data = data.assign_coords(time=data.time + np.timedelta64(1, "s"))
        original(data, path, first=first)

    monkeypatch.setattr(app, "write_batch", corrupt)
    with pytest.raises(RuntimeError, match="incomplete run"):
        app.run_generation(config, tmp_path / "images", None)
    assert not Path(str(tmp_path / "images") + "_status.zarr").exists()


def test_sink_failure_releases_geometry_and_preserves_partial(
    config, tmp_path, monkeypatch
):
    """Failed writes preserve partial artifacts and release reusable geometry."""
    config.sampler.type = "random_spatial"
    config.sampler.mean_density = 0.1
    config.sampler.correlation_length_km = 10
    config.sampler.diagnostics_path = str(tmp_path / "geometry")
    released = Mock()
    original_release = sim.PreparedGeometry.release
    original_write = app.write_batch

    def release(geometry):
        """Observe release of persisted geometry on a failing generation sink."""
        released()
        original_release(geometry)

    def fail_append(data, path, *, first):
        """Finish the first batch and fail before its next append."""
        if not first:
            raise OSError("injected sink failure")
        original_write(data, path, first=first)

    monkeypatch.setattr(sim.PreparedGeometry, "release", release)
    monkeypatch.setattr(app, "write_batch", fail_append)
    with pytest.raises(OSError, match="injected"):
        app.run_generation(config, tmp_path / "images", None)
    assert released.call_count == 2 * config.generation_batch_size
    assert (tmp_path / "images").exists()
    assert not Path(str(tmp_path / "images") + "_status.zarr").exists()
    for trial in range(released.call_count):
        assert (tmp_path / f"geometry_trial_{trial}_receivers.csv").exists()
        assert (tmp_path / f"geometry_trial_{trial}_observations.csv").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_main_owned_client_and_cleanup(config, tmp_path, monkeypatch, fail):
    """Main closes its client and cleans only successful owned product paths."""
    config.client = {}
    config.save = False
    config.output = {"root": str(tmp_path), "experiment_id": "test"}
    client = Mock(dashboard_link="test")
    monkeypatch.setattr(app.hydra.utils, "instantiate", lambda _cfg: client)
    original = app.run_generation

    def run(cfg, images, owned_client):
        """Use the real generation path and optionally fail after its sink."""
        assert owned_client is client
        # The application creates diagnostics only at an explicit export setting.
        (images.parent / "diagnostic.csv").write_text("explicit export")
        original(cfg, images, None)
        if fail:
            raise OSError("injected post-write failure")

    monkeypatch.setattr(app, "run_generation", run)
    if fail:
        with pytest.raises(OSError, match="injected"):
            app.main.__wrapped__(config)
    else:
        app.main.__wrapped__(config)
    client.close.assert_called_once()
    exp_dir = next(tmp_path.iterdir())
    assert (exp_dir / "images.zarr").exists() == fail
    assert (exp_dir / "images.zarr_status.zarr").exists() == fail
    assert (exp_dir / "diagnostic.csv").exists()


@pytest.mark.parametrize("key,value", [("generation_batch_size", -1), ("n_trials", 0)])
def test_invalid_execution_sizes(config, key, value):
    """Reject invalid operational sizes before building any simulation graph."""
    config[key] = value
    with pytest.raises(ValueError, match=key):
        app._resolve_execution(config)


def test_chunk_defaults_and_explicit_zero_sources(config):
    """Use central defaults and honor an explicit zero-source scene."""
    del config["chunks"]
    policy, _ = app._resolve_execution(config)
    assert policy == sim.ChunkPolicy()
    config.scenario.sources = []
    scenario, ranges = app._resolve_scenario(config, np.datetime64(config.reference_time))
    assert scenario.sources == ()
    assert ranges == {}


def test_graph_logging_has_no_execution():
    """Graph/chunk observability must not trigger payload computation."""
    data = xr.Dataset({"image": (("trial", "time"), da.ones((2, 4), chunks=(1, 2)))})
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        storage._log_graph("test", data)
    assert tasks == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("batch_size", 0),
        ("step_size", 0),
        ("block_size", 2),
        ("nfft", 2),
        ("smooth_win", 0),
        ("smooth_win", 2),
        ("q_threshold", float("nan")),
    ],
)
def test_detector_settings_fail_before_read(config, tmp_path, monkeypatch, key, value):
    """Check invalid detector configs with tmp_path and monkeypatch. Returns None."""
    config[key] = value
    sampler = Mock(side_effect=AssertionError("must not resolve geometry"))
    monkeypatch.setattr(app, "_resolve_sampler", sampler)
    with pytest.raises(ValueError, match=key):
        detector.run_estimation(config, tmp_path / "images", tmp_path / "results")
    sampler.assert_not_called()


def test_odd_fft_patch_and_unequal_spacing_remain_supported(config, caplog):
    """Do not tighten estimator constraints beyond actual kernel limitations."""
    config.block_size = 3
    config.nfft = 5
    time = pd.date_range(config.reference_time, periods=7, freq="60s")
    data = xr.Dataset(
        {
            "image": (
                ("trial", "time", "y", "x"),
                da.ones((1, 7, 5, 5), chunks=(1, 7, 5, 5)),
            )
        },
        coords={"trial": [0], "time": time, "y": np.arange(5) * 2, "x": np.arange(5)},
    )
    with caplog.at_level("WARNING", logger=detector.LOGGER.name):
        detector._validate_detector_view(data, config)
    params = detector.estimate_parameters_dask(
        data,
        Nfft=5,
        block_size=3,
        step_size=1,
        smooth_win=3,
    )
    assert params.sizes["px"] == params.sizes["py"] == 3
    assert "unequal x/y spacing" in caplog.text


@pytest.mark.parametrize("persistent", [False, True])
def test_marker_rename_windows_lock(tmp_path, monkeypatch, persistent):
    """Exercise a Windows lock on the completed marker directory.

    Args:
        tmp_path: Isolated directory for the completion marker.
        monkeypatch: Fixture injecting access denial without holding real locks.
        persistent: Whether the lock remains after the first retry.

    Returns:
        None. Only a successful rename may expose the final marker.
    """
    marker = tmp_path / "images_status.zarr"
    rename = Path.rename
    wait = Mock()

    def locked(path, target):
        """Rename path to target and return it, simulating a Windows lock."""
        if target == marker and (persistent or not wait.called):
            error = PermissionError("marker locked")
            error.winerror = 5
            raise error
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", locked)
    monkeypatch.setattr(storage, "sleep", wait)
    if persistent:
        with pytest.raises(PermissionError, match="marker locked"):
            storage.publish_completion(
                tmp_path / "images", "start", 1, "test", estimated=False
            )
        assert not marker.exists()
        assert len(list(tmp_path.glob("images_status.zarr.pending-*"))) == 1
    else:
        storage.publish_completion(
            tmp_path / "images", "start", 1, "test", estimated=False
        )
        wait.assert_called_once()
        assert marker.is_dir()


def test_failed_completion_sink_is_not_published(config, tmp_path, monkeypatch):
    """An incomplete marker sink leaves only a pending artifact, never success."""
    config.n_trials = 1
    original = xr.Dataset.to_zarr

    def fail_status(data, path, **kwargs):
        """Fail the completion sink even after its metadata has been written."""
        result = original(data, path, **kwargs)
        if ".pending-" in str(path):
            raise OSError("injected completion sink failure")
        return result

    monkeypatch.setattr(xr.Dataset, "to_zarr", fail_status)
    with pytest.raises(OSError, match="completion sink"):
        app.run_generation(config, tmp_path / "images", None)
    assert not (tmp_path / "images_status.zarr").exists()
    assert len(list(tmp_path.glob("images_status.zarr.pending-*"))) == 1


def test_result_sink_failure_never_publishes_completion(config, tmp_path, monkeypatch):
    """Image success cannot hide a later estimator sink failure."""
    config.n_trials = 1
    app.run_generation(config, tmp_path / "images", None)
    original = detector.write_batch

    def fail_results(data, path, *, first):
        """Allow image storage but fail the estimator product sink."""
        if path.name == "results":
            raise OSError("injected results failure")
        original(data, path, first=first)

    monkeypatch.setattr(detector, "write_batch", fail_results)
    with pytest.raises(OSError, match="results failure"):
        detector.run_estimation(config, tmp_path / "images", tmp_path / "results")
    assert (tmp_path / "images").exists()
    assert (tmp_path / "images_status.zarr").exists()
    assert not (tmp_path / "results_status.zarr").exists()


def test_cartesian_override_with_omitted_sampler_bounds(config, tmp_path):
    """Image bounds overrides do not eagerly access optional sampler config keys."""
    config.n_trials = 1
    config.sampler.type = "random_spatial"
    config.sampler.end_time = "2025-01-01T00:01:00"
    config.sampler.mean_density = 0.00001
    config.sampler.correlation_length_km = 500
    del config.sampler["xlim"]
    del config.sampler["ylim"]
    config.image.xlim = [-10, 10]
    config.image.ylim = [-5, 5]
    app.run_generation(config, tmp_path / "images", None)
    with xr.open_zarr(tmp_path / "images") as images:
        np.testing.assert_allclose(images.x[[0, -1]], [-10, 10])
        np.testing.assert_allclose(images.y[[0, -1]], [-5, 5])


def test_cleanup_marker_failure_preserves_products(config, tmp_path, monkeypatch):
    """A locked completion marker must stop cleanup before deleting products."""
    config.client = {}
    config.save = False
    config.output = {"root": str(tmp_path), "experiment_id": "cleanup"}
    client = Mock(dashboard_link="test")
    monkeypatch.setattr(app.hydra.utils, "instantiate", lambda _cfg: client)

    def completed(_cfg, images, _client):
        """Construct owned stand-ins for successful generation-only products."""
        images.mkdir()
        Path(str(images) + "_status.zarr").mkdir()

    original = app.shutil.rmtree

    def locked_status(path, *args, **kwargs):
        """Simulate silent marker-deletion failure rather than a normal exception."""
        if str(path).endswith("_status.zarr"):
            return
        return original(path, *args, **kwargs)

    monkeypatch.setattr(app, "run_generation", completed)
    monkeypatch.setattr(app.shutil, "rmtree", locked_status)
    with pytest.raises(OSError, match="could not remove"):
        app.main.__wrapped__(config)
    exp_dir = next(tmp_path.iterdir())
    assert (exp_dir / "images.zarr").exists()
    assert (exp_dir / "images.zarr_status.zarr").exists()
    client.close.assert_called_once()


def test_random_networks_replay_across_batches(config, tmp_path):
    """Verify independent geometry with constant wave parameters and no noise.

    Args:
        config: Tiny synthetic experiment settings.
        tmp_path: Temporary directory for two runs with different execution sizes.

    Returns:
        None. Checks images, density and trial seeds across both Zarr stores.
    """
    config.n_trials = 3
    config.noise.std_tecu = None
    config.scenario.sources[0].wave = {
        "type": "planar",
        "wavelength_km": 30,
        "period_min": 5,
    }
    config.sampler.type = "random_spatial"
    config.sampler.mean_density = 0.1
    config.sampler.correlation_length_km = 10
    config.image.image_maker.hres = 2
    config.image.image_maker.neighbor_radius = 5
    first, second = tmp_path / "first", tmp_path / "second"
    app.run_generation(config, first, None)
    config.generation_batch_size = 1
    config.chunks = {"geometry_epochs": 2, "obs": 11}
    app.run_generation(config, second, None)
    with xr.open_zarr(first) as a, xr.open_zarr(second) as b:
        xr.testing.assert_identical(a, b)
        for i in (1, 2):
            assert not np.allclose(a.density[0], a.density[i], equal_nan=True)
            assert not np.allclose(a.image[0], a.image[i], equal_nan=True)
