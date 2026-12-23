"""App-level tests: config resolution, safe Zarr appends, batch invariance."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import xarray as xr
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from apps import estimate_synthetic, synthetic_exp


def _compose(name, *overrides):
    """Compose one synthetic experiment using the CLI's Hydra defaults.

    Args:
        name: Experiment preset without its YAML suffix.
        *overrides: Optional Hydra CLI overrides.

    Returns:
        Composed experiment configuration including client and common settings.
    """
    directory = Path(__file__).resolve().parents[1] / "apps" / "conf"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        cfg = compose(config_name=name, overrides=list(overrides))
    OmegaConf.set_struct(cfg, False)
    return cfg


@pytest.fixture
def grid_cfg():
    """Return the composed grid preset with a laptop client. Takes no inputs."""
    return _compose("exp_grid", "client=laptop")


@pytest.fixture
def smoke_cfg():
    """Return the composed grid smoke-test configuration. Takes no inputs."""
    return _compose("exp_grid_smoke")


@pytest.mark.parametrize(
    "name,sampler,trials,batch",
    [
        ("exp_config", "random_spatial", 10, 2),
        ("exp_grid", "grid", 100, 10),
        ("exp_grid_multi_source", "grid", 5, 3),
        ("exp_grid_smoke", "grid", 3, 2),
        ("exp_real_gnss_smoke", "real_gnss", 2, 2),
    ],
)
def test_experiment_presets(name, sampler, trials, batch):
    """Verify the composed settings of every shipped synthetic preset.

    Args:
        name: Hydra config name.
        sampler: Expected sampling method.
        trials: Total number of trials.
        batch: Number of trials generated per write.

    Returns:
        None. Checks the effective options and scenario after Hydra composition.
    """
    cfg = _compose(name)
    OmegaConf.resolve(cfg)
    assert cfg.sampler.type == sampler
    assert cfg.n_trials == trials
    assert cfg.save and not {
        "estimate",
        "nfft",
        "density_threshold",
        "batch_size",
    }.intersection(cfg)
    assert synthetic_exp._resolve_execution(cfg)[1] == batch
    assert not {"forward_model", "wave_type"}.intersection(cfg)
    assert "overwrite" not in cfg.output
    scenario, _ = synthetic_exp._resolve_scenario(cfg, np.datetime64(cfg.reference_time))
    assert len(scenario.sources) == (2 if name == "exp_grid_multi_source" else 1)


def test_demo_variety_and_pairing():
    """Verify varied carriers and identical paired wave draws.

    Takes no inputs and returns None. Includes the optional recorded geometry.
    """
    import gnss_tid.simulate as sim

    scenes = {}
    for case in ("packet", "irregular", "recorded", "rings", "rings_varied", "crossing"):
        cfg = _compose("exp_demo", f"demo={case}")
        if case.startswith("rings"):
            assert list(cfg.scenario.sources[0].envelope.center_u_km) == [0, 600]
        if case == "recorded":
            assert cfg.sampler.type == "real_gnss"
            assert cfg.reference_time == "2015-03-25T23:15:00"
        scene, _ = synthetic_exp._resolve_scenario(cfg, np.datetime64(cfg.reference_time))
        for source in scene.sources:
            wave = source.wave
            if case == "rings_varied":
                assert source.amplitude_tecu == 0.2
            else:
                assert np.unique(source.amplitude_tecu).size == cfg.n_trials, case
            for values in (
                wave.wavelength_km,
                wave.period_s,
                wave.phase_rad,
            ):
                assert np.unique(values).size == cfg.n_trials, case
        truth = sim._attach_truth(
            xr.Dataset(coords={"trial": np.arange(cfg.n_trials)}), scene
        )
        noise = synthetic_exp._sample_noise(cfg, truth)
        targets = noise.target_snr_db.values
        assert np.all((targets >= 0) & (targets < 25))
        assert np.unique(targets).size == cfg.n_trials
        assert not np.allclose(np.diff(targets), np.diff(targets)[0])
        scenes[case] = truth.assign_coords(noise.coords)
    xr.testing.assert_identical(scenes["packet"], scenes["irregular"])
    xr.testing.assert_identical(scenes["packet"], scenes["recorded"])


def test_medium_packets_overlap_on_grid():
    """Check the medium schedule and sustained one-sigma overlap for its seed.

    Takes no inputs and returns None. Overlap must cover at least 10 pixels
    in each of three consecutive frames in more than half the trials.
    """
    from gnss_tid.simulate import CircularWave, PlanarWave

    cfg = _compose("exp_medium", "demo=mixed_packets")
    start = np.datetime64(cfg.reference_time)
    scenario, _ = synthetic_exp._resolve_scenario(cfg, start)
    grid = synthetic_exp._resolve_sampler(cfg).sample(start)
    assert grid.time.size == 41 and cfg.n_trials == 8
    assert isinstance(scenario.sources[0].wave, CircularWave)
    assert isinstance(scenario.sources[1].wave, PlanarWave)
    inside = []
    for src in scenario.sources:
        _, gain = src.phase_and_envelope(grid.x, grid.y, grid.t_seconds)
        spreading = np.hypot(1, grid.t_seconds / src.envelope.spreading_time_s)
        inside.append(gain * spreading >= np.exp(-0.5))
    overlap = (inside[0] & inside[1]).sum(("y", "x")).transpose("trial", "time")
    hit = overlap.values >= 10
    sustained = (hit[:, :-2] & hit[:, 1:-1] & hit[:, 2:]).any(axis=1)
    assert sustained.sum() > cfg.n_trials / 2


def test_snr_draws_follow_seed_and_global_trial():
    """Check sampling bounds, reproducibility, order and seed dependence.

    Takes no inputs and returns None. Uses a negative-to-positive dB range.
    """
    cfg = _compose("exp_grid", "noise.std_tecu=null", "noise.snr_db=[-5,10]")
    truth = xr.Dataset(
        coords={
            "trial": np.arange(6),
            "source": [0],
            "amplitude_tecu": (("trial", "source"), np.ones((6, 1))),
        }
    )
    noise = synthetic_exp._sample_noise(cfg, truth)
    targets = noise.target_snr_db.values
    assert np.all((targets >= -5) & (targets < 10))
    xr.testing.assert_identical(
        synthetic_exp._sample_noise(cfg, truth.sel(trial=[5, 1])),
        noise.sel(trial=[5, 1]),
    )
    cfg.seed += 1
    assert not np.array_equal(
        targets, synthetic_exp._sample_noise(cfg, truth).target_snr_db
    )


def test_snr_draws_batch_invariance():
    """Check noise injection and SNR truth for nonconsecutive trial IDs.

    Takes no inputs and returns None. Compares a combined batch to a single trial.
    """
    import gnss_tid.simulate as sim

    cfg = _compose("exp_demo", "demo=packet")
    epoch = np.datetime64(cfg.reference_time)
    scene, _ = synthetic_exp._resolve_scenario(cfg, epoch)
    truth = sim._attach_truth(
        xr.Dataset(coords={"trial": np.arange(cfg.n_trials)}), scene
    )
    noise = synthetic_exp._sample_noise(cfg, truth)
    policy, _ = synthetic_exp._resolve_execution(cfg)
    samples = sim.GridSampler(
        epoch, epoch + np.timedelta64(60, "s"), 60, (-300, 300), (-300, 300), 10
    ).sample(epoch)
    both, single = [
        synthetic_exp._generate_images(
            cfg, scene, policy, np.array(ids), samples, None, noise
        ).compute()
        for ids in ([1, 5], [5])
    ]
    xr.testing.assert_identical(both.sel(trial=[5]), single)
    grid = sim.grid_truth(both).compute()
    np.testing.assert_allclose(
        (both.image - grid.clean_dtec).std(("time", "y", "x")),
        both.noise_std_tecu,
        rtol=0.05,
    )
    np.testing.assert_allclose(
        grid.snr_db, both.target_snr_db + 20 * np.log10(grid.envelope)
    )
    cfg.noise.std_tecu = 0.1
    with pytest.raises(ValueError, match="only one"):
        synthetic_exp._sample_noise(cfg, truth)


def test_irregular_snr_roundtrip(tmp_path):
    """Check sampled SNR on reconstructed images after a short final batch.

    Args:
        tmp_path: Temporary directory for the generated Zarr store and marker.

    Returns:
        None. Checks per-trial noise metadata and the reference source power.
    """
    cfg = _compose(
        "exp_demo",
        "demo=irregular",
        "n_trials=3",
        "generation_batch_size=2",
        "sampler.xlim=[-160,160]",
        "sampler.ylim=[-160,160]",
        "sampler.end_time=2025-01-01T00:00:00",
        "debug_plot=false",
    )
    path = tmp_path / "images.zarr"
    synthetic_exp.run_generation(cfg, path, None)
    with xr.open_zarr(path) as images:
        assert images.noise_std_tecu.dims == images.target_snr_db.dims == ("trial",)
        assert "noise_std_tecu" not in images.attrs
        assert "noise_std_tecu" not in images.image.attrs
        assert np.unique(images.target_snr_db).size == 3
        rms = abs(images.amplitude_tecu.sel(source=0)) / np.sqrt(2)
        np.testing.assert_allclose(
            20 * np.log10(rms / images.noise_std_tecu), images.target_snr_db
        )


def test_preset_defaults_follow_overrides():
    """Check linked schedule, geographic bounds, and execution defaults.

    Takes no inputs and returns None. Exercises command-line-style overrides.
    """
    cfg = _compose(
        "exp_real_gnss_smoke",
        "generation_batch_size=4",
        'sampler.start_time="2025-01-01T01:00:00"',
        "sampler.latitude_limits=[25,55]",
    )
    assert cfg.reference_time == cfg.sampler.time_limits[0] == "2025-01-01T01:00:00"
    assert cfg.image.latitude_limits == [25, 55]
    assert cfg.generation_batch_size == 4
    cfg = _compose("estimate_synthetic", "input=images.zarr", "batch_size=3")
    assert cfg.batch_size == 3 and cfg.output is None
    assert "scenario" not in cfg and "sampler" not in cfg


class TestConfigResolution:
    """Hydra composition resolves effective settings."""

    def test_scenario_resolved_from_sources(self, grid_cfg):
        """Verify the planar source and envelope resolve to core types."""
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, ranges = synthetic_exp._resolve_scenario(grid_cfg, reference_time)
        assert len(scenario.sources) == 1
        wave = scenario.sources[0].wave
        assert isinstance(wave, __import__("gnss_tid").simulate.PlanarWave)
        assert scenario.sources[0].envelope is not None
        assert "0.wavelength_km" in ranges
        assert "0.direction_rad" in ranges
        assert "0.period_s" in ranges

    def test_envelope_parameters_sampled_per_trial(self, grid_cfg):
        """Verify all configured Gaussian envelope ranges vary by trial."""
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, ranges = synthetic_exp._resolve_scenario(grid_cfg, reference_time)
        envelope = scenario.sources[0].envelope
        assert envelope is not None
        expected_ranges = {
            "sigma_u_km": (250, 450),
            "sigma_v_km": (450, 750),
            "center_u_km": (0, 300),
            "speed_ratio": (0.7, 1.1),
            "spreading_time_s": (7200, 18000),
        }
        for field, (lower, upper) in expected_ranges.items():
            assert f"0.{field}" in ranges
            samples = getattr(envelope, field)
            assert samples.dims == ("trial",)
            assert np.all(samples.values >= lower)
            assert np.all(samples.values <= upper)

    def test_random_field_envelope_resolved_from_config(self, grid_cfg):
        """Verify random-field parameters resolve and sample per trial."""
        cfg = OmegaConf.merge(
            grid_cfg,
            OmegaConf.create(
                {
                    "n_trials": 3,
                    "scenario": {
                        "sources": [
                            {
                                "wave": {
                                    "type": "planar",
                                    "wavelength_km": 300,
                                    "period_min": 30,
                                },
                                "envelope": {
                                    "type": "random_field",
                                    "correlation_length_km": [300, 600],
                                    "correlation_time_s": [1800, 3600],
                                    "coverage": 0.4,
                                },
                            }
                        ]
                    },
                }
            ),
        )
        scenario, ranges = synthetic_exp._resolve_scenario(
            cfg, np.datetime64("2025-01-01")
        )
        envelope = scenario.sources[0].envelope
        import gnss_tid.simulate as sim

        assert isinstance(envelope, sim.RandomFieldEnvelope)
        assert np.unique(envelope.seed).size == cfg.n_trials
        assert envelope.seed.dtype == np.uint64
        assert "0.correlation_length_km" in ranges
        assert "0.correlation_time_s" in ranges
        assert envelope.correlation_length_km.dims == ("trial",)
        assert envelope.correlation_time_s.dims == ("trial",)

    def test_smoke_config_scalar_parameters(self, smoke_cfg):
        """Verify the smoke config resolves a well-resolved scalar source."""
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, ranges = synthetic_exp._resolve_scenario(smoke_cfg, reference_time)
        assert len(scenario.sources) == 1
        wave = scenario.sources[0].wave
        assert wave.wavelength_km == 300.0
        assert wave.period_s == 1800.0
        assert not ranges

    def test_removed_alias(self, grid_cfg):
        """Reject the old alias in grid_cfg; returns None."""
        grid_cfg.scenario.sources[0].wave.type = "spherical"
        with pytest.raises(ValueError, match="unknown wave type"):
            synthetic_exp._resolve_scenario(
                grid_cfg, np.datetime64(grid_cfg.reference_time)
            )

    def test_random_spatial_sampler_resolved(self, grid_cfg):
        """Verify the YAML random spatial sampler resolves its parameters."""
        cfg = OmegaConf.merge(
            grid_cfg,
            OmegaConf.create(
                {
                    "sampler": {
                        "type": "random_spatial",
                        "mean_density": 0.002,
                        "correlation_length_km": 300,
                        "correlation_time_s": 900,
                        "contrast": 1.0,
                        "seed": 42,
                        "start_time": "2025-01-01T00:00:00",
                        "end_time": "2025-01-01T01:00:00",
                        "cadence_s": 60,
                        "xlim": [-1500, 1500],
                        "ylim": [-1500, 1500],
                    }
                }
            ),
        )
        sampler = synthetic_exp._resolve_sampler(cfg)
        import gnss_tid.simulate as sim

        assert isinstance(sampler, sim.RandomSpatialSampler)
        assert sampler.mean_density == 0.002
        assert sampler.correlation_length_km == 300.0
        assert sampler.correlation_time_s == 900.0

    def test_main_passes_sampler_to_generation(self, monkeypatch, tmp_path):
        """Check the generation app receives the configured sampler (monkeypatch, tmp_path). Returns None."""
        called = []

        class FakeClient:
            """Minimal client used to observe dispatcher behavior."""

            dashboard_link = ""

            def close(self):
                """Satisfy the experiment runner cleanup contract."""

        cfg = OmegaConf.create(
            {
                "client": {},
                "save": True,
                "output": {"root": str(tmp_path), "experiment_id": "test"},
                "sampler": {"type": "random_spatial"},
            }
        )
        monkeypatch.setattr(
            synthetic_exp.hydra.utils, "instantiate", lambda _cfg: FakeClient()
        )
        monkeypatch.setattr(synthetic_exp, "_reserve_output_dir", lambda *_args: tmp_path)
        monkeypatch.setattr(
            synthetic_exp,
            "run_generation",
            lambda config, *_args: called.append(config.sampler.type),
        )
        synthetic_exp.main.__wrapped__(cfg)
        assert called == ["random_spatial"]

    def test_require_sources(self, grid_cfg):
        """Reject flat wave_type in grid_cfg; returns None."""
        grid_cfg.scenario = None
        grid_cfg.wave_type = "planar"
        with pytest.raises(ValueError, match=r"scenario\.sources"):
            synthetic_exp._resolve_scenario(
                grid_cfg, np.datetime64(grid_cfg.reference_time)
            )

    def test_flat_cli_overrides_effective(self, grid_cfg):
        """Verify flat CLI overrides change effective settings."""
        cfg = OmegaConf.merge(grid_cfg, OmegaConf.create({"n_trials": 7, "seed": 99}))
        assert cfg.n_trials == 7
        assert cfg.seed == 99
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, _ = synthetic_exp._resolve_scenario(cfg, reference_time)
        lam = scenario.sources[0].wave.wavelength_km
        expected = np.random.default_rng(99).uniform(150, 400, 7)
        np.testing.assert_array_equal(lam, expected)

    def test_parameter_order_and_units(self, grid_cfg):
        """Check draws and bounds with the composed grid_cfg fixture. Returns None."""
        grid_cfg.scenario.sources[0].wave.amplitude_tecu = [0.2, 0.4]
        scene, ranges = synthetic_exp._resolve_scenario(
            grid_cfg, np.datetime64(grid_cfg.reference_time)
        )
        assert not any("lim" in name for name in ranges)
        assert synthetic_exp._resolve_sampler(grid_cfg).xlim == (-1500, 1500)
        src = scene.sources[0]
        rng = np.random.default_rng(grid_cfg.seed)
        for value, lo, hi in (
            (src.wave.wavelength_km, 150, 400),
            (src.wave.period_s, 900, 2700),
            (src.wave.direction_rad, 0, 2 * np.pi),
            (src.envelope.sigma_u_km, 250, 450),
            (src.envelope.sigma_v_km, 450, 750),
            (src.envelope.speed_ratio, 0.7, 1.1),
            (src.envelope.center_u_km, 0, 300),
        ):
            np.testing.assert_array_equal(value, rng.uniform(lo, hi, grid_cfg.n_trials))
        np.testing.assert_array_equal(
            src.envelope.spreading_time_s, rng.uniform(7200, 18000, grid_cfg.n_trials)
        )
        np.testing.assert_array_equal(
            src.amplitude_tecu, rng.uniform(0.2, 0.4, grid_cfg.n_trials)
        )

    @pytest.mark.parametrize("option", ["motion", "seed", "spreading_time_s"])
    def test_invalid_random_options(self, grid_cfg, option):
        """Reject obsolete or unrelated option in grid_cfg; returns None."""
        grid_cfg.scenario.sources[0].envelope = {
            "type": "random_field",
            "correlation_length_km": 100,
            "correlation_time_s": 500,
            option: 1,
        }
        with pytest.raises(ValueError, match=option):
            synthetic_exp._resolve_scenario(
                grid_cfg, np.datetime64(grid_cfg.reference_time)
            )

    def test_gaussian_options(self, grid_cfg):
        """Check required transverse width and sole timescale in grid_cfg; returns None."""
        env = grid_cfg.scenario.sources[0].envelope
        ref = np.datetime64(grid_cfg.reference_time)
        env.spreading_time_s = 600
        scene, _ = synthetic_exp._resolve_scenario(grid_cfg, ref)
        assert scene.sources[0].envelope.spreading_time_s == 600
        env.spreading_epsilon = 0.2
        with pytest.raises(ValueError, match="spreading_epsilon"):
            synthetic_exp._resolve_scenario(grid_cfg, ref)
        del env.spreading_epsilon
        del env.sigma_v_km
        with pytest.raises(ValueError, match="sigma_v_km"):
            synthetic_exp._resolve_scenario(grid_cfg, ref)


class TestDetectorViewValidation:
    """Preflight checks reject invalid estimator inputs."""

    @pytest.fixture
    def detector_cfg(self):
        """Return the standalone detector config with no inputs."""
        return _compose("estimate_synthetic", "input=images.zarr")

    @pytest.fixture
    def valid_data(self):
        """Build a small valid grid dataset.

        Returns:
            Dataset with (trial, time, y, x) image meeting adapter checks.
        """
        import gnss_tid.simulate as sim

        sampler = sim.GridSampler(
            "2025-01-01T00:00:00",
            "2025-01-01T02:00:00",
            60.0,
            (-1500, 1500),
            (-1500, 1500),
            20.0,
        )
        samples = sampler.sample(np.datetime64("2025-01-01T00:00:00"))
        field = sim.AnalyticalTECForwardModel(
            sim.Scenario(
                (sim.Source(sim.PlanarWave(300.0, 1800.0), None, 1.0),),
                np.datetime64("2025-01-01T00:00:00"),
            ),
            np.arange(2),
        ).measure(samples)
        return sim.build_grid_dataset(
            samples, field, sim.Scenario((), samples.time.values[0])
        )

    def test_valid_data_passes(self, valid_data, detector_cfg):
        """Verify a well-formed dataset passes all checks."""
        estimate_synthetic._validate_detector_view(valid_data, detector_cfg)

    def test_rejects_even_smooth_win(self, detector_cfg):
        """Verify an even smooth_win is rejected."""
        cfg = OmegaConf.merge(detector_cfg, OmegaConf.create({"smooth_win": 8}))
        with pytest.raises(ValueError, match="smooth_win"):
            estimate_synthetic._validate_detector_settings(cfg)

    def test_rejects_nonregular_time(self, valid_data, detector_cfg):
        """Verify a gapped time axis is rejected."""
        data = valid_data.drop_sel(time=valid_data.time.values[5])
        with pytest.raises(ValueError, match="regularly spaced"):
            estimate_synthetic._validate_detector_view(data, detector_cfg)

    def test_rejects_small_spatial_axes(self, valid_data, detector_cfg):
        """Verify spatial axes smaller than block_size are rejected."""
        cfg = OmegaConf.merge(detector_cfg, OmegaConf.create({"block_size": 256}))
        with pytest.raises(ValueError, match="block_size"):
            estimate_synthetic._validate_detector_view(valid_data, cfg)


class TestSafeZarrAppends:
    """Nonaligned batches and remainders append safely."""

    @pytest.fixture
    def chunked_params(self):
        """Build estimator-like output with a non-trial chunk.

        Returns:
            Dataset with a (trial, time) variable chunked trial=1.
        """
        trials = np.arange(5)
        return xr.Dataset(
            {
                "period": (
                    ("trial", "time"),
                    np.random.default_rng(0).random((5, 4)),
                )
            },
            coords={"trial": trials, "time": np.arange(4)},
        ).chunk(trial=1)

    def test_batch_size_17_with_remainder(self, tmp_path):
        """Verify a nonaligned batch size appends correctly with remainder."""
        import gnss_tid.simulate as sim

        scenario = sim.Scenario(
            (sim.Source(sim.PlanarWave(300.0, 1800.0), None, 1.0),),
            np.datetime64("2025-01-01T00:00:00"),
        )
        sampler = sim.GridSampler(
            "2025-01-01T00:00:00",
            "2025-01-01T00:20:00",
            60.0,
            (-100, 100),
            (-100, 100),
            50.0,
        )
        samples = sampler.sample(np.datetime64("2025-01-01T00:00:00"))
        fn = tmp_path / "aligned.zarr"
        n_trials = 17
        written = 0
        for start in range(0, n_trials, 5):
            trials = np.arange(start, min(start + 5, n_trials))
            field = sim.AnalyticalTECForwardModel(scenario, trials).measure(samples)
            data = sim.build_grid_dataset(samples, field, scenario)
            if written == 0:
                data.to_zarr(fn, mode="w", zarr_format=3)
            else:
                data.to_zarr(fn, append_dim="trial", align_chunks=True, safe_chunks=True)
            written += len(trials)
        back = xr.open_zarr(fn)
        assert back.sizes["trial"] == n_trials
        expected = sim.AnalyticalTECForwardModel(scenario, np.arange(n_trials)).measure(
            samples
        )
        np.testing.assert_allclose(back.image.values, expected.values, atol=1e-6)

    def test_batch_invariant_output(self, tmp_path):
        """Verify identical data across generation batch sizes."""
        import gnss_tid.simulate as sim

        scenario = sim.Scenario(
            (sim.Source(sim.PlanarWave(300.0, 1800.0), None, 1.0),),
            np.datetime64("2025-01-01T00:00:00"),
        )
        sampler = sim.GridSampler(
            "2025-01-01T00:00:00",
            "2025-01-01T00:20:00",
            60.0,
            (-100, 100),
            (-100, 100),
            50.0,
        )
        samples = sampler.sample(np.datetime64("2025-01-01T00:00:00"))
        n_trials = 6
        shape = (
            n_trials,
            samples.t_seconds.sizes["time"],
            samples.y.sizes["y"],
            samples.x.sizes["x"],
        )
        noise_full = sim.noise_stream(shape, 0.02, 42)

        def generate(batch):
            """Generate the full noisy field with the given batch size.

            Args:
                batch: Number of trials per generation batch.

            Returns:
                Stacked noisy image values.
            """
            fields = []
            for start in range(0, n_trials, batch):
                trials = np.arange(start, start + batch)
                field = sim.AnalyticalTECForwardModel(scenario, trials).measure(samples)
                noise = noise_full.isel(trial=trials)
                chunks = dict(zip(field.dims, field.chunks, strict=True))
                fields.append(field + noise.chunk(chunks))
            return xr.concat(fields, dim="trial").transpose("trial", "time", "y", "x")

        a = generate(2)
        b = generate(3)
        np.testing.assert_allclose(a.values, b.values)

    def test_existing_destination_not_deleted(self, tmp_path):
        """Verify a reserved experiment dir fails on collision."""
        exp_dir = tmp_path / "run"
        exp_dir.mkdir()
        marker = exp_dir / "keep.txt"
        marker.write_text("data")

        from apps.synthetic_exp import _reserve_output_dir

        with pytest.raises(FileExistsError):
            _reserve_output_dir(tmp_path, "run")


class TestNoiseSeeding:
    """RNG layout is batch-invariant with separate streams."""

    def test_adjacent_batches_do_not_repeat_draws(self, tmp_path):
        """Verify generation batches draw distinct noise realizations."""
        import gnss_tid.simulate as sim

        scenario = sim.Scenario(
            (sim.Source(sim.PlanarWave(300.0, 1800.0), None, 1.0),),
            np.datetime64("2025-01-01T00:00:00"),
        )
        sampler = sim.GridSampler(
            "2025-01-01T00:00:00",
            "2025-01-01T00:10:00",
            60.0,
            (-100, 100),
            (-100, 100),
            50.0,
        )
        samples = sampler.sample(np.datetime64("2025-01-01T00:00:00"))
        b1 = sim.add_noise(
            sim.AnalyticalTECForwardModel(scenario, np.arange(0, 2)).measure(samples),
            0.05,
            100,
        )
        b2 = sim.add_noise(
            sim.AnalyticalTECForwardModel(scenario, np.arange(2, 4)).measure(samples),
            0.05,
            100,
        )
        clean1 = sim.AnalyticalTECForwardModel(scenario, np.arange(0, 2)).measure(samples)
        clean2 = sim.AnalyticalTECForwardModel(scenario, np.arange(2, 4)).measure(samples)
        n1 = (b1 - clean1).values
        n2 = (b2 - clean2).values
        # distinct realizations: residual noise differs between batches
        assert not np.allclose(n1, n2)


@pytest.mark.parametrize("planar", [True, False])
def test_legacy_grid_schema(planar):
    """Check legacy wrappers on a small irregular time axis.

    Args:
        planar: If true exercise the planar API, otherwise the spherical one.

    Returns:
        None. Verifies legacy variable layouts, coordinates, and actual output.
    """
    import pandas as pd

    from gnss_tid import synthetic

    model = synthetic.planar_model if planar else synthetic.spherical_model
    dims = ("trial", "x", "y", "time") if planar else ("x", "y", "trial", "time")
    times = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:01", "2025-01-01 00:03"])
    state = np.random.get_state()
    try:
        result = model(
            time=times, xlim=(-20, 20), ylim=(-10, 10), hres=10, n_trials=3, batch_size=2
        ).compute()
    finally:
        np.random.set_state(state)
    assert result.image.dims == result.density.dims == dims
    assert "snr" in result.coords and "lam" in result.coords and "tau" in result.coords
    assert ("dir" in result.coords) == planar
    assert np.isfinite(result.image).all()
    np.testing.assert_array_equal(result.density, 20)
    np.testing.assert_array_equal(result.time, times)
