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
        ("exp_orbit_smoke", "orbit_gnss", 2, 2),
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
        }
        for field, (lower, upper) in expected_ranges.items():
            assert f"0.{field}" in ranges
            samples = getattr(envelope, field)
            assert samples.dims == ("trial",)
            assert np.all(samples.values >= lower)
            assert np.all(samples.values <= upper)

        assert "0.spreading_epsilon" in ranges
        epsilon = envelope.sigma_u_km / (
            envelope.speed_ratio
            * scenario.sources[0].wave.wavelength_km
            / scenario.sources[0].wave.period_s
            * envelope.spreading_time_s
        )
        assert np.all(epsilon.values >= 0.1)
        assert np.all(epsilon.values <= 0.3)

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
                                    "motion": "propagating",
                                    "seed": 7,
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
        assert envelope.motion == "propagating"
        assert envelope.seed == 7
        assert "0.correlation_length_km" in ranges
        assert "0.correlation_time_s" in ranges
        assert envelope.correlation_length_km.dims == ("trial",)
        assert envelope.correlation_time_s.dims == ("trial",)

    def test_excessive_spreading_logs_warning(self, grid_cfg, caplog):
        """Verify excessive longitudinal spreading is reported to callers."""
        cfg = OmegaConf.merge(
            grid_cfg,
            OmegaConf.create(
                {
                    "n_trials": 1,
                    "scenario": {
                        "sources": [
                            {
                                "wave": {
                                    "type": "planar",
                                    "wavelength_km": 300,
                                    "period_min": 30,
                                    "direction_deg": 0,
                                },
                                "envelope": {
                                    "type": "gaussian",
                                    "sigma_u_km": 350,
                                    "speed_ratio": 0.9,
                                    "spreading_time_s": 1800,
                                },
                            }
                        ]
                    },
                }
            ),
        )
        with caplog.at_level("WARNING", logger=synthetic_exp.LOGGER.name):
            synthetic_exp._resolve_scenario(cfg, np.datetime64("2025-01-01"))
        assert "longitudinal spreading ratio epsilon" in caplog.text

    def test_smoke_config_scalar_parameters(self, smoke_cfg):
        """Verify the smoke config resolves a well-resolved scalar source."""
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, ranges = synthetic_exp._resolve_scenario(smoke_cfg, reference_time)
        assert len(scenario.sources) == 1
        wave = scenario.sources[0].wave
        assert wave.wavelength_km == 300.0
        assert wave.period_s == 1800.0
        assert not ranges

    def test_circular_alias_resolved(self, grid_cfg):
        """Verify the spherical alias resolves to a CircularWave."""
        cfg = OmegaConf.merge(
            grid_cfg,
            OmegaConf.create(
                {
                    "scenario": {
                        "sources": [
                            {
                                "wave": {
                                    "type": "spherical",
                                    "wavelength_km": 300,
                                    "period_min": 30,
                                }
                            }
                        ]
                    }
                }
            ),
        )
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, _ = synthetic_exp._resolve_scenario(cfg, reference_time)
        import gnss_tid.simulate as sim

        assert isinstance(scenario.sources[0].wave, sim.CircularWave)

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

    def test_legacy_wave_type_fallback(self, grid_cfg):
        """Verify the flat wave_type fallback builds the legacy preset."""
        cfg = OmegaConf.merge(
            grid_cfg, OmegaConf.create({"scenario": None, "wave_type": "spherical"})
        )
        reference_time = np.datetime64("2025-01-01T00:00:00")
        scenario, ranges = synthetic_exp._resolve_scenario(cfg, reference_time)
        assert ranges == {}
        import gnss_tid.simulate as sim

        assert isinstance(scenario.sources[0].wave, sim.CircularWave)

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
        rng.uniform(0.1, 0.3, grid_cfg.n_trials)
        np.testing.assert_array_equal(
            src.amplitude_tecu, rng.uniform(0.2, 0.4, grid_cfg.n_trials)
        )

    def test_fixed_spreading(self, grid_cfg):
        """Verify scalar epsilon for sampled waves in grid_cfg. Returns None."""
        env = grid_cfg.scenario.sources[0].envelope
        env.spreading_epsilon = 0.2
        ref = np.datetime64(grid_cfg.reference_time)
        fixed, _ = synthetic_exp._resolve_scenario(grid_cfg, ref)
        env.spreading_epsilon = [0.2, 0.2]
        sampled, _ = synthetic_exp._resolve_scenario(grid_cfg, ref)
        xr.testing.assert_identical(
            fixed.sources[0].envelope.spreading_time_s,
            sampled.sources[0].envelope.spreading_time_s,
        )
        env.spreading_time_s = 600
        with pytest.raises(ValueError, match="cannot both"):
            synthetic_exp._resolve_scenario(grid_cfg, ref)

    def test_incompatible_spreading(self, grid_cfg):
        """Reject spreading for random fields in the grid_cfg fixture. Returns None."""
        grid_cfg.scenario.sources[0].envelope = {
            "type": "random_field",
            "correlation_length_km": 100,
            "correlation_time_s": 500,
            "spreading_epsilon": 0.2,
        }
        with pytest.raises(ValueError, match="Gaussian"):
            synthetic_exp._resolve_scenario(
                grid_cfg, np.datetime64(grid_cfg.reference_time)
            )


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
