"""Lazy compact-parameter physics, broadcasting, and truth contracts."""

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

from gnss_tid import simulate

REF = np.datetime64("2025-01-01")


def parameter(values, labels=(9, 2, 17), chunks=1):
    """Return a lazy compact numeric DataArray on labeled ``trial``.

    Args:
        values: Small eager numeric values to wrap without execution.
        labels: Authoritative trial identities.
        chunks: Dask trial chunk size.

    Returns:
        DataArray on ``trial`` with an eager index and lazy payload.
    """
    return xr.DataArray(
        da.from_array(values, chunks=chunks), dims="trial", coords={"trial": list(labels)}
    )


@pytest.mark.parametrize("geometry", ["planar", "circular"])
@pytest.mark.parametrize(
    "envelope", ["none", "gaussian", "random_stationary", "random_propagating"]
)
@pytest.mark.parametrize("chunks", [1, 3])
def test_physics_backends_preserve_scientific_values(geometry, envelope, chunks):
    """Compare eager, raw Dask, and named Dask source sums without execution at assembly."""
    wave = (
        simulate.PlanarWave(300.0, 1800.0, direction_rad=0.4, center_km=(5.0, -3.0))
        if geometry == "planar"
        else simulate.CircularWave(300.0, 1800.0, center_km=(5.0, -3.0))
    )
    env = None
    if envelope == "gaussian":
        env = simulate.GaussianEnvelope(
            90.0, 140.0, speed_ratio=0.7, spreading_time_s=400.0
        )
    elif envelope.startswith("random"):
        motion = "propagating" if envelope.endswith("propagating") else "stationary"
        env = simulate.RandomFieldEnvelope(
            90.0, 400.0, coverage=0.35, motion=motion, seed=21
        )
    scenario = simulate.Scenario(
        (simulate.Source(wave, env, -2.0), simulate.Source(wave, None, 0.3)), REF
    )
    x = np.linspace(-80, 80, 6)
    y = np.linspace(30, -10, 6)
    t = np.arange(6) * 120.0
    expected = scenario.evaluate(x, y, t)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        raw = scenario.evaluate(
            da.from_array(x, chunks=chunks), y, da.from_array(t, chunks=chunks)
        )
        named = scenario.evaluate(
            xr.DataArray(
                da.from_array(x, chunks=chunks),
                dims="obs",
                coords={"obs": np.arange(10, 16)},
            ),
            xr.DataArray(y, dims="obs", coords={"obs": np.arange(10, 16)}),
            xr.DataArray(t, dims="obs", coords={"obs": np.arange(10, 16)}),
        )
    assert not tasks
    assert isinstance(raw, da.Array)
    assert isinstance(named.data, da.Array)
    np.testing.assert_allclose(raw.compute(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(named.compute(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(named.obs, np.arange(10, 16))


@pytest.mark.parametrize("lazy_axis", ["x", "y", "time", "parameter"])
def test_raw_backend_detects_every_lazy_input(lazy_axis):
    """A lazy y, time, or parameter must not be coerced through NumPy."""
    values = {
        "x": np.arange(4.0),
        "y": np.arange(4.0),
        "time": np.arange(4.0),
        "parameter": np.full(4, 300.0),
    }
    values[lazy_axis] = da.from_array(values[lazy_axis], chunks=2)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        scenario = simulate.Scenario(
            (
                simulate.Source(
                    simulate.CircularWave(values["parameter"], 1800.0), None, 1.0
                ),
            ),
            REF,
        )
        result = scenario.evaluate(values["x"], values["y"], values["time"])
    assert not tasks
    assert isinstance(result, da.Array)
    assert result.compute().shape == (4,)


@pytest.mark.parametrize(
    "factory,name",
    [
        (lambda p: simulate.PlanarWave(p, 100.0), "wavelength_km"),
        (lambda p: simulate.CircularWave(100.0, p), "period_s"),
        (lambda p: simulate.PlanarWave(100.0, 100.0, direction_rad=p), "direction_rad"),
        (lambda p: simulate.PlanarWave(100.0, 100.0, phase_rad=p), "phase_rad"),
        (lambda p: simulate.CircularWave(100.0, 100.0, phase_rad=p), "phase_rad"),
        (lambda p: simulate.CircularWave(100.0, 100.0, center_km=(p, 0.0)), "center_km"),
        (lambda p: simulate.GaussianEnvelope(p), "sigma_u_km"),
        (lambda p: simulate.GaussianEnvelope(100.0, sigma_v_km=p), "sigma_v_km"),
        (lambda p: simulate.GaussianEnvelope(100.0, speed_ratio=p), "speed_ratio"),
        (lambda p: simulate.GaussianEnvelope(100.0, center_u_km=p), "center_u_km"),
        (
            lambda p: simulate.GaussianEnvelope(100.0, spreading_time_s=p),
            "spreading_time_s",
        ),
        (lambda p: simulate.RandomFieldEnvelope(p, 100.0), "correlation_length_km"),
        (lambda p: simulate.RandomFieldEnvelope(100.0, p), "correlation_time_s"),
        (lambda p: simulate.RandomFieldEnvelope(100.0, 100.0, coverage=p), "coverage"),
        (
            lambda p: simulate.Source(simulate.PlanarWave(100.0, 100.0), None, p),
            "amplitude_tecu",
        ),
    ],
)
def test_constructor_retains_lazy_validation_in_parameter(factory, name):
    """Invalid lazy values fail from the actual retained parameter, not construction."""
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        instance = factory(parameter([0.5, np.nan, 0.7]))
    assert not tasks
    value = instance.center_km[0] if name == "center_km" else getattr(instance, name)
    assert isinstance(value.data, da.Array)
    np.testing.assert_allclose(value.sel(trial=[9]).compute(), [0.5])
    with pytest.raises(ValueError, match=name):
        value.sel(trial=[2]).compute()


def test_selected_trials_never_execute_unrequested_parameter_blocks():
    """Selection culls an invalid lazy trial and preserves reordered parameter identities."""
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        wave = simulate.PlanarWave(
            parameter([200.0, np.nan, 400.0]),
            parameter([600.0, 700.0, 800.0]),
            direction_rad=parameter([0.1, 0.2, 0.3]),
            center_km=(parameter([1.0, 2.0, 3.0]), 0.0),
        )
        env = simulate.GaussianEnvelope(
            parameter([50.0, 60.0, 70.0]), speed_ratio=parameter([0.0, 0.5, 0.8])
        )
        scenario = simulate.Scenario(
            (simulate.Source(wave, env, parameter([-1.0, 2.0, -3.0])),), REF
        )
        selected = simulate.select_scenario_trials(scenario, [17, 9], trial_chunk=1)
        result = selected.evaluate(xr.DataArray([0.0, 5.0], dims="obs"), 0.0, 0.0)
    assert not tasks
    np.testing.assert_array_equal(result.trial, [17, 9])
    expected = []
    for i in (2, 0):
        reference = simulate.Scenario(
            (
                simulate.Source(
                    simulate.PlanarWave(
                        [200.0, 300.0, 400.0][i],
                        [600.0, 700.0, 800.0][i],
                        direction_rad=[0.1, 0.2, 0.3][i],
                        center_km=([1.0, 2.0, 3.0][i], 0.0),
                    ),
                    simulate.GaussianEnvelope(
                        [50.0, 60.0, 70.0][i], speed_ratio=[0.0, 0.5, 0.8][i]
                    ),
                    [-1.0, 2.0, -3.0][i],
                ),
            ),
            REF,
        )
        expected.append(reference.evaluate(np.array([0.0, 5.0]), 0.0, 0.0))
    np.testing.assert_allclose(result.compute(), expected)
    with pytest.raises(ValueError, match="wavelength_km"):
        simulate.select_scenario_trials(scenario, [2]).evaluate(0.0, 0.0, 0.0).compute()


@pytest.mark.parametrize(
    "labels,requested", [([9, 9, 17], [9]), ([9, 2, 17], [17, 17]), ([9, 2, 17], [99])]
)
def test_selection_rejects_duplicate_or_missing_labels(labels, requested):
    """Trial selection never silently intersects, broadcasts, or relabels identities."""
    scene = simulate.Scenario(
        (
            simulate.Source(
                simulate.PlanarWave(
                    parameter([100.0, 200.0, 300.0], labels=labels), 600.0
                ),
                None,
                1.0,
            ),
        ),
        REF,
    )
    with pytest.raises(ValueError, match="trial"):
        simulate.select_scenario_trials(scene, requested)


def test_labeled_scalar_contract_and_ambiguous_arrays():
    """Named coordinates mixed with scalars retain labels; raw vectors require dimensions."""
    scene = simulate.Scenario(
        (simulate.Source(simulate.PlanarWave(300.0, 600.0), None, 1.0),), REF
    )
    x = xr.DataArray(da.arange(4, chunks=2), dims="obs", coords={"obs": [3, 6, 8, 12]})
    result = scene.evaluate(x, 0.0, 0.0)
    assert result.dims == ("obs",)
    xr.testing.assert_equal(result.obs, x.obs)
    with pytest.raises(ValueError, match="explicit DataArray dimensions"):
        scene.evaluate(x, np.zeros(4), 0.0)
    with pytest.raises(ValueError, match="explicit DataArray dimensions"):
        simulate.Scenario(
            (
                simulate.Source(
                    simulate.PlanarWave(da.ones(4, chunks=2), 600.0), None, 1.0
                ),
            ),
            REF,
        ).evaluate(x, 0.0, 0.0)


def test_named_broadcast_preserves_outer_coordinate_alignment():
    """Coordinate alignment retains the historical xarray broadcast union."""
    scene = simulate.Scenario(
        (simulate.Source(simulate.PlanarWave(300.0, 600.0), None, 1.0),), REF
    )
    result = scene.evaluate(
        xr.DataArray([0.0, 1.0], dims="obs", coords={"obs": [1, 2]}),
        xr.DataArray([2.0, 3.0], dims="obs", coords={"obs": [2, 3]}),
        0.0,
    )
    np.testing.assert_array_equal(result.obs, [1, 2, 3])
    assert np.isnan(result.sel(obs=1))
    assert np.isnan(result.sel(obs=3))


def test_coordinate_trial_labels_are_authoritative_and_reordered():
    """Coordinate trials select compact parameters before broadcasting, preserving order."""
    scene = simulate.Scenario(
        (
            simulate.Source(
                simulate.PlanarWave(parameter([200.0, np.nan, 400.0]), 600.0), None, 1.0
            ),
        ),
        REF,
    )
    x = xr.DataArray(
        [[0.0, 10.0], [20.0, 30.0]], dims=("trial", "obs"), coords={"trial": [17, 9]}
    )
    y = xr.DataArray([0.0, 1.0], dims="trial", coords={"trial": [9, 17]})
    result = scene.evaluate(x, y, 0.0).compute()
    np.testing.assert_array_equal(result.trial, [17, 9])
    np.testing.assert_allclose(
        result, np.cos(2 * np.pi * x / np.array([[400.0], [200.0]]))
    )
    with pytest.raises(ValueError, match="coordinate trial labels"):
        scene.evaluate(
            x, xr.DataArray([0.0] * 3, dims="trial", coords={"trial": [17, 9, 2]}), 0.0
        )


def test_raw_parameter_trial_axes_use_positional_broadcasting():
    """Raw arrays retain NumPy positional semantics without inferred trial axes."""
    wave = simulate.PlanarWave(da.from_array([[200.0], [400.0]], chunks=(1, 1)), 600.0)
    scene = simulate.Scenario((simulate.Source(wave, None, -2.0),), REF)
    result = scene.evaluate(np.arange(4.0), 0.0, 0.0)
    expected = -2.0 * np.cos(2 * np.pi * np.arange(4.0) / np.array([[200.0], [400.0]]))
    np.testing.assert_allclose(result.compute(), expected)


def test_random_field_compact_parameters_evaluate_by_trial():
    """Lazy random-field scales and coverage preserve per-trial numerical results."""
    scene = simulate.Scenario(
        (
            simulate.Source(
                simulate.PlanarWave(300.0, 600.0),
                simulate.RandomFieldEnvelope(
                    parameter([80.0, 90.0, 100.0]),
                    parameter([200.0, 250.0, 300.0]),
                    coverage=parameter([0.2, 0.4, 0.6]),
                    motion="propagating",
                    seed=31,
                ),
                -2.0,
            ),
        ),
        REF,
    )
    selected = simulate.select_scenario_trials(scene, [17, 9])
    x = xr.DataArray([0.0, 10.0], dims="obs")
    result = selected.evaluate(x, 0.0, 20.0).compute()
    expected = []
    for index in (2, 0):
        env = simulate.RandomFieldEnvelope(
            [80.0, 90.0, 100.0][index],
            [200.0, 250.0, 300.0][index],
            coverage=[0.2, 0.4, 0.6][index],
            motion="propagating",
            seed=31,
        )
        reference = simulate.Scenario(
            (simulate.Source(simulate.PlanarWave(300.0, 600.0), env, -2.0),), REF
        )
        expected.append(reference.evaluate(np.array([0.0, 10.0]), 0.0, 20.0))
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_random_envelope_keeps_feature_sum_inside_each_chunk():
    """Check graph size and seeded values under spatial and temporal chunking.

    Returns:
        None. Compares the computed DataArray with a direct NumPy evaluation.
    """
    env = simulate.RandomFieldEnvelope(100, 500, motion="propagating", seed=7)
    x = np.arange(12.0)
    y = np.arange(6.0)
    t = np.arange(5.0) * 60
    result = env.amplitude(
        xr.DataArray(x, dims="x").chunk(x=4),
        xr.DataArray(y, dims="y").chunk(y=3),
        xr.DataArray(t, dims="time").chunk(time=2),
        phase_speed=0.2,
    ).transpose("time", "y", "x")
    assert result.data.numblocks == (3, 2, 3)
    assert len(result.data.dask) < 40 * result.data.npartitions
    expected = env.amplitude(x, y[:, None], t[:, None, None], phase_speed=0.2)
    np.testing.assert_allclose(result.compute(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("wave_type", [simulate.PlanarWave, simulate.CircularWave])
def test_trial_centers_and_phase_survive_reordering(wave_type):
    """Exercise both center components and phase in the forward model and truth.

    Args:
        wave_type: Planar or circular carrier constructor.

    Returns:
        None. Checks that the two selected trials peak at their respective centers
        with the correct initial phase, skipping an invalid unrequested trial.
    """
    wave = wave_type(
        200,
        600,
        center_km=(parameter([0.0, np.nan, 30.0]), parameter([0.0, np.nan, 40.0])),
        phase_rad=parameter([np.pi, np.nan, 0.0]),
    )
    scene = simulate.Scenario((simulate.Source(wave, None, 1.0),), REF)
    samples = simulate.GridSampler(REF, REF, 60, (0, 30), (0, 40), 10).sample(REF)
    field = simulate.AnalyticalTECForwardModel(scene, [17, 9]).measure(samples)
    images = simulate.build_grid_dataset(samples, field, scene).compute()
    np.testing.assert_array_equal(images.center_x_km[:, 0], [30, 0])
    np.testing.assert_array_equal(images.center_y_km[:, 0], [40, 0])
    np.testing.assert_allclose(images.phase_rad[:, 0], [0, np.pi])
    assert images.image.sel(trial=17, x=30, y=40).item() == 1
    assert images.image.sel(trial=9, x=0, y=0).item() == -1
    np.testing.assert_allclose(simulate.grid_truth(images).clean_dtec, images.image)


def test_truth_is_lazy_and_selects_global_labels_with_aliases():
    """Truth values and aliases use exactly the selected global trial identities."""
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        wave = simulate.PlanarWave(
            parameter([200.0, np.nan, 400.0]),
            parameter([600.0, 700.0, 800.0]),
            direction_rad=parameter([0.1, 0.2, 0.3]),
        )
        scene = simulate.Scenario(
            (
                simulate.Source(
                    wave,
                    simulate.RandomFieldEnvelope(
                        80.0, 200.0, coverage=parameter([0.2, 0.3, 0.4]), seed=3
                    ),
                    -2.0,
                ),
            ),
            REF,
        )
        data = xr.Dataset(
            {"image": (("trial", "obs"), da.zeros((2, 3), chunks=(1, 2)))},
            coords={"trial": [17, 9]},
        )
        truth = simulate._attach_truth(data, scene)
    assert not tasks
    for name in (
        "wavelength_km",
        "period_s",
        "direction_rad",
        "coverage",
        "lam",
        "tau",
        "dir",
    ):
        assert isinstance(truth[name].data, da.Array)
    result = truth.compute()
    np.testing.assert_allclose(result.lam, [400.0, 200.0])
    np.testing.assert_allclose(result.tau, [800.0 / 60, 10.0])
    np.testing.assert_allclose(result.dir, [0.3, 0.1])
    np.testing.assert_allclose(result.coverage[:, 0], [0.4, 0.2])
    assert result.wave_type.dims == ("trial", "source")
    assert result.wave_type[0, 0].item() == "PlanarWave"
    assert result.random_field_motion[0, 0].item() == "stationary"
    assert result.amplitude_tecu.attrs["units"] == "TECU"
    assert result.tau.attrs["units"] == "minutes"


def test_truth_multisource_and_zero_source_metadata():
    """Heterogeneous sources retain source labels and zero-source datasets stay unchanged."""
    data = xr.Dataset(
        {"image": ("trial", da.zeros(2, chunks=1))}, coords={"trial": [17, 9]}
    )
    scene = simulate.Scenario(
        (
            simulate.Source(simulate.PlanarWave(300.0, 600.0), None, -1.0),
            simulate.Source(
                simulate.CircularWave(400.0, 900.0), simulate.GaussianEnvelope(50.0), 2.0
            ),
        ),
        REF,
    )
    truth = simulate._attach_truth(data, scene)
    assert truth.lam.dims == truth.tau.dims == truth.dir.dims == ("trial", "source")
    np.testing.assert_allclose(truth.lam, [[300, 400], [300, 400]])
    np.testing.assert_allclose(truth.tau, [[10, 15], [10, 15]])
    np.testing.assert_allclose(truth.dir, [[0, np.nan], [0, np.nan]])
    assert truth.source.size == 2
    np.testing.assert_allclose(truth.amplitude_tecu, [[-1.0, 2.0], [-1.0, 2.0]])
    xr.testing.assert_identical(
        simulate._attach_truth(data, simulate.Scenario((), REF)), data
    )


def test_no_revalidation_during_selection_or_expansion(monkeypatch):
    """Only original compact dataclass construction validates parameters."""
    scene = simulate.Scenario(
        (
            simulate.Source(
                simulate.PlanarWave(parameter([200.0, 300.0, 400.0]), 600.0),
                simulate.GaussianEnvelope(parameter([50.0, 60.0, 70.0])),
                1.0,
            ),
        ),
        REF,
    )

    def fail_validation(*_):
        """Fail if selected or expanded instances invoke dataclass validation."""
        pytest.fail("dataclass was revalidated during selection or evaluation")

    for cls in (simulate.PlanarWave, simulate.GaussianEnvelope, simulate.Source):
        monkeypatch.setattr(cls, "__post_init__", fail_validation)
    selected = simulate.select_scenario_trials(scene, [17, 9])
    assert selected.sources[0].wave.wavelength_km.shape == (2,)
    result = selected.evaluate(
        xr.DataArray(da.arange(12, chunks=3), dims="obs"), 0.0, 0.0
    )
    assert result.compute().shape == (2, 12)


def test_circular_transverse_preserves_nonfinite_behavior():
    """Lazy transverse coordinates preserve legacy zero-times-radius NaNs."""
    wave = simulate.CircularWave(300.0, 600.0)
    with np.errstate(invalid="ignore"):
        u, v = wave.uv(da.from_array([0.0, np.nan, np.inf], chunks=1), 0.0)
        actual_u, actual_v = dask.compute(u, v, scheduler="synchronous")
    np.testing.assert_allclose(actual_u, [0.0, np.nan, np.inf])
    np.testing.assert_allclose(actual_v, [0.0, np.nan, np.nan])


def test_same_seed_random_envelopes_share_realization_across_trials():
    """Broadcasting never invents trial-specific random Fourier seeds."""
    scene = simulate.Scenario(
        (
            simulate.Source(
                simulate.PlanarWave(parameter([300.0] * 3), 600.0),
                simulate.RandomFieldEnvelope(80.0, 300.0, seed=15),
                1.0,
            ),
        ),
        REF,
    )
    result = scene.evaluate(
        xr.DataArray(da.arange(4, chunks=2), dims="obs"), 0.0, 20.0
    ).compute()
    np.testing.assert_allclose(result[0], result[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result[0], result[2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("geometry", ["raw", "labeled"])
def test_zero_source_broadcast_is_lazy(geometry):
    """Noise-only scenes return zeros over every requested coordinate dimension."""
    x = da.arange(4, chunks=2)
    if geometry == "labeled":
        x = xr.DataArray(x, dims="obs")
    scene = simulate.Scenario((), REF)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        result = scene.evaluate(x, 0.0, 0.0)
    assert not tasks
    np.testing.assert_array_equal(result.compute(), np.zeros(4))


def test_grid_preserves_trial_chunks_and_compact_spatial_transform(monkeypatch):
    """Verify spatial transforms stay independent of time for chunked trials.

    Args:
        monkeypatch: Fixture recording the axes supplied to the wave.

    Returns:
        None. Checks dimensions and intermediate trial chunks before output rechunking.
    """
    original = simulate.PlanarWave.uv
    axes = []

    def observe(wave, x, y):
        """Return wave u/v on labeled x/y Cartesian axes, recording their dimensions.

        Args:
            wave: Planar carrier with per-trial direction.
            x: Kilometer DataArray on x with x coordinates.
            y: Kilometer DataArray on y with y coordinates.

        Returns:
            u and v DataArrays on x, y and trial with the input coordinate labels.
        """
        axes.append((x.dims, y.dims))
        return original(wave, x, y)

    monkeypatch.setattr(simulate.PlanarWave, "uv", observe)
    scene = simulate.Scenario(
        (simulate.Source(simulate.PlanarWave(300, 1800), None, 1.0),), REF
    )
    scene = simulate.sample_parameters(scene, 4, 1, {"0.direction_rad": [0, 1]})
    model = simulate.AnalyticalTECForwardModel(
        scene, np.arange(4), simulate.ChunkPolicy(trial=4)
    )
    grid = simulate.GridSampler(
        REF, REF + np.timedelta64(120, "s"), 60, (-20, 20), (-20, 20), 10
    ).sample(REF)
    result = model.scenario.evaluate(grid.x, grid.y, grid.t_seconds)
    assert axes == [(("x",), ("y",))]
    assert result.chunksizes["trial"] == (4,)
    assert result.sizes == {"trial": 4, "time": 3, "x": 5, "y": 5}
