"""Canonical measurement streams and lazy forward-model regression tests."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

import gnss_tid.simulate as sim


def test_noise_is_lazy_chunk_batch_and_prefix_invariant():
    """Build without execution, then compare global labels and partial tiles."""
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        full = sim.noise_stream((5, 2, 31, 71), 0.2, 42)
        rechunked = sim.noise_stream(
            (5, 2, 31, 71),
            0.2,
            42,
            trial_chunks=3,
            chunks={"trial": 3, "time": 1, "y": 7, "x": 11},
        )
        selected = sim.noise_stream((2, 2, 31, 71), 0.2, 42, trials=[4, 1])
        extended = sim.noise_stream((7, 2, 31, 71), 0.2, 42)
    assert not tasks
    expected = full.compute()
    np.testing.assert_array_equal(expected, rechunked.compute())
    np.testing.assert_array_equal(expected.sel(trial=[4, 1]), selected.compute())
    np.testing.assert_array_equal(expected, extended.isel(trial=slice(5)).compute())
    assert max(full.data.chunks[0]) == 1


def test_noise_rng_version_fixture():
    """Pin namespace and logical-tile draw ordering independently of Dask."""
    expected = np.random.default_rng(np.random.SeedSequence([17, 4, 1, 8, 0])).normal(
        0.0, 0.3, sim.NOISE_TILE_SIZE
    )[:7]
    actual = sim.noise_stream((1, 7), 0.3, 17, dims=("trial", "obs"), trials=[8])
    np.testing.assert_array_equal(actual.compute()[0], expected)
    assert actual.attrs["rng_algorithm"] == "pcg64-logical-tiles-v1"


def test_trial_noise_preserves_draws_and_chunks():
    """Compare labeled noise scales to separate scalar calls.

    Takes no inputs and returns None. Checks lazy construction, nonconsecutive
    trial IDs, a clean trial, and rejection of mismatched or invalid scales.
    """
    scales = xr.DataArray([0.15, 0.0, 0.07], coords=[("trial", [7, 1, 4])])
    field = xr.DataArray(
        da.ones((3, 31), chunks=(2, 10)),
        dims=("trial", "obs"),
        coords={"trial": scales.trial},
    )
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        noisy = sim.add_noise(field, scales, 42)
        for bad in (scales[::-1], scales.chunk(trial=1), -scales):
            with pytest.raises(ValueError, match="noise_std_tecu"):
                sim.add_noise(field, bad, 42)
    assert not tasks
    assert noisy.chunks == field.chunks
    assert "noise_std_tecu" not in noisy.attrs
    np.testing.assert_array_equal(noisy.noise_std_tecu, scales)
    for label, scale in zip(scales.trial.values, scales.values, strict=True):
        expected = sim.add_noise(field.sel(trial=[label]), scale, 42)
        np.testing.assert_array_equal(noisy.sel(trial=[label]), expected)


@pytest.mark.parametrize("scale", [-1, np.nan, np.inf, -np.inf])
def test_invalid_noise_scales_fail_before_execution(scale):
    """Reject invalid scalar scales in both public stream entry points."""
    field = xr.DataArray(da.zeros((1, 3)), dims=("trial", "obs"))
    with pytest.raises(ValueError, match="noise_std_tecu"):
        sim.noise_stream((1, 3), scale, 0, dims=field.dims)
    with pytest.raises(ValueError, match="noise_std_tecu"):
        sim.add_noise(field, scale, 0)


def test_noise_rectangular_and_reordered_subsets():
    """Use original per-axis positions, not one flattened rectangular offset."""
    field = xr.DataArray(
        da.zeros((2, 4, 7, 9), chunks=(1, 2, 3, 4)),
        dims=("trial", "time", "y", "x"),
        coords={"trial": [7, 2]},
        attrs={"noise_layout_shape": [4, 7, 9]},
    )
    positions = {"time": [3, 1], "y": [5, 2, 0], "x": [8, 4]}
    subset = field.isel(positions)
    with pytest.raises(ValueError, match="sample_positions"):
        sim.add_noise(subset, 0.1, 3)
    actual = sim.add_noise(
        subset, 0.1, 3, layout_shape=(4, 7, 9), sample_positions=positions
    )
    expected = sim.add_noise(field, 0.1, 3).isel(positions)
    np.testing.assert_array_equal(actual.compute(), expected.compute())


def test_noise_observation_rank_subset_and_zero_identity():
    """Map retained canonical ranks explicitly and preserve no-noise objects."""
    field = xr.DataArray(
        da.zeros((2, 8201), chunks=(1, 37)),
        dims=("trial", "obs"),
        coords={"trial": [5, 1]},
    )
    positions = {"obs": [8199, 4096, 1, 4095]}
    expected = sim.add_noise(field, 0.1, 8).isel(positions)
    actual = sim.add_noise(
        field.isel(positions), 0.1, 8, layout_shape=(8201,), sample_positions=positions
    )
    np.testing.assert_array_equal(actual.compute(), expected.compute())
    assert sim.add_noise(field, 0, 8) is field
    assert sim.add_noise(field, None, 8) is field


def test_forward_selects_sampled_nonconsecutive_trials_before_evaluation():
    """Numerical fields and truth use selected global parameters, not relabels."""
    epoch = np.datetime64("2025-01-01")
    scenario = sim.sample_parameters(
        sim.Scenario((sim.Source(sim.PlanarWave(300, 1800), None, -0.2),), epoch),
        7,
        17,
        {
            "0.wavelength_km": [150, 400],
            "0.period_s": [600, 2000],
            "0.direction_rad": [0, 5],
            "0.amplitude_tecu": [-0.4, -0.1],
        },
    )
    samples = sim.GridSampler(
        epoch, epoch + np.timedelta64(120, "s"), 60, (-20, 20), (-20, 20), 10
    ).sample(epoch)
    full = sim.AnalyticalTECForwardModel(scenario, np.arange(7)).measure(samples)
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        selected = sim.AnalyticalTECForwardModel(
            scenario, [5, 1, 6], chunks=sim.ChunkPolicy(x=2, y=2)
        ).measure(samples)
        product = sim.build_grid_dataset(samples, selected, scenario)
    assert not tasks
    np.testing.assert_allclose(selected.compute(), full.sel(trial=[5, 1, 6]).compute())
    np.testing.assert_allclose(
        product.wavelength_km.compute().squeeze(),
        scenario.sources[0].wave.wavelength_km.sel(trial=[5, 1, 6]),
    )


def test_gnss_forward_has_no_eager_observation_index():
    """Large observation identity stays auxiliary and lazy, never an index."""
    import pandas as pd

    epoch = np.datetime64("2025-01-01")
    n = 1003
    obs = pd.DataFrame(
        {
            "x": np.linspace(0, 10, n),
            "y": np.ones(n),
            "t_seconds": np.zeros(n),
            "obs_id": np.arange(n) + 10,
        }
    )
    samples = sim.GNSSSamples(obs, pd.DataFrame(), None, 350)
    scenario = sim.Scenario((sim.Source(sim.CircularWave(300, 1800), None, 0.1),), epoch)
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        field = sim.AnalyticalTECForwardModel(
            scenario, [2, 6], sim.ChunkPolicy(obs=31)
        ).measure(samples)
    assert not tasks
    assert "obs" not in field.indexes
    assert isinstance(field.obs_id.data, da.Array)
    assert max(field.data.chunks[1]) <= 31


def test_noise_process_serialization():
    """Canonical blocks serialize through process workers unchanged."""
    noise = sim.noise_stream((2, 4101), 0.1, 11, dims=("trial", "obs"))
    np.testing.assert_array_equal(
        noise.compute(scheduler="threads"),
        noise.compute(scheduler="processes", num_workers=2),
    )


def test_forward_retains_explicit_lazy_identity_through_full_reordering():
    """Original observation ranks, not reordered local shape, determine noise."""
    import pandas as pd

    epoch = np.datetime64("2025-01-01")
    samples = sim.GNSSSamples(
        pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0],
                "y": [0.0] * 4,
                "t_seconds": [0.0] * 4,
                "obs_id": [17, 2, 51, 3],
            }
        ),
        pd.DataFrame(),
        None,
        350.0,
    )
    scenario = sim.Scenario((), epoch)
    field = sim.AnalyticalTECForwardModel(scenario, [7], sim.ChunkPolicy(obs=2)).measure(
        samples
    )
    assert isinstance(field.coords["_sample_position_obs"].data, da.Array)
    for positions in ([3, 2, 1, 0], [3, 0, 2], [1, 1, 0]):
        actual = sim.add_noise(field.isel(obs=positions), 0.1, 9).compute()
        expected = sim.add_noise(field, 0.1, 9).isel(obs=positions).compute()
        np.testing.assert_array_equal(actual, expected)


def test_grid_retained_positions_reordering_and_layout_rejection():
    """Track rectangular slices and reject transposed canonical sample axes."""
    epoch = np.datetime64("2025-01-01")
    samples = sim.GridSampler(
        epoch, epoch + np.timedelta64(60, "s"), 60, (0, 20), (0, 10), 10
    ).sample(epoch)
    scenario = sim.Scenario((), epoch)
    field = sim.AnalyticalTECForwardModel(scenario, [0]).measure(samples)
    positions = {"time": [1, 0], "y": [1, 0], "x": [2, 0]}
    np.testing.assert_array_equal(
        sim.add_noise(field.isel(positions).chunk({"x": 1}), 0.1, 9).compute(),
        sim.add_noise(field, 0.1, 9).isel(positions).compute(),
    )
    with pytest.raises(ValueError, match="canonical noise layout order"):
        sim.add_noise(field.transpose("trial", "y", "time", "x"), 0.1, 9)
    with pytest.raises(ValueError, match="original noise layout"):
        sim.add_noise(field, 0.1, 9, layout_shape=(2, 3, 3))
    product = sim.build_grid_dataset(samples, field, scenario)
    assert not any(name.startswith("_sample_position_") for name in product.coords)


def test_identified_fields_require_explicit_canonical_ranks():
    """Never derive observation identity from arbitrary IDs or a local row count."""
    field = xr.DataArray(
        da.zeros((1, 4)),
        dims=("trial", "obs"),
        coords={"trial": [0], "obs_id": ("obs", [3, 1, 7, 4])},
        attrs={"noise_layout_dims": ["obs"], "noise_layout_shape": [4]},
    )
    with pytest.raises(ValueError, match="canonical sample_positions"):
        sim.add_noise(field, 0.1, 9)


def test_noise_rejects_lazy_scalar_settings_without_executing():
    """Scales and trial labels are small eager configuration, not lazy payloads."""
    tasks = []
    with Callback(pretask=lambda *args: tasks.append(args)):
        with pytest.raises(ValueError, match="eager"):
            sim.noise_stream((1, 3), da.asarray(0.1), 9, dims=("trial", "obs"))
        with pytest.raises(ValueError, match="eager"):
            sim.noise_stream(
                (1, 3), 0.1, 9, dims=("trial", "obs"), trials=da.asarray([0])
            )
    assert not tasks


def test_noise_across_physical_block_boundaries():
    """Check logical tile seeds across execution blocks. No inputs or return value."""
    size = sim.NOISE_TILE_SIZE * 35 + 19
    noise = sim.noise_stream((1, size), 0.2, 71, dims=("trial", "obs"), trials=[4])
    assert len(noise.chunks[1]) == 3
    expected = np.concatenate(
        [
            np.random.default_rng(np.random.SeedSequence([71, 4, 1, 4, tile])).normal(
                0.0, 0.2, sim.NOISE_TILE_SIZE
            )
            for tile in range(36)
        ]
    )[:size]
    np.testing.assert_array_equal(noise.values[0], expected)
