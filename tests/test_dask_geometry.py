"""Partitioned geometry contracts, preparation boundary, and epoch RNG tests."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
from dask.callbacks import Callback
from distributed import Client, Event, Queue

from gnss_tid import simulate
from gnss_tid.coords import Local2D
from gnss_tid.simulate import (
    ChunkPolicy,
    GridSampler,
    OrbitGNSSSampler,
    RandomSpatialSampler,
    RealGNSSSampler,
    assign_master_slots,
    prepare_geometry,
)

REF = np.datetime64("2025-01-01T00:00:00", "ns")


def random_sampler(**overrides):
    """Return a small nonuniform Cartesian sampler with multiple master slots."""
    options = {
        "mean_density": 0.02,
        "correlation_length_km": 8,
        "contrast": 1.2,
        "seed": 47,
        "xlim": (-10, 10),
        "ylim": (-10, 10),
        "start_time": REF,
        "end_time": REF + np.timedelta64(180, "s"),
        "cadence_s": 60,
    }
    options.update(overrides)
    return RandomSpatialSampler(**options)


def real_tables():
    """Return shuffled stable-ID observations with jitter and a missing slot."""
    slots = np.array([3, 0, 1, 0, 3, 1])
    jitter = np.array([10, -10, 10, 10, -10, -10])
    obs = pd.DataFrame(
        {
            "obs_id": [90, 14, 33, 12, 88, 31],
            "time": REF + (slots * 60 + jitter).astype("timedelta64[s]"),
            "rx": ["a"] * 6,
            "sv": ["G1", "G1", "G1", "G1", "G2", "G2"],
            "az": np.arange(6, dtype=float),
            "el": np.full(6, 70.0),
            "tec": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0],
        }
    )
    rx = pd.DataFrame({"rx": ["a"], "lat": [40.0], "lon": [-105.0], "alt": [1.6]})
    return obs, rx


def real_sampler(obs=None, rx=None, **options):
    """Return a real sampler accepting pandas or explicitly identified Dask rows."""
    default_obs, default_rx = real_tables()
    return RealGNSSSampler(
        default_obs if obs is None else obs,
        default_rx if rx is None else rx,
        Local2D.from_geodetic(40.0, -105.0, 350.0),
        350.0,
        REF,
        REF + np.timedelta64(180, "s"),
        60.0,
        timestamp_tolerance_s=15.0,
        **options,
    )


@pytest.mark.parametrize("name", list(vars(ChunkPolicy())))
@pytest.mark.parametrize("value", [0, -1, 1.5, True, np.inf])
def test_policy_rejects_invalid_sizes(name, value):
    """Every policy axis requires a finite positive non-boolean integer."""
    with pytest.raises(ValueError, match=name):
        ChunkPolicy(**{name: value})


def test_all_sampler_graphs_are_lazy_and_grid_axes_chunked():
    """Constructing all sampler graphs executes no Dask geometry task."""
    executions = []
    policy = ChunkPolicy(time=2, y=2, x=3, geometry_epochs=1, obs=3)
    with Callback(pretask=lambda *args: executions.append(args)):
        grid = GridSampler(
            REF, REF + np.timedelta64(180, "s"), 60.0, (-5.0, 5.0), (-5.0, 5.0), 1.0
        ).sample_chunked(REF, policy)
        random = random_sampler().sample_chunked(REF, chunks=policy)
        real = real_sampler().sample_chunked(REF, policy)
        orbit = OrbitGNSSSampler(
            n_rx=2,
            n_sat=8,
            seed=42,
            start_time=REF,
            end_time=REF + np.timedelta64(180, "s"),
            el_min=-90,
        ).sample_chunked(REF, real.proj, policy)
    assert not executions
    assert grid.t_seconds.data.chunks == ((2, 2),)
    assert max(grid.x.data.chunks[0]) == 3
    assert max(grid.y.data.chunks[0]) == 2
    for geometry in (random, real, orbit):
        assert isinstance(geometry.obs, dd.DataFrame)
        assert len(geometry.schedule) == 4


def test_real_preparation_orders_interleaved_slots_and_keeps_actual_time():
    """Nearest-slot authority survives global ordering, jitter and empty slots."""
    sampler = real_sampler()
    eager = sampler.sample(REF).obs.sort_values(["master_slot", "obs_id"])
    prepared = prepare_geometry(
        sampler.sample_chunked(REF, ChunkPolicy(obs=2, geometry_epochs=1))
    )
    try:
        frame = prepared.obs.compute().reset_index(drop=True)
        assert prepared.partition_lengths == (2, 2, 0, 2)
        np.testing.assert_array_equal(prepared.slot_offsets, [0, 2, 4, 4, 6])
        np.testing.assert_array_equal(frame.obs_id, [12, 14, 31, 33, 88, 90])
        np.testing.assert_array_equal(frame.t_seconds, [10, -10, 50, 70, 170, 190])
        np.testing.assert_allclose(frame[["x", "y"]], eager[["x", "y"]])
        for name, array in prepared.arrays.items():
            assert isinstance(array, da.Array)
            np.testing.assert_array_equal(array.compute(), frame[name])
    finally:
        prepared.release()
    assert prepared.obs is None


def test_real_dask_shuffle_and_repartition_preserve_identity():
    """Canonical arrays are invariant to partition/input order when IDs survive."""
    obs, _ = real_tables()
    outputs = []
    for seed, nparts in [(0, 2), (1, 5)]:
        source = dd.from_pandas(
            obs.sample(frac=1, random_state=seed), npartitions=nparts, sort=False
        )
        prepared = prepare_geometry(
            real_sampler(source).sample_chunked(REF, ChunkPolicy(geometry_epochs=2))
        )
        try:
            outputs.append(prepared.obs.compute().reset_index(drop=True))
        finally:
            prepared.release()
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


def test_real_identity_contract_and_duplicate_tuples():
    """Source row IDs, not duplicate time/rx/sv tuples or indexes, identify rows."""
    obs, _ = real_tables()
    obs.iloc[1, obs.columns.get_loc("time")] = obs.iloc[3].time
    obs.index = [7] * len(obs)
    source = dd.from_pandas(obs, npartitions=3, sort=False)
    prepared = prepare_geometry(real_sampler(source).sample_chunked(REF))
    try:
        assert sum(prepared.partition_lengths) == len(obs)
        assert prepared.obs.obs_id.nunique().compute() == len(obs)
    finally:
        prepared.release()
    with pytest.raises(ValueError, match="explicit stable"):
        real_sampler(source.drop(columns="obs_id"))
    for bad_ids in ([1, 1, 2, 3, 4, 5], [1, 2, None, 3, 4, 5]):
        bad = dd.from_pandas(obs.assign(obs_id=bad_ids), npartitions=2, sort=False)
        with pytest.raises(ValueError, match="globally unique"):
            prepare_geometry(real_sampler(bad).sample_chunked(REF))


def test_missing_ids_assigned_before_filter_and_global_lookup_validation():
    """Pandas missing IDs are source ordinals, and even unused lookup conflicts fail."""
    obs, rx = real_tables()
    sampler = real_sampler(obs.drop(columns="obs_id"))
    np.testing.assert_array_equal(sampler.obs.obs_id, np.arange(len(obs)))
    bad_rx = pd.concat(
        [
            rx,
            pd.DataFrame(
                {
                    "rx": ["unused", "unused"],
                    "lat": [40.0, 41.0],
                    "lon": [-105.0, -105.0],
                    "alt": [0.0, 0.0],
                }
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="conflicting"):
        real_sampler(obs, bad_rx).sample_chunked(REF)


def test_real_unmatched_accounting_and_observed_availability():
    """Preparation counts unmatched source timestamps before availability filtering."""
    obs, _ = real_tables()
    extra = obs.iloc[[0]].assign(obs_id=999, time=REF + np.timedelta64(900, "s"))
    obs = pd.concat([obs, extra], ignore_index=True)
    prepared = prepare_geometry(
        real_sampler(obs, availability="observed", tec_column="tec").sample_chunked(REF)
    )
    try:
        assert prepared.unmatched_rows == 1
        assert sum(prepared.partition_lengths) == 5
        assert 33 not in prepared.obs.obs_id.compute().to_list()
    finally:
        prepared.release()


def test_single_epoch_jitter_and_invalid_tolerance():
    """Single-slot nearest membership handles either jitter sign and rejects invalid tolerance."""
    slots, matched = assign_master_slots(
        REF + np.array([-10, 10, 16]).astype("timedelta64[s]"),
        np.array([REF]),
        15.0,
    )
    np.testing.assert_array_equal(slots, [0, 0, -1])
    np.testing.assert_array_equal(matched, [True, True, False])
    for tolerance in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            assign_master_slots(np.array([REF]), np.array([REF]), tolerance)


def test_epoch_rng_invariant_to_grouping_reference_and_schedule_extent():
    """Absolute epoch keys pin evolving density and point positions."""
    frames = []
    for group, obs_chunk in [(1, 3), (3, 7), (8, 65536)]:
        prepared = prepare_geometry(
            random_sampler().sample_chunked(
                REF, chunks=ChunkPolicy(geometry_epochs=group, obs=obs_chunk)
            )
        )
        try:
            frames.append(prepared.obs.compute().reset_index(drop=True))
        finally:
            prepared.release()
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], frame)
    changed_reference = random_sampler().sample(REF + np.timedelta64(17, "s")).obs
    pd.testing.assert_frame_equal(
        frames[0].drop(columns="t_seconds"), changed_reference.drop(columns="t_seconds")
    )
    extended = random_sampler(start_time=REF - np.timedelta64(60, "s")).sample(REF).obs
    overlap = extended.loc[extended.time >= pd.Timestamp(REF)]
    np.testing.assert_array_equal(frames[0][["x", "y"]], overlap[["x", "y"]])
    # Version-2 fixture: evolving density and absolute UTC keys pin point draws.
    np.testing.assert_array_equal(
        frames[0][["x", "y"]].iloc[0], [-7.769371886927503, -9.6971863306573]
    )


def test_empty_epochs_and_all_empty_are_explicit():
    """Sampling keeps typed empty epoch partitions; preparation rejects all-empty."""
    chunked = random_sampler(mean_density=1e-30).sample_chunked(
        REF, chunks=ChunkPolicy(geometry_epochs=1)
    )
    assert len(chunked.obs.to_delayed()) == 4
    assert all(len(part) == 0 for part in dask.compute(*chunked.obs.to_delayed()))
    with pytest.raises(ValueError, match="no observations"):
        prepare_geometry(chunked)


def test_density_is_grouped_and_prepared_consumers_do_not_resample():
    """Bounded density tasks serve epoch groups; prepared arrays reuse rows."""
    executed = []
    chunked = random_sampler().sample_chunked(
        REF, chunks=ChunkPolicy(geometry_epochs=1, obs=3)
    )
    with Callback(pretask=lambda key, *_: executed.append(str(key))):
        prepared = prepare_geometry(chunked)
    try:
        assert sum("_density_cells" in key for key in executed) == 4
        assert sum("_random_spatial_group" in key for key in executed) == 4
        executed.clear()
        with Callback(pretask=lambda key, *_: executed.append(str(key))):
            dask.compute(*prepared.arrays.values())
        assert not any(
            "_density_cells" in key or "_random_spatial_group" in key for key in executed
        )
    finally:
        prepared.release()


def test_density_tasks_evaluate_absolute_epoch_times(monkeypatch):
    """Verify density kernels receive actual epochs, not scenario-relative time.

    Args:
        monkeypatch: Pytest fixture replacing the concrete density evaluator.

    Returns:
        None. Checks each scheduled epoch is evaluated once in bounded groups.
    """
    evaluated = []
    original = RandomSpatialSampler._density_cells

    def observe_density(sampler, times):
        """Record Unix-second inputs and return the original NumPy density tuple."""
        evaluated.append(times.ravel())
        return original(sampler, times)

    monkeypatch.setattr(RandomSpatialSampler, "_density_cells", observe_density)
    chunked = random_sampler().sample_chunked(
        REF + np.timedelta64(17, "s"), chunks=ChunkPolicy(geometry_epochs=3)
    )
    chunked.obs.compute(scheduler="synchronous")
    assert sorted(map(len, evaluated)) == [1, 3]
    np.testing.assert_array_equal(
        np.sort(np.concatenate(evaluated)),
        chunked.epochs.astype("datetime64[ns]").astype(np.int64) / 1e9,
    )


def test_diagnostics_are_explicit_after_preparation(tmp_path):
    """Lazy orbit sampling never writes CSVs; only the explicit sink does."""
    sampler = OrbitGNSSSampler(n_rx=2, n_sat=8, seed=42, el_min=-90)
    sampler.set_diagnostic_path(str(tmp_path / "legacy"))
    chunked = sampler.sample_chunked(REF, Local2D.from_geodetic(40.0, -105.0, 350.0))
    assert not list(tmp_path.iterdir())
    prepared = prepare_geometry(chunked)
    try:
        assert not list(tmp_path.iterdir())
        prepared.export_diagnostics(str(tmp_path / "explicit"))
        observations = pd.read_csv(tmp_path / "explicit_observations.csv")
        receivers = pd.read_csv(tmp_path / "explicit_receivers.csv")
        assert len(observations) == sum(prepared.partition_lengths)
        assert len(receivers) == 2
    finally:
        prepared.release()


def test_string_source_ids_remain_unchanged():
    """Real source identities need not be integer canonical positions."""
    obs, _ = real_tables()
    obs["obs_id"] = [f"source-{value}" for value in obs.obs_id]
    source = dd.from_pandas(obs, npartitions=3, sort=False)
    prepared = prepare_geometry(real_sampler(source).sample_chunked(REF))
    try:
        assert set(prepared.obs_id.compute()) == set(obs.obs_id)
        assert prepared.obs_id.dtype.kind == "O"
    finally:
        prepared.release()


def test_orbit_multi_epoch_receiver_satellite_parity():
    """Grouped orbit tasks retain numerical science and numeric pair ordering."""
    proj = Local2D.from_geodetic(40.0, -105.0, 350.0)
    sampler = OrbitGNSSSampler(
        n_rx=3,
        n_sat=12,
        seed=42,
        el_min=-90,
        start_time=REF,
        end_time=REF + np.timedelta64(180, "s"),
    )
    eager = sampler.sample(REF, proj).obs
    prepared = prepare_geometry(
        sampler.sample_chunked(REF, proj, ChunkPolicy(geometry_epochs=3, obs=11))
    )
    try:
        frame = prepared.obs.compute().reset_index(drop=True)
        pd.testing.assert_frame_equal(frame, eager)
        for _, group in frame.groupby("master_slot"):
            pairs = list(zip(group.rx_ordinal, group.sv_ordinal, strict=True))
            assert pairs == sorted(pairs)
    finally:
        prepared.release()


@pytest.mark.parametrize("processes", [False, True])
@pytest.mark.parametrize("kind", ["random", "real", "orbit"])
def test_geometry_distributed_serialization_and_release(processes, kind):
    """Prepared geometry works with caller-owned threaded and process clients."""
    if kind == "random":
        sampler = random_sampler()
        chunked = sampler.sample_chunked(REF)
        expected = sampler.sample(REF).obs
    elif kind == "real":
        sampler = real_sampler()
        chunked = sampler.sample_chunked(REF)
        expected = sampler.sample(REF).obs.sort_values(
            ["master_slot", "obs_id"], ignore_index=True
        )
    else:
        sampler = OrbitGNSSSampler(n_rx=2, n_sat=8, el_min=-90, seed=42)
        proj = Local2D.from_geodetic(40.0, -105.0, 350.0)
        chunked = sampler.sample_chunked(REF, proj)
        expected = sampler.sample(REF, proj).obs
    with Client(
        n_workers=1, threads_per_worker=2, processes=processes, dashboard_address=None
    ) as client:
        prepared = prepare_geometry(chunked, client)
        actual = prepared.obs.compute().reset_index(drop=True)
        # Dask joins can use object strings where pandas uses StringDtype.
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        for name in ("x", "y", "t_seconds", "master_slot", "obs_id"):
            assert actual[name].dtype == expected[name].dtype
        prepared.release()
        assert client.submit(sum, [1, 2]).result() == 3


def test_independent_geometry_groups_overlap(monkeypatch):
    """Two epoch tasks reach a worker-side gate before either is released."""
    original = simulate.sampling._random_spatial_group
    queue_name, event_name = f"geometry-{uuid4()}", f"geometry-{uuid4()}"

    def gated(*args):
        """Report this epoch group before waiting for the shared test gate."""
        Queue(queue_name).put(args[2])
        if not Event(event_name).wait(timeout=20):
            raise RuntimeError("independent geometry groups did not overlap")
        return original(*args)

    monkeypatch.setattr(simulate.sampling, "_random_spatial_group", gated)
    with Client(
        n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None
    ) as client:
        queue, event = Queue(queue_name, client=client), Event(event_name, client=client)
        chunked = random_sampler().sample_chunked(
            REF, chunks=ChunkPolicy(geometry_epochs=1)
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(prepare_geometry, chunked, client)
            try:
                started = [queue.get(timeout=20), queue.get(timeout=20)]
                assert len(set(started)) == 2
            finally:
                event.set()
            prepared = result.result(timeout=30)
            prepared.release()
        queue.close()


def test_uniform_density_skips_random_features(monkeypatch):
    """Verify uniform sampling omits the Fourier field.

    Args:
        monkeypatch: Fixture replacing the random field evaluator with a failure.

    Returns:
        None. Checks density across all epochs and the original cell grid.
    """

    def unexpected_field(*args, **kwargs):
        """Reject any field arguments. Raises AssertionError without returning."""
        raise AssertionError("uniform density does not need random features")

    monkeypatch.setattr(simulate.sampling, "_smooth_random_field", unexpected_field)
    sampler = random_sampler(contrast=0)
    density, x, y = sampler._density_cells(np.arange(4)[:, None, None])
    assert density.shape == (4, len(y) - 1, len(x) - 1)
    np.testing.assert_array_equal(density, sampler.mean_density)


def test_ordered_point_partitions_match_sorted_reference():
    """Compare ordered and shuffled preparation. Takes no inputs and returns None."""
    from dataclasses import replace

    raw = random_sampler(mean_density=0.15).sample_chunked(
        REF, chunks=ChunkPolicy(geometry_epochs=1)
    )
    assert raw.ordered
    direct = prepare_geometry(raw)
    reference = prepare_geometry(replace(raw, ordered=False))
    try:
        np.testing.assert_array_equal(direct.slot_offsets, reference.slot_offsets)
        for key, value in direct.arrays.items():
            np.testing.assert_array_equal(
                value.compute(), reference.arrays[key].compute()
            )
        np.testing.assert_array_equal(
            direct.obs.obs_id.compute(), direct.obs_id.compute()
        )
    finally:
        direct.release()
        reference.release()


def test_decimal_grid_bounds_and_schedule():
    """Exercise fractional raw slots and grid steps that do not divide the extent.

    Returns:
        None. Checks the inclusive schedule and positions strictly within bounds.
    """
    start = np.datetime64("2025-01-01T00:00:00.000000001")
    end = start + np.timedelta64(300, "ms")
    grid = GridSampler(start, end, 0.1, (0, 0.3), (0, 0.25), 0.1).sample(start)
    np.testing.assert_allclose(grid.x, [0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(grid.y, [0, 0.1, 0.2])
    np.testing.assert_allclose(grid.t_seconds, [0, 0.1, 0.2, 0.3])
    np.testing.assert_array_equal(
        grid.time, start + np.arange(4) * np.timedelta64(100, "ms")
    )


def test_incomplete_orbit_schedules_are_rejected():
    """Guard against silently replacing an incomplete schedule with one frame.

    Returns:
        None. Verifies that orbit samplers require both endpoints or neither.
    """
    with pytest.raises(ValueError, match="start_time and end_time"):
        OrbitGNSSSampler(start_time=REF)
    with pytest.raises(ValueError, match="start_time and end_time"):
        OrbitGNSSSampler(end_time=REF)
