"""Lazy image graph, concrete interpolation, and label-aware gap regressions."""

from types import SimpleNamespace
from uuid import uuid4

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback
from distributed import Client, Event, LocalCluster

from gnss_tid.image import ScipyRbfImageMaker
from gnss_tid.simulate import (
    GNSSSamples,
    Scenario,
    apply_gap_mask,
    build_gnss_dataset,
    grid_truth,
)
from gnss_tid.simulate.storage import write_batch

REF = np.datetime64("2025-01-01T00:00:00", "ns")
KERNEL_CALLS = []
SOURCE_CALLS = []


class MeanMaker:
    """Fixed-grid maker with separate concrete interpolation/density kernels."""

    shape = (2, 3)
    xp = np.arange(3, dtype=float)
    yp = np.arange(2, dtype=float)
    neighbor_radius = 7.0

    def image_only(self, x, y, tec):
        """Return mean-valued ``(y, x)`` NumPy image from concrete x/y/TEC inputs."""
        assert all(isinstance(a, np.ndarray) for a in (x, y, tec))
        return np.full(self.shape, np.mean(tec))

    def get_data_density(self, x, y, threshold):
        """Return ``(y, x)`` density DataArray for concrete x/y and radius inputs."""
        assert threshold == self.neighbor_radius
        return xr.DataArray(np.full(self.shape, len(x), dtype=float), dims=("y", "x"))


class RecordingMaker(MeanMaker):
    """Count concrete kernel calls without changing interpolation semantics."""

    def image_only(self, x, y, tec):
        """Record concrete x/y/TEC inputs and return the fixed mean image."""
        KERNEL_CALLS.append(("image", len(tec)))
        return super().image_only(x, y, tec)

    def get_data_density(self, x, y, threshold):
        """Record concrete x/y/radius inputs and return geometry-only density."""
        KERNEL_CALLS.append(("density", len(x)))
        return super().get_data_density(x, y, threshold)


class SynchronizingMaker(MeanMaker):
    """Require two independent window kernels to enter before either returns."""

    def __init__(self, namespace):
        """Store the unique serializable distributed-event namespace input."""
        self.namespace = namespace

    def image_only(self, x, y, tec):
        """Synchronize concrete x/y/TEC window kernels and return their image."""
        slot = int(x[0])
        Event(f"{self.namespace}-{slot}").set()
        if not Event(f"{self.namespace}-{1 - slot}").wait(timeout=20):
            raise RuntimeError(
                "independent image window never entered its execution slot"
            )
        return super().image_only(x, y, tec)


def record_source_block(block, *, label, block_info=None):
    """Record a concrete NumPy source block's label/location and return it intact."""
    SOURCE_CALLS.append((label, block_info[None]["chunk-location"]))
    return block


def image_inputs(slots=(0, 0, 2, 2), n_epochs=4, trial_chunk=2):
    """Return prepared metadata, lazy ``(trial, obs)`` field, and empty scenario.

    Args:
        slots: Authoritative ordered master-slot membership of observations.
        n_epochs: Number of eager master schedule entries.
        trial_chunk: Maximum trial block length for interpolation tasks.

    Returns:
        Tuple of prepared-like geometry, field with reordered trial labels,
        and zero-source scenario; coordinate arrays remain Dask-backed.
    """
    n = len(slots)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(slots, minlength=n_epochs))))
    samples = SimpleNamespace(
        x=da.arange(n, chunks=2, dtype=float),
        y=da.arange(n, chunks=2, dtype=float),
        schedule=REF + np.arange(n_epochs) * np.timedelta64(1, "m"),
        slot_offsets=offsets,
        partition_lengths=(n,),
        true_height_km=np.nan,
        chunks=SimpleNamespace(trial=trial_chunk),
    )
    field = xr.DataArray(
        da.arange(3 * n, chunks=2, dtype=float).reshape((3, n)),
        dims=("trial", "obs"),
        coords={"trial": [9, 2, 17]},
    )
    return samples, field, Scenario((), REF)


def test_images_build_without_tasks_and_share_density():
    """Verify graph construction runs no tasks and density runs once per window."""
    samples, field, scenario = image_inputs()
    KERNEL_CALLS.clear()
    tasks = []

    with Callback(pretask=lambda key, *_: tasks.append(key)):
        result = build_gnss_dataset(samples, field, scenario, RecordingMaker())
    assert not tasks and not KERNEL_CALLS
    assert result.image.chunks == ((2, 1), (1, 1, 1, 1), (2,), (3,))
    assert result.image.dtype == np.float32
    result = result.compute(scheduler="threads")
    assert sum(kind == "density" for kind, _ in KERNEL_CALLS) == 2
    assert sum(kind == "image" for kind, _ in KERNEL_CALLS) == 6
    np.testing.assert_allclose(result.image[:, 0, 0, 0], [0.5, 4.5, 8.5])
    np.testing.assert_allclose(result.image[:, 2, 0, 0], [2.5, 6.5, 10.5])
    assert result.image.isel(time=[1, 3]).isnull().all()
    assert (result.density.isel(time=[1, 3]) == 0).all()
    assert result.attrs["geometry"] == "cartesian"
    assert "reconstruction_height_km" not in result.image.attrs


def test_observation_density_including_edges_and_gaps(tmp_path):
    """Check unfiltered neighborhood counts on a zero-source control.

    Args:
        tmp_path: Temporary directory for one synthetic image store.

    Returns:
        None. Checks the count, measurement density and detector support
        separately at boundaries, in overlapping windows and in a gap.
    """
    samples, field, control = image_inputs(slots=(0, 0, 1, 1), n_epochs=4)
    maker = ScipyRbfImageMaker(
        hres=1, hp_freq=None, neighbor_radius=2, kernel="linear", degree=0
    )
    maker.initialize_from_cartesian_bounds((0, 8), (0, 8))
    images = build_gnss_dataset(samples, field, control, maker, window=2, step=1)
    path = tmp_path / "images.zarr"
    write_batch(images, path, first=True)
    with xr.open_zarr(path) as saved:
        truth = grid_truth(saved).compute()
    assert "source" not in truth.dims and "snr_db" not in truth
    np.testing.assert_array_equal(truth.clean_dtec, 0)
    assert truth.measurement_count.dtype == np.int32
    assert truth.measurement_count.attrs["radius_km"] == 2
    np.testing.assert_array_equal(truth.measurement_count.isel(time=2), 0)
    # Observations are at (i, i). A point exactly two km away is excluded.
    counts = truth.measurement_count.sel(trial=9)
    np.testing.assert_array_equal(counts.sel(x=0, y=0), [2, 0, 0])
    np.testing.assert_array_equal(counts.sel(x=2, y=0), [1, 0, 0])
    np.testing.assert_array_equal(counts.sel(x=2, y=2), [3, 2, 0])
    np.testing.assert_allclose(
        truth.measurement_density, truth.measurement_count / (4 * np.pi)
    )
    assert truth.density.isel(time=0, x=0, y=0).isnull().all()


def test_overlapping_windows_share_field_and_geometry_sources():
    """Verify one joint image/density computation reuses overlapping source blocks."""
    samples, field, scenario = image_inputs((0, 0, 1, 1, 2, 2), n_epochs=3)
    samples.x = samples.x.map_blocks(
        record_source_block, label="x", dtype=float, meta=np.empty(0)
    )
    samples.y = samples.y.map_blocks(
        record_source_block, label="y", dtype=float, meta=np.empty(0)
    )
    field = field.copy(
        data=field.data.rechunk((1, 2)).map_blocks(
            record_source_block, label="field", dtype=float, meta=np.empty((0, 0))
        )
    )
    SOURCE_CALLS.clear()
    graph = build_gnss_dataset(samples, field, scenario, MeanMaker(), window=2)
    assert not SOURCE_CALLS
    graph.compute(scheduler="synchronous")
    assert len(SOURCE_CALLS) == len(set(SOURCE_CALLS)) == 15
    assert sum(label == "field" for label, _ in SOURCE_CALLS) == 9


@pytest.mark.parametrize("window,step", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("hp_freq", [None, 0.05])
@pytest.mark.parametrize("nan_tec", [False, True])
def test_rbf_images_match_eager_complete_frames(window, step, hp_freq, nan_tec):
    """Compare lazy complete-window RBF/filter/density outputs to eager makers.

    Args:
        window, step: Master-slot window settings, including overlap.
        hp_freq: Optional spatial Butterworth cutoff.
        nan_tec: Whether each window has a nonfinite TEC observation to filter.
    """
    slots = np.repeat(np.arange(3), 5)
    samples, field, scenario = image_inputs(slots, n_epochs=3)
    if nan_tec:
        field = field.where(xr.DataArray(np.arange(len(slots)) % 5 != 0, dims="obs"))
    rng = np.random.default_rng(42)
    x, y = rng.uniform(-5, 5, (2, len(slots)))
    samples.x, samples.y = da.from_array(x, chunks=3), da.from_array(y, chunks=3)
    samples.true_height_km = 350.0
    maker = ScipyRbfImageMaker(
        hres=1, hp_freq=hp_freq, neighbor_radius=4, kernel="linear", degree=0
    )
    maker.initialize_from_cartesian_bounds((-5, 5), (-5, 5))
    result = build_gnss_dataset(
        samples, field, scenario, maker, window=window, step=step
    ).compute()
    concrete = field.compute().data
    for i, start in enumerate(range(0, 4 - window, step)):
        rows = (slots >= start) & (slots < start + window)
        for trial in range(3):
            expected = maker(x[rows], y[rows], concrete[trial, rows])
            np.testing.assert_allclose(
                result.image[trial, i], expected.image, rtol=1e-6, atol=1e-6
            )
            np.testing.assert_allclose(
                result.density[trial, i], expected.density, equal_nan=True
            )
    assert result.image.attrs["reconstruction_height_km"] == 350


def test_eager_adapter_uses_authoritative_jittered_membership():
    """Verify eager interleaved rows use stored slots instead of jittered times."""
    samples, field, scenario = image_inputs(slots=(0, 0, 1, 1), n_epochs=2)
    obs = pd.DataFrame(
        {
            "x": [0, 1, 2, 3],
            "y": [0, 1, 2, 3],
            "master_slot": [1, 0, 1, 0],
            "time": samples.schedule[[1, 0, 1, 0]] + np.timedelta64(10, "s"),
        }
    )
    eager = GNSSSamples(obs, pd.DataFrame(), None, 350)
    result = build_gnss_dataset(
        eager, field, scenario, MeanMaker(), schedule=samples.schedule
    ).compute()
    np.testing.assert_allclose(result.image[:, 0, 0, 0], [2, 6, 10])
    np.testing.assert_allclose(result.image[:, 1, 0, 0], [1, 5, 9])


@pytest.mark.parametrize(
    "slots,n_epochs,window,step", [((), 3, 1, 1), ((0,), 1, 2, 1), ((1,), 3, 1, 2)]
)
def test_unsupported_windows_rejected_from_counts(slots, n_epochs, window, step):
    """Reject empty/no-complete/no-supported windows without executing payloads.

    Args:
        slots, n_epochs, window, step: Geometry and window metadata for invalid runs.
    """
    if not slots:
        samples, field, scenario = image_inputs((0,), n_epochs)
        samples.x = samples.y = da.zeros(0, chunks=1)
        samples.slot_offsets[:] = 0
        samples.partition_lengths = (0,)
        field = field.isel(obs=slice(0, 0))
    else:
        samples, field, scenario = image_inputs(slots, n_epochs)
    with pytest.raises(RuntimeError, match="no valid windows"):
        build_gnss_dataset(
            samples, field, scenario, MeanMaker(), window=window, step=step
        )


def test_nonempty_nan_tec_fails_at_execution_with_context():
    """Verify NaN TEC is not empty geometry and interpolation errors are contextual."""
    samples, field, scenario = image_inputs()

    class FailingMaker(MeanMaker):
        """Reject all-NaN concrete inputs to expose execution-time failures."""

        def image_only(self, x, y, tec):
            """Raise on concrete NaN TEC rather than treating x/y geometry as empty."""
            assert np.isnan(tec).all()
            raise ValueError("singular interpolation")

    graph = build_gnss_dataset(samples, field * np.nan, scenario, FailingMaker())
    with pytest.raises(RuntimeError, match=r"window .*trial .*singular interpolation"):
        graph.compute(scheduler="synchronous")


def test_genuine_rbf_failure_is_lazy_and_contextual():
    """Propagate a singular SciPy fit at execution with window and trial labels."""
    samples, field, scenario = image_inputs((0, 0, 0), n_epochs=1)
    samples.x = samples.y = da.zeros(3, chunks=1)
    maker = ScipyRbfImageMaker(hres=1, hp_freq=None, kernel="linear", degree=0)
    maker.initialize_from_cartesian_bounds((-5, 5), (-5, 5))
    result = build_gnss_dataset(samples, field, scenario, maker)
    with pytest.raises(RuntimeError, match=r"window .*trial .*Singular matrix"):
        result.compute(scheduler="synchronous")


def test_missing_grid_metadata_rejected_without_probe():
    """Require fixed shape/xp/yp metadata instead of executing a sample maker."""
    samples, field, scenario = image_inputs()
    with pytest.raises(ValueError, match="shape, xp, and yp"):
        build_gnss_dataset(
            samples, field, scenario, lambda *_: pytest.fail("probed maker")
        )


def test_independent_windows_execute_concurrently_on_threaded_client():
    """Prove two image windows enter worker kernels together without speed ratios."""
    samples, field, scenario = image_inputs((0, 1), n_epochs=2, trial_chunk=1)
    field = field.isel(trial=slice(0, 1))
    namespace = f"image-concurrency-{uuid4()}"
    with (
        LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
            memory_limit=0,
        ) as cluster,
        Client(cluster) as client,
    ):
        result = build_gnss_dataset(
            samples, field, scenario, SynchronizingMaker(namespace)
        )
        concrete = client.compute(result).result(timeout=60)
        assert Event(f"{namespace}-0").is_set()
        assert Event(f"{namespace}-1").is_set()
    np.testing.assert_array_equal(concrete.image[0, :, 0, 0], [0, 1])


def test_image_graph_serializes_to_process_client():
    """Execute fixed-metadata maker and window/trial kernels in a worker process."""
    samples, field, scenario = image_inputs((0, 1), n_epochs=2)
    expected = build_gnss_dataset(samples, field, scenario, MeanMaker()).compute(
        scheduler="synchronous"
    )
    with (
        LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            memory_limit=0,
        ) as cluster,
        Client(cluster) as client,
    ):
        result = client.compute(
            build_gnss_dataset(samples, field, scenario, MeanMaker())
        ).result(timeout=90)
    xr.testing.assert_identical(result, expected)


def test_gap_mask_lazy_union_label_alignment_and_attributes():
    """Verify exact historical union, chunk-crossing gaps, labels and complex dtype."""
    times = REF + np.arange(12) * np.timedelta64(1, "m")
    coords = {"trial": [9, 2], "time": times, "y": [0, 1], "x": [0, 1]}
    density = np.ones((2, 12, 2, 2))
    density[0, 4] = 0
    density[1, 7] = 0
    data = xr.Dataset(
        {
            "image": (("trial", "time", "y", "x"), np.ones_like(density)),
            "density": (("trial", "time", "y", "x"), density),
        },
        coords=coords,
    ).chunk({"trial": 1, "time": 4})
    data = data.assign_coords(truth=("trial", [300, 400]))
    params = xr.Dataset(
        {
            "period": (("trial", "time"), np.ones((2, 12), dtype=np.float32)),
            "phase_velocity": (
                ("trial", "time"),
                np.full((2, 12), 2 + 3j, dtype=np.complex64),
            ),
            "untouched": ("trial", [42, 43]),
        },
        coords={"trial": [2, 9], "time": times[::-1]},
        attrs={"origin": "estimator"},
    ).chunk({"time": 3})
    params.period.attrs["units"] = "s"
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        result = apply_gap_mask(params, data, smooth_win=3)
    assert not tasks
    assert "truth" not in result.coords
    assert result.attrs == params.attrs
    assert result.period.attrs == params.period.attrs
    assert result.period.dtype == np.float32
    assert result.phase_velocity.dtype == np.complex64
    xr.testing.assert_identical(result.untouched, params.untouched)
    result = result.compute()
    missing = xr.DataArray(
        (density <= 0).all(axis=(2, 3)),
        dims=("trial", "time"),
        coords={"trial": [9, 2], "time": times},
    )
    expected = (missing | missing.shift(time=1, fill_value=False)) | (
        missing.rolling(time=3, center=True, min_periods=1).max() > 0
    )
    expected = expected.sel(trial=params.trial, time=params.time)
    xr.testing.assert_equal(result.period.isnull(), expected.rename("period"))
    np.testing.assert_array_equal(result.phase_velocity.isnull(), expected)


def test_gap_mask_handles_nan_borders_and_raw_counts():
    """Use a tiny grid to verify zero support, NaN borders and nonfinite frames.

    Takes no inputs and returns None. Checks how raw counts retain a valid
    frame even when the smoothing window is larger than the entire grid.
    """
    coords = {"trial": [0], "time": np.arange(5), "y": [0], "x": [0, 1]}
    dims = ("trial", "time", "y", "x")
    density = np.full((1, 5, 1, 2), np.nan)
    density[0, :, 0, 0] = [0, 1, 1, 1, 1]
    image = np.zeros_like(density)
    image[:, -1] = np.inf
    data = xr.Dataset({"density": (dims, density), "image": (dims, image)}, coords=coords)
    params = xr.Dataset(
        {"period": (("trial", "time"), np.ones((1, 5)))},
        coords={"trial": [0], "time": coords["time"]},
    )
    masked = apply_gap_mask(params, data, smooth_win=1)
    np.testing.assert_array_equal(
        masked.period.isnull(), [[True, True, False, False, True]]
    )
    data["measurement_count"] = xr.ones_like(data.density)
    data["density"] = xr.full_like(data.density, np.nan)
    masked = apply_gap_mask(params, data, smooth_win=1)
    np.testing.assert_array_equal(
        masked.period.isnull(), [[False, False, False, False, True]]
    )


@pytest.mark.parametrize("bad_dimension", ["trial", "time"])
def test_gap_mask_rejects_missing_labels(bad_dimension):
    """Reject estimator labels absent from images, for the supplied bad dimension."""
    coords = {"trial": [0], "time": [REF], "y": [0], "x": [0]}
    data = xr.Dataset(
        {
            name: (("trial", "time", "y", "x"), np.ones((1, 1, 1, 1)))
            for name in ("image", "density")
        },
        coords=coords,
    )
    params = xr.Dataset(
        {"period": (("trial", "time"), [[1.0]])},
        coords={
            "trial": [1 if bad_dimension == "trial" else 0],
            "time": [REF + np.timedelta64(1 if bad_dimension == "time" else 0, "m")],
        },
    )
    with pytest.raises(ValueError, match=f"{bad_dimension} labels"):
        apply_gap_mask(params, data)
