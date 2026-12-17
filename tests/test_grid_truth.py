"""Physical truth on image coordinates, including overlap and controls."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from gnss_tid import simulate as sim
from gnss_tid.simulate.storage import write_batch

REF = np.datetime64("2025-01-01T00:00:00")


def test_truth_replays_mixed_sources_after_append(tmp_path):
    """Compare grid truth with the noiseless forward model.

    Args:
        tmp_path: Temporary directory for sequential Zarr writes.

    Returns:
        None. Checks labeled trial and source selection, time offsets,
        signed amplitudes, envelopes and local carrier properties.
    """
    samples = sim.GridSampler(
        REF + np.timedelta64(60, "s"),
        REF + np.timedelta64(120, "s"),
        60,
        (-10, 10),
        (-10, 10),
        10,
    ).sample_chunked(REF)
    widths = xr.DataArray([70.0, 80.0], dims="trial", coords={"trial": [2, 9]})
    scene = sim.Scenario(
        (
            sim.Source(
                sim.PlanarWave(200, 1200, direction_rad=0, phase_rad=0.2),
                sim.GaussianEnvelope(widths, 50, speed_ratio=1, spreading_time_s=60),
                -0.4,
            ),
            sim.Source(sim.CircularWave(350, 1800), None, 0.25),
            sim.Source(
                sim.PlanarWave(2 * widths, 900, 1.3, center_km=(1, -2)),
                sim.RandomFieldEnvelope(100, 240, 0.25, "propagating", seed=2**63 + 21),
                0.15,
            ),
        ),
        REF,
    )
    expected = sim.AnalyticalTECForwardModel(scene, [2, 9]).measure(samples).compute()
    path = tmp_path / "images.zarr"
    images = sim.build_grid_dataset(samples, sim.add_noise(expected, 0.1, 31), scene)
    for i in range(2):
        write_batch(images.isel(trial=[i]), path, first=i == 0)
    with xr.open_zarr(path) as saved:
        assert saved.random_field_seed[0, 2].compute().item() == 2**63 + 21
        assert saved.lam.dims == saved.tau.dims == saved.dir.dims == ("trial", "source")
        np.testing.assert_allclose(saved.lam, saved.wavelength_km)
        np.testing.assert_allclose(saved.tau, saved.period_s / 60)
        assert np.isnan(saved.dir.sel(source=1)).all().compute().item()
        selected = saved.sel(trial=[9, 2])
        truth = sim.grid_truth(selected)
        assert isinstance(truth.envelope.data, da.Array)
        assert truth.envelope.dims == ("trial", "source", "time", "y", "x")
        assert truth.clean_dtec.dims == ("trial", "time", "y", "x")
        truth = truth.compute()
        one = sim.grid_truth(selected.sel(source=[1], x=[0], y=[10])).compute()

    np.testing.assert_array_equal(truth.trial, [9, 2])
    np.testing.assert_allclose(truth.clean_dtec, expected.sel(trial=[9, 2]), atol=1e-12)
    np.testing.assert_allclose(truth.wavelength_km.sel(trial=9, source=2), 160)
    np.testing.assert_allclose(truth.period_s.sel(source=0), 1200)
    np.testing.assert_allclose(truth.speed_m_s.sel(source=0), 200000 / 1200)
    # At t=60 s the packet has moved 10 km and spread along both axes.
    peak = truth.sel(source=0, x=10, y=0).isel(time=0)
    np.testing.assert_allclose(peak.envelope, 1 / np.sqrt(2))
    np.testing.assert_allclose(peak.phase_rad, 0.2)
    np.testing.assert_allclose(peak.local_amplitude_tecu, -0.4 / np.sqrt(2))
    np.testing.assert_allclose(peak.snr_db, 10 * np.log10(4))
    np.testing.assert_allclose(truth.sel(source=1).envelope, 1)
    assert np.isnan(truth.direction_rad.sel(source=1, x=0, y=0)).all()
    np.testing.assert_allclose(one.direction_rad.sel(source=1), np.pi / 2)
    np.testing.assert_allclose(
        one.clean_dtec, truth.source_dtec.sel(source=1, x=[0], y=[10])
    )
    np.testing.assert_allclose(one.measurement_density, 1 / 100)
    np.testing.assert_array_equal(truth.measurement_count, 1)
    np.testing.assert_allclose(truth.density, 20)


@pytest.mark.parametrize(
    "amplitude,noise,db", [(1, 0, np.inf), (0, 1, -np.inf), (0, 0, np.nan)]
)
def test_single_source_snr_limits(amplitude, noise, db):
    """Check the SNR limits of an unmodulated cosine.

    Args:
        amplitude: Source amplitude in TECU.
        noise: Measurement noise standard deviation in TECU.
        db: Expected local SNR in dB.

    Returns:
        None. Also checks the single-source alias shapes.
    """
    samples = sim.GridSampler(REF, REF, 60, (0, 0), (0, 0), 10).sample(REF)
    scene = sim.Scenario((sim.Source(sim.PlanarWave(100, 600), None, amplitude),), REF)
    value = sim.AnalyticalTECForwardModel(scene, [0]).measure(samples)
    images = sim.build_grid_dataset(samples, sim.add_noise(value, noise, 7), scene)
    assert images.lam.dims == images.tau.dims == images.dir.dims == ("trial",)
    truth = sim.grid_truth(images)
    np.testing.assert_allclose(truth.snr_db, db)
    np.testing.assert_allclose(truth.measurement_density, 0.01)
