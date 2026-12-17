"""Read-only notebook controls and analytical overlays on completed stores."""

from pathlib import Path

import numpy as np

from gnss_tid import simulate as sim
from gnss_tid.simulate.dashboard import _stores, dashboard
from gnss_tid.simulate.storage import publish_completion, write_batch


def test_switch_scenes_and_step_time(tmp_path: Path):
    """Exercise the same widget callbacks used in the notebook.

    Args:
        tmp_path: Temporary root holding nested completed and incomplete runs.

    Returns:
        None. Checks labeled source/trial selection, motion and noise controls.
    """
    epoch = np.datetime64("2025-01-01T00:00:00")
    samples = sim.GridSampler(
        epoch, epoch + np.timedelta64(60, "s"), 60, (-20, 20), (-20, 20), 10
    ).sample(epoch)
    waves = (
        sim.Source(
            sim.PlanarWave(200, 1200),
            sim.GaussianEnvelope(100, speed_ratio=1, spreading_time_s=60),
            0.2,
        ),
        sim.Source(sim.CircularWave(300, 1800), None, 0.1),
    )
    for name, sources in (("waves", waves), ("noise", ())):
        path = tmp_path / "suite" / name / "images.zarr"
        scene = sim.Scenario(sources, epoch)
        field = sim.AnalyticalTECForwardModel(scene, [2, 9]).measure(samples)
        data = sim.build_grid_dataset(samples, sim.add_noise(field, 0.01, 3), scene)
        write_batch(data, path, first=True)
        publish_completion(path, str(epoch), 2, name, estimated=False)

    (tmp_path / "partial" / "images.zarr").mkdir(parents=True)
    paths = _stores(tmp_path)
    assert len(paths) == 2
    assert _stores(paths[0]) == _stores(paths[0].parent) == [paths[0]]
    run, selection, playback, status, plot = dashboard(tmp_path).children
    trial, source = selection.children
    _, step = playback.children
    assert trial.value == 2 and source.value == 0
    assert "100.0 km" in status.value
    first = bytes(plot.value)
    assert first.startswith(b"\x89PNG")
    trial.value = 9
    step.value = 1
    assert "141.4 km" in status.value and "10.0 km" in status.value
    assert bytes(plot.value) != first
    source.index = 1
    assert "Circular" in status.value
    run.index = 1
    assert source.disabled and step.value == 0
    assert "Noise control" in status.value and plot.value
