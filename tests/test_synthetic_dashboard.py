"""Read-only dashboard controls and analytical overlays on completed stores."""

import json
from pathlib import Path

import numpy as np
import panel as pn
import xarray as xr
from bokeh.core.serialization import Deserializer
from bokeh.document import Document
from bokeh.models import ColorBar, HoverTool, Plot, WheelZoomTool
from panel.io.notebook import ipywidget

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
            sim.GaussianEnvelope(100, 80, speed_ratio=1, spreading_time_s=60),
            0.2,
        ),
        sim.Source(sim.CircularWave(300, 1800), None, 0.1),
    )
    for name, sources in (("waves", waves), ("other", waves[:1]), ("noise", ())):
        if name == "other":
            samples = sim.GridSampler(
                epoch, epoch + np.timedelta64(120, "s"), 60, (-40, 40), (-40, 40), 10
            ).sample(epoch)
        path = tmp_path / "suite" / name / "images.zarr"
        scene = sim.Scenario(sources, epoch)
        field = sim.AnalyticalTECForwardModel(scene, [2, 9]).measure(samples)
        if name == "other":
            sd = xr.DataArray([0.01, 0.02], coords=[("trial", [2, 9])])
            data = sim.build_grid_dataset(samples, sim.add_noise(field, sd, 3), scene)
            data.coords["target_snr_db"] = 20 * np.log10(0.2 / (np.sqrt(2) * sd))
        else:
            data = sim.build_grid_dataset(samples, sim.add_noise(field, 0.01, 3), scene)
        if name == "noise":
            # Legacy scattered stores have only smoothed detector support.
            data.attrs["sampler_type"] = "random_spatial"
            del data.attrs["grid_cell_area_km2"]
        write_batch(data, path, first=True)
        publish_completion(path, str(epoch), 2, name, estimated=False)

    (tmp_path / "partial" / "images.zarr").mkdir(parents=True)
    paths = _stores(tmp_path)
    assert len(paths) == 3
    assert _stores(paths[0]) == _stores(paths[0].parent) == [paths[0]]
    viewer = dashboard(tmp_path)
    status, plot, player, selection = viewer
    run, trial, source = selection
    assert isinstance(player, pn.widgets.Player)
    assert isinstance(plot, pn.pane.HoloViews)
    assert trial.value == 2 and source.value == 0
    assert "100.0 km" in status.object
    assert "Source 0" in status.object and "Source 1" in status.object
    assert "Planar" in status.object and "Circular" in status.object
    assert "Direct grid" in status.object and "60 s between frames" in status.object
    assert "Trial 2" in status.object and "Peak SNR 23.0 dB" in status.object
    doc = Document()
    root = viewer.get_root(doc)
    doc.add_root(root)
    slider = root.children[2]
    assert slider.end == 1
    assert {"change:end", "change:value"} <= slider.js_property_callbacks.keys()
    maps = list(root.select({"type": Plot}))
    assert len(maps) == 6
    assert all(
        m.x_range is maps[0].x_range and m.y_range is maps[0].y_range for m in maps
    )
    assert list(root.select({"type": HoverTool}))
    assert list(root.select({"type": WheelZoomTool}))
    saved = next(m for m in maps if "Output image" in m.title.text)
    assert len(list(root.select({"type": ColorBar}))) == 3
    assert saved.select_one({"type": ColorBar}).title == "TECU"
    snr = next(m for m in maps if "Local SNR" in m.title.text)
    snr_bar = snr.select_one({"type": ColorBar})
    assert snr_bar.title == "dB"
    assert (snr_bar.color_mapper.low, snr_bar.color_mapper.high) == (-30, 30)
    snr_raster = snr.renderers[0].data_source
    first_snr = snr_raster.data["image"][0].copy()
    np.testing.assert_allclose(first_snr[2, 2], 20 * np.log10(0.2 / (np.sqrt(2) * 0.01)))
    truth = next(m for m in maps if "Analytical truth" in m.title.text)
    origin = truth.select_one({"name": "wave_origin"})
    outline = truth.select_one({"name": "one_sigma"})
    assert origin.visible and outline.visible
    for name in ("packet_center", "phase_velocity", "group_velocity"):
        assert truth.select_one({"name": name}) is None
    for label in ("◆ Packet center", "→ Phase", "→ Group", "Arrows show"):
        assert label not in status.object
    np.testing.assert_allclose(outline.data_source.data["xs"][0][0], 100)
    coverage = next(m for m in maps if "Samples" in m.title.text)
    colorbar = coverage.select_one({"type": ColorBar})
    assert all("Error" not in m.title.text for m in maps)
    assert "RMSE" in status.object
    raster = saved.renderers[0].data_source
    first = raster.data["image"][0].copy()
    saved.x_range.start = -10
    trial.value = 9
    player.value = 1
    assert "141.4 km" in status.object and "10.0 km" in status.object
    np.testing.assert_allclose(
        outline.data_source.data["xs"][0][0], 10 + 100 * np.sqrt(2)
    )
    assert not np.array_equal(first, raster.data["image"][0])
    assert not np.array_equal(first_snr, snr_raster.data["image"][0])
    assert all(m.x_range.start == -10 for m in maps)
    source.value = 1
    assert origin.visible and not outline.visible
    assert "Source 0" in status.object and "Planar" in status.object
    assert "Circular" in status.object
    assert "Source 1" in status.object and "Peak SNR 17.0 dB" in status.object
    np.testing.assert_allclose(
        snr_raster.data["image"][0], 20 * np.log10(0.1 / (np.sqrt(2) * 0.01))
    )
    layout = plot.object
    run.value = paths[1]
    assert plot.object is layout and source.value == 0
    assert slider.end == 2 and slider.value == 0
    assert raster.data["image"][0].shape != first.shape
    assert saved.x_range.start == saved.x_range.reset_start == -45
    trial.value = 9
    player.value = 1
    assert "Source 0 target 16.99 dB" in status.object
    assert "Peak SNR 14.0 dB" in status.object
    run.value = paths[2]
    assert source.disabled and player.value == 0
    assert "Noise control" in status.object and sum(m.visible for m in maps) == 3
    assert not snr.visible
    assert not outline.visible and not origin.visible
    assert "Peak SNR N/A" in status.object
    assert colorbar.title == coverage.title.text == "Detector support"
    # A queued zoom from the previous run must still resolve in Jupyter.
    assert doc.get_model_by_id(saved.x_range.id) is saved.x_range
    player.value = 2
    run.value = paths[0]
    assert slider.end == 1 and slider.value == 0
    # A delayed event from the longer run must not hide the shorter run.
    player.value = 2
    assert plot.visible and player.value == slider.value == 0
    assert "00:00:00 UTC" in status.object
    np.testing.assert_allclose(raster.data["image"][0], first)
    np.testing.assert_allclose(snr_raster.data["image"][0], first_snr)
    assert plot.object is layout and all(m.visible for m in maps)
    assert colorbar.title == coverage.title.text == "Samples per 1,000 km²"
    assert all(doc.get_model_by_id(m.id) is m for m in maps)
    assert origin.visible and outline.visible


def test_notebook_player_messages(tmp_path, monkeypatch):
    """Exercise the player through Jupyter's widget bridge in both directions.

    Args:
        tmp_path: Temporary directory for a completed three-frame grid.
        monkeypatch: Pytest fixture capturing outgoing widget messages.

    Returns:
        None. Checks raster and annotation updates, including the return to
        the first frame, without recreating the HoloViews layout.
    """
    epoch = np.datetime64("2025-01-01T00:00:00")
    samples = sim.GridSampler(
        epoch, epoch + np.timedelta64(120, "s"), 60, (-40, 40), (-40, 40), 10
    ).sample(epoch)
    wave = sim.PlanarWave(200, 1200)
    scenario = sim.Scenario(
        (sim.Source(wave, sim.GaussianEnvelope(30, 40, speed_ratio=1), 0.2),), epoch
    )
    field = sim.AnalyticalTECForwardModel(scenario, [0]).measure(samples)
    data = sim.build_grid_dataset(samples, field, scenario)
    path = tmp_path / "images.zarr"
    write_batch(data, path, first=True)
    publish_completion(path, str(epoch), 1, "playback", estimated=False)
    viewer = dashboard(path, cache_trial=True)
    widget = ipywidget(viewer)
    widget._view_count = 1
    messages = []
    monkeypatch.setattr(widget, "send", lambda content, *args: messages.append(content))
    root = widget._model
    player = root.children[2]
    outline = root.select_one({"name": "one_sigma"})
    tec = {
        m.title.text: m.renderers[0].data_source
        for m in root.select({"type": Plot})
        if "TECU" in m.title.text
    }
    assert len(tec) == 3
    snr = next(
        m.renderers[0].data_source
        for m in root.select({"type": Plot})
        if "Local SNR" in m.title.text
    )
    for index in (1, 2, 0):
        messages.clear()
        widget._sync_model(
            widget,
            {
                "event": "jsevent",
                "kind": "ModelChanged",
                "model": {"id": player.id},
                "attr": "value",
                "new": index,
            },
            [],
        )
        assert viewer[1].visible, viewer[0].object
        assert f"00:0{index}:00 UTC" in viewer[0].object
        np.testing.assert_allclose(outline.data_source.data["xs"][0][0], 30 + 10 * index)
        # Reconstruct the actual widget payload without out-of-band buffers.
        # For this noiseless single-wave grid all three TEC maps must match.
        updates = {
            event["model"]["id"]: Deserializer().decode(event["data"])
            for message in messages
            for event in json.loads(message.get("payload", "{}")).get("events", [])
            if event["kind"] == "ColumnDataChanged"
        }
        for raster in tec.values():
            np.testing.assert_allclose(
                updates[raster.id]["image"][0], data.image.isel(trial=0, time=index)
            )
        assert np.isposinf(updates[snr.id]["image"][0]).all()

    # Jupyter can dispose of an offscreen view and recreate it on scroll.
    viewer[2].value = 2
    widget._view_count = 0
    widget._view_count = 1
    restored = widget._model
    assert restored is not root
    assert restored.children[2].value == 2
    outline = restored.select_one({"name": "one_sigma"})
    output = next(
        m for m in restored.select({"type": Plot}) if "Output image" in m.title.text
    )
    for index in (2, 1):
        viewer[2].value = index
        assert viewer[1].visible, viewer[0].object
        np.testing.assert_allclose(
            output.renderers[0].data_source.data["image"][0],
            data.image.isel(trial=0, time=index),
        )
        np.testing.assert_allclose(outline.data_source.data["xs"][0][0], 30 + 10 * index)
