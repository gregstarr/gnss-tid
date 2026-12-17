"""Interactive inspection of completed synthetic experiments in Jupyter."""

from html import escape
from pathlib import Path

import holoviews as hv
import numpy as np
import panel as pn
import xarray as xr

from .geometry import ChunkPolicy
from .truth import grid_truth


def _stores(root: Path) -> list[Path]:
    """Find stores without visiting Zarr chunk directories.

    Args:
        root: A specific images.zarr, experiment directory, or suite root.

    Returns:
        Explicit store or completed stores, newest experiment name first.
    """
    if root.name == "images.zarr" and root.is_dir():
        return [root]
    stores = []
    for directory, folders, _ in root.walk():
        if "images.zarr" in folders and "images.zarr_status.zarr" in folders:
            stores.append(directory / "images.zarr")
        folders[:] = [
            d for d in folders if not d.endswith(".zarr") and ".pending-" not in d
        ]
    return sorted(stores, key=lambda p: p.parent.name, reverse=True)


def _trial(images: xr.Dataset, label: int) -> xr.Dataset:
    """Build a lazy scene for one trial using its saved source parameters.

    Args:
        images: Synthetic image, density and optional measurement_count on
            (trial, time, y, x) with trial IDs, UTC times, km y/x coordinates
            and optional wave and envelope parameters on (trial, source).
        label: Global trial coordinate to inspect.

    Returns:
        Image, clean_dtec and measurement_density (or counts/support) on
        (time, y, x), optional source_dtec and envelope on (source, time, y, x),
        and compact parameters on source. Original dimension coordinates and
        scalar trial ID are retained.
    """
    one = images.sel(trial=[label])
    one = one.assign_coords(one.coords.to_dataset().load().coords)
    truth = grid_truth(one, chunks=ChunkPolicy(time=1, x=256, y=256))
    coverage = next(
        k for k in ("measurement_density", "measurement_count", "density") if k in truth
    )
    fields = ["clean_dtec", coverage]
    if "source_dtec" in truth:
        fields.extend(["source_dtec", "envelope"])
    data = truth[fields].assign(image=one.image).assign_coords(one.coords)
    return data.assign_attrs(images.attrs).isel(trial=0)


def _parameters(source: xr.Dataset, seconds: float) -> str:
    """Describe a wave and its envelope at the selected epoch.

    Args:
        source: A single trial and source with scalar wave_type, wavelength_km,
            period_s, direction_rad, phase_rad, amplitude_tecu, center_x_km,
            center_y_km, envelope_type and envelope parameter coordinates.
        seconds: Elapsed seconds from the scenario reference UTC timestamp.

    Returns:
        Two lines of plain text with carrier and envelope parameters.
    """
    p = {key: coord.item() for key, coord in source.coords.items() if not coord.ndim}
    speed = p["wavelength_km"] / p["period_s"]
    planar = p["wave_type"] == "PlanarWave"
    wave = f"Planar {np.degrees(p['direction_rad']):.1f}°" if planar else "Circular"
    carrier = (
        f"{wave}  ·  λ {p['wavelength_km']:.1f} km  ·  {p['period_s'] / 60:.2f} min"
        f"  ·  {speed * 1000:.1f} m/s  ·  {p['amplitude_tecu']:.3g} TECU"
        f"  ·  φ₀ {p['phase_rad']:.2f} rad  ·  origin ({p['center_x_km']:g}, {p['center_y_km']:g}) km"
    )
    if p["envelope_type"] == "GaussianEnvelope":
        ts = p["spreading_time_s"]
        factor = np.hypot(1, seconds / ts) if np.isfinite(ts) else 1
        drift = speed * p["speed_ratio"]
        center = p["center_u_km"] + drift * seconds
        widths = f"\u03c3u {p['sigma_u_km'] * factor:.1f} km"
        if planar and np.isfinite(p["sigma_v_km"]):
            widths += f"  ·  \u03c3v {p['sigma_v_km'] * factor:.1f} km"
        location = "center along u" if planar else "radius"
        spreading = f"spread time {ts / 60:.1f} min" if np.isfinite(ts) else "fixed width"
        envelope = (
            f"Gaussian  ·  {location} {center:.1f} km  ·  {drift * 1000:.1f} m/s"
            f"  ·  {widths}  ·  {spreading}"
        )
    elif p["envelope_type"] == "RandomFieldEnvelope":
        envelope = (
            f"Random field  ·  {p['random_field_motion']}  ·  correlation scales "
            f"{p['correlation_length_km']:.1f} km and {p['correlation_time_s'] / 60:.1f} min"
            f"  ·  coverage {p['coverage']:.0%}  ·  seed {int(p['random_field_seed'])}"
        )
    else:
        envelope = "Uniform envelope  ·  gain 1"
    return f"{carrier}\n{envelope}"


def _render(frame: xr.Dataset, source: int | None) -> tuple[str, list[hv.Image]]:
    """Render one scene with a time-invariant dTEC scale for the trial.

    Args:
        frame: One computed trial/time slice of _trial. Image, clean_dtec and
            coverage have coordinates (y, x) in km. Optional source_dtec and
            envelope have axes (source, y, x) with source IDs and parameter
            coordinates. Time (UTC) and trial ID are scalar coordinates.
        source: Source label to isolate, or None for a noise control.

    Returns:
        Escaped HTML for the readout and HoloViews images for the linked maps.
    """
    noise = float(frame.attrs["noise_std_tecu"])
    total = float(abs(frame.amplitude_tecu).sum()) if source is not None else 0
    limit = max(total, 3 * noise) or 1.0
    reference = np.datetime64(frame.attrs["scenario_reference_time"])
    seconds = (frame.time.values - reference) / np.timedelta64(1, "s")
    stamp = np.datetime_as_string(frame.time.values, unit="s")
    residual = frame.image - frame.clean_dtec
    valid = np.isfinite(residual.values)
    rmse = (
        f"{np.sqrt(np.mean(residual.values[valid] ** 2)):.4g} TECU"
        if valid.any()
        else "no data"
    )
    title = (
        f"{stamp.replace('T', ' ')} UTC  ·  {seconds / 60:+.2f} min  ·  "
        f"{frame.attrs.get('sampler_type', 'unknown')}  ·  noise SD {noise:g} TECU  ·  RMSE {rmse}"
    )
    scale = ("RdBu_r", -limit, limit)
    panels = [
        ("Saved dTEC · TECU", frame.image, *scale),
        ("All waves · TECU", frame.clean_dtec, *scale),
        ("Saved - clean · TECU", residual, *scale),
    ]
    description = "Noise control · no wave sources"
    if source is not None:
        selected = frame.sel(source=source)
        description = _parameters(selected, seconds)
        panels.extend(
            [
                ("Selected source · TECU", selected.source_dtec, *scale),
                ("Envelope · gain", selected.envelope, "viridis", 0, 1),
            ]
        )
    if "measurement_density" in frame:
        coverage = frame.measurement_density * 1000
        label = "Samples per 1,000 km²"
    elif "measurement_count" in frame:
        coverage, label = frame.measurement_count, "Samples per cell"
    else:
        coverage, label = frame.density, "Detector support"
    panels.append((label, coverage, "cividis", 0, float(coverage.fillna(0).max()) or 1))

    maps = []
    for name, values, cmap, low, high in panels:
        image = hv.Image(
            (frame.x.values, frame.y.values, values.values),
            kdims=[hv.Dimension("x", unit="km"), hv.Dimension("y", unit="km")],
            vdims=[hv.Dimension("value", label=name)],
            label=name,
        )
        maps.append(
            image.opts(
                cmap=cmap,
                clim=(low, high),
                colorbar=True,
                clipping_colors={"NaN": "#d9dee6"},
                tools=["hover"],
                active_tools=["wheel_zoom"],
                responsive=True,
                data_aspect=1,
                min_width=240,
                min_height=220,
                title=name,
            )
        )
    text = f"<b>{escape(title)}</b><br>" + escape(description).replace("\n", "<br>")
    return text, maps


def _map_stream(pipe: hv.streams.Pipe, index: int) -> hv.DynamicMap:
    """Follow one image in a synchronized frame update.

    Args:
        pipe: A shared stream carrying all maps for a single frame.
        index: Position of this image in each frame.

    Returns:
        A DynamicMap that keeps its Bokeh axis ranges across frame changes.
    """
    return hv.DynamicMap(lambda data: data[index], streams=[pipe])


def dashboard(root: Path | str) -> pn.viewable.Viewable:
    """Open a read-only Panel viewer with linked HoloViews maps and playback.

    Args:
        root: Directory of experiments, one experiment, or its images.zarr.

    Returns:
        Panel layout showing the newest run or a message if none exist.
    """
    root = Path(root).expanduser()
    stores = _stores(root)
    if not stores:
        return pn.pane.HTML(
            f"No completed runs found in {escape(str(root))}. Set DATA and rerun."
        )
    if not hv.Store.renderers.get("bokeh"):
        hv.extension("bokeh")
    run = pn.widgets.Select(
        label="Run",
        options={
            (p.parent.name if len(stores) == 1 else str(p.parent.relative_to(root))): p
            for p in stores
        },
        sizing_mode="stretch_width",
    )
    trial = pn.widgets.Select(label="Trial", width=95)
    source = pn.widgets.Select(label="Source", width=95)
    player = pn.widgets.Player(
        label="Frame",
        start=0,
        end=1,
        interval=500,
        show_value=True,
        loop_policy="once",
        sizing_mode="stretch_width",
    )
    status = pn.pane.HTML(sizing_mode="stretch_width", styles={"line-height": "1.55"})
    plot = pn.pane.HoloViews(backend="bokeh", sizing_mode="stretch_width")
    images = scene = pipe = None
    updating = False

    def refresh(event=None):
        """Apply one control change, computing only the selected frame.

        Args:
            event: Panel parameter event, or None on first display.

        Returns:
            None. Updates a shared stream, resetting zoom only on run changes.
        """
        nonlocal images, scene, pipe, updating
        if updating:
            return
        updating = True
        try:
            trigger = event.obj if event is not None else run
            if trigger is run:
                player.direction = 0
                if images is not None:
                    images.close()
                images = scene = pipe = None
                path = run.value
                images = xr.open_zarr(path)
                if (
                    images.attrs.get("requires_completion_marker")
                    and not Path(f"{path}_status.zarr").is_dir()
                ):
                    raise ValueError(
                        "Missing completion marker. Select a completed experiment."
                    )
                trial.options = images.trial.values.tolist()
                trial.value = trial.options[0]
                source.options = (
                    images.source.values.tolist() if "source" in images.dims else []
                )
                source.value = source.options[0] if source.options else None
                source.disabled = not source.options
                player.value = 0
                player.end = images.sizes["time"] - 1
                player.disabled = player.end == 0
            if trigger is trial or scene is None:
                scene = _trial(images, trial.value)
            frame = scene.isel(time=player.value).compute()
            status.object, maps = _render(frame, source.value)
            if pipe is None:
                pipe = hv.streams.Pipe(data=maps)
                layers = [_map_stream(pipe, i) for i in range(len(maps))]
                plot.object = (
                    hv.Layout(layers)
                    .cols(len(maps) // 2)
                    .opts(shared_axes=True, merge_tools=True, toolbar="above")
                )
            else:
                pipe.send(maps)
        except Exception as error:
            player.direction = 0
            status.object = f"<b>Cannot display run</b> · {escape(str(error))}"
            plot.object = pipe = None
        finally:
            updating = False

    for control in (run, trial, source, player):
        control.param.watch(refresh, "value")
    refresh()
    return pn.Column(
        pn.Row(run, trial, source, sizing_mode="stretch_width"),
        player,
        status,
        plot,
        sizing_mode="stretch_width",
    )
