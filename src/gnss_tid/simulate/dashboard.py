"""Interactive inspection of synthetic experiments in Panel and Jupyter."""

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from weakref import WeakSet

import holoviews as hv
import numpy as np
import panel as pn
import xarray as xr
from bokeh.core.serialization import Serializable, Serializer
from bokeh.models import UIElement
from panel.io.notebook import patch_inline_stylesheets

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
        (time, y, x), optional source_dtec, envelope and snr_db on (source, time, y, x),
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
        fields.extend(["source_dtec", "envelope", "snr_db"])
    data = truth[fields].assign(image=one.image).assign_coords(one.coords)
    data = data.assign_attrs(images.attrs).isel(trial=0)
    if data.sizes["time"] > 1:
        steps = np.diff(data.time.values) / np.timedelta64(1, "s")
        if np.all(steps == steps[0]):
            data.attrs["frame_interval_s"] = float(steps[0])
    if "measurement_count" in images:
        data.attrs["radius_km"] = images.measurement_count.attrs["radius_km"]
    return data


def _info_row(label: str, *items: str) -> str:
    """Build one wrapping row of the trial readout.

    Args:
        label: Short heading for the row.
        items: Plain text measurements with units.

    Returns:
        HTML with escaped labels and nonbreaking measurement groups.
    """
    fields = "".join(
        f'<span style="white-space:nowrap">{escape(item)}</span>' for item in items
    )
    return (
        '<div style="display:flex;align-items:baseline;gap:12px;padding:4px 0">'
        '<strong style="flex:0 0 82px;font-size:11px;letter-spacing:0.08em;'
        f'text-transform:uppercase;opacity:0.75">{escape(label)}</strong>'
        f'<div style="display:flex;flex-wrap:wrap;gap:2px 18px">{fields}</div></div>'
    )


def _snapshot(source: xr.Dataset, seconds: float) -> dict:
    """Collect scalar parameters and evolve the Gaussian to the selected epoch.

    Args:
        source: A single trial and source with scalar wave_type, wavelength_km,
            period_s, direction_rad, phase_rad, amplitude_tecu, center_x_km,
            center_y_km, envelope_type and envelope parameter coordinates.
        seconds: Elapsed seconds from the scenario reference UTC timestamp.

    Returns:
        Source coordinates, phase and group speeds (km/s), and current Gaussian
        displacement and standard deviations (km) when applicable.
    """
    p = {key: coord.item() for key, coord in source.coords.items() if not coord.ndim}
    p["speed"] = p["wavelength_km"] / p["period_s"]
    if p["envelope_type"] == "GaussianEnvelope":
        ts = p["spreading_time_s"]
        factor = np.hypot(1, seconds / ts) if np.isfinite(ts) else 1
        p["drift"] = p["speed"] * p["speed_ratio"]
        p["center"] = p["center_u_km"] + p["drift"] * seconds
        p["width_u"] = p["sigma_u_km"] * factor
        p["width_v"] = p["sigma_v_km"] * factor
        p["annulus"] = p["wave_type"] == "CircularWave" and "random_field_motion" in p
    return p


def _parameters(p: dict, selected: bool) -> str:
    """Return carrier and envelope HTML for one snapshot and its selection flag."""
    planar = p["wave_type"] == "PlanarWave"
    wave = f"Planar {np.degrees(p['direction_rad']):.1f}°" if planar else "Circular"
    carrier = _info_row(
        f"Source {p['source']}" + (" ◀" if selected else ""),
        wave,
        f"λ {p['wavelength_km']:.1f} km",
        f"Period {p['period_s'] / 60:.2f} min",
        f"Phase {p['speed'] * 1000:.1f} m/s",
        f"Amplitude {p['amplitude_tecu']:.3g} TECU",
        f"φ₀ {p['phase_rad']:.2f} rad",
        f"Origin ({p['center_x_km']:.1f}, {p['center_y_km']:.1f}) km",
    )
    if p["envelope_type"] == "GaussianEnvelope":
        ts = p["spreading_time_s"]
        widths = f"\u03c3u {p['width_u']:.1f} km"
        annulus = p["annulus"]
        if not annulus and np.isfinite(p["width_v"]):
            widths += f"  ·  \u03c3v {p['width_v']:.1f} km"
        location = "radius" if annulus else "center along u"
        if not planar and not annulus:
            widths += f"  ·  Bearing {np.degrees(p['packet_direction_rad']):.1f}°"
        spreading = f"spread time {ts / 60:.1f} min" if np.isfinite(ts) else "fixed width"
        envelope = _info_row(
            "Envelope",
            "Gaussian",
            f"{location.capitalize()} {p['center']:.1f} km",
            f"Group {p['drift'] * 1000:.1f} m/s",
            widths,
            spreading.capitalize(),
        )
    elif p["envelope_type"] == "RandomFieldEnvelope":
        envelope = _info_row(
            "Envelope",
            "Random field",
            str(p.get("random_field_motion", "Cartesian")),
            f"Correlation {p['correlation_length_km']:.1f} km / {p['correlation_time_s'] / 60:.1f} min",
            f"Coverage {p['coverage']:.0%}",
            f"Seed {int(p['random_field_seed'])}",
        )
    else:
        envelope = _info_row("Envelope", "Uniform", "Gain 1")
    return carrier + envelope


def _sampling(frame: xr.Dataset, valid: np.ndarray) -> str:
    """Summarize sampler geometry and reconstruction for one image.

    Args:
        frame: Selected image on (y, x) in km, optional measurement_density
            on the same grid and sampler metadata from _trial.
        valid: Boolean finite output mask on (y, x).

    Returns:
        HTML row describing the sampling and spatial coverage.
    """
    attrs = frame.attrs
    kind = attrs.get("sampler_type", "unknown")
    names = {
        "grid": "Direct grid",
        "random_spatial": "Clustered random points",
        "real_gnss": "Recorded GNSS geometry",
    }
    items = [
        names.get(kind, kind),
        f"{frame.sizes['x']} \u00d7 {frame.sizes['y']} pixels",
    ]
    if min(frame.sizes["x"], frame.sizes["y"]) > 1:
        dx, dy = (abs(float(np.diff(frame[k].values[:2])[0])) for k in ("x", "y"))
        items.append(f"{dx:.4g} \u00d7 {dy:.4g} km pixels")
    if "frame_interval_s" in attrs:
        items.append(f"{attrs['frame_interval_s']:g} s between frames")
    if attrs.get("image_window", 1) > 1:
        items.append(f"{attrs['image_window']} epochs/window")
    if "reconstruction_height_km" in frame.image.attrs:
        items.append(f"{frame.image.attrs['reconstruction_height_km']:g} km shell")
    if "image_maker" in attrs:
        maker = attrs["image_maker"].split(".")[-1].removesuffix("ImageMaker")
        items.append("RBF" if maker == "ScipyRbf" else maker)
    if "image_neighbors" in attrs:
        items.append(f"{attrs['image_neighbors']} neighbors")
    if "radius_km" in attrs:
        items.append(f"{attrs['radius_km']:g} km count radius")
        items.append(f"{(frame.measurement_density.values > 0).mean():.1%} with samples")
    items.append(f"{valid.mean():.1%} valid pixels")
    return _info_row("Sampling", *items)


def _truth_overlay(plot, element: hv.Image, *, p: dict | None) -> None:
    """Update the selected source's origin marker and one-sigma outline.

    Args:
        plot: Bokeh-backed truth plot with persistent handles across frames.
        element: Current raster with bounds in km.
        p: Scalar source snapshot, or None to clear a noise control.

    Returns:
        None. Updates existing Bokeh models without changing the linked ranges.
    """
    if "wave_guides" not in plot.handles:
        figure = plot.state
        outline = figure.multi_line(
            xs=[],
            ys=[],
            line_color="#222936",
            line_dash="dashed",
            line_width=1.6,
            name="one_sigma",
        )
        origin = figure.scatter(
            [],
            [],
            marker="circle_cross",
            size=10,
            fill_color="white",
            line_color="#151926",
            line_width=2,
            name="wave_origin",
        )
        plot.handles["wave_guides"] = origin, outline
    origin, outline = plot.handles["wave_guides"]
    if p is None:
        origin.visible = outline.visible = False
        return
    origin.data_source.data = {"x": [p["center_x_km"]], "y": [p["center_y_km"]]}
    origin.visible = True
    paths = _envelope_paths(p, element.bounds.lbrt())
    outline.visible = bool(paths)
    if paths:
        outline.data_source.data = {
            "xs": [line[:, 0].tolist() for line in paths],
            "ys": [line[:, 1].tolist() for line in paths],
        }


def _envelope_paths(p: dict, bounds: tuple) -> list[np.ndarray]:
    """Return the one-sigma Gaussian envelope outlines in km.

    Args:
        p: Scalar source snapshot at the displayed time.
        bounds: Left, bottom, right and top raster edges in km.

    Returns:
        List of paths with x and y columns, or an empty list without an outline.
    """
    if p["envelope_type"] != "GaussianEnvelope":
        return []
    xy = np.array([p["center_x_km"], p["center_y_km"]])
    a, b = p["width_u"], p["width_v"]
    theta = np.linspace(0, 2 * np.pi, 129)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    if p["annulus"]:
        return [xy + r * circle for r in (p["center"] - a, p["center"] + a) if r > 0]

    angle = p["direction_rad"]
    if p["wave_type"] == "CircularWave":
        angle = p["packet_direction_rad"]
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-u[1], u[0]])
    center = xy + u * p["center"]
    if not np.isfinite(b):  # Historical Gaussian with infinite transverse width.
        left, bottom, right, top = bounds
        extent = np.hypot(right - left, top - bottom) + np.linalg.norm(center)
        return [
            center + sign * a * u + np.outer([-extent, extent], v) for sign in (-1, 1)
        ]
    return [center + circle @ np.stack((a * u, b * v))]


def _frame_data(frame: xr.Dataset, source: int | None):
    """Prepare one scene with a time-invariant dTEC scale for the trial.

    Args:
        frame: One computed trial/time slice of _trial. Image, clean_dtec and
            coverage have coordinates (y, x) in km. Optional source_dtec and
            envelope and snr_db have axes (source, y, x) with source IDs and parameter
            coordinates. Time (UTC) and trial ID are scalar coordinates.
        source: Source label to isolate, or None for a noise control.

    Returns:
        Readout HTML, selected source snapshot and six map specifications
        (title, raster on y/x in km, palette, lower and upper limits).
    """
    noise = (
        float(frame.noise_std_tecu.item())
        if "noise_std_tecu" in frame.coords
        else float(frame.attrs["noise_std_tecu"])
    )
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
    scale = ("RdBu_r", -limit, limit)
    description = _info_row("Source", "Noise control · no wave sources")
    source_dtec = envelope = local_snr = None
    snapshot = None
    snr = "N/A"
    if source is not None:
        selected = frame.sel(source=source)
        peak = selected.snr_db.max(skipna=True).item()
        if np.isfinite(peak):
            snr = f"{peak:.1f} dB"
        elif np.isposinf(peak):
            snr = "+∞ dB (no noise)"
        elif np.isneginf(peak):
            snr = "-∞ dB (no signal)"
        sources = [
            _snapshot(frame.sel(source=label), seconds) for label in frame.source.values
        ]
        snapshot = next(p for p in sources if p["source"] == source)
        description = "".join(_parameters(p, p is snapshot) for p in sources)
        description += f'<div style="padding:5px 0;font-size:12px">Truth · Source {source} &nbsp; ⊕ Origin '
        if snapshot["envelope_type"] == "GaussianEnvelope":
            description += " &nbsp; Dashed: 1\u03c3 envelope"
        description += "</div>"
        source_dtec, envelope, local_snr = (
            selected.source_dtec,
            selected.envelope,
            selected.snr_db,
        )
    if "measurement_density" in frame:
        coverage = frame.measurement_density * 1000
        label = "Samples per 1,000 km²"
    elif "measurement_count" in frame:
        coverage, label = frame.measurement_count, "Samples per cell"
    else:
        coverage, label = frame.density, "Detector support"
    # Keep the same Bokeh models attached even for noise controls. Delayed
    # notebook events may still refer to their axes after a run switch.
    panels = [
        ("Output image · TECU", frame.image, *scale),
        ("Analytical truth · TECU", frame.clean_dtec, *scale),
        (label, coverage, "cividis", 0, float(coverage.fillna(0).max()) or 1),
        ("Selected source · TECU", source_dtec, *scale),
        ("Envelope · gain", envelope, "viridis", 0, 1),
        ("Local SNR · dB", local_snr, "RdBu", -30, 30),
    ]
    target = (
        f"Source 0 target {frame.target_snr_db.item():.2f} dB · "
        if "target_snr_db" in frame.coords
        else ""
    )
    summary = _info_row(
        f"Trial {frame.trial.item()}",
        f"{stamp.replace('T', ' ')} UTC",
        f"{seconds / 60:+.2f} min",
        f"Noise SD {noise:.3g} TECU",
        f"RMSE {rmse}",
    )
    text = (
        '<div style="border-left:4px solid #159b91;border-radius:6px;padding:6px 14px;'
        'background:rgba(100,130,150,0.08);font-variant-numeric:tabular-nums">'
        '<div style="display:flex;align-items:center;flex-wrap:wrap;justify-content:space-between;'
        'border-bottom:1px solid rgba(100,130,150,0.25)">'
        f'{summary}<strong style="background:#096961;color:white;border-radius:5px;'
        f'padding:3px 9px">{target}Peak SNR {snr}</strong></div>'
        f"{_sampling(frame, valid)}{description}</div>"
    )
    return text, snapshot, panels


class _InlineImage(np.ndarray, Serializable):
    """Carry the image bytes inside the Bokeh patch sent through ipywidgets."""

    def to_serializable(self, serializer: Serializer) -> dict:
        """Return a self-contained Bokeh ndarray for the calling serializer.

        The widget bridge sends deferred buffers in separate messages. Use
        Bokeh's inline encoding so a grid can be decoded from its patch alone.
        """
        return Serializer(deferred=False).encode(np.asarray(self))


def _image_data(values: np.ndarray) -> np.ndarray:
    """Return a 2-D raster with inline notebook or native server serialization.

    Args:
        values: Pixel values on (y, x), including any missing pixels.

    Returns:
        A view of the same values, preserving dimensions, dtype and NaNs.
    """
    doc = pn.state.curdoc
    if doc is not None and doc.session_context is not None:
        return values
    return values.view(_InlineImage)


@dataclass(eq=False)
class _MapView:
    """Keep the current frame available when Jupyter recreates a plot view."""

    index: int
    plots: WeakSet = field(default_factory=WeakSet)
    snapshot: dict | None = None
    pixels: np.ndarray | None = None
    high: float = 1.0

    def attach(self, plot, element: hv.Image) -> None:
        """Attach a Bokeh plot to its current HoloViews image in km.

        Returns None. Restores any playback updates since the last full render.
        """
        self.plots.add(plot)
        _fit_grid(plot, element)
        self.draw(plot, element)

    def draw(self, plot, element: hv.Image) -> None:
        """Apply the latest pixels and guides to one plot with the given bounds.

        Returns None. Preserves the existing Bokeh ranges and tools.
        """
        if self.pixels is not None:
            cds = plot.handles["source"]
            cds.data = {**cds.data, "image": [self.pixels]}
            if self.index == 2:
                plot.handles["color_mapper"].high = self.high
        if self.index == 1:
            _truth_overlay(plot, element, p=self.snapshot)


def _render(
    frame: xr.Dataset, source: int | None, views: list[_MapView], *, playback: bool
) -> tuple[str, list[hv.Image]]:
    """Return the readout and new maps, or update the existing maps during playback.

    The computed frame has image, clean_dtec and coverage on y/x (km), scalar
    trial/time and optional source_dtec, envelope and snr_db on source/y/x.
    Pass None for a noise control. Each view tracks the live plots of one map.
    Playback changes only time-dependent fields and returns an empty map list.
    """
    text, snapshot, panels = _frame_data(frame, source)
    maps = []
    for view, (name, values, cmap, low, high) in zip(views, panels, strict=True):
        index = view.index
        view.snapshot = snapshot
        view.pixels = None
        if playback:
            if values is not None:
                view.pixels = _image_data(
                    np.ascontiguousarray(values.values, dtype=np.float32)
                )
                view.high = high
                for plot in view.plots:
                    view.draw(plot, plot.current_frame)
            continue
        raster = frame.clean_dtec if values is None else values
        image = hv.Image(
            (frame.x.values, frame.y.values, _image_data(raster.values)),
            kdims=[hv.Dimension("x", unit="km"), hv.Dimension("y", unit="km")],
            vdims=[hv.Dimension("value", label=name)],
            label=name,
        )
        # Size Bokeh's central grid cell to a square, letting the surrounding
        # tracks fit the axes and optional color bar independently.
        backend = {
            "plot.visible": values is not None,
            "plot.stylesheets": [
                ":host { grid-area: auto !important; aspect-ratio: auto !important; }"
                ':host::before { content: ""; grid-area: center; width: 100%; aspect-ratio: 1; }'
            ],
            "plot.min_border_left": 58,
            "plot.min_border_right": 12,
            "plot.title.standoff": 4,
        }
        for axis in ("xaxis", "yaxis"):
            backend[f"{axis}.axis_label_standoff"] = 2
            backend[f"{axis}.major_label_standoff"] = 3
        bar_title = {0: "TECU", 2: name, 5: "dB"}.get(index)
        if bar_title:
            backend["colorbar.title"] = bar_title
        maps.append(
            image.opts(
                cmap=cmap,
                backend_opts=backend,
                clim=(low, high),
                colorbar=bar_title is not None,
                colorbar_position="bottom",
                colorbar_opts={
                    "height": 7,
                    "padding": 2,
                    "title_standoff": 1,
                    "label_standoff": 3,
                },
                cticks=4,
                xticks=4,
                yticks=4,
                fontsize={"title": "10pt", "ticks": "8pt", "clabel": "9pt"},
                clipping_colors={"NaN": "#d9dee6"},
                tools=["hover"],
                active_tools=["wheel_zoom"],
                responsive=True,
                aspect=1,
                min_width=240,
                title=name,
                hooks=[view.attach],
            )
        )
    return text, maps


def _fit_grid(plot, element: hv.Image) -> None:
    """Fit linked ranges when the grid changes, preserving zoom during playback.

    Args:
        plot: HoloViews Bokeh image plot with shared x and y ranges.
        element: Current image with pixel bounds in km.

    Returns:
        None. Updates existing ranges and their toolbar reset limits in place.
    """
    bounds = element.bounds.lbrt()
    if plot.handles.get("grid_bounds") == bounds:
        return
    plot.handles["grid_bounds"] = bounds
    left, bottom, right, top = bounds
    # A square viewport keeps the km scale identical on both axes when the
    # recorded GNSS grid is taller than the demo grids.
    span = max(right - left, top - bottom)
    for axis, start, end in (
        (plot.state.x_range, left, right),
        (plot.state.y_range, bottom, top),
    ):
        middle = (start + end) / 2
        lower, upper = middle - span / 2, middle + span / 2
        axis.update(start=lower, end=upper, reset_start=lower, reset_end=upper)


def _map_stream(pipe: hv.streams.Pipe, index: int) -> hv.DynamicMap:
    """Follow one image in a synchronized frame update.

    Args:
        pipe: A shared stream carrying all maps for a single frame.
        index: Position of this image in each frame.

    Returns:
        A DynamicMap that keeps its Bokeh axis ranges across frame changes.
    """
    return hv.DynamicMap(lambda data: data[index], streams=[pipe])


def _inline_styles(view, root) -> None:
    """Give each notebook output its own copy of Panel's local stylesheets.

    Args:
        view: Panel column being displayed.
        root: Bokeh root before the widget attaches it to a document.

    Returns:
        None. Avoids reusing models owned by a previous widget document.
    """
    for model in root.select({"type": UIElement}):
        patch_inline_stylesheets(model)


def dashboard(root: Path | str, *, cache_trial: bool = False) -> pn.viewable.Viewable:
    """Open a read-only Panel viewer with linked HoloViews maps and playback.

    Args:
        root: Directory of experiments, one experiment, or its images.zarr.
        cache_trial: Cache the selected trial in the notebook kernel for playback.
            Trials over 32 MiB retain the on-demand Python frame path.

    Returns:
        Panel layout showing the newest run or a message if none exist.
    """
    root = Path(root).expanduser()
    stores = _stores(root)
    if not stores:
        return pn.pane.HTML(
            f"No completed runs found in {escape(str(root))}. Check the results path and completion markers."
        )
    if not hv.Store.renderers.get("bokeh"):
        hv.extension("bokeh")
    run = pn.widgets.Select(
        label="Run",
        options={
            (p.parent.name if len(stores) == 1 else str(p.parent.relative_to(root))): p
            for p in stores
        },
        styles={"flex": "1 1 380px"},
        sizing_mode="stretch_width",
    )
    trial = pn.widgets.Select(label="Trial", width=95)
    source = pn.widgets.Select(label="Source", width=95)
    player = pn.widgets.Player(
        label="Frame",
        start=0,
        end=1,
        interval=500,
        height=100,
        show_value=True,
        loop_policy="once",
        sizing_mode="stretch_width",
    )
    # Panel updates the slider limits on value changes and the displayed
    # number on title changes. A run switch can change either independently.
    player.jscallback(end="cb_obj.properties.value.change.emit()")
    player.jscallback(value="cb_obj.properties.title.change.emit()")
    status = pn.pane.HTML(sizing_mode="stretch_width", styles={"line-height": "1.55"})
    # Let the figures flow into one to three columns without replacing the
    # Bokeh grid, its shared toolbar or its linked axes on notebook resize.
    plot = pn.pane.HoloViews(
        backend="bokeh",
        sizing_mode="stretch_width",
        stylesheets=[
            ".bk-GridBox {grid-template-columns: repeat(auto-fit, "
            "minmax(min(100%, max(260px, 33.33%)), 1fr)); grid-template-rows: auto;}"
        ],
    )
    images = scene = pipe = None
    views = [_MapView(i) for i in range(6)]
    updating = False

    def refresh(event=None):
        """Apply one control change, reusing the selected trial during playback.

        Args:
            event: Panel parameter event, or None on first display.

        Returns:
            None. Updates a shared stream, resetting zoom on grid changes.
        """
        nonlocal images, scene, pipe, updating
        if updating:
            return
        updating = True
        try:
            trigger = event.obj if event is not None else run
            if trigger is not player:
                player.direction = 0
            if trigger is run:
                if images is not None:
                    images.close()
                images = scene = None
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
                player.end = images.sizes["time"] - 1
                player.value = 0
                player.disabled = player.end == 0
            if trigger is trial or scene is None:
                scene = _trial(images, trial.value)
                if cache_trial and scene.nbytes <= 32 * 1024**2:
                    scene = scene.compute()
            # A queued slider event may still refer to a longer previous run.
            if not player.start <= player.value <= player.end:
                player.direction = 0
                player.value = player.start
            frame = scene.isel(time=player.value).compute()
            playback = trigger is player and plot.visible and all(v.plots for v in views)
            status.object, maps = _render(frame, source.value, views, playback=playback)
            if playback:
                return
            if pipe is None:
                pipe = hv.streams.Pipe(data=maps)
                layers = [_map_stream(pipe, i) for i in range(len(maps))]
                plot.object = (
                    hv.Layout(layers)
                    .cols(3)
                    .opts(shared_axes=True, merge_tools=True, toolbar="above")
                )
            else:
                pipe.send(maps)
            plot.visible = True
        except Exception as error:
            player.direction = 0
            status.object = f"<b>Cannot display run</b> · {escape(str(error))}"
            plot.visible = False
        finally:
            updating = False

    for control in (run, trial, source, player):
        control.param.watch(refresh, "value")
    refresh()
    return pn.Column(
        status,
        plot,
        player,
        pn.Row(
            run, trial, source, sizing_mode="stretch_width", styles={"flex-wrap": "wrap"}
        ),
        hooks=[_inline_styles],
        sizing_mode="stretch_width",
    )
