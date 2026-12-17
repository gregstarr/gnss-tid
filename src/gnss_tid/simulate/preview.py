"""Small, headless previews of the actual saved synthetic images."""

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.figure import Figure


def save_preview(images: xr.Dataset, path: Path) -> None:
    """Save the first trial at the start, middle and end on a shared dTEC scale.

    Args:
        images: Reopened synthetic dataset with image(trial, time, y, x) in
            TECU, numeric trial labels, datetime time, x/y in km and a
            sampler_type attribute. Source coordinates are optional.
        path: Destination PNG beside the image store.

    Returns:
        None. Reads at most three frames, decimating large spatial axes.
    """
    nt = images.sizes["time"]
    steps = sorted({0, nt // 2, nt - 1})
    strides = {d: slice(None, None, (images.sizes[d] + 511) // 512) for d in ("x", "y")}
    frames = (
        images.image.reset_coords(drop=True)
        .isel(trial=0, time=steps, **strides)
        .compute()
    )
    finite = np.abs(frames.values[np.isfinite(frames.values)])
    limit = float(finite.max()) if finite.size else 0.0
    limit = limit or 1.0

    fig = Figure(figsize=(3.35 * len(steps) + 1, 3.9), layout="constrained")
    axes = fig.subplots(1, len(steps), sharey=True, squeeze=False)[0]
    fig.suptitle(
        f"{path.parent.name}   /   {images.attrs['sampler_type']}   /   "
        f"trial {images.trial.values[0]}",
        fontsize=12,
        fontweight="bold",
        color="#19354a",
    )
    for ax, frame in zip(axes, frames, strict=True):
        raster = ax.pcolormesh(
            frame.x,
            frame.y,
            frame.values,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            shading="nearest",
        )
        elapsed = (frame.time.values - images.time.values[0]) / np.timedelta64(1, "m")
        ax.set(title=f"+{elapsed:g} min", xlabel="x (km)", aspect="equal")
        ax.set_facecolor("#dde3e7")
        if not np.isfinite(frame.values).any():
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
    axes[0].set_ylabel("y (km)")
    fig.colorbar(raster, ax=axes, label="dTEC (TECU)", shrink=0.84)
    fig.savefig(path, dpi=135)
