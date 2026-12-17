"""Estimate TID parameters from a completed synthetic image store."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import xarray
from omegaconf import DictConfig

from gnss_tid.parameter import estimate_parameters_dask
from gnss_tid.simulate import apply_gap_mask
from gnss_tid.simulate.storage import publish_completion, validate_axes, write_batch

LOGGER = logging.getLogger(__name__)


def _validate_detector_settings(cfg: DictConfig) -> None:
    """Reject unsupported detector scalars before opening the image store.

    Args:
        cfg: Config with patch/FFT/stride sizes and smoothing/threshold settings.

    Returns:
        None. Does not build or execute numerical graphs.

    Raises:
        ValueError: If a setting is incompatible with the existing estimator.
    """
    if int(cfg.batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    smooth_win = int(cfg.get("smooth_win", 9))
    if smooth_win <= 0 or smooth_win % 2 == 0:
        raise ValueError("smooth_win must be positive and odd")
    if not 0 < float(cfg.get("q_threshold", 0.95)) < 1:
        raise ValueError("q_threshold must be in (0, 1)")
    if int(cfg.get("density_threshold", 5)) <= 0:
        raise ValueError("density_threshold must be positive")
    block = int(cfg.block_size)
    if block < 3:
        raise ValueError("block_size must be >= 3")
    if int(cfg.step_size) <= 0:
        raise ValueError("step_size must be positive")
    if int(cfg.nfft) < block:
        raise ValueError("nfft must be >= block_size")


def _validate_detector_view(data: xarray.Dataset, cfg: DictConfig) -> None:
    """Preflight-validate the grid dataset for the estimator.

    Args:
        data: Dataset with ``image(trial, time, y, x)`` and optional matching
            density, integer trial, datetime time, and x/y coordinates in km.
        cfg: Validated detector configuration containing block_size.

    Returns:
        None. Reads only compact dimension indexes, never image/density payloads.

    Raises:
        ValueError: If the time axis is not regularly spaced/increasing,
            spatial axes are nonuniform or smaller than ``block_size``,
            or image dimensions or trial labels are invalid.
    """
    dims = ("trial", "time", "y", "x")
    if "image" not in data or data.image.dims != dims:
        raise ValueError("Expected image(trial, time, y, x)")
    if "density" in data and data.density.dims != dims:
        raise ValueError("Expected density(trial, time, y, x)")
    if not data.sizes["trial"] or not data.get_index("trial").is_unique:
        raise ValueError("Expected nonempty unique trial labels")
    time = data["time"].values
    if time.size < 2:
        raise ValueError("image time axis needs at least two epochs")
    dt = np.diff(time) / np.timedelta64(1, "s")
    if np.any(dt <= 0):
        raise ValueError("image time axis must be strictly increasing")
    if not np.allclose(dt, dt[0]):
        raise ValueError("image time axis must be regularly spaced for the estimator")

    for axis in ("x", "y"):
        values = data[axis].values
        if values.size < int(cfg.block_size):
            raise ValueError(
                f"{axis} axis has {values.size} pixels; needs >= block_size "
                f"{cfg.block_size}"
            )
        spacing = np.diff(values)
        if np.any(spacing <= 0) or not np.allclose(spacing, spacing[0]):
            raise ValueError(f"{axis} axis must be uniformly increasing in km")

    if not np.isclose(np.diff(data.x.values)[0], np.diff(data.y.values)[0]):
        LOGGER.warning(
            "unequal x/y spacing: estimator uses x spacing for both spectral axes"
        )


def run_estimation(cfg: DictConfig, data_fn: Path, output_fn: Path) -> None:
    """Estimate saved images in batches and verify the new product.

    Args:
        cfg: Detector settings and positive estimation batch_size.
        data_fn: Completed synthetic images.zarr store, opened read-only.
        output_fn: New estimates store, normally results.zarr beside images.

    Returns:
        None. Writes estimates and a separate completion marker. The input
        store and its marker remain unchanged even if estimation fails.
    """
    _validate_detector_settings(cfg)
    if output_fn.exists() or Path(str(output_fn) + "_status.zarr").exists():
        raise FileExistsError(f"Choose a new output path: {output_fn}")
    marker = Path(str(data_fn) + "_status.zarr")
    if any(path.resolve() in output_fn.resolve().parents for path in (data_fn, marker)):
        raise ValueError("Estimates must be outside the input store and its marker")
    started = datetime.now().isoformat(timespec="seconds")
    settings = {
        "Nfft": int(cfg.nfft),
        "block_size": int(cfg.block_size),
        "step_size": int(cfg.step_size),
        "normalize": cfg.get("norm"),
        "smooth_win": int(cfg.get("smooth_win", 9)),
        "q_threshold": float(cfg.get("q_threshold", 0.95)),
        "density_threshold": int(cfg.get("density_threshold", 5)),
    }
    with xarray.open_zarr(data_fn) as images:
        _validate_detector_view(images, cfg)
        trials, schedule = images.trial.values, images.time.values
        if marker.exists():
            with xarray.open_zarr(marker, chunks=None) as status:
                complete = status.attrs.get("status") == "complete"
                if not complete or status.trials.item() != len(trials):
                    raise ValueError("Image completion marker disagrees with input")
        elif images.attrs.get("requires_completion_marker"):
            raise ValueError(f"Image generation is incomplete: missing {marker}")
        batch_size = int(cfg.batch_size)
        for start in range(0, len(trials), batch_size):
            batch = images.isel(trial=slice(start, start + batch_size))
            LOGGER.info("estimating trials %s", trials[start : start + batch_size])
            params = estimate_parameters_dask(batch, **settings)
            params = apply_gap_mask(params, batch, smooth_win=settings["smooth_win"])
            params.attrs.update(
                input_store=str(data_fn.resolve()), detector_settings=settings
            )
            write_batch(params, output_fn, first=start == 0)
        with xarray.open_zarr(output_fn) as results:
            validate_axes(results, "results", trials, schedule)
    publish_completion(
        output_fn, started, len(trials), data_fn.parent.name, estimated=True
    )


@hydra.main(config_path="conf", config_name="estimate_synthetic", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run the standalone detector with its own Dask client.

    Args:
        cfg: Composed Hydra configuration with input path, optional output
            path, client settings and detector parameters.

    Returns:
        None. Writes results.zarr next to the images unless output is set.
    """
    data_fn = Path(cfg.input)
    output_fn = Path(cfg.output) if cfg.output else data_fn.with_name("results.zarr")
    client = hydra.utils.instantiate(cfg.client)
    try:
        LOGGER.info("Dask dashboard %s", client.dashboard_link)
        run_estimation(cfg, data_fn, output_fn)
        LOGGER.info("Saved estimates to %s", output_fn)
    finally:
        client.close()


if __name__ == "__main__":
    main()
