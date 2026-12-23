"""Sequential trial-batched storage shared by generation and estimation."""

import logging
import uuid
from datetime import datetime
from pathlib import Path
from time import sleep

import numpy as np
import xarray
from zarr.codecs import BloscCodec

LOGGER = logging.getLogger(__name__)


def _log_graph(stage: str, data: xarray.Dataset) -> None:
    """Log lazy graph metadata without evaluating dataset payloads.

    Args:
        stage: Stage label.
        data: Lazy image or result dataset on trial/time and x/y or px/py
            with dimension coordinates and optional source metadata.

    Returns:
        None. Logs shapes, chunks, graph size, and largest block bytes.
    """
    graph = data.__dask_graph__()
    blocks = [
        int(np.prod([max(c) for c in var.chunks])) * var.dtype.itemsize
        for var in data.variables.values()
        if var.chunks and all(var.shape)
    ]
    LOGGER.info(
        "%s: sizes=%s chunks=%s tasks=%d max_block_bytes=%d",
        stage,
        dict(data.sizes),
        {name: var.chunks for name, var in data.variables.items() if var.chunks},
        len(graph) if graph is not None else 0,
        max(blocks, default=0),
    )


def write_batch(data: xarray.Dataset, path: Path, *, first: bool) -> None:
    """Execute one sequential Zarr sink with safe, batch-independent storage.

    Args:
        data: Image and density on (trial, time, y, x) with optional truth
            coordinates on (trial, source), or detector estimates on
            (trial, time, py, px). Both have labeled trial IDs, timestamps
            and spatial coordinates. All trial chunks are stored singly.
        path: Owned output Zarr store.
        first: Whether to create the store rather than append trials.

    Returns:
        None. Returns only after the batch sink succeeds.
    """
    data = data.copy(deep=False).chunk({"trial": 1})
    encoding = {}
    for name, variable in data.variables.items():
        # Discard inherited source-store encodings before choosing this sink's layout.
        variable.encoding = {}
        if first and "trial" in variable.dims:
            encoding[name] = {
                "chunks": tuple(
                    1 if dim == "trial" else max(chunks)
                    for dim, chunks in zip(
                        variable.dims,
                        variable.chunks or tuple((s,) for s in variable.shape),
                        strict=True,
                    )
                )
            }
    _log_graph("sink " + path.name, data)
    if first:
        compressor = BloscCodec(cname="lz4", clevel=5, shuffle="shuffle")
        for name in ("image", "density", "measurement_count"):
            if name in data:
                encoding.setdefault(name, {})["compressors"] = compressor
        data.to_zarr(
            path,
            mode="w-",
            encoding=encoding,
            zarr_format=3,
            safe_chunks=True,
            align_chunks=True,
        )
    else:
        # Trial chunks of one make every absolute append offset a safe boundary.
        data.to_zarr(
            path, mode="a-", append_dim="trial", safe_chunks=True, align_chunks=True
        )


def validate_axes(product: xarray.Dataset, name: str, trials, schedule) -> None:
    """Check exact trial and time coverage after reopening a product.

    Args:
        product: Image and density on (trial, time, y, x), or estimates on
            (trial, time, py, px), with explicit trial and time coordinates.
        name: Product label for error reporting.
        trials: Ordered global trial labels.
        schedule: Expected image window start timestamps.

    Returns:
        None. Raises RuntimeError for missing, duplicate or reordered labels.
    """
    if "trial" not in product.coords or not np.array_equal(product.trial, trials):
        raise RuntimeError(f"incomplete run: {name} trial labels differ from config")
    if "time" not in product.coords or not np.array_equal(product.time, schedule):
        raise RuntimeError(f"incomplete run: {name} schedule differs from config")


def publish_completion(
    path: Path, started: str, trials: int, experiment_id: str, *, estimated: bool
) -> None:
    """Publish a product-specific marker after validation succeeds.

    Args:
        path: Zarr product that has been written and reopened.
        started: Start of this operation as an ISO timestamp.
        trials: Number of verified trials.
        experiment_id: Experiment label, possibly empty.
        estimated: True only for an estimation product.

    Returns:
        None. A failed marker write leaves no completed marker.
    """
    status_path = Path(str(path) + "_status.zarr")
    status = {
        "experiment_id": experiment_id,
        "started": started,
        "completed": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "trials": trials,
    }
    pending_status = status_path.with_name(
        status_path.name + ".pending-" + uuid.uuid4().hex
    )
    xarray.Dataset({key: ((), value) for key, value in status.items()}).assign_attrs(
        status="complete",
        estimated=estimated,
    ).to_zarr(pending_status, mode="w-", zarr_format=3)
    # Windows can deny a directory rename while a reader briefly holds a
    # newly written file open. Retry only the atomic rename, never the write.
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            pending_status.rename(status_path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32) or status_path.exists():
                raise
            sleep(delay)
    pending_status.rename(status_path)
