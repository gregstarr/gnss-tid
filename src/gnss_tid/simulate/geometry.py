"""Observation layouts, epoch assignment, and geometry preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import xarray as xr

from .physics import _validate_positive


@dataclass(frozen=True)
class ChunkPolicy:
    """Positive execution chunk sizes, independent of scientific RNG streams."""

    trial: int = 1
    time: int = 16
    y: int = 64
    x: int = 64
    geometry_epochs: int = 8
    obs: int = 65536

    def __post_init__(self) -> None:
        """Reject noninteger, boolean, or nonpositive chunk sizes."""
        for name, value in vars(self).items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")


_DEFAULT_CHUNKS = ChunkPolicy()


@dataclass(frozen=True)
class ChunkedGNSSSamples:
    """Lazy ragged geometry graph; execution occurs only during preparation.

    Attributes:
        obs: Lazy table containing x/y (km), t_seconds, master_slot, obs_id.
        epochs: Small eager datetime master schedule, including empty slots.
        rx: Globally validated eager receiver lookup.
        proj: Local projection, or None for Cartesian points.
        true_height_km: Physical shell height; NaN for Cartesian points.
        generated_ids: Whether preparation assigns IDs by canonical row rank.
        ordered: Sampler guarantees consecutive partitions and ascending
            (master_slot, obs_id) rows, including empty epoch groups.
        source_ids: Unfiltered real source IDs, for global validation.
        unmatched: Lazy count of timestamps outside schedule tolerance.
        chunks: Execution chunk policy.
        xlim: Cartesian bounds, or None for physical GNSS rays.
        ylim: Cartesian bounds, or None for physical GNSS rays.
    """

    obs: dd.DataFrame
    epochs: np.ndarray
    rx: pd.DataFrame
    proj: object
    true_height_km: float
    generated_ids: bool = False
    source_ids: object = None
    unmatched: object = None
    chunks: ChunkPolicy = ChunkPolicy()
    xlim: tuple | None = None
    ylim: tuple | None = None
    ordered: bool = False

    @property
    def schedule(self) -> np.ndarray:
        """Return the eager master datetime schedule."""
        return self.epochs


@dataclass
class PreparedGeometry:
    """Persisted canonical geometry and lazy aligned one-dimensional arrays.

    All arrays have positional dimension ``obs`` without an eager row index.
    ``obs_id`` is stable identity; ``master_slot`` is authoritative membership.
    ``slot_offsets[s:s+2]`` bounds slot s in every array and in the table.
    """

    obs: dd.DataFrame
    x: da.Array
    y: da.Array
    t_seconds: da.Array
    obs_id: da.Array
    master_slot: da.Array
    epochs: np.ndarray
    slot_offsets: np.ndarray
    partition_lengths: tuple[int, ...]
    rx: pd.DataFrame
    proj: object
    true_height_km: float
    chunks: ChunkPolicy
    unmatched_rows: int = 0
    xlim: tuple | None = None
    ylim: tuple | None = None

    @property
    def schedule(self) -> np.ndarray:
        """Return the eager master datetime schedule, including empty slots."""
        return self.epochs

    @property
    def arrays(self) -> dict[str, da.Array]:
        """Return aligned lazy numeric/identity columns keyed by name."""
        return {
            name: getattr(self, name)
            for name in ("x", "y", "t_seconds", "obs_id", "master_slot")
        }

    def release(self) -> None:
        """Release owned persisted references after all dependent sinks finish.

        No client is closed and no shared scheduler keys are cancelled.
        The prepared object must not be used after release.
        """
        self.obs = None
        for name in self.arrays:
            setattr(self, name, None)

    def export_diagnostics(self, path: str) -> None:
        """Explicitly write receiver and observation CSV sinks.

        Args:
            path: Output filename stem. Only this explicit sink executes I/O.
        """
        self.rx.to_csv(f"{path}_receivers.csv", index=False)
        self.obs.to_csv(f"{path}_observations.csv", single_file=True, index=False)


def _geometry_summary(frame: pd.DataFrame) -> tuple:
    """Summarize one concrete ordered geometry partition.

    Args:
        frame: Pandas observations with authoritative integer master_slot.

    Returns:
        Row count and sparse slot-to-count dictionary; never observation rows.
    """
    return len(frame), frame["master_slot"].value_counts().to_dict()


def _rank_geometry(frame: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Assign generated canonical IDs to one ordered partition.

    Args:
        frame: Canonically ordered pandas geometry partition.
        offset: Sum of preceding partition lengths, computed at preparation.

    Returns:
        Pandas rows with obs_id equal to global positional rank.
    """
    return frame.assign(obs_id=np.arange(offset, offset + len(frame), dtype="int64"))


def prepare_geometry(chunked: ChunkedGNSSSamples, client=None) -> PreparedGeometry:
    """Execute geometry preparation, gathering only validation and compact counts.

    Args:
        chunked: Lazy sampler result. Real IDs are validated globally before
            filtering, and generated IDs are assigned by ordered prefix counts.
        client: Optional caller-owned distributed Client; never closed here.

    Returns:
        PreparedGeometry with persisted slot/identity-ordered Dask DataFrame,
        aligned lazy 1-D Dask arrays, eager schedule and slot offsets. No trial
        physics or image task is part of this execution boundary.
    """
    compute = (
        dask.compute
        if client is None
        else lambda *args: client.gather(client.compute(args))
    )
    if chunked.source_ids is not None:
        ids = chunked.source_ids
        size, unique, nulls = compute(ids.size, ids.nunique(), ids.isna().sum())
        if nulls or size != unique:
            raise ValueError("obs_id must be non-null and globally unique")
    nslots = len(chunked.epochs)
    ordered = chunked.obs
    if not chunked.ordered:
        divisions = [*range(0, nslots, chunked.chunks.geometry_epochs), nslots]
        ordered = ordered.set_index(
            "master_slot", divisions=divisions, drop=False, shuffle_method="tasks"
        ).map_partitions(
            lambda frame: frame.reset_index(drop=True).sort_values(
                ["master_slot", "obs_id"], ignore_index=True
            ),
            meta=chunked.obs._meta,
            clear_divisions=True,
        )
    ordered = ordered.persist() if client is None else client.persist(ordered)
    try:
        tasks = [dask.delayed(_geometry_summary)(part) for part in ordered.to_delayed()]
        unmatched_task = (
            chunked.unmatched.to_delayed() if chunked.unmatched is not None else 0
        )
        results = compute(*tasks, unmatched_task)
        summaries, unmatched = results[:-1], results[-1]
        lengths = tuple(summary[0] for summary in summaries)
        counts = np.zeros(nslots, dtype="int64")
        for _, sparse in summaries:
            for slot, count in sparse.items():
                if not 0 <= slot < nslots:
                    raise ValueError("geometry contains an invalid master_slot")
                counts[slot] += count
        if not sum(lengths):
            raise ValueError(
                "sampler produced no observations (no rays above minimum elevation)"
            )
        arrays = {}
        for name in ("x", "y", "t_seconds", "obs_id", "master_slot"):
            if name == "obs_id" and chunked.generated_ids:
                arrays[name] = da.arange(
                    sum(lengths), chunks=chunked.chunks.obs, dtype="int64"
                )
                continue
            column = ordered[name]
            if isinstance(column.dtype, pd.StringDtype):
                column = column.astype(object)
            arrays[name] = column.to_dask_array(lengths=lengths).rechunk(
                chunked.chunks.obs
            )
        # Only table consumers (e.g. diagnostics) need the ranked pandas
        # frames. The numerical path can use the same ranks without a copy.
        if chunked.generated_ids:
            offsets = np.cumsum((0, *lengths))
            ordered = dd.from_delayed(
                [
                    dask.delayed(_rank_geometry)(part, int(offset))
                    for part, offset in zip(
                        ordered.to_delayed(), offsets[:-1], strict=True
                    )
                ],
                meta=ordered._meta,
            )
        return PreparedGeometry(
            obs=ordered,
            **arrays,
            epochs=chunked.epochs,
            slot_offsets=np.concatenate(([0], np.cumsum(counts))),
            partition_lengths=lengths,
            rx=chunked.rx,
            proj=chunked.proj,
            true_height_km=chunked.true_height_km,
            chunks=chunked.chunks,
            unmatched_rows=int(unmatched),
            xlim=chunked.xlim,
            ylim=chunked.ylim,
        )
    except BaseException:
        del ordered
        raise


@dataclass(frozen=True)
class GridSamples:
    """Uniform-grid sample geometry.

    Attributes:
        x: 1-D coordinate array (dim ``x``, km).
        y: 1-D coordinate array (dim ``y``, km).
        t_seconds: 1-D coordinate array (dim ``time``, seconds relative to
            the scenario epoch).
        time: Actual datetime timestamps (dim ``time``).
        cell_area_km2: Area represented by one measurement, including when
            the grid has only one pixel along an axis.
    """

    x: xr.DataArray
    y: xr.DataArray
    t_seconds: xr.DataArray
    time: xr.DataArray
    cell_area_km2: float | None = None


@dataclass
class GNSSSamples:
    """Epoch-level GNSS sample geometry (one row per original observation).

    Attributes:
        obs: DataFrame with one row per original observation containing
            ``obs_id``, ``time``, ``rx``, ``sv``, ``az``, ``el``, ``x`` (km),
            ``y`` (km), and ``t_seconds``. ``obs_id`` is stable and
            independent of DataFrame index labels.
        rx: Receiver metadata, unique by receiver identity, with geodetic
            ``lat``/``lon`` (degrees), ``alt`` (km), and ECEF coordinates
            (km).
        proj: Shared :class:`~gnss_tid.coords.Local2D` projection frame.
        true_height_km: True thin-shell height in km used for IPP projection.
        schedule: Optional eager master epochs, including empty slots.
    """

    obs: pd.DataFrame
    rx: pd.DataFrame
    proj: object
    true_height_km: float
    schedule: np.ndarray | None = None


@runtime_checkable
class Sampler(Protocol):
    """Geometry sampler returning locations and times, not TEC."""

    def sample(self, reference_time: np.datetime64) -> GridSamples | GNSSSamples:
        """Return sample geometry for the given scenario epoch."""
        ...


def master_epochs(
    start_time,
    end_time,
    cadence_s: float,
) -> np.ndarray:
    """Build the master requested raw-epoch axis before filtering.

    Args:
        start_time: Requested start timestamp (UTC, timezone-naive); both
            endpoints are included.
        end_time: Requested end timestamp; must be aligned to the cadence.
        cadence_s: Positive finite raw sampling cadence in seconds, rounded
            to the nearest nanosecond.

    Returns:
        1-D array of ``np.datetime64`` epochs from ``start_time`` to
        ``end_time`` inclusive at ``cadence_s`` spacing.

    Raises:
        ValueError: If the cadence is not positive/finite or the end time
            is not cadence-aligned.
    """
    _validate_positive(cadence_s, "cadence_s")
    # Integer ticks avoid both rejecting aligned decimal cadences (1 % 0.1)
    # and losing the last slot through truncation (int(0.3 / 0.1)).
    start = pd.Timestamp(start_time).as_unit("ns").to_datetime64()
    end = pd.Timestamp(end_time).as_unit("ns").to_datetime64()
    span_ns = int((end - start).astype(np.int64))
    step_ns = round(float(cadence_s) * 1e9)
    if step_ns == 0 or span_ns < 0 or span_ns % step_ns:
        raise ValueError(
            "end_time must be aligned to cadence_s from start_time; got a "
            f"span of {span_ns / 1e9} s with cadence {cadence_s} s"
        )
    return start + np.arange(span_ns // step_ns + 1) * np.timedelta64(step_ns, "ns")


def _eager_geometry(chunked: ChunkedGNSSSamples) -> GNSSSamples:
    """Materialize an explicitly eager adapter using shared geometry kernels.

    Args:
        chunked: Sampler graph to prepare and gather for the pandas API.

    Returns:
        GNSSSamples with concrete pandas observations and shared metadata.
    """
    prepared = prepare_geometry(chunked)
    try:
        return GNSSSamples(
            prepared.obs.compute().reset_index(drop=True),
            prepared.rx,
            prepared.proj,
            prepared.true_height_km,
            prepared.epochs,
        )
    finally:
        prepared.release()


def join_receiver_metadata(
    obs: pd.DataFrame,
    rx: pd.DataFrame,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Join canonical receiver metadata onto observations with validation.

    Deduplicates identical receiver records within ``tol`` and validates a
    many-to-one join; missing or conflicting receiver positions raise.

    Args:
        obs: Observation DataFrame with a ``rx`` column (one row per
            original observation).
        rx: Receiver metadata, unique by receiver identity, with columns
            ``rx``, ``lat`` (deg), ``lon`` (deg), ``alt`` (km), and ECEF
            coordinates ``x_ecef``/``y_ecef``/``z_ecef`` (km) when present.
        tol: Numerical tolerance for deduplicating identical receiver
            records.

    Returns:
        Observation DataFrame with receiver metadata columns joined
        one-to-one (row count unchanged).

    Raises:
        ValueError: If receiver records conflict beyond ``tol``, receiver
            positions are missing, or the join would expand observations.
    """
    if "rx" not in obs.columns or "rx" not in rx.columns:
        raise ValueError("obs and rx must both contain a 'rx' column")
    geo_cols = [c for c in ("lat", "lon", "alt") if c in rx.columns]
    if not geo_cols:
        raise ValueError("rx must contain receiver position columns")
    position_cols = geo_cols + [
        c for c in ("x_ecef", "y_ecef", "z_ecef") if c in rx.columns
    ]
    rx_unique = rx.drop_duplicates(subset=["rx"])
    if len(rx_unique) != rx["rx"].nunique():
        raise ValueError("rx contains conflicting duplicate receiver records")
    # verify duplicate records agree within tol
    for name, group in rx.groupby("rx"):
        for col in position_cols:
            values = group[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"receiver {name} has nonfinite {col}")
            if np.ptp(values) > tol:
                raise ValueError(
                    f"receiver {name} has conflicting {col} records beyond "
                    f"tolerance {tol}"
                )
    merged = obs.merge(rx_unique, on="rx", how="left", validate="many_to_one")
    if len(merged) != len(obs):
        raise ValueError(
            "receiver join expanded observations; receiver metadata must be unique by rx"
        )
    for col in geo_cols:
        if merged[col].isna().any():
            missing = merged.loc[merged[col].isna(), "rx"].unique()
            raise ValueError(f"missing receiver positions for: {list(missing)}")
    return merged


def assign_master_slots(
    times: np.ndarray,
    epochs: np.ndarray,
    tolerance_s: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign observation timestamps to master slots.

    Args:
        times: Observation timestamps (``np.datetime64`` array).
        epochs: Master requested raw-epoch axis.
        tolerance_s: Optional nearest-slot tolerance in seconds; must be
            less than half the raw cadence. 0 enforces exact matching.

    Returns:
        Tuple ``(slot_index, matched)`` where ``slot_index`` gives the
        assigned master slot per row (-1 for unmatched) and ``matched`` is
        the boolean mask of rows assigned to a slot.

    Raises:
        ValueError: If the tolerance is not less than half the raw cadence.
    """
    cadence = (
        (epochs[1] - epochs[0]) / np.timedelta64(1, "s") if len(epochs) > 1 else np.inf
    )
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("timestamp tolerance must be finite and nonnegative")
    if tolerance_s >= cadence / 2:
        raise ValueError(
            "timestamp tolerance must be less than half the raw cadence; "
            f"got {tolerance_s} s with cadence {cadence} s"
        )
    slot_index = np.full(len(times), -1, dtype=int)
    if tolerance_s == 0:
        # exact timestamp matching against the master axis
        pos = np.searchsorted(epochs, times)
        pos = np.clip(pos, 0, len(epochs) - 1)
        exact = epochs[pos] == times
        slot_index[exact] = pos[exact]
    elif len(epochs) == 1:
        near = np.abs((times - epochs[0]) / np.timedelta64(1, "s")) <= tolerance_s
        slot_index[near] = 0
    else:
        pos = np.searchsorted(epochs, times)
        pos = np.clip(pos, 1, len(epochs) - 1)
        left = np.abs((times - epochs[pos - 1]) / np.timedelta64(1, "s"))
        right = np.abs((epochs[pos] - times) / np.timedelta64(1, "s"))
        nearest = np.where(left <= right, pos - 1, pos)
        dist = np.minimum(left, right)
        near = dist <= tolerance_s
        slot_index[near] = nearest[near]
    matched = slot_index >= 0
    return slot_index, matched


def build_master_windows(
    epochs: np.ndarray,
    window: int,
    step: int,
    slot_index: np.ndarray,
    obs_id: np.ndarray,
    drop_incomplete: bool = True,
) -> list:
    """Build positional ``TimeWindow`` objects on the master epoch axis.

    A window's logical start/end and membership do not move when an epoch
    has no rows; a final incomplete window is dropped by default, not
    internal empty slots. Membership is built only after final filtering,
    using the fixed schedule and retained ``obs_id`` mapping.

    Args:
        epochs: Master requested raw-epoch axis.
        window: Positive count of master slots per window.
        step: Positive count of master slots between window starts.
        slot_index: Assigned master slot per observation (-1 unmatched).
        obs_id: Stable observation IDs aligned to ``slot_index``.
        drop_incomplete: Whether to drop a final incomplete window.

    Returns:
        List of :class:`gnss_tid.pointdata.TimeWindow` with logical
        start/end times on the master axis and ``row_indices`` into the
        retained observation rows. Empty windows keep empty ``row_indices``.

    Raises:
        ValueError: If ``window`` or ``step`` is not a positive count.
    """
    from ..pointdata import TimeWindow

    if window <= 0 or step <= 0:
        raise ValueError("window and step must be positive counts of master slots")
    order = np.argsort(slot_index, kind="stable")
    sorted_slots = slot_index[order]
    windows = []
    start = 0
    n_epochs = len(epochs)
    while start < n_epochs:
        stop = start + window
        if stop > n_epochs:
            if not drop_incomplete:
                stop = n_epochs
                windows.append((start, stop))
            break
        windows.append((start, stop))
        start += step
    result = []
    for w_start, w_stop in windows:
        lo, hi = np.searchsorted(sorted_slots, [w_start, w_stop])
        rows = order[lo:hi]
        result.append(
            TimeWindow(
                epochs[w_start],
                epochs[min(w_stop, n_epochs) - 1],
                rows,
            )
        )
    return result
