"""Recorded receiver and satellite geometry."""

from __future__ import annotations

import dask.dataframe as dd
import numpy as np
import pandas as pd

from .geometry import (
    _DEFAULT_CHUNKS,
    ChunkedGNSSSamples,
    ChunkPolicy,
    GNSSSamples,
    assign_master_slots,
    join_receiver_metadata,
    master_epochs,
    prepare_geometry,
)
from .physics import _validate_positive


def _unmatched_count(frame, epochs, tolerance):
    """Count source rows outside the schedule tolerance.

    Args:
        frame: Concrete source observation partition containing time.
        epochs: Eager master datetime schedule.
        tolerance: Maximum nearest-slot distance in seconds.

    Returns:
        One-element int64 pandas Series, suitable for a lazy sum reduction.
    """
    _, matched = assign_master_slots(
        pd.to_datetime(frame["time"]).to_numpy(), epochs, tolerance
    )
    return pd.Series([int((~matched).sum())], dtype="int64")


def _real_geometry_partition(
    frame,
    rx,
    epochs,
    reference_time,
    proj,
    height,
    el_min,
    availability,
    tec_column,
    tolerance,
):
    """Filter and project one concrete observation partition with shared science.

    Args:
        frame: Pandas source rows carrying stable obs_id/time/rx/sv/az/el.
        rx: Globally validated small receiver lookup, geodetic degrees/km.
        epochs: Master datetime schedule.
        reference_time: Scenario epoch for seconds offsets.
        proj: Shared Local2D frame.
        height: Physical shell altitude in km.
        el_min: Elevation threshold in degrees.
        availability: Geometry or observed availability policy.
        tec_column: Finite measurement column for observed availability.
        tolerance: Nearest-slot timestamp tolerance in seconds.

    Returns:
        Pandas projected rows preserving actual time, source obs_id and
        authoritative master_slot, with local x/y in km and t_seconds.
    """
    from ..pointdata import convert_to_local_coords, project_to_ipp

    slots, matched = assign_master_slots(
        pd.to_datetime(frame["time"]).to_numpy(), epochs, tolerance
    )
    valid = matched & (frame["el"].to_numpy() >= el_min)
    valid &= np.isfinite(frame["az"]) & np.isfinite(frame["el"])
    if availability == "observed":
        valid &= np.isfinite(frame[tec_column])
    result = frame.loc[valid].assign(master_slot=slots[valid]).reset_index(drop=True)
    result = join_receiver_metadata(result, rx)
    if len(result):
        result = project_to_ipp(result, result[["lat", "lon", "alt"]].to_numpy(), height)
        result = convert_to_local_coords(result, proj)
    else:
        result = result.assign(x=pd.Series(dtype="float64"), y=pd.Series(dtype="float64"))
    result["t_seconds"] = (
        pd.to_datetime(result["time"]) - pd.Timestamp(reference_time)
    ).dt.total_seconds()
    return result


class RealGNSSSampler:
    """Epoch-level GNSS sampler from loaded real observations.

    Works from the original epoch-level observations, before
    ``pointdata.get_data()``'s receiver/satellite window aggregation. Every
    retained geometry row receives a simulated measurement (geometry-only
    availability by default); an opt-in observed-availability mode excludes
    rows where a selected loaded TEC column is nonfinite.

    Attributes:
        obs: Epoch-level observation DataFrame from
            ``pointdata.load_observations()``.
        rx: Receiver metadata DataFrame (unique by receiver identity).
        proj: Shared :class:`~gnss_tid.coords.Local2D` projection frame.
        true_height_km: True thin-shell height in km for IPP projection.
        el_min: Minimum elevation filter in degrees.
        start_time: Requested schedule start (UTC, timezone-naive).
        end_time: Requested schedule end, aligned to the cadence.
        cadence_s: Positive raw sampling cadence in seconds.
        availability: ``"geometry"`` or ``"observed"`` availability policy.
        tec_column: Selected TEC column for observed availability.
        timestamp_tolerance_s: Optional nearest-slot tolerance in seconds.
    """

    def __init__(
        self,
        obs: pd.DataFrame | dd.DataFrame,
        rx: pd.DataFrame,
        proj,
        true_height_km: float,
        start_time,
        end_time,
        cadence_s: float,
        el_min: float = 0.0,
        availability: str = "geometry",
        tec_column: str | None = None,
        timestamp_tolerance_s: float = 0.0,
    ) -> None:
        """Store observation tables and sampling settings.

        Args:
            obs: Epoch-level pandas or Dask observation DataFrame with ``time``, ``rx``,
                ``sv``, ``az``, ``el`` columns (from
                ``pointdata.load_observations()``). Missing pandas obs_id is
                assigned once before filtering. Dask inputs require stable,
                non-null globally unique obs_id, validated at preparation.
            rx: Receiver metadata with ``rx``, ``lat``, ``lon``, ``alt``.
            proj: Shared :class:`~gnss_tid.coords.Local2D` projection.
            true_height_km: True thin-shell height in km.
            start_time: Requested schedule start (both endpoints included).
            end_time: Requested schedule end, cadence-aligned.
            cadence_s: Positive raw sampling cadence in seconds.
            el_min: Minimum elevation filter in degrees.
            availability: ``"geometry"`` gives every retained geometry row a
                simulated measurement; ``"observed"`` additionally excludes
                rows where ``tec_column`` is nonfinite after loader
                filtering.
            tec_column: Selected TEC column for observed availability
                (required when ``availability == "observed"``).
            timestamp_tolerance_s: Optional nearest-slot tolerance in
                seconds; must be less than half the raw cadence.

        Raises:
            ValueError: If required columns are missing, availability
                settings are inconsistent, or the cadence is not positive.
        """
        for col in ("time", "rx", "sv", "az", "el"):
            if col not in obs.columns:
                raise ValueError(f"obs is missing required column '{col}'")
        if availability not in ("geometry", "observed"):
            raise ValueError("availability must be 'geometry' or 'observed'")
        if availability == "observed" and not tec_column:
            raise ValueError("observed availability requires a tec_column")
        if availability == "observed" and tec_column not in obs.columns:
            raise ValueError(f"tec_column '{tec_column}' not in obs")
        _validate_positive(cadence_s, "cadence_s")
        self.obs = (
            obs.reset_index(drop=True).copy() if isinstance(obs, pd.DataFrame) else obs
        )
        if "obs_id" not in self.obs.columns:
            if not isinstance(self.obs, pd.DataFrame):
                raise ValueError("Dask observations require explicit stable obs_id")
            self.obs["obs_id"] = np.arange(len(self.obs), dtype="int64")
        if isinstance(self.obs, pd.DataFrame) and (
            self.obs["obs_id"].isna().any() or not self.obs["obs_id"].is_unique
        ):
            raise ValueError("obs_id must be non-null and globally unique")
        self.rx = rx.copy()
        self.proj = proj
        self.true_height_km = float(true_height_km)
        self.el_min = float(el_min)
        self.start_time = pd.Timestamp(start_time).to_datetime64()
        self.end_time = pd.Timestamp(end_time).to_datetime64()
        self.cadence_s = float(cadence_s)
        self.availability = str(availability)
        self.tec_column = tec_column
        self.timestamp_tolerance_s = float(timestamp_tolerance_s)
        self.unmatched_rows = 0

    def sample_chunked(
        self, reference_time: np.datetime64, chunks: ChunkPolicy = _DEFAULT_CHUNKS
    ) -> ChunkedGNSSSamples:
        """Partition, filter and project real geometry without computing payloads.

        Args:
            reference_time: Scenario epoch for actual-timestamp seconds.
            chunks: Geometry partition and aligned observation chunk policy.

        Returns:
            ChunkedGNSSSamples retaining source IDs and nearest master_slot.
            Dask source IDs must already be stable and globally unique; their
            global validation executes at prepare_geometry, before filtering.
        """
        epochs = master_epochs(self.start_time, self.end_time, self.cadence_s)
        assign_master_slots(
            np.array([], dtype="datetime64[ns]"), epochs, self.timestamp_tolerance_s
        )
        # The complete small lookup must be checked before partitioned joins.
        join_receiver_metadata(
            pd.DataFrame({"rx": pd.Series(dtype=self.rx["rx"].dtype)}), self.rx
        )
        rx = self.rx.drop_duplicates("rx").reset_index(drop=True)
        source = (
            dd.from_pandas(self.obs, chunksize=chunks.obs, sort=False)
            if isinstance(self.obs, pd.DataFrame)
            else self.obs
        )
        meta = source._meta.copy()
        meta["master_slot"] = pd.Series(dtype="int64")
        for name in rx.columns:
            if name not in meta:
                meta[name] = pd.Series(dtype=rx[name].dtype)
        for name in ("x", "y", "t_seconds"):
            meta[name] = pd.Series(dtype="float64")
        obs = source.map_partitions(
            _real_geometry_partition,
            rx,
            epochs,
            np.datetime64(reference_time),
            self.proj,
            self.true_height_km,
            self.el_min,
            self.availability,
            self.tec_column,
            self.timestamp_tolerance_s,
            meta=meta,
        )
        unmatched = source.map_partitions(
            _unmatched_count,
            epochs,
            self.timestamp_tolerance_s,
            meta=pd.Series(dtype="int64"),
        ).sum()
        return ChunkedGNSSSamples(
            obs,
            epochs,
            rx,
            self.proj,
            self.true_height_km,
            source_ids=source["obs_id"],
            unmatched=unmatched,
            chunks=chunks,
        )

    def sample(self, reference_time: np.datetime64) -> GNSSSamples:
        """Build epoch-level GNSS sample geometry.

        Assigns observations to master slots, applies elevation and
        availability filtering, projects retained rows to IPPs with
        ``pointdata.project_to_ipp()`` and
        ``pointdata.convert_to_local_coords()``, and computes ``t_seconds``
        from each retained row's actual timestamp relative to the scenario
        epoch.

        Args:
            reference_time: Scenario epoch; ``t_seconds`` are relative to it.

        Returns:
            :class:`GNSSSamples` with one row per retained original
            observation: ``obs_id``, ``time``, ``rx``, ``sv``, ``az``,
            ``el``, ``x`` (km), ``y`` (km), ``t_seconds``, and receiver
            metadata. Evaluating the analytical field yields one dTEC value
            per retained observation.

        Raises:
            ValueError: If the timestamp tolerance exceeds half the cadence.
        """
        if not isinstance(self.obs, pd.DataFrame):
            prepared = prepare_geometry(self.sample_chunked(reference_time))
            self.unmatched_rows = prepared.unmatched_rows
            try:
                return GNSSSamples(
                    prepared.obs.compute(),
                    self.rx,
                    self.proj,
                    self.true_height_km,
                    prepared.epochs,
                )
            finally:
                prepared.release()
        epochs = master_epochs(self.start_time, self.end_time, self.cadence_s)
        self.unmatched_rows = int(
            _unmatched_count(self.obs, epochs, self.timestamp_tolerance_s).iloc[0]
        )
        obs = _real_geometry_partition(
            self.obs,
            self.rx,
            epochs,
            np.datetime64(reference_time),
            self.proj,
            self.true_height_km,
            self.el_min,
            self.availability,
            self.tec_column,
            self.timestamp_tolerance_s,
        )
        return GNSSSamples(
            obs=obs,
            rx=self.rx.drop_duplicates(subset=["rx"]).reset_index(drop=True),
            proj=self.proj,
            true_height_km=self.true_height_km,
            schedule=epochs,
        )
